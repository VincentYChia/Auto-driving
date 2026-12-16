"""The matched short RL stage of docs/archive/HEADS_PLAN.md (phase 4) for one path generator: one GPU, with rewards from
``pdm_server.py``.

    python pilot_sft/heads/rl_head.py --run <exp>/heads/<sft run> --weights epoch_<k> --out <exp>/heads/<run>-rl-s0 \\
        --rl-scenes <view of the RL scenes> --steps <S> --scale <x> --seed 0

**Each update (the settings are the plan's, the same for every method):**
- Take 32 scenes: the RL scenes, shuffled once with seed 0, in the same order for every method and seed. They are
  rows of the stored training features, and their tokens key the navtrain metric cache.
- Sample 8 candidate paths per scene from the method's stochastic policy (``Head.rl_sample``) at its R7 setting.
- Reward each candidate with NAVSIM v1.1 PDMS, from the server.
- Compute group-relative advantages: (reward - group mean) / (group SD + 1e-4). A scene whose 8 rewards are equal
  gives no gradient, and is counted.
- One gradient step on -mean(advantage x log p) + kl_beta x mean(KL), with log p the exact log-probability of
  what was sampled (``Head.rl_logprob``) and KL its exact KL to the frozen starting policy along that path:
  AdamW, betas (0.9, 0.95), no weight decay, 50 warm-up steps then constant, gradient clip 1.0, bf16.
- The learning rate, kl_beta, and candidates x scenes per update are the R12 recipe's (RL0 = 1e-5, no KL,
  8 x 32).
- R13's options (all off by default, which is the registered recipe):
  - ``--adv dr``: the advantage is reward - group mean, without the SD division (Dr. GRPO).
  - ``--bc-balance 1``: adds lambda x the method's own supervised loss on the logged paths of the update's scenes
    (behaviour cloning). lambda is fixed so that, at the starting weights, this term's gradient norm equals the RL
    term's: each the mean over the first 4 batches, from a separate noise seed. It is logged in run.json.
  - ``--lp-sd-floor 0.1``: every Gaussian step's SD is floored at 0.1 inside the log-probability and KL (D, B, C);
    sampling is unchanged.
- R21's screen options (all off by default):
  - ``--sde-a``: C's Flow-GRPO noise level a (the model's default is 0.7), for sampling and the log-probability.
  - ``--bc-weight``: the BC term's weight, given instead of measured (a screen keeps its start run's weight).
  - ``--skip-tokens``: a file of RL-scene tokens to leave out (R21: scenes where every candidate already scores 1).
- R29's option (off by default): ``--nc-penalty x``: each candidate's reward is PDMS - x (1 - no_at_fault_collisions),
  so an at-fault collision (PDMS 0) scores -x, below every other failure. The log's ``reward`` stays the plain PDMS.
- docs/archive/RL_PLAN.md step B, arm B1 (off by default):
  - ``--adv safety``: a candidate that fails a gate (any at-fault collision, NC < 1, or off the drivable area,
    DAC = 0) gets advantage -1; the others keep their Dr. GRPO advantage clamped at >= 0 (DiffusionDriveV2,
    AMPT). A group where every candidate fails still pushes them all down.
  - ``--replay-frac f``: that fraction of each update's scenes is drawn from the scenes where any candidate failed
    a gate in earlier updates (a buffer of ``--replay-size``), so rare failures come back (hard-case replay).
- docs/archive/RL_PLAN.md step B, arm B2 (off by default): ``--margin-lambda l0`` scores each scene's logged path as a
  ninth candidate (the server must run with ``--ttc2``) and subtracts lambda x [a candidate fails the 2-s
  time-to-collision check that the logged path passes] from its reward. lambda starts at l0 and moves like a
  Lagrange multiplier (Safe RLHF): ln lambda changes by ``--margin-lr`` x the relative excess of the moving
  violation rate over its target, ``--margin-target`` x the rate of the first 50 updates; it stays in [0.01, 2].
- ``--weights`` may be an RL save (``rl_<u>``), so a run can start from another run's save.

**Outputs:**
- Every ``--save-every`` updates, ``rl_<u>.pt`` in the format of the supervised epochs, so ``predict_head.py
  --weights rl_<u>`` loads it.
- ``checkpoint.pt`` for ``--resume``.
- ``log.jsonl``: the reward and its sub-scores, the best-of-8 reward, the share of equal-reward groups, scorer
  errors, the loss, the gradient norm and the time split.
- ``run.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features  # noqa: E402
from pdm_client import PDMClient  # noqa: E402
from predict_head import load_head  # noqa: E402
from train_head import to_torch  # noqa: E402

SUBS = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
        "comfort", "driving_direction_compliance"]


def rl_rows(store: features.Store, rl_view: str, limit_tokens=None, skip_tokens=None):
    """Rows of the stored training features that are RL scenes (the view's train ids), optionally only those in
    ``limit_tokens`` and never those in ``skip_tokens`` (bare tokens)."""
    with open(os.path.join(rl_view, "train.jsonl"), encoding="utf-8") as f:
        ids = {json.loads(l)["id"] for l in f if l.strip()}
    rows = [i for i, x in enumerate(store.ids) if x in ids]
    if limit_tokens is not None:
        rows = [i for i in rows if store.ids[i].rsplit("/", 1)[-1] in limit_tokens]
    if skip_tokens:
        rows = [i for i in rows if store.ids[i].rsplit("/", 1)[-1] not in skip_tokens]
    return rows


def read_tokens(path):
    """A file of bare tokens, one per line, as a set (None without a path)."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


def save(path: str, obj) -> None:
    torch.save(obj, path + ".part")
    os.replace(path + ".part", path)


def advantages(r: torch.Tensor, kind: str, infeasible: torch.Tensor = None) -> torch.Tensor:
    """Group-relative advantages [B, G] from rewards [B, G]. 'grpo' (as registered): (r - mean) / (SD + 1e-4);
    'dr' (R13, Dr. GRPO): r - mean. A group whose rewards are all equal gives zeros either way.
    'safety' (RL_PLAN B1): -1 for every ``infeasible`` candidate, the Dr. GRPO advantage clamped at >= 0 otherwise."""
    std = r.std(1, keepdim=True)
    centred = r - r.mean(1, keepdim=True)
    if kind == "safety":
        a = torch.where(std > 0, centred, torch.zeros_like(r)).clamp(min=0.0)
        return torch.where(infeasible, torch.full_like(r, -1.0), a)
    if kind == "dr":
        return torch.where(std > 0, centred, torch.zeros_like(r))
    return torch.where(std > 0, centred / (std + 1e-4), torch.zeros_like(r))


def gate_failures(res, device: str) -> torch.Tensor:
    """[B, G] True where a candidate fails a PDMS gate: an at-fault collision (NC < 1) or off the drivable area
    (DAC = 0). A scorer error has no sub-scores and counts as no failure."""
    return torch.tensor([[float(c.get("no_at_fault_collisions", 1.0)) < 1.0
                          or float(c.get("drivable_area_compliance", 1.0)) == 0.0 for c in per] for per in res],
                        dtype=torch.bool, device=device)


def margin_violations(res, human, device: str) -> torch.Tensor:
    """RL_PLAN B2: [B, G] 1.0 where a candidate fails the 2-s time-to-collision check (``ttc_2s`` = 0) on a scene
    whose logged path passes it. A missing field (no --ttc2, a scorer error) counts as no violation."""
    rows = []
    for per, h in zip(res, human):
        human_ok = float(h.get("ttc_2s", 0.0)) == 1.0
        rows.append([1.0 if human_ok and float(c.get("ttc_2s", 1.0)) == 0.0 else 0.0 for c in per])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def update_lambda(lam: float, rate: float, target: float, lr: float, lo: float = 0.01, hi: float = 2.0) -> float:
    """RL_PLAN B2: ln lambda moves by lr x (rate - target) / target, at most 1 per update, and lambda stays in
    [lo, hi]; no target, no change."""
    if target <= 0:
        return lam
    step = max(-1.0, min(1.0, lr * (rate - target) / target))
    return float(min(hi, max(lo, lam * math.exp(step))))


def shaped_reward(pdms: torch.Tensor, res, nc_penalty: float, device: str) -> torch.Tensor:
    """R29: PDMS minus ``nc_penalty`` x (1 - no_at_fault_collisions) per candidate, so an at-fault collision ranks below
    every other failure in its group. A scorer error has no sub-scores and gets no extra penalty."""
    if nc_penalty <= 0:
        return pdms
    nc = torch.tensor([[float(c.get("no_at_fault_collisions", 1.0)) for c in per] for per in res], dtype=torch.float32,
                      device=device)
    return pdms - nc_penalty * (1.0 - nc)


def progress_reward(res, device: str) -> torch.Tensor:
    """Study B (docs/STUDY_PLAN_2026-12-15.md): NAVSIM's ego progress alone, 0 for any at-fault collision (static objects
    too) or any road departure. Time to collision and comfort do not count. A scorer error gives 0, as PDMS does."""
    return torch.tensor([[float(c["ego_progress"]) if "error" not in c and float(c["no_at_fault_collisions"]) == 1.0
                          and float(c["drivable_area_compliance"]) == 1.0 else 0.0 for c in per] for per in res],
                        dtype=torch.float32, device=device)


def grad_norm(params) -> float:
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.norm(torch.stack(g))) if g else 0.0


def bc_loss(head, b, device: str, seed: int) -> torch.Tensor:
    """R13's imitation term: the method's own supervised loss on the logged paths of the batch, as in training (bf16).
    Its random draws (masks, noise levels) use their own seed, so the sampling generator is untouched."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            return head.loss(b["feats"], b["mask"], b["ego"], b["xy"])["loss"].float()


def measure_bc_weight(head, store, order, args, device: str, client, batches: int = 4):
    """R13: the BC weight that makes the imitation term's gradient norm equal ``args.bc_balance`` x the RL term's at
    the starting weights, each the mean over the first ``batches`` batches of the scene order. The candidates come
    from a separate generator, so the first update's candidates match the recipes without BC. No weight changes."""
    gen = torch.Generator(device=device).manual_seed(5000 + args.seed)
    params = [p for p in head.parameters() if p.requires_grad]
    rl_n, bc_n = [], []
    for u in range(batches):
        idx = order[u * args.scenes_per_update : (u + 1) * args.scenes_per_update]
        b = to_torch(store.batch(idx), device)
        tokens = [store.ids[i].rsplit("/", 1)[-1] for i in idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            xy, trace = head.rl_sample(b["feats"], b["mask"], b["ego"], args.g, args.steps, args.scale, gen)
        paths = xy.float().cpu().numpy().round(3)
        res = client.score([(t, paths[i].tolist()) for i, t in enumerate(tokens)])
        r = torch.tensor([[c["score"] for c in per] for per in res], dtype=torch.float32, device=device)
        head.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            lp = head.rl_logprob(b["feats"], b["mask"], b["ego"], trace, lp_floor=args.lp_sd_floor)
        (-(advantages(r, args.adv) * lp.float()).mean()).backward()
        rl_n.append(grad_norm(params))
        head.zero_grad(set_to_none=True)
        bc_loss(head, b, device, 9000 + u).backward()
        bc_n.append(grad_norm(params))
        head.zero_grad(set_to_none=True)
    w = args.bc_balance * float(np.mean(rl_n)) / max(float(np.mean(bc_n)), 1e-12)
    return w, [round(x, 5) for x in rl_n], [round(x, 5) for x in bc_n]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="the supervised run to start from")
    p.add_argument("--weights", required=True, help="epoch_<k>: its navdev best-of-6 epoch (R10)")
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default=os.path.expanduser("~/navsim_workspace/head_cache/h1_l12-18-24/train"))
    p.add_argument("--rl-scenes", required=True, help="the view whose train.jsonl ids are the RL scenes (v1-nt)")
    p.add_argument("--only-tokens", default=None, help="a file of tokens to restrict to (the throughput trial)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--scale", type=float, required=True, help="the method's R7 sampling setting")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--scenes-per-update", type=int, default=32)
    p.add_argument("--g", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-beta", type=float, default=0.0,
                   help="weight of the exact KL to the frozen starting policy along each sampled path (R12); 0 = none")
    p.add_argument("--adv", choices=("grpo", "dr", "safety"), default="grpo",
                   help="grpo: (r - mean) / (SD + 1e-4), as registered; dr: r - mean (R13, Dr. GRPO); safety: -1 "
                        "for a gate failure, the dr advantage clamped at >= 0 otherwise (RL_PLAN B1)")
    p.add_argument("--replay-frac", type=float, default=0.0,
                   help="RL_PLAN B1: share of each update's scenes drawn from scenes where a candidate failed a gate")
    p.add_argument("--replay-size", type=int, default=4096, help="RL_PLAN B1: the failure buffer's length")
    p.add_argument("--margin-lambda", type=float, default=0.0,
                   help="RL_PLAN B2: start weight of the 2-s margin penalty; 0 = off (needs pdm_server --ttc2)")
    p.add_argument("--margin-target", type=float, default=0.5,
                   help="RL_PLAN B2: the violation-rate target as a fraction of the first 50 updates' rate")
    p.add_argument("--margin-lr", type=float, default=0.02, help="RL_PLAN B2: the multiplier's step")
    p.add_argument("--bc-balance", type=float, default=0.0,
                   help="R13: add the supervised loss on the logged paths, weighted so its gradient norm is this "
                        "multiple of the RL term's at the start; 0 = none")
    p.add_argument("--lp-sd-floor", type=float, default=0.0,
                   help="R13: floor on every Gaussian step's SD inside the log-probability and KL; 0 = exact")
    p.add_argument("--sde-a", type=float, default=0.0,
                   help="R21: C's Flow-GRPO noise level a for sampling and the log-probability; 0 = the model's 0.7")
    p.add_argument("--bc-weight", type=float, default=0.0,
                   help="R21: the BC term's weight, given instead of measured by --bc-balance; 0 = not given")
    p.add_argument("--skip-tokens", default=None, help="R21: a file of RL-scene tokens to leave out")
    p.add_argument("--nc-penalty", type=float, default=0.0,
                   help="R29: reward = PDMS - this x (1 - no_at_fault_collisions) per candidate; 0 = PDMS alone")
    p.add_argument("--reward", choices=("pdms", "progress"), default="pdms",
                   help="Study B: progress = ego progress, 0 on any collision or road departure. The BC weight is "
                        "measured with PDMS either way, so both rewards get the same weight")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0, help="the RL seed: sampling noise (the scene order is always seed 0)")
    p.add_argument("--port", type=int, default=47411)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.reward == "progress" and (args.nc_penalty > 0 or args.margin_lambda > 0 or args.adv == "safety"):
        raise SystemExit("--reward progress is tested alone: no --nc-penalty, --margin-lambda or --adv safety")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    src = torch.load(os.path.join(args.run, f"{args.weights}.pt"), map_location="cpu", weights_only=False)
    head = load_head(os.path.join(args.run, f"{args.weights}.pt"), device)
    head.train()
    ref = None
    if args.kl_beta > 0:  # the frozen starting policy, for the KL term
        ref = load_head(os.path.join(args.run, f"{args.weights}.pt"), device)
        for q in ref.parameters():
            q.requires_grad_(False)
    if args.sde_a > 0:  # R21: an instance attribute shadows the class's FLOW_GRPO_A in _flow_sde_step
        if head.cfg.kind != "flow":
            raise SystemExit("--sde-a applies to flow matching (C) only")
        for h in (head, ref):
            if h is not None:
                h.FLOW_GRPO_A = args.sde_a
    store = features.Store(args.cache, head.cfg.layers)
    only = read_tokens(args.only_tokens)
    skip = read_tokens(args.skip_tokens)
    rows = rl_rows(store, args.rl_scenes, only, skip)
    order = random.Random(0).sample(rows, len(rows))  # the same scene order for every method and seed
    measure_bc = args.bc_balance > 0 and args.bc_weight <= 0
    need = max(args.updates, 4 if measure_bc else 0) * args.scenes_per_update  # BC's weight reads 4 batches
    while len(order) < need:  # more updates than scenes: further passes, each its own fixed permutation
        order += random.Random(len(order)).sample(rows, len(rows))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    gen = torch.Generator(device=device).manual_seed(1000 + args.seed)
    u0, bc_w = 0, 0.0
    replay = collections.deque(maxlen=args.replay_size)  # RL_PLAN B1: row indices of scenes with a gate failure
    lam, margin_rates, margin_ema, margin_target = args.margin_lambda, [], None, 0.0  # RL_PLAN B2
    ck = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        head.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        sched.load_state_dict(c["scheduler"])
        gen.set_state(c["generator"])
        u0, bc_w = c["update"], c.get("bc_weight", 0.0)
        replay.extend(c.get("replay", []))
        m = c.get("margin", {})
        lam, margin_ema, margin_target = m.get("lambda", lam), m.get("ema"), m.get("target", 0.0)
        margin_rates = m.get("first_rates", [])
        print(f"resumed at update {u0}", flush=True)
    run = {"args": vars(args), "start": {"run": args.run, "weights": args.weights, "dev": src.get("dev")},
           "config": head.cfg.to_dict(), "rl_scenes": len(rows), "skipped_scenes": len(skip or ()),
           "sde_a": getattr(head, "FLOW_GRPO_A", None) if head.cfg.kind == "flow" else None, "scenes_used": need,
           "passes": round(need / max(1, len(rows)), 3), "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(f"RL of {head.cfg.kind} from {args.run}/{args.weights}: {len(rows)} RL scenes, {args.updates} updates x "
          f"{args.scenes_per_update} scenes x {args.g} candidates ({run['passes']} passes)", flush=True)

    client = PDMClient(args.port)
    if args.bc_weight > 0:  # R21: given (a resumed run keeps its stored weight, which is the same)
        bc_w = bc_w if bc_w > 0 else args.bc_weight
        run["bc"] = {"weight": bc_w, "given": True, "rule": "docs/archive/HEADS_PLAN.md R21"}
        with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
            json.dump(run, f, indent=1)
    elif args.bc_balance > 0:
        if bc_w <= 0:  # measured once, at the starting weights; a resumed run keeps its weight
            bc_w, rl_n, bc_n = measure_bc_weight(head, store, order, args, device, client)
            run["bc"] = {"weight": bc_w, "balance": args.bc_balance, "rl_grad_norms": rl_n, "bc_grad_norms": bc_n,
                         "rule": "docs/archive/HEADS_PLAN.md R13"}
            print(f"BC weight {bc_w:.6g} (RL gradient norms {rl_n}, BC {bc_n})", flush=True)
        run.setdefault("bc", {"weight": bc_w, "balance": args.bc_balance, "rule": "docs/archive/HEADS_PLAN.md R13"})
        with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
            json.dump(run, f, indent=1)
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
    weights = {k: src[k] for k in ("config", "stats")}
    for u in range(u0, args.updates):
        t0 = time.time()
        idx = list(order[u * args.scenes_per_update : (u + 1) * args.scenes_per_update])
        n_rep = int(round(args.replay_frac * args.scenes_per_update)) if replay else 0
        if n_rep:  # RL_PLAN B1: revisit scenes where a candidate failed a gate
            rr = random.Random(7919 * (args.seed + 1) + u)
            idx = idx[: args.scenes_per_update - n_rep] + [replay[rr.randrange(len(replay))] for _ in range(n_rep)]
        b = to_torch(store.batch(idx), device)
        tokens = [store.ids[i].rsplit("/", 1)[-1] for i in idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            xy, trace = head.rl_sample(b["feats"], b["mask"], b["ego"], args.g, args.steps, args.scale, gen)
        t1 = time.time()
        paths = xy.float().cpu().numpy().round(3)
        if args.margin_lambda > 0:  # RL_PLAN B2: the logged path is scored as a ninth candidate
            logged = b["xy"].float().cpu().numpy().round(3)
            res = client.score([(t, paths[i].tolist() + [logged[i].tolist()]) for i, t in enumerate(tokens)])
            human = [per[-1] for per in res]
            res = [per[:-1] for per in res]
        else:
            res = client.score([(t, paths[i].tolist()) for i, t in enumerate(tokens)])
        t2 = time.time()
        pdms = torch.tensor([[c["score"] for c in per] for per in res], dtype=torch.float32, device=device)
        r = progress_reward(res, device) if args.reward == "progress" else shaped_reward(pdms, res, args.nc_penalty, device)
        if args.margin_lambda > 0:  # RL_PLAN B2: the margin penalty and its multiplier
            viol = margin_violations(res, human, device)
            rate = float(viol.mean())
            r = r - lam * viol
            margin_ema = rate if margin_ema is None else 0.98 * margin_ema + 0.02 * rate
            if len(margin_rates) < 50:
                margin_rates.append(rate)
                if len(margin_rates) == 50:
                    margin_target = args.margin_target * float(np.mean(margin_rates))
            else:
                lam = update_lambda(lam, margin_ema, margin_target, args.margin_lr)
        errors = sum(1 for per in res for c in per if "error" in c)
        std = r.std(1, keepdim=True)
        fail = gate_failures(res, device)
        n_coll = torch.tensor([[float(c.get("no_at_fault_collisions", 1.0)) < 1.0 for c in per] for per in res],
                              dtype=torch.float32, device=device).sum(1)
        if args.replay_frac > 0:
            replay.extend(idx[i] for i in range(len(idx)) if bool(fail[i].any()))
        adv = advantages(r, args.adv, fail)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            if ref is not None:
                lp, kl = head.rl_logprob(b["feats"], b["mask"], b["ego"], trace, ref, lp_floor=args.lp_sd_floor)
            else:
                lp = head.rl_logprob(b["feats"], b["mask"], b["ego"], trace, lp_floor=args.lp_sd_floor)
                kl = torch.zeros(1, device=device)
        rl_loss = -(adv * lp.float()).mean() + args.kl_beta * kl.float().mean()
        bc = bc_loss(head, b, device, 100003 * (args.seed + 1) + u) if bc_w > 0 else None
        loss = rl_loss + bc_w * bc if bc is not None else rl_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        t3 = time.time()
        rec = {"update": u + 1, "reward": round(float(pdms.mean()), 4), "best_of_g": round(float(pdms.max(1).values.mean()), 4),
               **({"reward_shaped": round(float(r.mean()), 4)} if args.nc_penalty > 0 or args.reward == "progress" else {}),
               "equal_reward_groups": round(float((std.squeeze(1) == 0).float().mean()), 3), "scorer_errors": errors,
               "gate_failure_samples": round(float(fail.float().mean()), 4),
               "mixed_collision_groups": round(float(((n_coll > 0) & (n_coll < args.g)).float().mean()), 3),
               "all_collide_groups": round(float((n_coll == args.g).float().mean()), 3),
               **({"replayed_scenes": n_rep, "replay_buffer": len(replay)} if args.replay_frac > 0 else {}),
               **({"margin_violation": round(rate, 4), "margin_ema": round(margin_ema, 4), "margin_lambda": round(lam, 4),
                   "margin_target": round(margin_target, 4),
                   "human_ttc2_fail": round(float(np.mean([float(h.get("ttc_2s", 0.0)) == 0.0 for h in human])), 3)}
                  if args.margin_lambda > 0 else {}),
               "loss": round(float(loss), 5), "kl": round(float(kl.float().mean()), 5), "grad_norm": round(float(gn), 3),
               **({"bc": round(float(bc), 5)} if bc is not None else {}),
               "lr": sched.get_last_lr()[0],
               **{k: round(float(np.mean([c.get(k, 0.0) for per in res for c in per])), 4) for k in SUBS},
               "s_sample": round(t1 - t0, 2), "s_score": round(t2 - t1, 2), "s_update": round(t3 - t2, 2),
               "paths_per_s": round(len(tokens) * args.g / max(t2 - t1, 1e-6), 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (u + 1) % 10 == 0 or u == u0:
            print(json.dumps(rec), flush=True)
        if (u + 1) % args.save_every == 0 or u + 1 == args.updates:
            save(os.path.join(args.out, f"rl_{u + 1}.pt"), {**weights, "model": head.state_dict(), "epoch": f"rl_{u + 1}"})
            save(ck, {"model": head.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                      "generator": gen.get_state(), "update": u + 1, "bc_weight": bc_w, "replay": list(replay),
                      "margin": {"lambda": lam, "ema": margin_ema, "target": margin_target, "first_rates": margin_rates}})
    client.close()
    run["finished_updates"] = args.updates
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


if __name__ == "__main__":
    main()
