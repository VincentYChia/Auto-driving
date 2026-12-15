"""docs/archive/CONTEXT_PLAN.md section 5, iteration 4: the cue branch with a line on every training scene (GPU).

Three steps, each its own call:

    python pilot_sft/heads/cue_branch_it4.py lines --adapter <H1>/adapter --pool-view <it4-unseen-p12> \\
        --pool-cues <cues_it4_pool.json> --navtest-cues <heads>/context_1202/cues_navtest.json --out <run>
    python pilot_sft/heads/cue_branch_it4.py train --kind R --store <head_cache>/it4_unseen/train --pool-view <...> \\
        --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 --out <run>/R
    python pilot_sft/heads/cue_branch_it4.py navtest --kind R --store <head_cache>/h1_l12-18-24/navtest \\
        --branch <run>/R/branch_best.pt --writer-run <...> --default <B0 navtest steps2/single> --out <run>/R/navtest

- ``lines``: each pool scene's simulated line (``cue_branch_eval.sim_line``) and each navtest scene's, and the frozen
  0.8B's hidden states (layers 12/18/24) of every distinct line text (``line_states.pt``).
- ``train``: the branch (``cue_branch.py``, every writer block) on the frozen default system, the writer's flow-matching
  imitation loss on the logged path, from the cached features. **R** reads each scene's own line; **F** reads the fixed
  line on every scene. Same seed, same scene order and the same noise for both. Probes every ``--probe-every`` updates
  on a fixed set of validation scenes (held-out logs): R with the right lines, R with shuffled lines, F's fixed line,
  and no line (the default system); ``branch_best.pt`` is the save with the lowest validation loss for its own kind.
- ``navtest``: every navtest scene's path with the branch reading its line (``with``) and without (``without``, the
  default system from the same cached features), and the speed-only form (``speedonly``: the no-line path at the
  with-line distance, never ahead, ``postprocess.retime``), each as ``<out>/<variant>/single/shard_000_of_001.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_branch_train as cbt  # noqa: E402
import features  # noqa: E402

FIXED = "Instructor: nothing notable."
LAYERS = (12, 18, 24)


def token_of(row_id: str) -> str:
    return row_id.rsplit("/", 1)[-1]


def log_of(row_id: str) -> str:
    return row_id.split("/")[1]


def line_for(kind: str, token: str, lines: dict) -> str:
    return FIXED if kind == "F" else lines[token]


def cue_batch(texts, states: dict, device: str):
    """Padded line states [b, L, n, d] and mask [b, n] for the texts of one batch."""
    ts = [states[t] for t in texts]
    n = max(x.shape[1] for x in ts)
    L, d = ts[0].shape[0], ts[0].shape[2]
    cf = torch.zeros(len(ts), L, n, d, dtype=torch.bfloat16)
    cm = torch.zeros(len(ts), n, dtype=torch.bool)
    for i, x in enumerate(ts):
        cf[i, :, : x.shape[1]] = x
        cm[i, : x.shape[1]] = True
    return cf.to(device, non_blocking=True), cm.to(device, non_blocking=True)


def cmd_lines(a) -> None:
    import cue_branch_eval as cbe
    from transformers import AutoProcessor

    os.makedirs(a.out, exist_ok=True)
    with open(a.pool_cues, encoding="utf-8") as f:
        pool_c = json.load(f)["cues"]
    with open(a.navtest_cues, encoding="utf-8") as f:
        nav_c = json.load(f)["cues"]
    ids = [json.loads(l)["id"] for l in open(os.path.join(a.pool_view, "train.jsonl"), encoding="utf-8") if l.strip()]
    pool = {token_of(i): cbe.sim_line(pool_c[token_of(i)]) for i in ids if token_of(i) in pool_c}
    nav = {t: cbe.sim_line(c) for t, c in nav_c.items()}
    texts = sorted(set(pool.values()) | set(nav.values()) | {FIXED})
    device = "cuda"
    lm, backbone = cbt.load_lm(a.model, a.adapter, device)
    tok = AutoProcessor.from_pretrained(a.adapter).tokenizer
    tok.padding_side = "right"
    states = cbt.line_states(backbone, tok, texts, device)
    torch.save(states, os.path.join(a.out, "line_states.pt"))
    for name, d in (("lines_pool.json", pool), ("lines_navtest.json", nav)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            json.dump(d, f)
    counts = {}
    for t in pool.values():
        counts[t] = counts.get(t, 0) + 1
    print(json.dumps({"pool_scenes": len(ids), "pool_with_lines": len(pool), "navtest_lines": len(nav),
                      "distinct_lines": len(texts), "pool_nothing_notable": counts.get(FIXED, 0),
                      "top_pool_lines": sorted(counts.items(), key=lambda kv: -kv[1])[:8]}), flush=True)


def cmd_train(a) -> None:
    import train_head as th
    from predict_head import load_head

    device = "cuda"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    store = features.Store(a.store)
    with open(os.path.join(a.lines_dir, "lines_pool.json"), encoding="utf-8") as f:
        lines = json.load(f)
    states = torch.load(os.path.join(a.lines_dir, "line_states.pt"), weights_only=False)
    with open(os.path.join(a.pool_view, "val_logs.json"), encoding="utf-8") as f:
        val_logs = set(json.load(f))
    rows = [i for i, rid in enumerate(store.ids) if token_of(rid) in lines]
    val = [i for i in rows if log_of(store.ids[i]) in val_logs]
    train = [i for i in rows if log_of(store.ids[i]) not in val_logs]
    rng = random.Random(a.seed)
    probe_rows = sorted(rng.sample(val, min(a.probe_scenes, len(val))))
    perm = probe_rows[:]
    random.Random(a.seed + 1).shuffle(perm)
    shuffled = {r: lines[token_of(store.ids[p])] for r, p in zip(probe_rows, perm)}  # R's shuffled-line probe

    src = os.path.join(a.writer_run, f"{a.writer_weights}.pt")
    head = load_head(src, device)
    for q in head.parameters():
        q.requires_grad_(False)
    head.eval()
    branch = cb.CueBranch(head.cfg, cb.parse_blocks("all", head.cfg.depth), n_layers=len(LAYERS)).to(device)
    opt = torch.optim.AdamW(branch.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    run = {"args": vars(a), "kind": a.kind, "train_scenes": len(train), "val_scenes": len(val),
           "probe_scenes": len(probe_rows), "store_rows": store.rows, "rows_with_lines": len(rows),
           "branch_parameters": int(sum(q.numel() for q in branch.parameters())), "writer": src,
           "rule": "docs/archive/CONTEXT_PLAN.md section 5, iteration 4"}
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(json.dumps({k: v for k, v in run.items() if k != "args"}), flush=True)

    def loss_of(b, texts, seed):
        tb = th.to_torch(b, device)
        cf, cm = cue_batch(texts, states, device) if texts is not None else (None, None)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return cb.loss(head, branch, tb["feats"], tb["mask"], tb["ego"], tb["xy"], cf, cm)

    def probe():
        branch.eval()
        sums = {"right": 0.0, "shuffled": 0.0, "fixed": 0.0, "none": 0.0}
        with torch.no_grad():
            for k in range(0, len(probe_rows), 64):
                part = probe_rows[k : k + 64]
                b = store.batch(part)
                seed = 424242 + k
                toks = [token_of(store.ids[r]) for r in part]
                sums["none"] += float(loss_of(b, None, seed)) * len(part)
                sums["fixed"] += float(loss_of(b, [FIXED] * len(part), seed)) * len(part)
                if a.kind == "R":
                    sums["right"] += float(loss_of(b, [lines[t] for t in toks], seed)) * len(part)
                    sums["shuffled"] += float(loss_of(b, [shuffled[r] for r in part], seed)) * len(part)
        branch.train()
        n = max(1, len(probe_rows))
        out = {f"val_{k}": round(v / n, 6) for k, v in sums.items() if a.kind == "R" or k in ("fixed", "none")}
        if a.kind == "R":
            out["val_content_gain"] = round((sums["shuffled"] - sums["right"]) / n, 6)
        out["val_own"] = out["val_right"] if a.kind == "R" else out["val_fixed"]
        return out

    def save(name):
        torch.save({"branch": branch.state_dict(), "blocks": branch.blocks, "cue_layers": list(LAYERS), "writer": src,
                    "config": head.cfg.to_dict(), "update": name, "kind": a.kind}, os.path.join(a.out, f"{name}.pt"))

    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    rec = {"update": 0, **probe(), "best": True}
    log.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    best = rec["val_own"]
    save("branch_best")
    order_rng = random.Random(a.seed)
    order = []
    while len(order) < a.updates * a.batch:
        order += order_rng.sample(train, len(train))
    order = order[: a.updates * a.batch]
    t0 = time.time()
    for u, b in enumerate(th.batches(store, order, a.batch, a.workers)):
        toks = [token_of(store.ids[r]) for r in order[u * a.batch : (u + 1) * a.batch]]
        loss = loss_of(b, [line_for(a.kind, t, lines) for t in toks], 100003 * (a.seed + 1) + u)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        opt.step()
        sched.step()
        rec = {"update": u + 1, "loss": round(float(loss), 6), "grad_norm": round(float(gn), 4)}
        if (u + 1) % a.probe_every == 0 or u + 1 == a.updates:
            rec.update(probe())
            rec["gates"] = [round(float(g), 4) for g in torch.tanh(branch.gate.detach())]
            rec["elapsed_s"] = round(time.time() - t0, 1)
            if rec["val_own"] < best:
                best = rec["val_own"]
                save("branch_best")
                rec["best"] = True
            print(json.dumps(rec), flush=True)
            save(f"branch_{u + 1}")
        log.write(json.dumps(rec) + "\n")
        log.flush()
    run.update({"finished_updates": a.updates, "best_val_own": best, "seconds": round(time.time() - t0, 1),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


def write_folder(folder: str, paths: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
        for t, w in paths.items():
            f.write(json.dumps({"token": t, "waypoints": w}) + "\n")


def cmd_navtest(a) -> None:
    import cue_branch_eval as cbe
    import postprocess as pp
    import train_head as th
    from predict_head import load_head

    device = "cuda"
    store = features.Store(a.store)
    states = torch.load(os.path.join(a.lines_dir, "line_states.pt"), weights_only=False)
    with open(os.path.join(a.lines_dir, "lines_navtest.json"), encoding="utf-8") as f:
        lines = json.load(f)
    head = load_head(os.path.join(a.writer_run, f"{a.writer_weights}.pt"), device)
    branch = cbe.load_branch(a.branch, head, device)
    toks = [token_of(r) for r in store.ids]
    with_line, without = {}, {}
    order = list(range(store.rows))
    with torch.no_grad():
        for k, b in enumerate(th.batches(store, order, 64, 4)):
            part = order[k * 64 : (k + 1) * 64]
            tb = th.to_torch(b, device)
            texts = [line_for(a.kind, toks[r], lines) if toks[r] in lines else FIXED for r in part]
            cf, cm = cue_batch(texts, states, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pc = cb.generate(head, branch, tb["feats"], tb["mask"], tb["ego"], a.steps, cf, cm)
                pn = cb.generate(head, branch, tb["feats"], tb["mask"], tb["ego"], a.steps)
            for i, r in enumerate(part):
                with_line[toks[r]] = pc[i].float().cpu().round(decimals=3).tolist()
                without[toks[r]] = pn[i].float().cpu().round(decimals=3).tolist()
    # <out>/<variant>/single: each variant in its own folder, so b_eval.slowed_folder's single_s<f> siblings stay apart
    write_folder(os.path.join(a.out, "with", "single"), with_line)
    write_folder(os.path.join(a.out, "without", "single"), without)
    write_folder(os.path.join(a.out, "speedonly", "single"), {t: pp.retime(without[t], with_line[t]) for t in with_line})
    check = {"scenes": len(with_line), "with_a_line": sum(1 for t in toks if t in lines), "kind": a.kind,
             "branch": os.path.abspath(a.branch)}
    if a.default:
        stored = {}
        with open(os.path.join(a.default, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    stored[r["token"]] = r["waypoints"]
        d = np.array([np.abs(np.array(without[t]) - np.array(stored[t])).max() for t in without if t in stored])
        check.update({"without_vs_default_max_m": round(float(d.max()), 4), "without_vs_default_mean_m":
                      round(float(d.mean()), 5), "compared": int(len(d))})
    with open(os.path.join(a.out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, indent=1)
    print(json.dumps(check), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("lines", "train", "navtest"))
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter")
    p.add_argument("--pool-view")
    p.add_argument("--pool-cues")
    p.add_argument("--navtest-cues")
    p.add_argument("--lines-dir")
    p.add_argument("--store")
    p.add_argument("--kind", choices=("R", "F"), default="R")
    p.add_argument("--writer-run")
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--branch")
    p.add_argument("--default", default=None)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--probe-every", type=int, default=250)
    p.add_argument("--probe-scenes", type=int, default=2048)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"lines": cmd_lines, "train": cmd_train, "navtest": cmd_navtest}[a.step](a)


if __name__ == "__main__":
    main()
