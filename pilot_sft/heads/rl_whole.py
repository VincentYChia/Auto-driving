"""docs/archive/RL_PLAN.md step C: RL on the whole fast model, the 0.8B pilot and the path generator together.

    python pilot_sft/heads/rl_whole.py --model Qwen/Qwen3.5-0.8B --adapter <H1 run>/adapter --view <RL view> \\
        --only-tokens <R27's scene tokens> --writer-run <heads>/c-r152-l12-18-24-s2-soup --writer-weights soup \\
        --out <heads>/<run> [step B's options: --adv safety --replay-frac 0.25 --margin-lambda 0.5 ...]

Unlike ``rl_head.py``, which reads the frozen pilot's stored features, every update runs the pilot itself:
- **The pilot:** Qwen3.5-0.8B with H1's adapter merged in, plus a new LoRA (rank 16, alpha 32, no dropout) on every
  linear layer of the language model (``train_lora.language_linear_layers``); the vision tower stays frozen.
  Gradient checkpointing.
- **Its features:** one prefill per scene, as ``cache_features.py`` stores them: hidden states 12, 18 and 24 from the
  ``<|vision_start|>`` token on, the image at the view's width, the prompt as in training.
- **The path generator:** R28's single model (the soup), C's flow sampler with the RL settings of ``rl_head.py``.
- **Each update:** 32 scenes; the generator samples 8 paths from the live features (no gradient), NAVSIM v1.1 scores
  them (``pdm_server.py``), and one step on -mean(advantage x log p) + BC x the generator's own supervised loss on the
  logged path, both through the live features, so the LoRA learns from the driving score too. AdamW, betas (0.9,
  0.95), learning rates 3e-5 (LoRA, about 10 x full fine-tuning's) and 1e-5 (generator), 50 warm-up steps, gradient
  clip 1.0 over both, bf16. Step B's options (advantages, failure replay, the margin penalty) work as in ``rl_head.py``.
- **Saves** every ``--save-every`` updates: the generator as ``rl_<u>.pt`` (``predict_head.py`` loads it) and the LoRA
  as ``lora_rl_<u>/``; ``cache_features.py --extra-adapter`` computes a save's features for prediction.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # pilot_sft/: train_lora, view_images
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # the repo: data_pipeline

import features  # noqa: E402
import rl_head  # noqa: E402
import train_lora  # noqa: E402
from cache_features import Encoder  # noqa: E402
from pdm_client import PDMClient  # noqa: E402
from predict_head import load_head  # noqa: E402

LAYERS = (12, 18, 24)


def token_of(item_id: str) -> str:
    return item_id.rsplit("/", 1)[-1]


def rl_items(view: str, only_tokens: str):
    """The view's training items whose scene token is in ``only_tokens`` (R27's RL scenes, all with a metric cache)."""
    keep = set(open(only_tokens, encoding="utf-8").read().split()) if only_tokens else None
    items = train_lora.read_jsonl(os.path.join(view, "train.jsonl"))
    return [it for it in items if keep is None or token_of(it["id"]) in keep]


def live_features(backbone, batch, start: int, layers=LAYERS):
    """feats [B, L, t, d] and mask [B, t] from one prefill, laid out as ``cache_features.py`` stores them."""
    out = backbone(**batch, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    stored = batch["attention_mask"].sum(dim=1) - start
    t = int(stored.max())
    feats = torch.stack([hs[l][:, start : start + t] for l in layers], dim=1)
    mask = torch.arange(t, device=feats.device)[None, :] < stored[:, None]
    return feats, mask


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True, help="H1's adapter, merged into the base model first")
    p.add_argument("--view", required=True, help="the pilot_v1 view whose train.jsonl holds the RL scenes")
    p.add_argument("--only-tokens", default=None)
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="soup")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr-lora", type=float, default=3e-5)
    p.add_argument("--lr-writer", type=float, default=1e-5)
    p.add_argument("--updates", type=int, default=3000)
    p.add_argument("--scenes-per-update", type=int, default=32)
    p.add_argument("--g", type=int, default=8)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--sde-a", type=float, default=0.7)
    p.add_argument("--lp-sd-floor", type=float, default=0.1)
    p.add_argument("--adv", choices=("grpo", "dr", "safety"), default="dr")
    p.add_argument("--replay-frac", type=float, default=0.0)
    p.add_argument("--replay-size", type=int, default=4096)
    p.add_argument("--margin-lambda", type=float, default=0.0)
    p.add_argument("--margin-target", type=float, default=0.5)
    p.add_argument("--margin-lr", type=float, default=0.02)
    p.add_argument("--bc-weight", type=float, required=True, help="the BC term's weight (seed 2's, as step B)")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--port", type=int, default=47411)
    p.add_argument("--workers", type=int, default=4, help="threads building batches ahead of the GPU")
    p.add_argument("--limit", type=int, default=None, help="only the first N RL scenes (smoke tests)")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    torch.set_num_threads(2)
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    items = rl_items(args.view, args.only_tokens)[: args.limit]
    order = random.Random(0).sample(range(len(items)), len(items))
    while len(order) < args.updates * args.scenes_per_update:
        order += random.Random(len(order)).sample(range(len(items)), len(items))
    encoder = Encoder(args.adapter, args.view)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = train_lora.language_linear_layers(model)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=targets, task_type="CAUSAL_LM")).to(device)
    model.train()
    backbone = model.base_model.model.model  # vision tower + language model, without the LM head
    lora_params = [q for q in model.parameters() if q.requires_grad]

    src = torch.load(os.path.join(args.writer_run, f"{args.writer_weights}.pt"), map_location="cpu", weights_only=False)
    head = load_head(os.path.join(args.writer_run, f"{args.writer_weights}.pt"), device)
    head.train()
    head.FLOW_GRPO_A = args.sde_a
    if tuple(head.cfg.layers) != LAYERS:
        raise SystemExit(f"the generator reads layers {head.cfg.layers}, the live features give {LAYERS}")
    weights = {k: src[k] for k in ("config", "stats")}

    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora}, {"params": head.parameters(), "lr": args.lr_writer}],
                            betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    gen = torch.Generator(device=device).manual_seed(1000 + args.seed)
    u0 = 0
    replay = collections.deque(maxlen=args.replay_size)
    lam, margin_rates, margin_ema, margin_target = args.margin_lambda, [], None, 0.0
    ck = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, c["lora"])
        head.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        sched.load_state_dict(c["scheduler"])
        gen.set_state(c["generator"])
        u0 = c["update"]
        replay.extend(c.get("replay", []))
        m = c.get("margin", {})
        lam, margin_ema, margin_target = m.get("lambda", lam), m.get("ema"), m.get("target", 0.0)
        margin_rates = m.get("first_rates", [])
        print(f"resumed at update {u0}", flush=True)
    run = {"args": vars(args), "rl_scenes": len(items), "lora_targets": len(targets),
           "lora_parameters": int(sum(q.numel() for q in lora_params)),
           "writer_start": {"run": args.writer_run, "weights": args.writer_weights}, "rule": "docs/archive/RL_PLAN.md step C"}
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(f"step C: {len(items)} RL scenes, LoRA on {len(targets)} layers ({run['lora_parameters']:,} parameters), "
          f"{args.updates} updates x {args.scenes_per_update} scenes x {args.g} paths", flush=True)

    client = PDMClient(port=args.port)
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
    pool = ThreadPoolExecutor(args.workers)

    def batch_idx(u: int):
        idx = list(order[u * args.scenes_per_update : (u + 1) * args.scenes_per_update])
        n_rep = int(round(args.replay_frac * args.scenes_per_update)) if replay else 0
        if n_rep:
            rr = random.Random(7919 * (args.seed + 1) + u)
            idx = idx[: args.scenes_per_update - n_rep] + [replay[rr.randrange(len(replay))] for _ in range(n_rep)]
        return idx, n_rep

    start = None
    for u in range(u0, args.updates):
        t0 = time.time()
        idx, n_rep = batch_idx(u)
        chunk = [items[i] for i in idx]
        batch = pool.submit(encoder, chunk).result().to(device)
        if start is None:
            s = (batch["input_ids"] == vision_start).int().argmax(dim=1)
            if not bool((s == s[0]).all()):
                raise SystemExit(f"the image starts at different positions: {s.tolist()}")
            start = int(s[0])
        ego = torch.tensor([features.parse_ego(it["prompt"]) for it in chunk], dtype=torch.float32, device=device)
        logged = torch.tensor([it["target_xy"] for it in chunk], dtype=torch.float32, device=device)
        tokens = [token_of(it["id"]) for it in chunk]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats, mask = live_features(backbone, batch, start)
            with torch.no_grad():
                xy, trace = head.rl_sample(feats.detach(), mask, ego, args.g, args.steps, args.scale, gen)
        t1 = time.time()
        paths = xy.float().cpu().numpy().round(3)
        if args.margin_lambda > 0:
            lg = logged.cpu().numpy().round(3)
            res = client.score([(t, paths[i].tolist() + [lg[i].tolist()]) for i, t in enumerate(tokens)])
            human = [per[-1] for per in res]
            res = [per[:-1] for per in res]
        else:
            res = client.score([(t, paths[i].tolist()) for i, t in enumerate(tokens)])
        t2 = time.time()
        pdms = torch.tensor([[c["score"] for c in per] for per in res], dtype=torch.float32, device=device)
        r = pdms.clone()
        rate = 0.0
        if args.margin_lambda > 0:
            viol = rl_head.margin_violations(res, human, device)
            rate = float(viol.mean())
            r = r - lam * viol
            margin_ema = rate if margin_ema is None else 0.98 * margin_ema + 0.02 * rate
            if len(margin_rates) < 50:
                margin_rates.append(rate)
                if len(margin_rates) == 50:
                    margin_target = args.margin_target * float(np.mean(margin_rates))
            else:
                lam = rl_head.update_lambda(lam, margin_ema, margin_target, args.margin_lr)
        errors = sum(1 for per in res for c in per if "error" in c)
        std = r.std(1, keepdim=True)
        fail = rl_head.gate_failures(res, device)
        n_coll = torch.tensor([[float(c.get("no_at_fault_collisions", 1.0)) < 1.0 for c in per] for per in res],
                              dtype=torch.float32, device=device).sum(1)
        if args.replay_frac > 0:
            replay.extend(idx[i] for i in range(len(idx)) if bool(fail[i].any()))
        adv = rl_head.advantages(r, args.adv, fail)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = head.rl_logprob(feats, mask, ego, trace, lp_floor=args.lp_sd_floor)
        rl_loss = -(adv * lp.float()).mean()
        bc = rl_head.bc_loss(head, {"feats": feats, "mask": mask, "ego": ego, "xy": logged}, device,
                             100003 * (args.seed + 1) + u)
        loss = rl_loss + args.bc_weight * bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g_lora = float(torch.norm(torch.stack([q.grad.detach().float().norm() for q in lora_params if q.grad is not None])))
        gn = torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        t3 = time.time()
        rec = {"update": u + 1, "reward": round(float(pdms.mean()), 4), "best_of_g": round(float(pdms.max(1).values.mean()), 4),
               "equal_reward_groups": round(float((std.squeeze(1) == 0).float().mean()), 3), "scorer_errors": errors,
               "gate_failure_samples": round(float(fail.float().mean()), 4),
               "mixed_collision_groups": round(float(((n_coll > 0) & (n_coll < args.g)).float().mean()), 3),
               "all_collide_groups": round(float((n_coll == args.g).float().mean()), 3),
               **({"replayed_scenes": n_rep, "replay_buffer": len(replay)} if args.replay_frac > 0 else {}),
               **({"margin_violation": round(rate, 4), "margin_lambda": round(lam, 4), "margin_target": round(margin_target, 4)}
                  if args.margin_lambda > 0 else {}),
               "loss": round(float(loss), 5), "bc": round(float(bc), 5), "grad_norm": round(float(gn), 3),
               "grad_norm_lora": round(g_lora, 4), "lr_lora": sched.get_last_lr()[0],
               **{k: round(float(np.mean([c.get(k, 0.0) for per in res for c in per])), 4) for k in rl_head.SUBS},
               "s_prefill_sample": round(t1 - t0, 2), "s_score": round(t2 - t1, 2), "s_update": round(t3 - t2, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (u + 1) % 10 == 0 or u == u0:
            print(json.dumps(rec), flush=True)
        if (u + 1) % args.save_every == 0 or u + 1 == args.updates:
            rl_head.save(os.path.join(args.out, f"rl_{u + 1}.pt"), {**weights, "model": head.state_dict(), "epoch": f"rl_{u + 1}"})
            model.save_pretrained(os.path.join(args.out, f"lora_rl_{u + 1}"))
            from peft import get_peft_model_state_dict
            rl_head.save(ck, {"lora": get_peft_model_state_dict(model), "model": head.state_dict(),
                              "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "generator": gen.get_state(),
                              "update": u + 1, "replay": list(replay),
                              "margin": {"lambda": lam, "ema": margin_ema, "target": margin_target, "first_rates": margin_rates}})
    client.close()
    pool.shutdown()
    run["finished_updates"] = args.updates
    run["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


if __name__ == "__main__":
    main()
