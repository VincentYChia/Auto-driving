"""docs/archive/CONTEXT_PLAN.md section 4, iteration 3: train the instructor-cue branch (``cue_branch.py``) on the frozen
default system.

    python pilot_sft/heads/cue_branch_train.py --adapter <H1>/adapter --view <v1-hard-p12> \\
        --extra-view <v1-full-thin-p12> --cues <annotation files, comma-separated> \\
        --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 --writer-weights avg_3000_5000 --out <heads>/<run>

- **Frozen:** the 0.8B with H1's adapter merged, and B0's path writer. **Trained:** only the branch.
- **Data:** the hand-cued training scenes. A share ``--val-share`` of the unseen ones (those from ``--extra-view``),
  by whole logs, are held out for validation; the annotated dev-v2 scenes are the test and never steer training.
- **Inputs, computed once:** each scene's stored layers from one prefill of its prompt and image **without** the line
  (exactly the default system's input), and each line's hidden states from a prefill of the line's text alone.
- **Each update:** ``--scenes`` training cue scenes with their lines; the writer's flow-matching imitation loss on the
  logged path; AdamW on the branch.
- **Probes** every ``--probe-every`` updates (paired noise): the loss with the line (branch on) and without it (the
  default system) on the validation scenes, on the dev scenes and on 32 training scenes; ``cue_gain`` = without - with.
  ``branch_<u>.pt`` every ``--save-every`` updates and at the end; ``branch_best.pt`` at the best validation cue gain.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_sft as cs  # noqa: E402
import features  # noqa: E402
import train_lora  # noqa: E402

LAYERS = (12, 18, 24)


def load_lm(model_name: str, adapter: str, device: str):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    m = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload().to(device).eval()
    return m, m.model  # the inner model returns the hidden states


@torch.no_grad()
def line_states(backbone, tokenizer, texts, device: str, layers=LAYERS, bs: int = 64) -> dict:
    """{line: [L, n, d] bf16 on the CPU}: the frozen 0.8B's hidden states of each line's text alone."""
    out = {}
    uniq = sorted(set(texts))
    for k in range(0, len(uniq), bs):
        part = uniq[k : k + bs]
        enc = tokenizer(part, return_tensors="pt", padding=True).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            hs = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True,
                          use_cache=False).hidden_states
        for i, t in enumerate(part):
            n = int(enc["attention_mask"][i].sum())
            out[t] = torch.stack([hs[l][i, :n] for l in layers]).to(torch.bfloat16).cpu()
    return out


@torch.no_grad()
def scene_states(backbone, encoder, items, vision_start: int, device: str, bs: int = 16) -> list:
    """Per item: (feats [L, t, d] bf16 on ``device``) from one prefill of its prompt and image, as the default system."""
    out = []
    for k in range(0, len(items), bs):
        part = items[k : k + bs]
        batch = encoder(part).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            feats, mask = cs.batch_features(backbone, batch, vision_start)
        for i in range(len(part)):
            n = int(mask[i].sum())
            out.append(feats[i, :, :n].to(torch.bfloat16))
    return out


def collate(rows, device: str, with_cue: bool = True) -> dict:
    """rows: dicts with feats [L, t, d], ego, xy, line [L, n, d] -> padded batch tensors."""
    b, L = len(rows), rows[0]["feats"].shape[0]
    t = max(r["feats"].shape[1] for r in rows)
    d = rows[0]["feats"].shape[2]
    feats = torch.zeros(b, L, t, d, dtype=torch.bfloat16, device=device)
    mask = torch.zeros(b, t, dtype=torch.bool, device=device)
    for i, r in enumerate(rows):
        n = r["feats"].shape[1]
        feats[i, :, :n] = r["feats"]
        mask[i, :n] = True
    out = {"feats": feats, "mask": mask,
           "ego": torch.tensor([r["ego"] for r in rows], dtype=torch.float32, device=device),
           "xy": torch.tensor([r["xy"] for r in rows], dtype=torch.float32, device=device)}
    if with_cue:
        n = max(r["line"].shape[1] for r in rows)
        cf = torch.zeros(b, L, n, d, dtype=torch.bfloat16, device=device)
        cm = torch.zeros(b, n, dtype=torch.bool, device=device)
        for i, r in enumerate(rows):
            m = r["line"].shape[1]
            cf[i, :, :m] = r["line"].to(device)
            cm[i, :m] = True
        out.update(cue_feats=cf, cue_mask=cm)
    return out


def split_val(cue_train: list, share: float, seed: int):
    """Hold out ``share`` of the unseen cue scenes' logs (whole logs) for validation."""
    logs = sorted({it["id"].split("/")[1] for it, _ in cue_train if it.get(cs.EXTRA)})
    rng = random.Random(seed)
    held = set(rng.sample(logs, int(round(share * len(logs)))))
    val = [x for x in cue_train if x[0].get(cs.EXTRA) and x[0]["id"].split("/")[1] in held]
    train = [x for x in cue_train if not (x[0].get(cs.EXTRA) and x[0]["id"].split("/")[1] in held)]
    return train, val


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--extra-view", required=True)
    p.add_argument("--cues", required=True, help="annotation files, comma-separated")
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--out", required=True)
    p.add_argument("--blocks", default="all", help='writer blocks followed by the branch: "all", "6-11" or "3,7,11"')
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--scenes", type=int, default=32)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--val-share", type=float, default=0.25)
    p.add_argument("--probe-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-smoke", action="store_true", help="20 scenes per set, 6 updates (smoke test)")
    args = p.parse_args()

    from cache_features import Encoder
    from predict_head import load_head

    device = "cuda"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    ann = cs.read_cues(args.cues)
    by_id = {it["id"]: it for it in train_lora.read_jsonl(os.path.join(args.view, "train.jsonl"))}
    by_id.update(cs.extra_cue_items(args.view, args.extra_view, ann, by_id))
    dev_by_id = {it["id"]: it for it in train_lora.read_jsonl(os.path.join(args.view, "dev.jsonl"))}
    cue_train = cs.cue_items(by_id, ann, "train")
    cue_dev = cs.cue_items(dev_by_id, ann, "dev")
    train, val = split_val(cue_train, args.val_share, args.seed)
    if args.limit_smoke:
        train, val, cue_dev = train[:20], val[:20], cue_dev[:20]
        args.updates, args.probe_every, args.save_every = 6, 3, 3

    lm, backbone = load_lm(args.model, args.adapter, device)
    encoder = cs.two_view_encoder(Encoder, args.adapter, args.view, args.extra_view)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    t0 = time.time()
    lines = line_states(backbone, processor.tokenizer, [c for _, c in train + val + cue_dev], device)

    def rows_of(pairs):
        st = scene_states(backbone, encoder, [it for it, _ in pairs], vision_start, device)
        return [{"feats": f, "ego": features.parse_ego(it["prompt"]), "xy": it["target_xy"], "line": lines[c],
                 "id": it["id"]} for f, (it, c) in zip(st, pairs)]

    tr, va, de = rows_of(train), rows_of(val), rows_of(cue_dev)
    prep_s = round(time.time() - t0, 1)
    del lm, backbone
    torch.cuda.empty_cache()

    src = os.path.join(args.writer_run, f"{args.writer_weights}.pt")
    head = load_head(src, device)
    for q in head.parameters():
        q.requires_grad_(False)
    head.eval()  # frozen; it has no dropout or batch statistics
    branch = cb.CueBranch(head.cfg, cb.parse_blocks(args.blocks, head.cfg.depth), n_layers=len(LAYERS)).to(device)
    opt = torch.optim.AdamW(branch.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    run = {"args": vars(args), "train_scenes": len(tr), "val_scenes": len(va), "dev_scenes": len(de),
           "train_unseen": sum(1 for it, _ in train if it.get(cs.EXTRA)), "lines": len(lines),
           "branch_parameters": int(sum(q.numel() for q in branch.parameters())), "prep_seconds": prep_s,
           "writer": src, "rule": "docs/archive/CONTEXT_PLAN.md section 4, iteration 3"}
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    print(json.dumps({k: v for k, v in run.items() if k != "args"}), flush=True)

    def batch_loss(rows, seed, with_cue=True):
        b = collate(rows, device, with_cue)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return cb.loss(head, branch, b["feats"], b["mask"], b["ego"], b["xy"],
                               b.get("cue_feats"), b.get("cue_mask"))

    def probe(rows, tag, bs=32):
        branch.eval()
        with torch.no_grad():
            lw = lo = 0.0
            for k in range(0, len(rows), bs):
                part = rows[k : k + bs]
                seed = 424242 + k
                lw += float(batch_loss(part, seed, True)) * len(part)
                lo += float(batch_loss(part, seed, False)) * len(part)
        branch.train()
        n = max(1, len(rows))
        return {f"{tag}_loss_with_cue": round(lw / n, 6), f"{tag}_loss_without": round(lo / n, 6),
                f"{tag}_cue_gain": round((lo - lw) / n, 6)}

    def save(name):
        torch.save({"branch": branch.state_dict(), "blocks": branch.blocks, "cue_layers": list(LAYERS),
                    "writer": src, "config": head.cfg.to_dict(), "update": name}, os.path.join(args.out, f"{name}.pt"))

    probe_train = rng.sample(tr, min(32, len(tr)))
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")
    rec = {"update": 0, **probe(va, "val"), **probe(de, "dev"), **probe(probe_train, "train"), "best": True}
    log.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    best = rec["val_cue_gain"]  # 0: every gate starts at 0, the branch changes nothing
    save("branch_best")  # stays the start (no effect) unless a later probe beats it
    order = []
    for u in range(args.updates):
        t1 = time.time()
        if len(order) < args.scenes:
            order += rng.sample(range(len(tr)), len(tr))
        picks, order = order[: args.scenes], order[args.scenes :]
        loss = batch_loss([tr[i] for i in picks], 100003 * (args.seed + 1) + u)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        opt.step()
        sched.step()
        rec = {"update": u + 1, "loss": round(float(loss), 6), "grad_norm": round(float(gn), 4),
               "gates": [round(float(g), 4) for g in torch.tanh(branch.gate.detach())], "s_update": round(time.time() - t1, 3)}
        if (u + 1) % args.probe_every == 0 or u + 1 == args.updates:
            rec.update(probe(va, "val"))
            rec.update(probe(de, "dev"))
            rec.update(probe(probe_train, "train"))
            if rec["val_cue_gain"] > best:
                best = rec["val_cue_gain"]
                save("branch_best")
                rec["best"] = True
            print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (u + 1) % args.save_every == 0 or u + 1 == args.updates:
            save(f"branch_{u + 1}")
    run["finished_updates"] = args.updates
    run["best_val_cue_gain"] = best
    run["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(os.path.join(args.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)


if __name__ == "__main__":
    main()
