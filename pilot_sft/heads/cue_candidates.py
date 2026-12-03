"""Cues v0.3 scene choice (docs/training_data/cues_v0/README.md): where does the default system's plan disagree with
the human driver on training scenes it never trained on?

    python pilot_sft/heads/cue_candidates.py --adapter <H1>/adapter --view <v1-full-thin-p12> \\
        --exclude-view <v1-hard-p12> --exclude-logs-of <scenes files, comma-separated> \\
        --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 --writer-weights avg_3000_5000 --out <dir>/candidates.jsonl

Candidates: ``--per-log`` scenes from each of ``--logs`` random training logs of ``--view`` that are neither in
``--exclude-view`` (the 0.8B's training scenes) nor in an earlier cue version's logs. For each, the default system's
path (one prefill, the writer's deterministic best guess, 2 steps, at full speed) against the logged path: the planned
and the logged distance at 4 s, their difference, and the average and final displacement. Scenes where the default
plans to go much farther than the human did are where an instructor's line can carry information the image alone
did not give the default system. One line per candidate: token, log, image, ego speed, the measures.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_branch_train as cbt  # noqa: E402
import features  # noqa: E402
import train_lora  # noqa: E402


def distance(wps) -> float:
    w = np.vstack([[0.0, 0.0], np.asarray(wps, dtype=float)])
    return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--exclude-view", required=True)
    p.add_argument("--exclude-logs-of", default=None)
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--logs", type=int, default=400)
    p.add_argument("--per-log", type=int, default=15)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from cache_features import Encoder
    from predict_head import load_head

    device = "cuda"
    rng = random.Random(args.seed)
    skip = {it["id"] for it in train_lora.read_jsonl(os.path.join(args.exclude_view, "train.jsonl"))}
    skip_logs = set()
    for fn in (args.exclude_logs_of or "").split(","):
        if fn:
            with open(fn, encoding="utf-8") as f:
                skip_logs |= {json.loads(l)["log"] for l in f if l.strip()}
    per_log = defaultdict(list)
    for it in train_lora.read_jsonl(os.path.join(args.view, "train.jsonl")):
        log = it["id"].split("/")[1]
        if it["id"] not in skip and log not in skip_logs:
            per_log[log].append(it)
    logs = rng.sample(sorted(per_log), min(args.logs, len(per_log)))
    items = [x for lg in logs for x in rng.sample(per_log[lg], min(args.per_log, len(per_log[lg])))]
    print(f"{len(items)} candidates from {len(logs)} logs ({len(skip_logs)} earlier logs excluded)", flush=True)

    lm, backbone = cbt.load_lm(args.model, args.adapter, device)
    encoder = Encoder(args.adapter, args.view)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    head = load_head(os.path.join(args.writer_run, f"{args.writer_weights}.pt"), device)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fo:
        for k in range(0, len(items), 64):
            part = items[k : k + 64]
            st = cbt.scene_states(backbone, encoder, part, vision_start, device)
            rows = [{"feats": f, "ego": features.parse_ego(it["prompt"]), "xy": it["target_xy"]} for f, it in zip(st, part)]
            b = cbt.collate(rows, device, with_cue=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                plan = cb.generate(head, None, b["feats"], b["mask"], b["ego"], 2).float().cpu().numpy()
            for i, it in enumerate(part):
                logged = np.asarray(it["target_xy"], dtype=float)
                d = np.linalg.norm(plan[i] - logged, axis=1)
                _, log, tok = it["id"].split("/")
                fo.write(json.dumps({"token": tok, "log": log, "image": it["image"], "ego_speed": round(rows[i]["ego"][0], 2),
                                     "planned_m": round(distance(plan[i]), 2), "logged_m": round(distance(logged), 2),
                                     "over_plan_m": round(distance(plan[i]) - distance(logged), 2),
                                     "ade_m": round(float(d.mean()), 2), "fde_m": round(float(d[-1]), 2)}) + "\n")
            print(f"{min(k + 64, len(items))}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
