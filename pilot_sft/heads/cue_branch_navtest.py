"""docs/archive/CONTEXT_PLAN.md section 4, iteration 3's NAVSIM test (only for a strong candidate): navtest paths of the
default system with the instructor-cue branch reading the context study's simulated lines, and without them.

    python pilot_sft/heads/cue_branch_navtest.py --adapter <H1>/adapter --navtest <navtest records json> \\
        --sim-cues <heads>/context_1202/cues_navtest.json --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 \\
        --writer-weights avg_3000_5000 --branch <run>/branch_best.pt --out <run>/navtest_best

Streams the 12,146 scenes in chunks (one prefill each, as ``cache_features.py --navtest``): ``<out>/sim`` and
``<out>/simnocue`` (``steps2/single/shard_000_of_001.jsonl``) hold every scene's path with and without its simulated
line (``cue_branch_eval.sim_line``), from the same prefill; ``<out>/simspeed`` the speed-only variant (the no-line path
at the with-line distance, never ahead: ``postprocess.retime``). The simulated lines know the logged road users at t <= 0
perfectly and say nothing about the road or the route: a test bed for whether reading such lines helps, not a reasoner.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_branch_eval as cbe  # noqa: E402
import cue_branch_train as cbt  # noqa: E402
import features  # noqa: E402
import postprocess as pp  # noqa: E402
import predict_navsim  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--navtest", required=True, help="the exported navtest records (cache_features.py --navtest)")
    p.add_argument("--sim-cues", required=True)
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--branch", required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--constant-line", default=None, help="every scene gets this line (the no-reasoner diagnostic)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from cache_features import Encoder
    from predict_head import load_head

    device = "cuda"
    version = predict_navsim.run_prompt_version(args.adapter)
    with open(args.navtest, encoding="utf-8") as f:
        records = sorted(json.load(f), key=lambda r: r["id"])[: args.limit]
    items = []
    for r in records:
        it = predict_navsim.item(r, version)
        it["file"] = r["image"]
        items.append(it)
    with open(args.sim_cues, encoding="utf-8") as f:
        table = json.load(f)["cues"]
    lines_of = {it["id"]: cbe.sim_line(table.get(it["id"].rsplit("/", 1)[-1])) for it in items}
    if args.constant_line is not None:
        lines_of = {k: args.constant_line for k in lines_of}

    lm, backbone = cbt.load_lm(args.model, args.adapter, device)
    encoder = Encoder(args.adapter, None)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    line_feats = cbt.line_states(backbone, processor.tokenizer, list(lines_of.values()), device)
    head = load_head(os.path.join(args.writer_run, f"{args.writer_weights}.pt"), device)
    branch = cbe.load_branch(args.branch, head, device)
    outs = {}
    for name in ("sim", "simnocue", "simspeed"):
        d = os.path.join(args.out, name, "steps2", "single")
        os.makedirs(d, exist_ok=True)
        outs[name] = open(os.path.join(d, "shard_000_of_001.jsonl"), "w", encoding="utf-8")
    moved = []
    for k in range(0, len(items), args.chunk):
        part = items[k : k + args.chunk]
        st = cbt.scene_states(backbone, encoder, part, vision_start, device)
        rows = [{"feats": f, "ego": features.parse_ego(it["prompt"]), "xy": [[0.0, 0.0]] * 8,
                 "line": line_feats[lines_of[it["id"]]], "token": it["id"].rsplit("/", 1)[-1]} for f, it in zip(st, part)]
        for j in range(0, len(rows), 32):
            sub = rows[j : j + 32]
            b = cbt.collate(sub, device, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pc = cb.generate(head, branch, b["feats"], b["mask"], b["ego"], args.steps, b["cue_feats"], b["cue_mask"])
                pn = cb.generate(head, branch, b["feats"], b["mask"], b["ego"], args.steps)
            pc, pn = pc.float().cpu(), pn.float().cpu()
            for i, r in enumerate(sub):
                outs["sim"].write(json.dumps({"token": r["token"], "waypoints": pc[i].round(decimals=3).tolist()}) + "\n")
                outs["simnocue"].write(json.dumps({"token": r["token"], "waypoints": pn[i].round(decimals=3).tolist()}) + "\n")
                speed_only = pp.retime(pn[i].round(decimals=3).tolist(), pc[i].round(decimals=3).tolist())
                outs["simspeed"].write(json.dumps({"token": r["token"], "waypoints": speed_only}) + "\n")
                moved.append(float((pc[i] - pn[i]).norm(dim=-1).max()))
        print(f"{min(k + args.chunk, len(items))}/{len(items)}", flush=True)
    for f in outs.values():
        f.close()
    with open(os.path.join(args.out, "sim_lines.json"), "w", encoding="utf-8") as f:
        json.dump({i.rsplit("/", 1)[-1]: c for i, c in lines_of.items()}, f)
    info = {"scenes": len(items), "with_a_cue": sum(1 for c in lines_of.values() if c != "Instructor: nothing notable."),
            "branch": os.path.abspath(args.branch), "moved_max_m_mean": round(sum(moved) / max(1, len(moved)), 4)}
    with open(os.path.join(args.out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
