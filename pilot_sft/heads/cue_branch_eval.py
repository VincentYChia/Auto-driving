"""docs/archive/CONTEXT_PLAN.md section 4, iteration 3: dev-v2 paths of the default system with the instructor-cue branch.

    python pilot_sft/heads/cue_branch_eval.py --adapter <H1>/adapter --view <v1-hard-p12> \\
        --cues docs/training_data/cues_v0/annotations_v0.jsonl --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 \\
        --writer-weights avg_3000_5000 --branch <run>/branch_best.pt --default <heads>/context_1202/p0 \\
        --out <run>/eval_best

Writes ``<out>/cue`` and ``<out>/nocue`` (``paths/steps2/single``) with a path for every dev-v2 scene. The annotated
scenes come from one prefill each, generated in the same batches with the branch reading their line (cue) and without
it (nocue: the default writer itself); every other scene keeps the default system's stored path (``--default``),
the same in both. So cue minus nocue is the branch's effect alone. ``check.json`` reports how far the live no-line
paths are from the default's stored ones (numerical noise of a second prefill). Then ``cue_sft_eval.py --root <out>``
measures as in iterations 1 and 2.

**Secondary, simulated lines on all of dev-v2** (``--sim-cues``, the context study's log-based cues at t <= 0,
``cues.py``, worded in the hand vocabulary by ``SIM_WORDS``): ``<out>/sim`` and ``<out>/simnocue`` hold every
dev-v2 scene's path with and without its simulated line, from the same prefills. ``--score-sim`` (CPU, after the
paths exist) scores both on navdev_all at 100% and 90% speed and writes ``sim_eval.json``. The simulated lines know
the logged road users perfectly and say nothing about the road or the route, so this is a test bed, not a reasoner.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_branch_train as cbt  # noqa: E402
import cue_sft as cs  # noqa: E402
import features  # noqa: E402
import train_lora  # noqa: E402


SIM_WORDS = (("car ahead stopped, close", "car ahead stopped"), ("car ahead braking, close", "car ahead braking"),
             ("slower car ahead, close", "slow car ahead"), ("slower car ahead", "slow car ahead"),
             ("car cutting in from", "car merging from"))


def sim_line(c) -> str:
    """The context study's simulated line (cue set "all") in the hand annotations' words."""
    import cues as C

    text = C.cue_text(c, "all")
    for a, b in SIM_WORDS:
        text = text.replace(a, b)
    return text


def score_sim(out: str, view: str) -> dict:
    """navdev_all scores of ``<out>/sim`` against ``<out>/simnocue`` at 100% and 90% speed (CPU)."""
    import context_eval as ce
    import cue_sft_eval as ev

    drives = ce.drives_of(view)
    with open(os.path.join(out, "sim_lines.json"), encoding="utf-8") as f:
        lines = json.load(f)
    res = {"scenes": len(lines), "with_a_cue": sum(1 for v in lines.values() if v != "Instructor: nothing notable.")}
    for f in (1.0, 0.90):
        fs, fn = ev.folder(os.path.join(out, "sim"), f), ev.folder(os.path.join(out, "simnocue"), f)
        ts, tn = ce.table(fs, "navdev_all"), ce.table(fn, "navdev_all")
        ls, ln = ev.lengths(fs), ev.lengths(fn)
        cued = [t for t, v in lines.items() if v != "Instructor: nothing notable."]
        lead = [t for t, v in lines.items() if any(w in v for w in ("car ahead", "slow car ahead", "car close ahead"))]
        res[f"speed_{f:.2f}"] = {"all": {**ce.paired(ts, tn, drives), "with": ce.measures(ts), "without": ce.measures(tn)},
                                 "scenes with a cue": ev.subset(ts, tn, cued, drives, ls, ln),
                                 "scenes with a car-ahead cue": ev.subset(ts, tn, lead, drives, ls, ln)}
    with open(os.path.join(out, "sim_eval.json"), "w", encoding="utf-8") as fo:
        json.dump(res, fo, indent=1)
    return res


def build_speed_only(out: str) -> str:
    """``<out>/speedonly``: the same folders with every with-line path replaced by the no-line path travelled at the
    with-line distance, never ahead (``postprocess.retime``); the no-line folders and the lines copied (CPU)."""
    import shutil

    import postprocess as pp

    dst = os.path.join(out, "speedonly")
    for with_name, without_name in (("cue", "nocue"), ("sim", "simnocue")):
        src_w, src_n = os.path.join(out, with_name), os.path.join(out, without_name)
        if not os.path.isdir(src_w):
            continue
        w, n = read_paths(src_w), read_paths(src_n)
        write_paths(os.path.join(dst, with_name), list(w), {t: pp.retime(n[t], w[t]) for t in w})
        write_paths(os.path.join(dst, without_name), list(n), n)
    if os.path.exists(os.path.join(out, "sim_lines.json")):
        shutil.copy(os.path.join(out, "sim_lines.json"), os.path.join(dst, "sim_lines.json"))
    return dst


def load_branch(path: str, head, device: str) -> cb.CueBranch:
    w = torch.load(path, map_location="cpu", weights_only=False)
    branch = cb.CueBranch(head.cfg, w["blocks"], n_layers=len(w["cue_layers"]))
    branch.load_state_dict(w["branch"])
    return branch.to(device).eval()


def read_paths(folder: str) -> dict:
    with open(os.path.join(folder, "paths", "steps2", "single", "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        return {r["token"]: r["waypoints"] for r in (json.loads(l) for l in f if l.strip())}


def write_paths(folder: str, order, paths: dict) -> None:
    d = os.path.join(folder, "paths", "steps2", "single")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
        for tok in order:
            f.write(json.dumps({"token": tok, "waypoints": paths[tok]}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--cues", required=True, help="annotations with the dev-v2 lines")
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--branch", required=True)
    p.add_argument("--default", required=True, help="the default system's dev-v2 run folder (context_1202/p0)")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--sim-cues", default=None, help="the context study's simulated cues for dev-v2 (cues_navdev_all.json)")
    p.add_argument("--score-sim", action="store_true", help="CPU: score <out>/sim against <out>/simnocue")
    p.add_argument("--speed-only", action="store_true",
                   help="CPU: write <out>/speedonly (the no-line paths at the with-line distance, never ahead)")
    p.add_argument("--shuffle-seed", type=int, default=None,
                   help="the control: every line given to another scene (one seeded permutation per set)")
    p.add_argument("--constant-line", default=None,
                   help='the diagnostic: every scene gets this line in the simulated set (e.g. "Instructor: nothing notable.")')
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.score_sim:
        print(json.dumps(score_sim(args.out, args.view)), flush=True)
        return
    if args.speed_only:
        print(build_speed_only(args.out), flush=True)
        return

    from cache_features import Encoder
    from predict_head import load_head

    device = "cuda"
    ann = cs.read_cues(args.cues)
    dev_items = train_lora.read_jsonl(os.path.join(args.view, "dev.jsonl"))
    dev_by_id = {it["id"]: it for it in dev_items}
    pairs = cs.cue_items(dev_by_id, ann, "dev")
    sim = {}
    if args.sim_cues:
        with open(args.sim_cues, encoding="utf-8") as f:
            table = json.load(f)["cues"]
        sim = {it["id"]: sim_line(table.get(it["id"].rsplit("/", 1)[-1])) for it in dev_items}
    sim_true = dict(sim)  # sim_lines.json keeps each scene's own line, so subsets match the unshuffled run
    if args.constant_line is not None:  # the diagnostic: one line for every scene (no reasoner)
        sim = {k: args.constant_line for k in sim}
    if args.shuffle_seed is not None:  # the control: the same lines, each on another scene
        import random

        rng = random.Random(args.shuffle_seed)
        texts = [c for _, c in pairs]
        rng.shuffle(texts)
        pairs = [(it, c) for (it, _), c in zip(pairs, texts)]
        keys, vals = list(sim), list(sim.values())
        rng.shuffle(vals)
        sim = dict(zip(keys, vals))
    lm, backbone = cbt.load_lm(args.model, args.adapter, device)
    encoder = Encoder(args.adapter, args.view)
    processor, _ = encoder.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    lines = cbt.line_states(backbone, processor.tokenizer, [c for _, c in pairs] + list(sim.values()), device)
    scene_items = dev_items if sim else [it for it, _ in pairs]
    st = cbt.scene_states(backbone, encoder, scene_items, vision_start, device)
    feats_of = {it["id"]: f for it, f in zip(scene_items, st)}
    ego_of = {it["id"]: features.parse_ego(it["prompt"]) for it in scene_items}

    def rows_for(id_line):
        return [{"feats": feats_of[i], "ego": ego_of[i], "xy": [[0.0, 0.0]] * 8, "line": lines[c],
                 "token": i.rsplit("/", 1)[-1]} for i, c in id_line]

    rows = rows_for([(it["id"], c) for it, c in pairs])
    sim_rows = rows_for(list(sim.items()))
    del lm, backbone
    torch.cuda.empty_cache()

    head = load_head(os.path.join(args.writer_run, f"{args.writer_weights}.pt"), device)
    branch = load_branch(args.branch, head, device)

    def paths_for(rs):
        with_line, without = {}, {}
        for k in range(0, len(rs), 16):
            part = rs[k : k + 16]
            b = cbt.collate(part, device, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pc = cb.generate(head, branch, b["feats"], b["mask"], b["ego"], args.steps, b["cue_feats"], b["cue_mask"])
                pn = cb.generate(head, branch, b["feats"], b["mask"], b["ego"], args.steps)
            for i, r in enumerate(part):
                with_line[r["token"]] = pc[i].float().cpu().round(decimals=3).tolist()
                without[r["token"]] = pn[i].float().cpu().round(decimals=3).tolist()
        return with_line, without

    with_line, without = paths_for(rows)
    if sim_rows:
        sw, sn = paths_for(sim_rows)
        order_sim = [r["token"] for r in sim_rows]
        write_paths(os.path.join(args.out, "sim"), order_sim, sw)
        write_paths(os.path.join(args.out, "simnocue"), order_sim, sn)
        with open(os.path.join(args.out, "sim_lines.json"), "w", encoding="utf-8") as f:
            json.dump({i.rsplit("/", 1)[-1]: c for i, c in sim_true.items()}, f)
        if args.shuffle_seed is not None or args.constant_line is not None:
            with open(os.path.join(args.out, "sim_lines_given.json"), "w", encoding="utf-8") as f:
                json.dump({i.rsplit("/", 1)[-1]: c for i, c in sim.items()}, f)
    default = read_paths(args.default)
    order = list(default)
    missing = [t for t in with_line if t not in default]
    if missing:
        raise SystemExit(f"{len(missing)} annotated scenes are not in the default's paths")
    write_paths(os.path.join(args.out, "cue"), order, {**default, **with_line})
    write_paths(os.path.join(args.out, "nocue"), order, {**default, **without})
    live = np.array([np.abs(np.array(without[t]) - np.array(default[t])).max() for t in without])
    moved = np.array([np.linalg.norm(np.array(with_line[t]) - np.array(without[t]), axis=1).max() for t in without])
    check = {"annotated_scenes": len(rows), "branch": os.path.abspath(args.branch),
             "live_vs_stored_no_line_max_m": round(float(live.max()), 4),
             "live_vs_stored_no_line_mean_m": round(float(live.mean()), 4),
             "branch_moves_waypoints_max_m": {"mean": round(float(moved.mean()), 3), "max": round(float(moved.max()), 3)},
             "gates": [round(float(g), 4) for g in torch.tanh(branch.gate.detach())]}
    with open(os.path.join(args.out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, indent=1)
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
