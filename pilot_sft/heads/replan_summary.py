"""docs/archive/SAFETY_STUDY_PLAN.md §10: the stitched re-planning runs against single t = 0 plans, paired on the analysis set.

    python pilot_sft/heads/replan_summary.py --exp $NAVSIM_EXP_ROOT --tokens replan_k05_tokens.json \\
        --drives drives_navtest.json --pair replan-def94-k05=rlb-b0-speed094 [...] \\
        [--state-root <desktop state copies, for the drift rule>] --out <json>

Per pair (run = reference): on the analysis set, collision scenes (no at-fault-collision sub-score 0, as in all our
reports), PDMS and ego progress for both, and the paired differences with drive-bootstrap 95% intervals. The
secondary set keeps scenes whose logged-vs-simulated gap stays under 2 m and 2 m/s at every re-query (registered).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import navtest_summary as ns  # noqa: E402

DRIFT_M, DRIFT_MS = 2.0, 2.0


def low_drift(state_dir: str, toks):
    worst = {t: (0.0, 0.0) for t in toks}
    for fn in glob.glob(os.path.join(state_dir, "drift_*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            d = json.loads(line)
            if d["token"] in worst:
                p, s = worst[d["token"]]
                worst[d["token"]] = (max(p, d["dpos"]), max(s, abs(d["dspeed"])))
    return [t for t in toks if worst[t][0] < DRIFT_M and worst[t][1] < DRIFT_MS]


def paired(run: dict, ref: dict, toks, drives: dict) -> dict:
    a, b = ns.arrays(run, toks), ns.arrays(ref, toks)
    g = np.array([drives.get(t, t) for t in toks])
    coll = lambda x: (x["nc"] == 0).astype(float)
    return {"scenes": len(toks), "run": ns.stats(a), "ref": ns.stats(b),
            "d_pdms": round(100 * float((a["score"] - b["score"]).mean()), 2),
            "d_pdms_ci": [round(100 * v, 2) for v in ns.interval(a["score"] - b["score"], g)],
            "d_collision_scenes": int(coll(a).sum() - coll(b).sum()),
            "d_collision_pct_ci": [round(100 * v, 2) for v in ns.interval(coll(a) - coll(b), g)],
            "d_progress": round(100 * float((a["ep"] - b["ep"]).mean()), 2),
            "d_progress_ci": [round(100 * v, 2) for v in ns.interval(a["ep"] - b["ep"], g)]}


def floor_adjusted(run: dict, ref: dict, toks, drives: dict, floor: dict, speed: str) -> dict:
    """Per scene: (run - ref) minus (human stitched - human single) at the same speed (``replan_oracle.py``), so the
    replay's own cost drops out. Scenes the floor lacks are left out."""
    toks = [t for t in toks if t in floor and speed in floor[t]]
    a, b = ns.arrays(run, toks), ns.arrays(ref, toks)
    hf = lambda w, k: np.array([floor[t][speed][w][k] for t in toks])
    h_s = hf("stitched", "score") - hf("single", "score")
    h_c = (hf("stitched", "no_at_fault_collisions") == 0).astype(float) - (hf("single", "no_at_fault_collisions") == 0)
    h_e = hf("stitched", "ego_progress") - hf("single", "ego_progress")
    g = np.array([drives.get(t, t) for t in toks])
    d_s = (a["score"] - b["score"]) - h_s
    d_c = ((a["nc"] == 0).astype(float) - (b["nc"] == 0)) - h_c
    d_e = (a["ep"] - b["ep"]) - h_e
    return {"scenes": len(toks), "speed": speed, "floor_d_pdms": round(100 * float(h_s.mean()), 2),
            "floor_d_collision_scenes": int(h_c.sum()),
            "adj_d_pdms": round(100 * float(d_s.mean()), 2), "adj_d_pdms_ci": [round(100 * v, 2) for v in ns.interval(d_s, g)],
            "adj_d_collision_scenes": round(float(d_c.sum()), 1),
            "adj_d_collision_pct_ci": [round(100 * v, 2) for v in ns.interval(d_c, g)],
            "adj_d_progress": round(100 * float(d_e.mean()), 2), "adj_d_progress_ci": [round(100 * v, 2) for v in ns.interval(d_e, g)]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--drives", required=True)
    p.add_argument("--pair", nargs="+", required=True, help="run=reference (score names)")
    p.add_argument("--state-root", default=None, help="folder of per-run state dirs (named like the run minus 'replan-')")
    p.add_argument("--floor", nargs="*", default=[], help="run=<replan_oracle.py json>:<speed key, e.g. 1 or 0.94>")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.tokens, encoding="utf-8") as f:
        subset = sorted(json.load(f))
    with open(a.drives, encoding="utf-8") as f:
        drives = json.load(f)
    out = {"analysis_set": len(subset), "pairs": {}}
    for spec in a.pair:
        run_n, ref_n = spec.split("=", 1)
        run, ref = ns.load(a.exp, run_n), ns.load(a.exp, ref_n)
        if run is None or ref is None:
            out["pairs"][spec] = {"error": "not scored yet"}
            continue
        toks = [t for t in subset if t in run and t in ref]
        full = sorted(set(run) & set(ref))
        r = {"analysis": paired(run, ref, toks, drives), "full_navtest": paired(run, ref, full, drives)}
        if a.state_root:
            sd = os.path.join(a.state_root, run_n.replace("replan-h-", "").replace("replan-", "").replace("-", "_"))
            if os.path.isdir(sd):
                keep = low_drift(sd, toks)
                r["low_drift"] = paired(run, ref, keep, drives)
                r["low_drift"]["excluded"] = len(toks) - len(keep)
        for fspec in a.floor:
            fr_run, rest = fspec.split("=", 1)
            if fr_run == run_n:
                path, speed = rest.rsplit(":", 1)
                with open(path, encoding="utf-8") as f:
                    r["floor_adjusted"] = floor_adjusted(run, ref, toks, drives, json.load(f)["per_scene"], speed)
                fa = r["floor_adjusted"]
                print(f"   floor-adjusted (human floor {fa['floor_d_pdms']} PDMS, {fa['floor_d_collision_scenes']:+d} collision "
                      f"scenes): d PDMS {fa['adj_d_pdms']} {fa['adj_d_pdms_ci']}, d collisions {fa['adj_d_collision_scenes']:+} "
                      f"(pct {fa['adj_d_collision_pct_ci']}), d EP {fa['adj_d_progress']}", flush=True)
        out["pairs"][spec] = r
        x = r["analysis"]
        print(f"{run_n:28s} vs {ref_n:18s} n={x['scenes']}: collisions {x['run']['collision_scenes']} vs "
              f"{x['ref']['collision_scenes']}, PDMS {x['run']['pdms']} vs {x['ref']['pdms']} "
              f"(d {x['d_pdms']} {x['d_pdms_ci']}), EP {x['run']['progress']} vs {x['ref']['progress']}", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
