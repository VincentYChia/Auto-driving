"""docs/archive/SAFETY_STUDY_PLAN.md §3 / WP2: the matched gap. Method M against its base B slowed to M's collision count.

The base's slowing curve is its navtest scores at several speed steps. M's collision count falls between two of them
(s_hi with more collisions, s_lo with fewer); the matched reference is their per-scene mix with weight w chosen so its
collision count equals M's. Gap = M minus the reference, per scene, for PDMS and ego progress, with a drive-bootstrap
95% interval (``navtest_summary.interval``). M is above the curve if the PDMS interval is above 0.

    python pilot_sft/heads/matched_gap.py --exp $NAVSIM_EXP_ROOT --drives drives_navtest.json \\
        --curve rlb-b0-speed100,rlb-b0-speed097,... --model rlb-b1-speed100 [...] --out <json>
A model outside the curve's range is reported as outside (no extrapolation).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import navtest_summary as ns  # noqa: E402


def matched(curve: list, model: dict, drives: dict) -> dict:
    """``curve``: [(name, table)] in any order; ``model``: table. Tables: token -> row dict."""
    toks = sorted(set(model).intersection(*[set(t) for _, t in curve]))
    A = ns.arrays(model, toks)
    pts = [(n, ns.arrays(t, toks)) for n, t in curve]
    pts.sort(key=lambda p: -(p[1]["nc"] == 0).sum())  # most collisions first
    c = lambda a: float((a["nc"] == 0).sum())
    cm = c(A)
    if not (c(pts[-1][1]) <= cm <= c(pts[0][1])):
        return {"scenes": len(toks), "collision_scenes": int(cm), "outside_curve": True,
                "curve_range": [int(c(pts[-1][1])), int(c(pts[0][1]))]}
    for (nh, h), (nl, lo) in zip(pts, pts[1:]):
        if c(lo) <= cm <= c(h):
            break
    w = 1.0 if c(h) == c(lo) else (cm - c(lo)) / (c(h) - c(lo))  # weight on the faster point
    ref = {k: w * h[k] + (1 - w) * lo[k] for k in ("score", "ep")}
    g = np.array([drives.get(t, t) for t in toks])
    d_s, d_e = A["score"] - ref["score"], A["ep"] - ref["ep"]
    ci_s, ci_e = ns.interval(d_s, g), ns.interval(d_e, g)
    side = "above" if ci_s[0] > 0 else "below" if ci_s[1] < 0 else "on"
    return {"scenes": len(toks), "collision_scenes": int(cm), "between": [nh, nl], "w_faster": round(w, 3),
            "pdms": round(100 * float(A["score"].mean()), 2), "ref_pdms": round(100 * float(ref["score"].mean()), 2),
            "gap_pdms": round(100 * float(d_s.mean()), 2), "gap_pdms_ci": [round(100 * v, 2) for v in ci_s],
            "gap_progress": round(100 * float(d_e.mean()), 2), "gap_progress_ci": [round(100 * v, 2) for v in ci_e],
            "curve": side}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--drives", required=True)
    p.add_argument("--curve", required=True, help="comma-separated score names of the base at its speed steps")
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.drives, encoding="utf-8") as f:
        drives = json.load(f)
    curve = [(n, ns.load(a.exp, n)) for n in a.curve.split(",")]
    out = {"curve": a.curve.split(","), "models": {}}
    for m in a.model:
        out["models"][m] = r = matched(curve, ns.load(a.exp, m), drives)
        print(m, json.dumps(r), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
