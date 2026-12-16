"""The NAVSIM test on the desktop (docs/reports/09_operations_and_handoff.md: its navtest metric cache scores H1 exactly as Anvil does).

    python pilot_sft/heads/score_navtest_desk.py --sets <file: "label folder" per line> --ref <label> \\
        --drives <heads>/post_1202/navtest_all/drives_navtest.json --out <json>

Scores every folder (``shard_000_of_001.jsonl`` with 12,146 paths) on navtest if it is not scored yet
(``context_eval.table``), then per set: PDMS, collision and off-road scenes, progress and TTC, and the paired difference
to ``--ref`` with a 95% drive-level bootstrap interval (``navtest_summary``). ``--pairs a:b,...`` adds paired differences
of a against b.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context_eval as ce  # noqa: E402
import driver  # noqa: E402
import navtest_summary as ns  # noqa: E402


def compare(arr, a: str, b: str, groups) -> dict:
    d = 100 * (arr[a]["score"] - arr[b]["score"])
    c = 100 * ((arr[a]["nc"] == 0).astype(float) - (arr[b]["nc"] == 0).astype(float))
    return {"pdms_diff": round(float(d.mean()), 2), "pdms_interval": ns.interval(d, groups),
            "collision_pp_diff": round(float(c.mean()), 2), "collision_pp_interval": ns.interval(c, groups),
            "collision_scene_diff": int((arr[a]["nc"] == 0).sum() - (arr[b]["nc"] == 0).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sets", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--pairs", default="")
    p.add_argument("--drives", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sets = [l.split(None, 1) for l in open(a.sets, encoding="utf-8") if l.strip()]
    tabs = {}
    for label, folder in sets:
        folder = folder.strip()
        ce.table(folder, "navtest")  # scores it if needed
        tabs[label] = ns.load(driver.P["exp"], driver.score_name(folder))
    toks = sorted(set.intersection(*(set(t) for t in tabs.values())))
    drives = json.load(open(a.drives))
    groups = np.array([drives[t] for t in toks])
    arr = {n: ns.arrays(t, toks) for n, t in tabs.items()}
    out = {"scenes": len(toks), "ref": a.ref, "sets": {}, "pairs": {}}
    for n in arr:
        r = ns.stats(arr[n])
        if n != a.ref:
            r["vs_ref"] = compare(arr, n, a.ref, groups)
        out["sets"][n] = r
    for pair in [x for x in a.pairs.split(",") if x]:
        x, y = pair.split(":")
        out["pairs"][f"{x} - {y}"] = compare(arr, x, y, groups)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
