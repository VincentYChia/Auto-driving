"""docs/archive/CONTEXT_PLAN.md section 5: does a simulated line's content predict where the default system out-runs the human?

    python pilot_sft/heads/cue_info_check.py --meta <head_cache>/h1_l12-18-24/dev/meta.jsonl \\
        --paths <heads>/context_1202/p0/paths/steps2/single --cues <heads>/context_1202/cues_navdev_all.json --out <json>

Per dev-v2 scene: the default system's planned distance along its path at 4 s minus the human's logged one (over-plan,
metres), grouped by the line's car-ahead content (stopped, braking, slower, close, none) and by whether any line speaks.
If the groups differ clearly, the content carries information the default lacks and a branch could learn it; if not,
there is little for the line to fix. Analysis only (numpy).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def arc(pts) -> float:
    p = [(0.0, 0.0)] + [tuple(x[:2]) for x in pts]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p, p[1:]))


def group(c: dict) -> str:
    lead = (c or {}).get("lead") or []
    if lead:
        return "car ahead " + lead[0].split(",")[0].replace("car ahead ", "").replace("slower car ahead", "slower").replace("car close ahead", "close")
    if any((c or {}).get(k) for k in ("cut_in", "vru", "side")):
        return "other line (side, cut-in, bike, pedestrian)"
    return "nothing notable"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--meta", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--cues", required=True)
    p.add_argument("--oov", default=None, help="cues_oov.py output: group by the out-of-view cue instead")
    p.add_argument("--collisions", default=None, help="a file of collision-scene tokens (the default at 94%%)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    human = {}
    with open(a.meta, encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if "target_xy" in m:
                human[m["id"].rsplit("/", 1)[-1]] = (m["target_xy"], m["ego"][0])
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        plan = {r["token"]: r["waypoints"] for r in map(json.loads, f)}
    with open(a.cues, encoding="utf-8") as f:
        cues = json.load(f)["cues"]
    if a.oov:  # group by the out-of-view cue instead (cues_oov.py)
        with open(a.oov, encoding="utf-8") as f:
            oovc = json.load(f)["cues"]
        cues = {t: c for t, c in oovc.items()}
        group_of = lambda c: ("out-of-view: " + c["oov"][0].split(" approaching")[0]) if c.get("oov") else "nothing out of view"
    else:
        group_of = group
    crash = set()
    if a.collisions:
        crash = {t for t in open(a.collisions, encoding="utf-8").read().split() if t}
    rows, coll = {}, {}
    for t, (xy, v) in human.items():
        if t in plan and t in cues:
            g = group_of(cues[t])
            rows.setdefault(g, []).append(arc(plan[t]) - arc(xy))
            coll.setdefault(g, []).append(t in crash)
    out = {"scenes": sum(len(v) for v in rows.values()), "over_plan_m_by_line": {}}
    if a.collisions:
        out["collision_scenes_by_line"] = {g: {"n": len(v), "collisions": int(sum(v)),
                                               "pct": round(100 * sum(v) / len(v), 2)} for g, v in coll.items()}
    for g, v in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        v = np.array(v)
        se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        out["over_plan_m_by_line"][g] = {"n": int(len(v)), "mean": round(float(v.mean()), 2), "se": round(se, 2),
                                         "median": round(float(np.median(v)), 2),
                                         "share_over_5m": round(float((v > 5).mean()), 3)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
