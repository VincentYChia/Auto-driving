"""docs/archive/NARRATION_PLAN.md N4: the narrator with lidar-cluster proposals against N1's (the recordings' boxes), dev-v2.

    python pilot_sft/heads/narr_n4.py --n1-scenes <n1_scenes.json> --n1-paths <n1/paths.json> \\
        --n4-scenes <n4_scenes.json> --n4-paths <n4/paths.json> --out <n4_summary.json>

Each side's cause in a scene is N2's ``truth``: the object whose mask moves the plan most among those judged causal by
N1's amended rule, or none. Agreement (registered): both none, or both name an object with centres within ``MATCH_M``.
A looser secondary match (the lidar cluster's centre inside the recordings' box grown by 1 m) is reported beside it,
because a lidar cluster's centre sits on the visible side of a car. Coverage: of N1's named causes, the share the lidar
narrator names. Extra causes: lidar causes with no recorded road user within ``MATCH_M``, by size.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_n2 as n2  # noqa: E402

MATCH_M, GROW_M = 2.0, 1.0


def in_box(x: float, y: float, u: dict, grow: float) -> bool:
    """Axis-aligned test in the ego frame (the boxes' yaw is not kept in ``truth_users``; a conservative grown extent)."""
    half = max(u["length"], u["width"]) / 2.0 + grow
    return abs(x - u["x"]) <= half and abs(y - u["y"]) <= half


def compare(s1: dict, p1: dict, s4: dict, p4: dict) -> dict:
    T1, T4 = n2.truth(s1, p1), n2.truth(s4, p4)
    common = sorted(set(T1) & set(T4))
    obj = lambda S, tok, tr: next(o for o in S[tok]["objects"] if o["track"] == tr)
    kinds, loose, extra, rows = Counter(), Counter(), [], []
    named1 = found = found_loose = 0
    for tok in common:
        m1, m4 = T1[tok]["main"], T4[tok]["main"]
        o1 = obj(s1, tok, m1) if m1 else None
        o4 = obj(s4, tok, m4) if m4 else None
        users = s4[tok].get("truth_users", [])
        if m1 is None and m4 is None:
            k = "both none"
        elif m1 is None:
            k = "lidar only"
        elif m4 is None:
            k = "recordings only"
        else:
            k = "same object" if math.hypot(o1["x"] - o4["x"], o1["y"] - o4["y"]) <= MATCH_M else "different objects"
        kinds[k] += 1
        if k == "different objects":
            u = next((u for u in users if u["track"] == m1), None)
            loose["same object (loose)" if u and in_box(o4["x"], o4["y"], u, GROW_M) else "different (loose)"] += 1
        if m1 is not None:
            named1 += 1
            c4 = [obj(s4, tok, t) for t in T4[tok]["causal"]]
            found += any(math.hypot(o1["x"] - c["x"], o1["y"] - c["y"]) <= MATCH_M for c in c4)
            u = next((u for u in users if u["track"] == m1), None)
            found_loose += any(u and in_box(c["x"], c["y"], u, GROW_M) for c in c4) or any(
                math.hypot(o1["x"] - c["x"], o1["y"] - c["y"]) <= MATCH_M for c in c4)
        if m4 is not None and not any(math.hypot(o4["x"] - u["x"], o4["y"] - u["y"]) <= MATCH_M or in_box(o4["x"], o4["y"], u, GROW_M)
                                      for u in users):
            extra.append({"token": tok, "x": o4["x"], "y": o4["y"], "size": o4.get("size"), "name": o4["name"]})
        rows.append({"token": tok, "kind": k, "n1": m1 and {"name": o1["name"], "x": o1["x"], "y": o1["y"]},
                     "n4": m4 and {"name": o4["name"], "x": o4["x"], "y": o4["y"], "size": o4.get("size")}})
    n = len(common)
    agree = kinds["both none"] + kinds["same object"]
    return {"scenes": n, "agreement_pct": round(100 * agree / n, 1) if n else None,
            "agreement_pct_with_loose_match": round(100 * (agree + loose["same object (loose)"]) / n, 1) if n else None,
            "kinds": dict(kinds), "different_objects_loose": dict(loose),
            "n1_named_causes": named1, "coverage_pct": round(100 * found / named1, 1) if named1 else None,
            "coverage_pct_loose": round(100 * found_loose / named1, 1) if named1 else None,
            "lidar_causes": sum(1 for r in rows if r["n4"]), "extra_causes": len(extra),
            "extra_causes_by_name": dict(Counter(e["name"] for e in extra)),
            "proposals_per_scene": round(sum(len(s4[t]["objects"]) for t in common) / n, 2) if n else None,
            "extra": extra[:60], "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--n1-scenes", required=True)
    p.add_argument("--n1-paths", required=True)
    p.add_argument("--n4-scenes", required=True)
    p.add_argument("--n4-paths", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    L = lambda f: json.load(open(f, encoding="utf-8"))
    s1, s4 = L(a.n1_scenes)["scenes"], L(a.n4_scenes)["scenes"]
    p1, p4 = L(a.n1_paths), L(a.n4_paths)
    p1, p4 = p1.get("paths", p1), p4.get("paths", p4)
    out = compare(s1, p1, s4, p4)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "extra")}, indent=1))


if __name__ == "__main__":
    main()
