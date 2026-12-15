"""R31 (docs/archive/RL_PLAN.md): a speed-calibrated single model.

The single model's path (R28's soup, 2-step deterministic path) driven at speed f keeps its shape: each waypoint moves
to the fraction f of its arc length along the original path. A1's folders hold every speed's navdev and navdev_all
paths (``heads/diag_caution_1202``). The pick, among the speeds whose navdev PDMS is at least the model's own: the
fewest collision scenes on navdev_all, a tie going to the higher navdev PDMS. Then navtest once, for the pick only.

    python pilot_sft/heads/speed_pick.py pick      # on the desktop, after A1's folders are scored
    python pilot_sft/heads/speed_pick.py navtest   # once
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import single_pick as sp  # noqa: E402

SPEEDS = (1.00, 0.97, 0.94, 0.92, 0.90, 0.88, 0.85)
DIAG = "diag_caution_1202"
SOUP = "c-r152-l12-18-24-s2-soup"
OUT = "r31_speed_pick.json"
REFS = {"R28's single model (90.94; 1.79%)": f"heads-{SOUP}-navtest_soup-steps2-single_navtest_v1"}


def slow_path(wps, f: float) -> List[List[float]]:
    """The same polyline (from the origin through the waypoints), each waypoint moved to the fraction ``f`` of its
    arc length. f = 1 returns the path unchanged."""
    if f == 1.0:
        return [list(map(float, p)) for p in wps]
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in wps]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    out = []
    for i in range(1, len(pts)):
        target = f * cum[i]
        j = 1
        while j < len(cum) - 1 and cum[j] < target:
            j += 1
        seg = cum[j] - cum[j - 1]
        u = 0.0 if seg <= 1e-9 else min(max((target - cum[j - 1]) / seg, 0.0), 1.0)
        a, b = pts[j - 1], pts[j]
        out.append([round(a[0] + u * (b[0] - a[0]), 3), round(a[1] + u * (b[1] - a[1]), 3)])
    return out


def tag(f: float) -> str:
    return "s%03d" % round(100 * f)


def folder(split: str, f: float) -> str:
    return os.path.join(driver.P["heads"], DIAG, f"{split}_{tag(f)}", "steps2", "single")


def measure(split: str, f: float) -> Optional[dict]:
    t = sp.scores_table(f"{driver.score_name(folder(split, f))}_{split}_v1")
    if t is None:
        return None
    s, nc = t["score"].astype(float), t["no_at_fault_collisions"].astype(float)
    return {"scenes": int(len(t)), "pdms": round(100 * float(s.mean()), 2), "collision_scenes": int((nc == 0).sum()),
            "collision_pct": round(100 * float((nc == 0).mean()), 2)}


def choose(rows: List[dict], base_pdms: float) -> dict:
    """R31: among the speeds with navdev PDMS >= the model's own, the fewest navdev_all collision scenes; a tie goes
    to the higher navdev PDMS."""
    ok = [r for r in rows if r["navdev"]["pdms"] >= base_pdms]
    return min(ok, key=lambda r: (r["navdev_all"]["collision_scenes"], -r["navdev"]["pdms"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("pick", "navtest"))
    a = p.parse_args()
    out = os.path.join(driver.P["heads"], "choices", OUT)
    if a.cmd == "pick":
        if os.path.exists(out):
            raise SystemExit(f"R31 already picked: {out}")
        rows = [{"speed": f, "navdev": measure("navdev", f), "navdev_all": measure("navdev_all", f)} for f in SPEEDS]
        if any(r["navdev"] is None for r in rows):
            raise SystemExit("a speed is not scored on navdev yet")
        base = next(r for r in rows if r["speed"] == 1.0)["navdev"]["pdms"]
        if any(r["navdev_all"] is None for r in rows if r["navdev"]["pdms"] >= base):
            raise SystemExit("an eligible speed is not scored on navdev_all yet")
        pick = choose(rows, base)
        driver.write_json(out, {"rule": "docs/archive/RL_PLAN.md R31", "candidates": rows, "pick": pick,
                                "decided": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
        print(json.dumps({"pick": pick["speed"], "navdev": pick["navdev"], "navdev_all": pick["navdev_all"]}))
        return
    ch = driver.read_json(out)  # navtest: once, for the pick only
    if "navtest" in ch:
        raise SystemExit(f"R31's pick already scored on navtest: {ch['navtest']}")
    f = ch["pick"]["speed"]
    src = os.path.join(driver.P["heads"], SOUP, "navtest_soup", "steps2", "single", "shard_000_of_001.jsonl")
    dst = os.path.join(driver.P["heads"], "r31_speed_pick", f"navtest_{tag(f)}", "steps2", "single")
    os.makedirs(dst, exist_ok=True)
    with open(src, encoding="utf-8") as fi, open(os.path.join(dst, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as fo:
        for line in fi:
            if line.strip():
                r = json.loads(line)
                r["waypoints"] = slow_path(r["waypoints"], f)
                fo.write(json.dumps(r) + "\n")
    v = driver.score(dst, "navtest")
    if v is None:
        raise SystemExit("navtest scoring failed")
    t = sp.scores_table(f"{driver.score_name(dst)}_navtest_v1")
    nc = t["no_at_fault_collisions"].astype(float)
    drives = driver.read_json(os.path.join(os.path.dirname(driver.P["cache"]), "drives_navtest.json"))
    ch["navtest"] = {"pdms": round(100 * float(v.mean()), 2), "collision_pct": round(100 * float((nc == 0).mean()), 2),
                     "collision_scenes": int((nc == 0).sum()), "zero_pct": round(100 * float((v == 0).mean()), 2)}
    ch["navtest_interval"] = driver.drive_interval(100 * v.sort_index().values, [drives[k] for k in v.sort_index().index])
    ch["navtest_minus_reference"] = {}
    for name, exp in REFS.items():
        ref = driver.load_scores(exp)
        rt = sp.scores_table(exp)
        if ref is None or rt is None:
            continue
        mine = (nc == 0).astype(float)
        theirs = (rt["no_at_fault_collisions"].astype(float) == 0).astype(float)
        ch["navtest_minus_reference"][name] = {"pdms": sp.paired(v, ref, drives),
                                               "collision_pp": sp.paired(mine, theirs, drives)}
    ch["navtest_scored"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    driver.write_json(out, ch)
    print(json.dumps({k: ch[k] for k in ("navtest", "navtest_interval", "navtest_minus_reference")}))


if __name__ == "__main__":
    main()
