"""docs/archive/RL_PLAN.md step G: what kind of collisions remain. Summarises ``collision_study.py`` outputs (pure Python).

    python pilot_sft/heads/collision_types.py --study <collision_study json> [--study ...] --names default e3 --out <json>

Per study, over the at-fault collisions of the model's paths (``no_at_fault_collisions`` 0), the first object hit
(red lights aside) is counted by:
- NAVSIM's collision type (``get_collision_type``) and the object's class;
- its heading relative to the ego's (``collision_study.py``'s ``rel_heading_deg``): same direction under 30 degrees, oncoming over
  150, crossing between;
- where it was at the collision (ego frame): ahead in our lane (ahead > 0, |left| < 2 m), beside (|left| >= 2 m) or
  behind (ahead <= 0);
- its speed (stopped under 0.5 m/s, slow under 3, moving), the collision time and the ego's start speed;
- whether the logged human path also collides in that scene.

Step G's decision class, fixed at registration: a **front collision with a vehicle moving our way** is NAVSIM type
``ACTIVE_FRONT_COLLISION`` or ``STOPPED_TRACK_COLLISION`` with a vehicle whose relative heading is under 30 degrees.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FRONT_TYPES = ("ACTIVE_FRONT_COLLISION", "STOPPED_TRACK_COLLISION")


def heading_class(rel_deg) -> str:
    if rel_deg is None:
        return "unknown"
    a = abs(rel_deg)
    return "same direction" if a < 30 else "oncoming" if a > 150 else "crossing"


def first_hit(desc: dict) -> Optional[dict]:
    for h in desc.get("hits", []):
        if h.get("object") != "red light":
            return h
    return None


def where(h: dict) -> str:
    if h["ahead_m"] <= 0:
        return "behind"
    return "ahead in our lane" if abs(h["left_m"]) < 2 else "beside"


def speed_bin(v) -> str:
    if v is None:
        return "unknown"
    return "stopped (<0.5 m/s)" if v < 0.5 else "slow (0.5-3 m/s)" if v < 3 else "moving (>=3 m/s)"


def ego_bin(v: float) -> str:
    return "standstill or crawl (<1 m/s)" if v < 1 else "1-5 m/s" if v < 5 else "5-10 m/s" if v < 10 else ">=10 m/s"


def time_bin(t: float) -> str:
    return "0-1 s" if t < 1 else "1-2 s" if t < 2 else "2-3 s" if t < 3 else "3-4 s"


def is_front_vehicle(h: dict) -> bool:
    return (h.get("collision_type") in FRONT_TYPES and h.get("object") == "VEHICLE"
            and heading_class(h.get("rel_heading_deg")) == "same direction")


def summarize(rows: List[dict]) -> Dict:
    coll = [r for r in rows if r["model"].get("no_at_fault_collisions", 1.0) == 0.0]
    counts = {k: Counter() for k in ("collision_type", "object", "heading", "where", "object_speed", "time",
                                     "ego_start_speed")}
    front, human_also, no_hit = 0, 0, 0
    for r in coll:
        m = r["model"]
        h = first_hit(m)
        if "human" in r and r["human"].get("no_at_fault_collisions", 1.0) == 0.0:
            human_also += 1
        if h is None:
            no_hit += 1
            continue
        counts["collision_type"][h.get("collision_type", "unknown")] += 1
        counts["object"][h["object"]] += 1
        counts["heading"][heading_class(h.get("rel_heading_deg"))] += 1
        counts["where"][where(h)] += 1
        counts["object_speed"][speed_bin(h.get("object_speed_mps"))] += 1
        counts["time"][time_bin(m["time_s"])] += 1
        counts["ego_start_speed"][ego_bin(m["ego_speed_start_mps"])] += 1
        front += is_front_vehicle(h)
    n = len(coll)
    return {"scenes": len(rows), "collision_scenes": n, "without_object_hit": no_hit,
            "front_vehicle_same_direction": front, "front_share": round(front / n, 3) if n else None,
            "human_also_collides": human_also, **{k: dict(v.most_common()) for k, v in counts.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--study", action="append", required=True, help="a collision_study.py output (json)")
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if len(a.study) != len(a.names):
        raise SystemExit("one --names entry per --study")
    out = {}
    for name, path in zip(a.names, a.study):
        with open(path, encoding="utf-8") as f:
            out[name] = summarize(json.load(f))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
