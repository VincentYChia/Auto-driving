"""``pilot_sft/heads/collision_types.py``: RL_PLAN step G's collision breakdown."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import collision_types as ct  # noqa: E402


def desc(nc, ctype=None, obj="VEHICLE", rel=0.0, ahead=5.0, left=0.0, v=0.0, t=3.0, ego0=4.0):
    d = {"no_at_fault_collisions": nc, "score": 0.0 if nc == 0 else 0.9}
    if ctype:
        d.update({"time_s": t, "ego_speed_mps": 5.0, "ego_speed_start_mps": ego0,
                  "hits": [{"object": "red light"},
                           {"object": obj, "collision_type": ctype, "rel_heading_deg": rel, "object_speed_mps": v,
                            "ahead_m": ahead, "left_m": left}]})
    return d


def test_heading_and_bins():
    assert ct.heading_class(10) == "same direction" and ct.heading_class(-170) == "oncoming"
    assert ct.heading_class(90) == "crossing" and ct.heading_class(None) == "unknown"
    assert ct.speed_bin(0.2).startswith("stopped") and ct.speed_bin(2).startswith("slow") and ct.speed_bin(None) == "unknown"
    assert ct.time_bin(3.5) == "3-4 s" and ct.ego_bin(0.5).startswith("standstill")


def test_summarize_counts_front_vehicle_share():
    rows = [
        {"model": desc(0, "STOPPED_TRACK_COLLISION"), "human": desc(1)},                       # front, stopped car
        {"model": desc(0, "ACTIVE_FRONT_COLLISION", v=4.0), "human": desc(0, "ACTIVE_FRONT_COLLISION")},  # human too
        {"model": desc(0, "ACTIVE_LATERAL_COLLISION", rel=80.0, left=2.5)},                     # crossing, beside
        {"model": desc(0, "ACTIVE_FRONT_COLLISION", obj="PEDESTRIAN", rel=90.0)},              # not a vehicle
        {"model": desc(1)},                                                                    # no collision
    ]
    s = ct.summarize(rows)
    assert s["scenes"] == 5 and s["collision_scenes"] == 4 and s["without_object_hit"] == 0
    assert s["front_vehicle_same_direction"] == 2 and s["front_share"] == 0.5
    assert s["human_also_collides"] == 1
    assert s["where"] == {"ahead in our lane": 3, "beside": 1}
    assert s["object"] == {"VEHICLE": 3, "PEDESTRIAN": 1}
