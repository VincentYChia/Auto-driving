"""Safety study WP2 (``pilot_sft/heads/matched_gap.py``): the matched reference mixes two curve points to the model's
collision count; a uniformly slowed copy of the base lands on the curve."""

import sys
from pathlib import Path

HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import matched_gap as M  # noqa: E402


def tab(coll_idx, score, ep, n=100):
    return {f"t{i}": {"no_at_fault_collisions": 0.0 if i in coll_idx else 1.0, "drivable_area_compliance": 1.0,
                      "ego_progress": ep, "time_to_collision_within_bound": 1.0,
                      "score": 0.0 if i in coll_idx else score} for i in range(n)}


def test_model_between_points_and_sides():
    fast = tab(set(range(20)), 0.70, 0.9)   # 20 collisions
    slow = tab(set(range(10)), 0.60, 0.8)   # 10 collisions
    drives = {f"t{i}": f"d{i // 5}" for i in range(100)}
    mid = tab(set(range(15)), 0.40, 0.7)    # 15 collisions, worse than the mix: below
    r = M.matched([("fast", fast), ("slow", slow)], mid, drives)
    assert r["between"] == ["fast", "slow"] and abs(r["w_faster"] - 0.5) < 1e-9
    assert r["curve"] == "below" and r["gap_pdms"] < 0
    good = tab(set(range(15)), 0.99, 0.95)
    assert M.matched([("slow", slow), ("fast", fast)], good, drives)["curve"] == "above"
    out = tab(set(range(5)), 0.9, 0.9)
    assert M.matched([("fast", fast), ("slow", slow)], out, drives)["outside_curve"] is True
