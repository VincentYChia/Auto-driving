"""``pilot_sft/heads/n6_gate.py`` (NARRATION_PLAN N6b): the confidence gate and its threshold rule."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import n6_gate as ng  # noqa: E402

OBJS = [{"track": "c1", "name": "vehicle", "lead": True, "x": 10.0, "y": 0.0}]


def test_gated_drops_only_low_confidence_reasons():
    t = "slow down: holding back for the car ahead; without it, 6 m farther."
    assert ng.gated(t, 0.2, 0.5) == "slow down."
    assert ng.gated(t, 0.7, 0.5) == t
    assert ng.gated("hold speed.", None, 0.9) == "hold speed."


def test_curve_and_choose():
    T = {"a": {"main": "c1", "causal": {"c1"}}, "b": {"main": None, "causal": set()}, "c": {"main": None, "causal": set()}}
    scenes = {k: {"objects": OBJS} for k in T}
    rows = {"a": {"narration": "slow down: holding back for the car ahead.", "conf": 0.9},
            "b": {"narration": "slow down: holding back for the car ahead.", "conf": 0.4},
            "c": {"narration": "hold speed.", "conf": None}}
    cur = ng.curve(T, scenes, rows, ng.thresholds_of(rows))
    assert [c["threshold"] for c in cur] == [0.0, 0.4, 0.9, 1.01]
    assert cur[0]["outcomes"] == {"right": 2, "invented": 1}
    assert cur[1]["outcomes"] == {"right": 2, "invented": 1}  # 0.4 >= 0.4 keeps it
    assert cur[2]["outcomes"] == {"right": 3} and cur[3]["outcomes"] == {"right": 2, "missed": 1}
    assert ng.choose(cur, 0.0) == 0.9
    assert ng.choose(cur, 0.5) == 0.0


def test_gate_keeps_the_route_clause():
    t = "slow down: holding back for the car ahead; without it, 6 m farther; following the route."
    assert ng.gated(t, 0.2, 0.5) == "slow down: following the route."
    assert ng.gated("turn left: following the road.", 0.1, 0.5) == "turn left: following the road."
