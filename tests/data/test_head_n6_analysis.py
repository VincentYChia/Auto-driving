"""``pilot_sft/heads/n6_analysis.py`` and the exact-name match of ``narr_n2.narration_pick`` (NARRATION_PLAN N6)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import n6_analysis as na  # noqa: E402
import narr_n2 as n2  # noqa: E402

OBJS = [{"track": "c1", "name": "vehicle", "lead": True, "x": 10.0, "y": 0.0},
        {"track": "c2", "name": "vehicle", "lead": False, "x": 12.0, "y": 3.5},
        {"track": "p1", "name": "pedestrian", "lead": False, "x": 8.0, "y": -3.0}]


def test_exact_names():
    assert n2.narration_pick("slow down: holding back for the car ahead.", OBJS) == "c1"
    assert n2.narration_pick("hold speed: following the car on the left.", OBJS) == "c2"
    assert n2.narration_pick("stop: holding back for the pedestrian on the right.", OBJS) == "p1"
    assert n2.narration_pick("stop: holding back for the bike on the left.", OBJS) == "unlisted"
    assert n2.narration_pick("hold speed.", OBJS) is None


def test_narrated_verb_and_analyse():
    assert na.narrated_verb("hold speed: following the car ahead.") == "drew forward"
    assert na.narrated_verb("stop: car ahead stopped.") is None
    T = {"a": {"main": "c1", "causal": {"c1"}, "what": "slow down", "cls": "the car ahead", "how": "held back"},
         "b": {"main": None, "causal": set(), "what": "hold speed", "cls": "none", "how": None},
         "c": {"main": "c2", "causal": {"c2"}, "what": "hold speed", "cls": "another car", "how": "drew forward"}}
    scenes = {k: {"objects": OBJS} for k in T}
    rows = {"a": "slow down: holding back for the car ahead.", "b": "hold speed: following the car ahead.", "c": "hold speed."}
    r = na.analyse(T, scenes, rows)
    assert r["by_truth"]["the car ahead (held back)"] == {"right": 1}
    assert r["by_truth"]["none"] == {"invented": 1} and r["by_truth"]["another car (drew forward)"] == {"missed": 1}
    assert r["verb_when_right"] == {"matches": 1} and r["silent_by_what"] == {"hold speed": 1}
