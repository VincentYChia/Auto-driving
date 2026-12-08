"""``pilot_sft/heads/n6_labels.py`` (NARRATION_PLAN N6): labels from what the default itself reacts to."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import n6_labels as nl  # noqa: E402


def test_narration_templates():
    assert nl.narration("hold speed", None) == "Narration: hold speed."
    c = {"how": "held back", "noun": "the car ahead"}
    assert nl.narration("slow down", c) == "Narration: slow down: holding back for the car ahead."
    assert nl.narration("hold speed", dict(c, how="drew forward")) == "Narration: hold speed: following the car ahead."
    assert nl.narration("hold speed, nudge left", dict(c, how="sideways", noun="the pedestrian on the right")) == \
        "Narration: hold speed, nudge left: steering around the pedestrian on the right."


def test_build_picks_the_largest_causal_mover():
    straight = [[2.0 * (k + 1), 0.0] for k in range(8)]
    short = [[1.0 * (k + 1), 0.0] for k in range(8)]
    longer = [[3.0 * (k + 1), 0.0] for k in range(8)]
    scenes = {"t": {"ego_speed": 4.0, "objects": [
        {"track": "a", "name": "vehicle", "lead": True, "x": 10.0, "y": 0.0, "speed": 0.0, "rect": [0, 0, 10, 10], "ctrl": [20, 0, 30, 10]},
        {"track": "b", "name": "pedestrian", "lead": False, "x": 8.0, "y": -3.0, "speed": 1.0, "rect": [40, 0, 45, 10], "ctrl": [60, 0, 65, 10]}]}}
    # masking the car ahead lets the plan go 8 m farther (held back); the pedestrian moves it 1 m; controls move nothing
    paths = {"t": {"live": short, "obj0": straight, "ctrl0": short, "obj1": [[1.0 * (k + 1), 0.0] for k in range(7)] + [[9.0, 0.0]],
                   "ctrl1": short}}
    out = nl.build(scenes, paths)["t"]
    assert out["cause"]["track"] == "a" and out["cause"]["how"] == "held back"
    assert out["narration"].endswith(": holding back for the car ahead.")
    assert abs(out["path"][-1][0] - 0.94 * 8.0) < 0.01
