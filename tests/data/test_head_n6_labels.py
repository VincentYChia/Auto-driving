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


def test_wording_v2_ordinal_and_counterfactual():
    assert nl.ordinal_name("the car on the left", 0) == "the car on the left"
    assert nl.ordinal_name("the car on the left", 1) == "the second car on the left"
    assert nl.counterfactual("held back", 5.6, 0.2) == "without it, 6 m farther"
    assert nl.counterfactual("drew forward", -0.7, 0.1) == "without it, 1 m shorter"
    assert nl.counterfactual("sideways", 0.3, -2.4) == "without it, 2 m more to the right"
    c = {"how": "held back", "noun": "the car ahead", "counterfactual": "without it, 6 m farther"}
    assert nl.narration("slow down", c) == "Narration: slow down: holding back for the car ahead; without it, 6 m farther."


def test_build_v2_names_the_second_car_on_the_left():
    short = [[1.0 * (k + 1), 0.0] for k in range(8)]
    scenes = {"t": {"ego_speed": 4.0, "objects": [
        {"track": "a", "name": "vehicle", "lead": False, "x": 8.0, "y": 3.0, "speed": 0.0, "rect": [0, 0, 10, 10], "ctrl": [20, 0, 30, 10]},
        {"track": "b", "name": "vehicle", "lead": False, "x": 15.0, "y": 3.5, "speed": 0.0, "rect": [40, 0, 50, 10], "ctrl": [60, 0, 70, 10]}]}}
    # only the farther car on the left matters: without it the plan goes 4 m farther
    paths = {"t": {"live": short, "obj0": short, "ctrl0": short, "obj1": short[:7] + [[12.0, 0.0]], "ctrl1": short}}
    out = nl.build(scenes, paths, wording="v2")["t"]
    assert out["cause"]["track"] == "b"
    assert out["narration"].endswith(": holding back for the second car on the left; without it, 4 m farther.")
    assert nl.build(scenes, paths)["t"]["narration"].endswith(": holding back for the car on the left.")


def test_build_consensus_labels():
    short = [[1.0 * (k + 1), 0.0] for k in range(8)]
    far = short[:7] + [[13.0, 0.0]]
    scenes = {"t": {"ego_speed": 4.0, "objects": [
        {"track": "a", "name": "vehicle", "lead": True, "x": 10.0, "y": 0.0, "rect": [0, 0, 10, 10]},
        {"track": "b", "name": "vehicle", "lead": False, "x": 12.0, "y": 3.0, "rect": [50, 0, 60, 10]}]}}
    P = {"live": short}
    for k in range(6):
        P[f"obj0b{k}"] = far       # the car ahead: 5 m farther without it, in every version
        P[f"obj1b{k}"] = short
    for j in range(8):
        P[f"ctrl0c{j}"] = short
        P[f"ctrl1c{j}"] = short
    out = nl.build_consensus(scenes, {"t": P}, {"edges": [], "p90": {"0": 1.0}})["t"]
    assert out["cause"]["track"] == "a"
    assert out["narration"].endswith(": holding back for the car ahead; without it, 5 m farther.")
