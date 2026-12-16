"""``pilot_sft/heads/narr_verify.py`` (NARRATION_PLAN priority 3): reasons verified in post by the masking re-runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_eval as ne  # noqa: E402
import narr_verify as nv  # noqa: E402

SHORT = [[1.0 * (k + 1), 0.0] for k in range(8)]
SCENES = {"t": {"ego_speed": 4.0, "objects": [
    {"track": "a", "name": "vehicle", "lead": True, "x": 10.0, "y": 0.0, "speed": 0.0, "rect": [0, 0, 10, 10], "ctrl": [20, 0, 30, 10]},
    {"track": "b", "name": "pedestrian", "lead": False, "x": 8.0, "y": -3.0, "speed": 1.0, "rect": [40, 0, 45, 10], "ctrl": [60, 0, 65, 10]}]}}
# masking the car ahead lets the plan go 8 m farther; the pedestrian's mask moves it 0.2 m
PATHS = {"t": {"live": SHORT, "obj0": [[2.0 * (k + 1), 0.0] for k in range(8)], "ctrl0": SHORT,
               "obj1": SHORT[:7] + [[8.2, 0.0]], "ctrl1": SHORT}}


def by_track():
    return {o["track"]: o for o in ne.summarize(SCENES, PATHS)["objects_table"]}


def test_tags():
    rec, objs = SCENES["t"], by_track()
    v = nv.verify("slow down: holding back for the car ahead; without it, 7 m farther.", rec, objs)
    assert v["tag"] == "verified" and abs(v["move_m"] - 8.0) < 1e-6
    assert v["counterfactual"] == {"said_m": 7, "said": "farther", "measured_m": 8.0, "measured": "farther"}
    assert nv.verify("slow down: holding back for the pedestrian on the right.", rec, objs)["tag"] == "not confirmed"
    assert nv.verify("slow down: holding back for the bike on the left.", rec, objs)["tag"] == "not checkable"
    assert nv.verify("hold speed.", rec, objs)["tag"] == "no reason"
    assert nv.verify("slow down: holding back for the car ahead.", None, {})["tag"] == "not checkable"


def test_display():
    v = nv.verify("slow down: holding back for the car ahead.", SCENES["t"], by_track())
    assert nv.display("slow down: holding back for the car ahead.", v) == \
        "Slow down: holding back for the car ahead. [verified in post: masking it moves the plan 8.0 m]"
    assert nv.display("hold speed.", {"tag": "no reason"}) == "Hold speed."


def test_route_tag():
    rv = {"follows_route": False, "move_m": 0.3}
    assert nv.route_tag("turn left: following the road.", rv) == {"said": "road", "verified": True, "route_move_m": 0.3}
    assert nv.route_tag("turn left: following the route.", rv)["verified"] is False
    assert nv.route_tag("hold speed.", rv) is None
    v = {"tag": "no reason", "route": {"said": "road", "verified": True, "route_move_m": 0.3}}
    assert nv.display("turn left: following the road.", v).endswith("[route: verified, without it the plan moves 0.3 m]")
