"""docs/archive/CONTEXT_PLAN.md: the simulated reasoner's cue rules (pilot_sft/heads/cues.py)."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import cues as C  # noqa: E402


def veh(x, y, speed, accel=0.0, vy=0.0, length=4.5, name="vehicle"):
    return {"name": name, "x": x, "y": y, "length": length, "speed": speed, "accel": accel, "vy": vy}


def test_car_ahead_states_and_closeness():
    assert C.cues([veh(20, 0.3, 0.1)], ego_speed=5.0)["lead"] == ["car ahead stopped"]
    assert C.cues([veh(6, 0.0, 0.0)], ego_speed=1.0)["lead"] == ["car ahead stopped, close"]
    assert C.cues([veh(25, -0.5, 6.0, accel=-2.0)], ego_speed=8.0)["lead"] == ["car ahead braking"]
    assert C.cues([veh(30, 0.0, 3.0)], ego_speed=8.0)["lead"] == ["slower car ahead"]
    assert C.cues([veh(9, 0.0, 9.0)], ego_speed=9.0)["lead"] == ["car close ahead"]  # gap 4.25 < 9 m
    assert C.cues([veh(30, 0.0, 9.0)], ego_speed=9.0)["lead"] == []  # a normal car ahead is not mentioned
    # the nearest car in the lane is the one judged; a car in the next lane is not "ahead"
    c = C.cues([veh(35, 0.0, 0.0), veh(15, 0.2, 9.0), veh(10, 3.5, 0.0)], ego_speed=9.0)
    assert c["lead"] == [] and c["side"] == ["car on left"]


def test_bikes_pedestrians_and_cars_alongside():
    c = C.cues([veh(8, -3.0, 2.0, name="bicycle"), veh(12, 0.5, 1.0, name="pedestrian")], ego_speed=5.0)
    assert c["vru"] == ["bike on right", "pedestrian ahead"]
    c = C.cues([veh(5, 3.0, 8.0, vy=-1.0), veh(2, -3.2, 8.0, vy=-0.2)], ego_speed=8.0)
    assert c["cut_in"] == ["car cutting in from left"] and c["side"] == ["car on right"]
    assert C.cues([veh(40, 1.0, 1.0, name="pedestrian")], ego_speed=5.0)["vru"] == []  # beyond 25 m


def test_cue_text_by_set_order_and_cap():
    c = {"lead": ["car ahead braking"], "cut_in": ["car cutting in from left"], "vru": ["bike on right"],
         "side": ["car on right"]}
    assert C.cue_text(c, "control") == "Instructor: nothing notable."
    assert C.cue_text(c, "lead") == "Instructor: car ahead braking."
    assert C.cue_text(c, "lead_vru") == "Instructor: car ahead braking; bike on right."
    assert C.cue_text(c, "all") == "Instructor: car ahead braking; car cutting in from left; bike on right."
    assert C.cue_text({"lead": [], "vru": []}, "lead") == "Instructor: nothing notable."
    assert C.cue_text(None, "all") == "Instructor: nothing notable."
    with pytest.raises(ValueError):
        C.cue_text(c, "everything")


def test_apply_cue_places():
    item = {"system": "You are the motion planner of a self-driving car.",
            "prompt": "Front camera image (CAM_F0).\nEgo state: speed 5.0 m/s.\nRoute command: go straight.\n"
                      "Predict the path for the next 4 seconds."}
    s = C.apply_cue(item, "Instructor: bike on right.", "system")
    assert s["system"].endswith("car. Instructor: bike on right.") and s["prompt"] == item["prompt"]
    u = C.apply_cue(item, "Instructor: bike on right.", "suffix")
    assert u["prompt"].split("\n")[-2:] == ["Instructor: bike on right.", "Predict the path for the next 4 seconds."]
    assert u["system"] == item["system"]


def test_agents_from_tracks_speed_accel_and_lateral_velocity():
    # the ego drives north (heading pi/2) at 10 m/s; a car 20 m ahead slows from 8 to 6 m/s and drifts left
    frames = []
    for k, (ego_y, car_y, car_x_left) in enumerate([(0.0, 20.0, 0.0), (5.0, 24.0, 0.3), (10.0, 27.0, 0.8)]):
        # the car's global position: (car_x, car_y) with x = -left drift (north-facing ego: left is -x)
        gx, gy = -car_x_left, car_y
        # its position in this frame's ego frame (ego at (0, ego_y), heading pi/2): forward = gy - ego_y, left = -gx
        frames.append({"pose": (0.0, ego_y, math.pi / 2), "boxes": [[gy - ego_y, -gx, 0, 4.5, 2, 1.5, 0]],
                       "names": ["vehicle"], "tracks": ["t1"]})
    a = C.agents_from_tracks(frames)[0]
    assert a["x"] == pytest.approx(17.0) and a["y"] == pytest.approx(0.8)
    assert a["speed"] == pytest.approx(math.hypot(0.5, 3.0) / 0.5)
    assert a["accel"] == pytest.approx((math.hypot(0.5, 3.0) - math.hypot(0.3, 4.0)) / 0.25)
    assert a["vy"] == pytest.approx(1.0)  # 0.5 m left in 0.5 s
    # a track seen only now has no speed or acceleration estimate
    frames[-1] = {**frames[-1], "boxes": frames[-1]["boxes"] + [[5, 3, 0, 4.5, 2, 1.5, 0]], "names": ["vehicle"] * 2,
                  "tracks": ["t1", "new"]}
    b = C.agents_from_tracks(frames)[1]
    assert b["speed"] == 0.0 and b["accel"] is None and b["vy"] is None
