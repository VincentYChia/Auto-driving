"""Safety study WP4c/WP2 risk labels (``pilot_sft/heads/risk_labels.py``) on synthetic scenes: closing gaps, braking,
moving traffic, an empty road, and a car ahead on a curve that a straight corridor would miss."""

import math
import sys
from pathlib import Path

import numpy as np

HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import risk_labels as R  # noqa: E402

CUR = 3


def scene(ego_xy, ego_h, agents):
    """Frames -1.5..4 s (12 frames). ego_xy(t), ego_h(t): global ego pose; agents: {track: (name, xy(t) global)}."""
    frames = []
    for k in range(-CUR, R.HORIZON + 1):
        t = k * R.DT
        x, y = ego_xy(t)
        h = ego_h(t)
        boxes, names, tracks = [], [], []
        for tr, (name, f) in agents.items():
            p = f(t)
            if p is None:
                continue
            c, s = math.cos(h), math.sin(h)
            dx, dy = p[0] - x, p[1] - y
            boxes.append([c * dx + s * dy, -s * dx + c * dy, 0, 4.5, 2.0, 1.5, 0])
            names.append(name)
            tracks.append(tr)
        frames.append({"pose": (x, y, h), "boxes": boxes, "names": names, "tracks": tracks})
    return frames


def straight(v):
    return lambda t: (v * t, 0.0)


def test_a_stopped_car_ahead_closes_the_gap():
    f = scene(straight(10.0), lambda t: 0.0, {"a": ("vehicle", lambda t: (30.0, 0.0))})
    r = R.scene_risk(f, CUR, 10.0)
    assert r["risky"] and not r["calm"] and r["lead0"]
    assert r["min_ttc"] < 0.1  # the gap is all but gone within 4 s at 10 m/s
    assert abs(r["lead0_x"] - 30.0) < 1e-6 and r["lead0_speed"] < 1e-6


def test_moving_traffic_at_our_speed_is_not_risky_but_not_calm():
    f = scene(straight(10.0), lambda t: 0.0, {"a": ("vehicle", lambda t: (25.0 + 10.0 * t, 0.0))})
    r = R.scene_risk(f, CUR, 10.0)
    assert not r["risky"] and not r["calm"] and r["min_ttc"] is None
    assert abs(r["max_brake"]) < 1e-6


def test_a_braking_car_ahead_is_risky_by_its_deceleration():
    def lead(t):  # 12 m/s, braking at 3 m/s^2 from t = 0 (stops at 4 s), 35 m ahead: never within the TTC threshold
        tt = max(t, 0.0)
        return (35.0 + 12.0 * min(t, 0.0) + 12.0 * tt - 1.5 * tt * tt, 0.0)
    f = scene(straight(5.0), lambda t: 0.0, {"a": ("vehicle", lead)})
    r = R.scene_risk(f, CUR, 5.0)
    assert r["max_brake"] > 2.5 and r["risky"]
    assert r["min_ttc"] is None or r["min_ttc"] >= R.TTC_RISKY or r["max_brake"] >= R.BRAKE_RISKY


def test_an_empty_road_is_calm_and_people_on_the_kerb_do_not_count():
    f = scene(straight(10.0), lambda t: 0.0, {"p": ("pedestrian", lambda t: (15.0, 6.0))})
    r = R.scene_risk(f, CUR, 10.0)
    assert r["calm"] and not r["risky"] and not r["lead0"] and r["min_ttc"] is None


def test_a_car_on_the_curve_ahead_is_in_the_corridor():
    rad, v = 30.0, 8.0  # a left curve of radius 30 m; a stopped car on it about 28 m along
    ego = lambda t: (rad * math.sin(max(t, 0) * v / rad) + v * min(t, 0), rad - rad * math.cos(max(t, 0) * v / rad))
    hd = lambda t: max(t, 0) * v / rad
    ang = 28.0 / rad
    car = (rad * math.sin(ang), rad - rad * math.cos(ang))
    f = scene(ego, hd, {"a": ("vehicle", lambda t: car)})
    r = R.scene_risk(f, CUR, v)
    assert not r["calm"] and r["risky"]
    assert not r["lead0"]  # the straight cue rule at t = 0 misses it (|y| > 1.8 m)
    assert car[1] > 1.8


def test_thresholds_for_the_sensitivity_sweep():
    r = {"min_ttc": 3.5, "max_brake": 1.5}
    assert R.is_risky(r) and not R.is_risky(r, ttc=3.0) and R.is_risky(r, ttc=3.0, brake=1.0)
    assert not R.is_risky({"min_ttc": None, "max_brake": None})


def test_path_projection_signs_left_positive():
    poly = R.path_polyline(np.array([[5.0, 0.0], [10.0, 0.0]]))
    s, d = R.project(poly, np.array([7.0, 1.0]))
    assert abs(s - 7.0) < 1e-9 and abs(d - 1.0) < 1e-9
    assert R.project(poly, np.array([7.0, -1.0]))[1] < 0
    assert poly[-1][0] >= R.EXTEND - 1e-6


def test_a_car_the_ego_would_already_have_passed_is_not_the_car_ahead():
    # a slow car ahead that turns off the path early (out of the lane after 1 s): it must not count once the ego
    # that keeps going would be beyond it; with v0 = 10 and the car at 30 m moving at 8 m/s the gap never closes
    # below 4 s of time to contact before it leaves
    car = lambda t: (30.0 + 8.0 * t, 0.0) if t <= 1.0 else (30.0 + 8.0 * t, 6.0)
    f = scene(straight(10.0), lambda t: 0.0, {"a": ("vehicle", car)})
    r = R.scene_risk(f, CUR, 10.0)
    assert r["min_gap"] > 0 and not r["risky"]
    # a parked car beside the path behind the moving window never becomes "ahead"
    f2 = scene(straight(10.0), lambda t: 0.0, {"b": ("vehicle", lambda t: (3.0 if t <= 0 else -50.0, 0.0))})
    assert R.scene_risk(f2, CUR, 10.0)["min_ttc"] in (None, 0.0)
