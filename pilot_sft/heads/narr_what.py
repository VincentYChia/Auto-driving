"""docs/archive/NARRATION_PLAN.md: the what-narration, read off the plan itself (numpy only).

A plan is 8 waypoints (x forward, y left, metres) at 0.5 s steps over 4 s, in the ego frame at t = 0, and the current
speed. The description cannot disagree with the driving because it is computed from the path the car follows.

Longitudinal (first match):
- *stay stopped*: now below 0.5 m/s and under 1 m travelled in 4 s;
- *start off*: now below 0.5 m/s and at least 1 m travelled;
- *stop*: the last 1 s below 0.5 m/s (under 0.5 m moved between the last three waypoints) while now moving;
- *slow down*: the speed over the last second below 80% of now and at least 1 m/s lower;
- *speed up*: the speed over the last second above 120% of now and at least 1 m/s higher;
- *hold speed*: otherwise.
Lateral, at 4 s (the heading from the last two waypoints; skipped when under 2 m travelled):
- *turn left/right*: the heading changed by more than 30 degrees;
- *change lanes left/right*: 2.5 m or more to the side with the heading within 20 degrees of straight;
- *nudge left/right*: 0.75 to 2.5 m to the side;
- *keep lane*: otherwise.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

DT = 0.5
STOPPED = 0.5
SLOW, FAST, DELTA = 0.8, 1.2, 1.0
TURN_DEG, LANE_M, LANE_DEG, NUDGE_M = 30.0, 2.5, 20.0, 0.75
MIN_TRAVEL = 2.0


def describe(waypoints: Sequence[Sequence[float]], speed_now: float) -> Dict[str, object]:
    """``{"long": ..., "lat": ..., "text": ...}`` plus the numbers behind them."""
    p = np.vstack([[0.0, 0.0], np.asarray(waypoints, dtype=float)[:, :2]])
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    travelled = float(steps.sum())
    v_end = float(steps[-2:].sum() / (2 * DT))
    v0 = float(speed_now)
    if v0 < STOPPED:
        long = "stay stopped" if travelled < 1.0 else "start off"
    elif steps[-2:].sum() < STOPPED * 2 * DT:
        long = "stop"
    elif v_end < SLOW * v0 and v0 - v_end >= DELTA:
        long = "slow down"
    elif v_end > FAST * v0 and v_end - v0 >= DELTA:
        long = "speed up"
    else:
        long = "hold speed"
    lat, heading_deg = "keep lane", 0.0
    if travelled >= MIN_TRAVEL:
        d = p[-1] - p[-2]
        if np.linalg.norm(d) > 1e-6:
            heading_deg = math.degrees(math.atan2(d[1], d[0]))
        side_m = float(p[-1, 1])
        way = "left" if side_m > 0 else "right"
        if abs(heading_deg) > TURN_DEG:
            lat = "turn " + ("left" if heading_deg > 0 else "right")
        elif abs(side_m) >= LANE_M and abs(heading_deg) <= LANE_DEG:
            lat = "change lanes " + way
        elif abs(side_m) >= NUDGE_M:
            lat = "nudge " + way
    text = long if lat == "keep lane" else f"{long}, {lat}"
    return {"long": long, "lat": lat, "text": text, "travelled_m": round(travelled, 2),
            "speed_now": round(v0, 2), "speed_end": round(v_end, 2), "heading_deg": round(heading_deg, 1)}
