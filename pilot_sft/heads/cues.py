"""docs/archive/CONTEXT_PLAN.md: simulated reasoner cues from a scene's annotations at t <= 0 (numpy only).

The researcher (2026-12-02) sees the reasoner as "a very chill hands off driving instructor" that casually mentions
what might be slightly troublesome: "car ahead braking", "bike on right", "caution of car on X". These cues are made
from the recordings, so they are an upper reference for what a reasoner could say; they use only the current frame and
the two before it (0.5 s apart), never the future, and they describe rather than instruct.

Agents come in the ego frame at t = 0 (x forward, y left, metres) with their speed and acceleration from their tracked
positions (``agents_from_tracks``). Cue rules (CONTEXT_PLAN section 2):
- car ahead: the nearest vehicle with 0 < x < 40 m and |y| < 1.8 m: "stopped" (speed < 0.5 m/s), "braking"
  (acceleration < -1 m/s^2 over the last 0.5 s), "slower" (> 2 m/s slower than us); ", close" when the gap is under
  max(5 m, 1 s at our speed). A car ahead in none of these states is not mentioned.
- bikes and pedestrians within 0 < x < 25 m, |y| < 6 m: the nearest of each, "ahead" (|y| < 1.8 m) or on a side.
- cars alongside (1.8 <= |y| < 5.5 m, -5 < x < 15 m): "cutting in from <side>" when moving toward our lane faster
  than 0.5 m/s, else "car on <side>" (the nearest per side).
At most three cues, in the order car ahead, cutting in, bikes and pedestrians, cars alongside; none: "nothing notable".
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

LEAD_X, LANE_Y = 40.0, 1.8
STOPPED, BRAKING, SLOWER = 0.5, -1.0, 2.0
CLOSE_M, CLOSE_S = 5.0, 1.0
EGO_FRONT = 2.5  # metres from the ego's reference point to its front bumper (approximate)
VRU_X, VRU_Y = 25.0, 6.0
SIDE_Y, SIDE_X = (1.8, 5.5), (-5.0, 15.0)
CUT_IN = 0.5
MAX_CUES = 3
CUE_SETS = ("control", "lead", "lead_vru", "all")
NONE = "nothing notable"


def side(y: float) -> str:
    return "left" if y > 0 else "right"


def cues(agents: Sequence[Dict[str, Any]], ego_speed: float) -> Dict[str, List[str]]:
    """The cue phrases by category: ``lead``, ``cut_in``, ``vru``, ``side``.

    Each agent: ``name`` (vehicle, bicycle, pedestrian, ...), ``x``, ``y``, ``length``, ``speed`` (m/s),
    ``accel`` (m/s^2 or None) and ``vy`` (lateral velocity in the ego frame, m/s or None)."""
    out: Dict[str, List[str]] = {"lead": [], "cut_in": [], "vru": [], "side": []}
    vehicles = [a for a in agents if a["name"] == "vehicle"]
    ahead = [a for a in vehicles if 0.0 < a["x"] < LEAD_X and abs(a["y"]) < LANE_Y]
    if ahead:
        lead = min(ahead, key=lambda a: a["x"])
        if lead["speed"] < STOPPED:
            state = "car ahead stopped"
        elif lead.get("accel") is not None and lead["accel"] < BRAKING:
            state = "car ahead braking"
        elif lead["speed"] < ego_speed - SLOWER:
            state = "slower car ahead"
        else:
            state = None
        gap = lead["x"] - lead.get("length", 4.5) / 2.0 - EGO_FRONT
        close = gap < max(CLOSE_M, CLOSE_S * ego_speed)
        if state and close:
            out["lead"].append(state + ", close")
        elif state:
            out["lead"].append(state)
        elif close:
            out["lead"].append("car close ahead")
    for name, word in (("bicycle", "bike"), ("pedestrian", "pedestrian")):
        near = [a for a in agents if a["name"] == name and 0.0 < a["x"] < VRU_X and abs(a["y"]) < VRU_Y]
        if near:
            a = min(near, key=lambda a: math.hypot(a["x"], a["y"]))
            out["vru"].append(f"{word} ahead" if abs(a["y"]) < LANE_Y else f"{word} on {side(a['y'])}")
    for s in ("left", "right"):
        along = [a for a in vehicles if SIDE_Y[0] <= abs(a["y"]) < SIDE_Y[1] and SIDE_X[0] < a["x"] < SIDE_X[1]
                 and side(a["y"]) == s]
        if not along:
            continue
        a = min(along, key=lambda a: math.hypot(a["x"], a["y"]))
        toward = a.get("vy") is not None and (-a["vy"] if a["y"] > 0 else a["vy"]) > CUT_IN
        (out["cut_in"] if toward else out["side"]).append(f"car cutting in from {s}" if toward else f"car on {s}")
    return out


def cue_text(c: Optional[Dict[str, List[str]]], cue_set: str) -> str:
    """The instructor's line for one scene under a cue set (CONTEXT_PLAN P1-P4)."""
    if cue_set not in CUE_SETS:
        raise ValueError(f"unknown cue set {cue_set!r}, expected one of {CUE_SETS}")
    if cue_set == "control" or not c:
        return f"Instructor: {NONE}."
    keys = {"lead": ("lead",), "lead_vru": ("lead", "vru"), "all": ("lead", "cut_in", "vru", "side")}[cue_set]
    phrases = [p for k in keys for p in c.get(k, [])][:MAX_CUES]
    return f"Instructor: {'; '.join(phrases) if phrases else NONE}."


def apply_cue(item: Dict[str, Any], text: str, place: str) -> Dict[str, Any]:
    """The sample with the instructor's line added: ``system`` appends it to the system text (before the image, so
    the stored tokens from the image on keep their layout); ``suffix`` inserts it as a line before the final
    instruction of the user text (the stored tokens then include it)."""
    if place == "system":
        return {**item, "system": f"{item['system']} {text}"}
    if place == "suffix":
        lines = item["prompt"].split("\n")
        at = len(lines) - 1 if lines and lines[-1].startswith("Predict") else len(lines)
        return {**item, "prompt": "\n".join(lines[:at] + [text] + lines[at:])}
    raise ValueError(f"unknown cue place {place!r}")


def agents_from_tracks(frames: Sequence[Dict[str, Any]], dt: float = 0.5) -> List[Dict[str, Any]]:
    """Agents at the last frame, in its ego frame, with speed, acceleration and lateral velocity from their tracked
    positions over the frames given (oldest first, ``dt`` apart).

    Each frame: ``pose`` (global x, y, heading of the ego), ``boxes`` [N, >=7] (x, y, z, length, width, height,
    heading in that frame's ego frame), ``names`` and ``tracks`` (track tokens)."""
    def to_global(f, xy):
        x, y, h = f["pose"]
        c, s = math.cos(h), math.sin(h)
        return np.array([x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1]])

    cur = frames[-1]
    hist = [{t: to_global(f, b[:2]) for t, b in zip(f["tracks"], np.asarray(f["boxes"], dtype=float))}
            for f in frames]
    h0 = cur["pose"][2]
    c0, s0 = math.cos(h0), math.sin(h0)
    out = []
    for i, (t, name) in enumerate(zip(cur["tracks"], cur["names"])):
        b = np.asarray(cur["boxes"][i], dtype=float)
        pts = [hk[t] for hk in hist if t in hk]
        speed, accel, vy = 0.0, None, None
        if len(pts) >= 2:
            v = (pts[-1] - pts[-2]) / dt
            speed = float(np.hypot(*v))
            vy = float(-s0 * v[0] + c0 * v[1])  # the velocity's component along the ego's left axis
            if len(pts) >= 3:
                accel = (speed - float(np.hypot(*((pts[-2] - pts[-3]) / dt)))) / dt
        out.append({"name": name, "x": float(b[0]), "y": float(b[1]), "length": float(b[3]), "speed": speed,
                    "accel": accel, "vy": vy, "track": t})
    return out
