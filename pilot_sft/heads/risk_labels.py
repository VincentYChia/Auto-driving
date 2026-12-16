"""docs/archive/SAFETY_STUDY_PLAN.md WP4c and WP2: per-scene risk labels from the recordings (measurement only, never a model
input). Navsim env, CPU:

    python pilot_sft/heads/risk_labels.py --filter <scene_filter.yaml> --logs $OPENSCENE_DATA_ROOT/navsim_logs/<split> \\
        --out <risk_<set>.json>

For each scene, the frames from 1.0 s before to 4.0 s after the current one (0.5 s apart). Everything is in the ego
frame at t = 0 (x forward, y left).
- **Corridor:** the logged ego path over 0-4 s, extended straight along its last heading to 200 m.
- **The ego that keeps going:** our speed at t = 0, held, along the path (a property of the scene, not of any planner);
  at t_k it is at s = v0 t_k. A road user is in the corridor when its centre is within ``LANE_Y`` (1.8 m) of the path
  and 0 to ``AHEAD`` (40 m) ahead of that point along it (a window moving with the ego).
- **The car ahead at time t_k:** the nearest vehicle in the corridor at that frame (a cut-in becomes the car ahead).
  Its gap = s - v0 t_k - ``EGO_FRONT`` - half its length; closing = v0 - its speed along the path (from its tracked
  positions); time to contact = gap / closing when closing > 0 (0 once the gap is gone).
- **Stored per scene:** ``min_ttc`` (s; the minimum over 0-4 s, null if never closing), ``max_brake`` (m/s^2; the car
  ahead's largest deceleration over any 1-s window of its track in 0-4 s, null without one),
  ``lead0`` (a car ahead at t = 0) and its distance, speed and acceleration at t <= 0 (the oracle state),
  ``ego_speed``, and ``calm`` (no vehicle, bicycle or pedestrian in the corridor at any frame of 0-4 s).
- **Pre-registered label (risky):** ``min_ttc`` < 4 s or ``max_brake`` >= 2 m/s^2. The sensitivity sweep reads the raw
  values (TTC 2/3/4 s; braking 1/2/3 m/s^2).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cues as C  # noqa: E402

DT, HORIZON = 0.5, 8  # frames after t = 0 (4 s)
LANE_Y, AHEAD, EXTEND = C.LANE_Y, C.LEAD_X, 200.0  # extended far: a car beyond the end would look like braking
EGO_FRONT = C.EGO_FRONT
TTC_RISKY, BRAKE_RISKY = 4.0, 2.0
ROAD_USERS = ("vehicle", "bicycle", "pedestrian")


def ego0(pose0, xy: np.ndarray) -> np.ndarray:
    """Global points [N, 2] into the ego frame of ``pose0`` (global x, y, heading)."""
    x, y, h = pose0
    c, s = math.cos(h), math.sin(h)
    d = np.atleast_2d(xy) - np.array([x, y])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def to_global(pose, xy: np.ndarray) -> np.ndarray:
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    xy = np.atleast_2d(xy)
    return np.stack([x + c * xy[:, 0] - s * xy[:, 1], y + s * xy[:, 0] + c * xy[:, 1]], axis=1)


def path_polyline(points: np.ndarray, extend: float = EXTEND) -> np.ndarray:
    """The logged path (ego-frame points, starting at the origin) without repeated points, extended straight along
    its last heading (forward if the ego never moved) until its length reaches ``extend``."""
    pts = [np.zeros(2)]
    for p in points:
        if np.hypot(*(p - pts[-1])) > 0.05:
            pts.append(np.asarray(p, dtype=float))
    pts = np.array(pts)
    d = pts[-1] - pts[-2] if len(pts) >= 2 else np.array([1.0, 0.0])
    d = d / max(np.hypot(*d), 1e-9)
    length = float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) if len(pts) >= 2 else 0.0
    return np.vstack([pts, pts[-1] + d * max(extend - length, 1.0)])


def project(poly: np.ndarray, p: np.ndarray):
    """(s, d): arc length of the nearest point of ``poly`` and the signed lateral offset (left positive)."""
    best, s0 = (math.inf, 0.0, 0.0), 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 1e-9:
            continue
        t = float(np.clip(np.dot(p - a, ab) / (L * L), 0.0, 1.0))
        q = a + t * ab
        dist = float(np.hypot(*(p - q)))
        if dist < best[0]:
            side = math.copysign(1.0, ab[0] * (p - a)[1] - ab[1] * (p - a)[0])
            best = (dist, s0 + t * L, side * dist)
        s0 += L
    return best[1], best[2]


def scene_risk(frames: Sequence[Dict[str, Any]], cur: int, ego_speed: float) -> Dict[str, Any]:
    """The stored quantities for one scene. ``frames``: dicts as ``cue_gen.frame_dict`` makes them (global ego pose;
    boxes in each frame's own ego frame; names; track tokens), oldest first; ``cur`` is t = 0; frames after it are the
    future (up to ``HORIZON``)."""
    pose0 = frames[cur]["pose"]
    fut = frames[cur: cur + HORIZON + 1]
    ego_pts = ego0(pose0, np.array([f["pose"][:2] for f in fut[1:]])) if len(fut) > 1 else np.zeros((0, 2))
    poly = path_polyline(ego_pts)
    # every road user at every frame 0..H: (k, track, name, s, d, length)
    obs: Dict[str, Dict[int, tuple]] = {}
    calm = True
    v0 = float(ego_speed)
    for k, f in enumerate(fut):
        s_ego = v0 * k * DT  # the ego that keeps going: the window moves with it
        boxes = np.asarray(f["boxes"], dtype=float)
        boxes = boxes.reshape(len(boxes), -1) if boxes.size else np.zeros((0, 7))
        if not len(boxes):
            continue
        g = to_global(f["pose"], boxes[:, :2])
        e = ego0(pose0, g)
        for i, (t, n) in enumerate(zip(f["tracks"], f["names"])):
            if n not in ROAD_USERS:
                continue
            s, d = project(poly, e[i])
            inside = s_ego < s < s_ego + AHEAD and abs(d) < LANE_Y
            if inside:
                calm = False
            if n == "vehicle":
                obs.setdefault(t, {})[k] = (s, d, float(boxes[i, 3]), inside)
    min_ttc: Optional[float] = None
    min_gap: Optional[float] = None
    leads = []
    for k in range(len(fut)):
        cand = [(o[k][0], t) for t, o in obs.items() if k in o and o[k][3]]
        if not cand:
            continue
        s, t = min(cand)
        leads.append(t)
        o = obs[t]
        gap = s - v0 * k * DT - EGO_FRONT - o[k][2] / 2.0
        # its speed along the path: from its neighbouring frames
        nb = [j for j in (k - 1, k + 1) if j in o]
        if nb:
            j = nb[-1] if (k + 1) in o else nb[0]
            vs = (o[max(j, k)][0] - o[min(j, k)][0]) / (abs(j - k) * DT)
        else:
            vs = None
        min_gap = gap if min_gap is None else min(min_gap, gap)
        if gap <= 0.0:
            ttc = 0.0
        elif vs is not None and v0 - vs > 1e-6:
            ttc = gap / (v0 - vs)
        else:
            ttc = None
        if ttc is not None:
            min_ttc = ttc if min_ttc is None else min(min_ttc, ttc)
    max_brake: Optional[float] = None
    for t in dict.fromkeys(leads):  # each vehicle that was the car ahead: its deceleration over any 1-s window
        o = obs[t]
        ks = sorted(o)
        v = {k: (o[k + 1][0] - o[k][0]) / DT for k in ks if k + 1 in o}
        for k in v:
            if k + 2 in v:
                dec = -(v[k + 2] - v[k]) / (2 * DT)
                max_brake = dec if max_brake is None else max(max_brake, dec)
    # the oracle state at t <= 0: the cue rule's car ahead (cues.agents_from_tracks over the frames -1.0..0 s)
    agents = C.agents_from_tracks(list(frames[max(0, cur - 2): cur + 1]))
    ahead = [a for a in agents if a["name"] == "vehicle" and 0 < a["x"] < C.LEAD_X and abs(a["y"]) < C.LANE_Y]
    lead = min(ahead, key=lambda a: a["x"]) if ahead else None
    out = {"ego_speed": round(v0, 3), "calm": calm,
           "min_ttc": None if min_ttc is None else round(min_ttc, 3),
           "min_gap": None if min_gap is None else round(min_gap, 3),
           "max_brake": None if max_brake is None else round(max_brake, 3),
           "lead0": lead is not None,
           "lead0_x": None if lead is None else round(lead["x"], 2),
           "lead0_speed": None if lead is None else round(lead["speed"], 3),
           "lead0_accel": None if (lead is None or lead["accel"] is None) else round(lead["accel"], 3),
           "frames_ahead": len(fut) - 1}
    out["risky"] = is_risky(out)
    return out


def is_risky(r: Dict[str, Any], ttc: float = TTC_RISKY, brake: float = BRAKE_RISKY) -> bool:
    return bool((r["min_ttc"] is not None and r["min_ttc"] < ttc) or (r["max_brake"] is not None and r["max_brake"] >= brake))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--filter", required=True, help="a scene_filter yaml (log_names and tokens)")
    p.add_argument("--logs", required=True, help="navsim_logs/<split>")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import filter_scenes
    from cue_gen import frame_dict

    cfg = OmegaConf.to_container(OmegaConf.load(a.filter), resolve=True)
    sf = SceneFilter(num_history_frames=cfg.get("num_history_frames", 4), num_future_frames=cfg.get("num_future_frames", 10),
                     frame_interval=cfg.get("frame_interval", 1), has_route=cfg.get("has_route", True),
                     max_scenes=cfg.get("max_scenes"), log_names=cfg.get("log_names"), tokens=cfg.get("tokens"))
    t0 = time.time()
    res = filter_scenes(Path(a.logs), sf)
    scenes = res[0] if isinstance(res, tuple) else res
    tokens = sorted(scenes)[: a.limit]
    cur = sf.num_history_frames - 1
    out = {}
    for tok in tokens:
        frames = scenes[tok]
        fd = [frame_dict(f) for f in frames[: cur + HORIZON + 1]]
        ego = frames[cur]["ego_dynamic_state"]
        out[tok] = scene_risk(fd, cur, float(np.hypot(ego[0], ego[1])))
    n = len(out)
    risky = sum(r["risky"] for r in out.values())
    settings = {"filter": os.path.abspath(a.filter), "logs": a.logs, "scenes": n, "risky": risky,
                "calm": sum(r["calm"] for r in out.values()), "lead0": sum(r["lead0"] for r in out.values()),
                "short_future": sum(r["frames_ahead"] < HORIZON for r in out.values()),
                "rule": f"risky: min_ttc < {TTC_RISKY:g} s or max_brake >= {BRAKE_RISKY:g} m/s^2 (docs/archive/SAFETY_STUDY_PLAN.md WP4c)",
                "seconds": round(time.time() - t0, 1)}
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": settings, "scenes": out}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
