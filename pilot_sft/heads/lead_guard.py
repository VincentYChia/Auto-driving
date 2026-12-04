"""docs/CONTEXT_PLAN.md section 5, iteration 5: the car ahead's state caps the plan's speed (post-processing).

States (navsim env, from the recordings at t <= 0 only):

    python pilot_sft/heads/lead_guard.py states --filter <scene filter yaml> --logs <navsim_logs/split> --out <leads.json>

Guard (numpy):

    python pilot_sft/heads/lead_guard.py guard --paths <folder with shard_000_of_001.jsonl> --leads <leads.json> \\
        --tau 1.0 --out <folder>

The lead is the nearest vehicle whose centre at t = 0 lies within ``LANE_M`` of the plan's path and ahead along it. Its
position along our path is predicted from its current speed and, when it is braking, its deceleration until it stops
(nothing from the future). At each waypoint time the plan's distance along its own path is capped at the lead's
predicted position minus half its length, ``FRONT_M`` (our rear axle to front bumper) and a gap of ``GAP_M`` plus
``tau`` times the lead's speed then; the capped distances never decrease and never exceed the plan's own, and the path
keeps its geometry. Scenes without a lead keep their path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postprocess as pp  # noqa: E402

LANE_M, FRONT_M, GAP_M, DT = 1.8, 4.0, 2.0, 0.5
REACH = 100.0


def project(pts, cum, x: float, y: float):
    """(arc length, distance) of the point's closest place on the polyline ``pts``."""
    best = (0.0, float("inf"))
    for j in range(1, len(pts)):
        ax, ay = pts[j - 1]
        bx, by = pts[j]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        u = 0.0 if seg2 <= 1e-12 else min(max(((x - ax) * dx + (y - ay) * dy) / seg2, 0.0), 1.0)
        px, py = ax + u * dx, ay + u * dy
        d = math.hypot(x - px, y - py)
        if d < best[1]:
            best = (cum[j - 1] + u * math.sqrt(seg2), d)
    return best


def lead_of(pts, cum, vehicles):
    """The lead (arc length, length, speed, accel) among ``vehicles`` [[x, y, length, speed, accel], ...], or None."""
    ext = pts + [[pts[-1][0] + 60.0 * (pts[-1][0] - pts[-2][0]) / max(1e-6, cum[-1] - cum[-2]),
                  pts[-1][1] + 60.0 * (pts[-1][1] - pts[-2][1]) / max(1e-6, cum[-1] - cum[-2])]] \
        if cum[-1] - cum[-2] > 1e-3 else pts + [[pts[-1][0] + 60.0, pts[-1][1]]]
    ecum = pp._arc(ext)
    cands = []
    for x, y, length, speed, accel in vehicles:
        s, d = project(ext, ecum, x, y)
        if d <= LANE_M and s > 0.0:
            cands.append((s, length, speed, accel))
    return min(cands) if cands else None


def lead_position(s0: float, v: float, a, t: float):
    """(position along our path, speed) of the lead at time t: constant speed, or braking until it stops."""
    if a is None or a >= 0.0:
        return s0 + v * t, v
    t_stop = v / -a
    tt = min(t, t_stop)
    return s0 + v * tt + 0.5 * a * tt * tt, max(v + a * tt, 0.0)


def degrade(vehicles, mode: str = "track", noise_pos: float = 0.0, noise_speed: float = 0.0, seed: str = ""):
    """Iteration 6: less than perfect knowledge of the vehicles. ``mode``: ``track`` (speed and braking from the
    recordings), ``zero`` (position only: every vehicle assumed stopped), ``const`` (speed, no braking term). Gaussian
    noise on the position along x and on the speed, seeded by ``seed`` (the scene token) so a run is repeatable."""
    import random

    rng = random.Random(seed)
    out = []
    for x, y, length, speed, accel in vehicles:
        if noise_pos:
            x += rng.gauss(0.0, noise_pos)
        if mode == "zero":
            speed, accel = 0.0, None
        elif mode == "const":
            accel = None
        if noise_speed and mode != "zero":
            speed = max(0.0, speed + rng.gauss(0.0, noise_speed))
        out.append([x, y, length, speed, accel])
    return out


def guard(waypoints, vehicles, tau: float):
    """The waypoints with the plan's distance capped behind the predicted lead (unchanged without a lead)."""
    pts = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints]
    cum = pp._arc(pts)
    if cum[-1] < 1e-3:
        return [list(p) for p in waypoints], None
    lead = lead_of(pts, cum, vehicles)
    if lead is None:
        return [list(p) for p in waypoints], None
    s0, length, v, a = lead
    out, s_prev, capped = [], 0.0, False
    for i in range(1, len(pts)):
        sl, vl = lead_position(s0, v, a, i * DT)
        cap = sl - length / 2.0 - FRONT_M - GAP_M - tau * vl
        s = max(s_prev, min(cum[i], cap))
        capped |= s < cum[i] - 1e-6
        s_prev = s
        out.append([round(c, 3) for c in pp._at(pts, cum, s)])
    return out, {"lead_s": round(s0, 1), "lead_speed": round(v, 2), "capped": capped}


def cmd_states(a) -> None:
    import numpy as np
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import filter_scenes

    import cue_gen
    import cues as C

    cfg = OmegaConf.to_container(OmegaConf.load(a.filter), resolve=True)
    sf = SceneFilter(num_history_frames=cfg.get("num_history_frames", 4), num_future_frames=cfg.get("num_future_frames", 10),
                     frame_interval=cfg.get("frame_interval", 1), has_route=cfg.get("has_route", True),
                     max_scenes=cfg.get("max_scenes"), log_names=cfg.get("log_names"), tokens=cfg.get("tokens"))
    t0 = time.time()
    res = filter_scenes(Path(a.logs), sf)
    scenes = res[0] if isinstance(res, tuple) else res
    cur = sf.num_history_frames - 1
    out = {}
    for tok in sorted(scenes):
        frames = scenes[tok]
        hist = [cue_gen.frame_dict(frames[k]) for k in range(max(0, cur - 2), cur + 1)]
        agents = C.agents_from_tracks(hist)
        out[tok] = [[round(g["x"], 2), round(g["y"], 2), round(g["length"], 2), round(g["speed"], 2),
                     None if g["accel"] is None else round(g["accel"], 2)]
                    for g in agents if g["name"] == "vehicle" and -10.0 < g["x"] < REACH and abs(g["y"]) < 30.0]
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": {"filter": os.path.abspath(a.filter), "logs": a.logs, "scenes": len(out),
                                "seconds": round(time.time() - t0, 1), "fields": "x, y, length, speed, accel (t <= 0)"},
                   "scenes": out}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps({"scenes": len(out), "seconds": round(time.time() - t0, 1)}))


def cmd_guard(a) -> None:
    with open(a.leads, encoding="utf-8") as f:
        leads = json.load(f)["scenes"]
    os.makedirs(a.out, exist_ok=True)
    n = capped = with_lead = 0
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as fi, \
            open(os.path.join(a.out, "shard_000_of_001.jsonl.part"), "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            veh = degrade(leads.get(r["token"], []), a.mode, a.noise_pos, a.noise_speed, r["token"])
            wp, info = guard(r["waypoints"], veh, a.tau)
            n += 1
            with_lead += info is not None
            capped += bool(info and info["capped"])
            fo.write(json.dumps({"token": r["token"], "waypoints": wp}) + "\n")
    os.replace(os.path.join(a.out, "shard_000_of_001.jsonl.part"), os.path.join(a.out, "shard_000_of_001.jsonl"))
    print(json.dumps({"scenes": n, "with_a_lead": with_lead, "capped": capped, "tau": a.tau, "out": a.out}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("states", "guard"))
    p.add_argument("--filter")
    p.add_argument("--logs")
    p.add_argument("--paths")
    p.add_argument("--leads")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--mode", choices=("track", "zero", "const"), default="track")
    p.add_argument("--noise-pos", type=float, default=0.0)
    p.add_argument("--noise-speed", type=float, default=0.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"states": cmd_states, "guard": cmd_guard}[a.step](a)


if __name__ == "__main__":
    main()
