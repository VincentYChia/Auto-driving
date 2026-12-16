"""docs/archive/CONTEXT_PLAN.md section 5, iteration 5: the car ahead's state caps the plan's speed (post-processing).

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


def extended(pts, cum):
    """The plan's path with 60 m more along its last direction (straight ahead when its last step is ~0)."""
    return pts + [[pts[-1][0] + 60.0 * (pts[-1][0] - pts[-2][0]) / max(1e-6, cum[-1] - cum[-2]),
                   pts[-1][1] + 60.0 * (pts[-1][1] - pts[-2][1]) / max(1e-6, cum[-1] - cum[-2])]] \
        if cum[-1] - cum[-2] > 1e-3 else pts + [[pts[-1][0] + 60.0, pts[-1][1]]]


def lead_of(pts, cum, vehicles):
    """The lead (arc length, length, speed, accel) among ``vehicles`` [[x, y, length, speed, accel], ...], or None."""
    ext = extended(pts, cum)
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


def tracker_noise(sigma_pos: float):
    """Iteration 8: the errors of speed and braking taken by differencing positions 0.5 s apart, each with Gaussian
    error ``sigma_pos``: speed sqrt(2)/0.5 x sigma (2.83x), braking sqrt(6)/0.25 x sigma (9.80x)."""
    return sigma_pos, math.sqrt(2.0) / 0.5 * sigma_pos, math.sqrt(6.0) / 0.25 * sigma_pos


def degrade(vehicles, mode: str = "track", noise_pos: float = 0.0, noise_speed: float = 0.0, seed: str = "",
            noise_accel: float = 0.0):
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
        if noise_accel and accel is not None:
            accel = accel + rng.gauss(0.0, noise_accel)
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


def users_with_velocity(hist, dt: float = 0.5) -> list:
    """Iteration 7: every road user at the last frame in its ego frame, [x, y, length, width, vx, vy, name], with its
    velocity from its tracked positions over the last ``dt`` (0 when it has no earlier position)."""
    def to_global(f, xy):
        x, y, h = f["pose"]
        c, s = math.cos(h), math.sin(h)
        return (x + c * xy[0] - s * xy[1], y + s * xy[0] + c * xy[1])

    cur, prev = hist[-1], (hist[-2] if len(hist) >= 2 else None)
    h0 = cur["pose"][2]
    c0, s0 = math.cos(h0), math.sin(h0)
    before = {}
    if prev is not None:
        before = {t: to_global(prev, b[:2]) for t, b in zip(prev["tracks"], prev["boxes"])}
    out = []
    for t, name, b in zip(cur["tracks"], cur["names"], cur["boxes"]):
        if name not in ("vehicle", "bicycle", "pedestrian"):
            continue
        vx = vy = 0.0
        if t in before:
            gx, gy = to_global(cur, b[:2])
            wx, wy = (gx - before[t][0]) / dt, (gy - before[t][1]) / dt
            vx, vy = c0 * wx + s0 * wy, -s0 * wx + c0 * wy
        out.append([round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[3]), 2), round(float(b[4]), 2),
                    round(vx, 2), round(vy, 2), name])
    return out


def corridor_guard(waypoints, users, tau: float):
    """Iteration 7: the plan's distance capped behind every road user predicted (constant velocity from t <= 0) to be
    in our path corridor ahead of us at a waypoint time; crossing traffic is yielded to until it has passed."""
    pts = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints]
    cum = pp._arc(pts)
    if cum[-1] < 1e-3:
        return [list(p) for p in waypoints], None
    ext_len = 60.0
    d = [pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]]
    n = math.hypot(*d) or 1.0
    ext = pts + [[pts[-1][0] + ext_len * d[0] / n, pts[-1][1] + ext_len * d[1] / n]]
    ecum = pp._arc(ext)
    out, s_prev, capped = [], 0.0, False
    for i in range(1, len(pts)):
        t = i * DT
        cap = float("inf")
        for x, y, length, width, vx, vy, name in users:
            if x < 0.0 and abs(y) < LANE_M + width / 2.0:
                continue  # behind us in our own lane: not ours to avoid (constant velocity would pass through us)
            px, py = x + vx * t, y + vy * t
            s, dist = project(ext, ecum, px, py)
            if dist > LANE_M + width / 2.0 or s <= 0.0:
                continue
            j = max(1, min(len(ext) - 1, next((k for k in range(1, len(ecum)) if ecum[k] >= s), len(ecum) - 1)))
            ux, uy = ext[j][0] - ext[j - 1][0], ext[j][1] - ext[j - 1][1]
            un = math.hypot(ux, uy) or 1.0
            v_along = max(0.0, (vx * ux + vy * uy) / un)
            cap = min(cap, s - length / 2.0 - FRONT_M - GAP_M - tau * v_along)
        s_i = max(s_prev, min(cum[i], cap))
        capped |= s_i < cum[i] - 1e-6
        s_prev = s_i
        out.append([round(c, 3) for c in pp._at(pts, cum, s_i)])
    return out, {"capped": capped}


EGO_FRONT, EGO_REAR, EGO_HALF_W = 4.049, 1.127, 1.1485  # nuPlan's Pacifica, from the rear axle


def _rect(cx: float, cy: float, h: float, front: float, rear: float, half_w: float):
    c, s = math.cos(h), math.sin(h)
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((front, half_w), (front, -half_w), (-rear, -half_w), (-rear, half_w))]


def _overlap(a, b) -> bool:
    """Separating-axis test of two convex quadrilaterals."""
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            nx, ny = y2 - y1, x1 - x2
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _pose_at(pts, cum, s: float):
    x, y = pp._at(pts, cum, s)
    j = 1
    while j < len(cum) - 1 and cum[j] < s:
        j += 1
    dx, dy = pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1]
    return x, y, (math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else 0.0)


def overlap_guard(waypoints, users, margin: float = 0.5, rounds: int = 6, kinds=("vehicle", "bicycle", "pedestrian")):
    """Iteration 16: hold the plan back only where it would overlap a road user predicted at constant velocity.

    At each waypoint time the ego's footprint (nuPlan's Pacifica, grown by ``margin``) at its planned place on its own
    path is tested against every road user's footprint (its box, heading along its velocity when it moves faster than
    1 m/s), predicted from its position and velocity at t <= 0. Where they overlap, that time's distance is pulled
    back in 0.5 m steps until they do not, less ``margin``; earlier times are lowered so the distance never decreases;
    repeated until no overlap is left (at most ``rounds``). ``users`` rows: [x, y, length, width, vx, vy, name]."""
    pts = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints]
    cum = pp._arc(pts)
    if cum[-1] < 1e-3:
        return [list(p) for p in waypoints], None
    s = list(cum[1:])
    us = [u for u in users if u[6] in kinds and u[0] > -1.0]  # behind our rear axle: not ours to avoid
    capped = False
    for _ in range(rounds):
        changed = False
        for k in range(len(s)):
            t = (k + 1) * DT
            boxes = []
            for x, y, length, width, vx, vy, name in us:
                h = math.atan2(vy, vx) if math.hypot(vx, vy) > 1.0 else 0.0
                boxes.append(_rect(x + vx * t, y + vy * t, h, length / 2.0, length / 2.0, width / 2.0))
            ego = lambda d: _rect(*_pose_at(pts, cum, d), EGO_FRONT + margin, EGO_REAR, EGO_HALF_W + margin)
            if not any(_overlap(ego(s[k]), b) for b in boxes):
                continue
            d = s[k]
            while d > 0.0 and any(_overlap(ego(d), b) for b in boxes):
                d -= 0.5
            if d <= 0.0 and any(_overlap(ego(0.0), b) for b in boxes):
                continue  # it would reach us even if we stayed put: holding back does not avoid it
            d = max(0.0, d - margin)
            s[k] = d
            for j in range(k):
                s[j] = min(s[j], d)
            changed = capped = True
        if not changed:
            break
    out = [[round(c, 3) for c in pp._at(pts, cum, d)] for d in s]
    return out, {"capped": capped}


def replay_vehicles(drive: dict, j: int, dt: float = 0.5) -> list:
    """The vehicles at re-plan frame j of a replay export drive, in that frame's ego frame, as ``guard`` reads them:
    [x, y, length, speed, accel], speed from frames j-1 and j and braking from j-2 (t <= 0 only); a vehicle without an
    earlier position is left out (its speed is unknown)."""
    ex, ey, eh = drive["ego"][drive["replan_offset"] + j]
    c, s = math.cos(eh), math.sin(eh)
    out = []
    for t in drive["tracks"]:
        if t["type"] != "vehicle" or t["p"][j] is None or j < 1 or t["p"][j - 1] is None:
            continue
        p0, p1 = t["p"][j], t["p"][j - 1]
        dx, dy = p0[0] - ex, p0[1] - ey
        x, y = c * dx + s * dy, -s * dx + c * dy
        v = math.hypot(p0[0] - p1[0], p0[1] - p1[1]) / dt
        a = None
        if j >= 2 and t["p"][j - 2] is not None:
            p2 = t["p"][j - 2]
            a = (v - math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / dt) / dt
        if -10.0 < x < REACH and abs(y) < 30.0:
            out.append([round(x, 2), round(y, 2), float(t["l"]), round(v, 2), None if a is None else round(a, 2)])
    return out


def cmd_replay(a) -> None:
    """The 20 s replay with the guard: the default's replay paths (full speed) at the speed step, and the same with the
    car-ahead guard, from the export's own tracks at each re-plan (t <= 0 only)."""
    with open(os.path.join(a.drives, "drives.json"), encoding="utf-8") as f:
        drives = json.load(f)["drives"]
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        raw = {r["token"]: r["waypoints"] for r in map(json.loads, f) if r}
    step, guarded, n, capped = {}, {}, 0, 0
    for d in drives:
        for j, rp in enumerate(d["replans"]):
            tok = rp["token"]
            if tok not in raw:
                continue
            wp = pp.speed(raw[tok], a.speed)
            g, info = guard(wp, replay_vehicles(d, j), a.tau)
            step[tok], guarded[tok] = wp, g
            n += 1
            capped += bool(info and info["capped"])
    for name, paths in (("default", step), ("guard", guarded)):
        folder = os.path.join(a.out, name, "single")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
            for tok, wp in paths.items():
                f.write(json.dumps({"token": tok, "waypoints": [[round(x, 3) for x in p] for p in wp]}) + "\n")
    print(json.dumps({"replans": n, "capped": capped, "speed": a.speed, "tau": a.tau, "out": a.out}))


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
        if a.velocity:  # iteration 7: every road user with its velocity vector
            out[tok] = [u for u in users_with_velocity(hist) if -10.0 < u[0] < REACH and abs(u[1]) < 40.0]
            continue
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
    global GAP_M
    if a.gap is not None:  # iteration 19: the standstill gap
        GAP_M = a.gap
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
            if a.overlap:  # iteration 16: hold back only where the plan would overlap a road user
                kinds = ("vehicle",) if a.overlap == "vehicle" else ("vehicle", "bicycle", "pedestrian")
                wp, info = overlap_guard(r["waypoints"], leads.get(r["token"], []), kinds=kinds)
            elif a.corridor:  # iteration 7: every road user, constant velocity
                wp, info = corridor_guard(r["waypoints"], leads.get(r["token"], []), a.tau)
            else:
                if a.tracker_sigma:
                    np_, ns_, na_ = tracker_noise(a.tracker_sigma)
                    veh = degrade(leads.get(r["token"], []), a.mode, np_, ns_, r["token"], na_)
                else:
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
    p.add_argument("step", choices=("states", "guard", "replay"))
    p.add_argument("--drives", help="replay: the replay export folder (drives.json)")
    p.add_argument("--speed", type=float, default=0.94, help="replay: the speed step before the guard")
    p.add_argument("--filter")
    p.add_argument("--logs")
    p.add_argument("--paths")
    p.add_argument("--leads")
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--gap", type=float, default=None, help="guard: the standstill gap in m (default GAP_M, 2.0)")
    p.add_argument("--mode", choices=("track", "zero", "const"), default="track")
    p.add_argument("--noise-pos", type=float, default=0.0)
    p.add_argument("--noise-speed", type=float, default=0.0)
    p.add_argument("--tracker-sigma", type=float, default=0.0,
                   help="iteration 8: a tracker's position error (m); speed and braking errors follow from differencing")
    p.add_argument("--velocity", action="store_true", help="states: every road user with its velocity (iteration 7)")
    p.add_argument("--corridor", action="store_true", help="guard: every road user in the path corridor (iteration 7)")
    p.add_argument("--overlap", choices=("all", "vehicle"), default=None,
                   help="guard: hold back only where the plan would overlap a road user (iteration 16; --leads from states --velocity)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"states": cmd_states, "guard": cmd_guard, "replay": cmd_replay}[a.step](a)


if __name__ == "__main__":
    main()
