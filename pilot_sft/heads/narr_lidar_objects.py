"""docs/archive/NARRATION_PLAN.md N4: object proposals for the masking narrator from the lidar alone (navsim env, CPU).

    python pilot_sft/heads/narr_lidar_objects.py --filter <navdev_all.yaml> --logs <navsim_logs/trainval> \\
        --sensor <sensor_blobs/trainval> --out <heads>/narration/n4_scenes.json [--workers 32]

The same record as ``narr_scenes.py`` (so ``narr_interventions.py`` masks them unchanged), but the objects are clusters
of the current frame's merged lidar, with nothing from the recordings: ground removed per 2 m tile (10th-percentile
height), points 0.3 to 2.5 m above it, grouped by 8-connected 0.3 m cells, kept with at least ``MIN_POINTS`` points, a
lowest point within 1.0 m of the ground (no overhangs: CONTEXT_PLAN iteration 14) and a footprint under 15 m (no
buildings). Each cluster gets an upright box from its extent, projected into the front camera (``narr_mask``) with a
control rectangle; ``name`` is ``vehicle-sized`` (footprint at least 2.5 m) or ``small`` (a person, a bike, a post).
``lead``: the nearest vehicle-sized cluster 0-40 m ahead within 1.8 m of our lane centre (the cue rule's corridor).
The recordings' road users are kept apart under ``truth_users`` for the evaluation only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import narr_mask as nm  # noqa: E402

CELL, TILE, Z_LO, Z_HI, FLOOR = 0.3, 2.0, 0.3, 2.5, 1.0
MIN_POINTS, MAX_FOOT, BIG = 15, 15.0, 2.5
X_RANGE, Y_ABS, MAX_OBJECTS = (-5.0, 60.0), 20.0, 8
LEAD_X, LANE_Y, NEAR_Y = 40.0, 1.8, 6.0


def ground_height(p: np.ndarray) -> np.ndarray:
    """Per point: the 10th-percentile height of its 2 m tile (tiles with < 10 points take the overall 10th percentile)."""
    tile = np.floor(p[:, :2] / TILE).astype(np.int64)
    key = tile[:, 0] * 1_000_003 + tile[:, 1]
    order = np.lexsort((p[:, 2], key))
    ks, zs = key[order], p[order, 2]
    uniq, start, counts = np.unique(ks, return_index=True, return_counts=True)
    q = zs[start + (counts * 0.1).astype(np.int64)]
    fallback = float(np.percentile(p[:, 2], 10))
    q = np.where(counts >= 10, q, fallback)
    return q[np.searchsorted(uniq, key)]


SPLIT_M = 6.0


def min_points(dist: float, adaptive: bool) -> int:
    """N4c: 15 within 20 m, then 15 x (20 / distance)^2, at least 5."""
    if not adaptive or dist <= 20.0:
        return MIN_POINTS
    return max(5, int(round(MIN_POINTS * (20.0 / dist) ** 2)))


def clusters(xyz: np.ndarray, split_long: bool = False, adaptive: bool = False) -> list:
    """Upright boxes [x, y, z, length, width, height, 0] with stats, for the lidar clusters (module docstring)."""
    from scipy import ndimage

    sel = (xyz[:, 0] > X_RANGE[0] - 2) & (xyz[:, 0] < X_RANGE[1] + 2) & (np.abs(xyz[:, 1]) < Y_ABS)
    p = xyz[sel]
    if len(p) < MIN_POINTS:
        return []
    g = ground_height(p)
    h = p[:, 2] - g
    keep = (h >= Z_LO) & (h <= Z_HI)
    p, h, g = p[keep], h[keep], g[keep]
    if len(p) < MIN_POINTS:
        return []
    ij = np.floor((p[:, :2] - np.array([X_RANGE[0] - 2, -Y_ABS])) / CELL).astype(np.int64)
    shape = (int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1)
    occ = np.zeros(shape, dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), dtype=bool))
    pl = lab[ij[:, 0], ij[:, 1]]
    out = []
    def emit(m):
        q = p[m]
        lo, hi = q.min(0), q.max(0)
        L, W = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        d = float(np.hypot((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2))
        if m.sum() < min_points(d, adaptive) or h[m].min() > FLOOR:
            return
        gz = float(np.median(g[m]))
        z0, z1 = gz + float(h[m].min()), gz + float(h[m].max())
        out.append({"box": [float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), (z0 + z1) / 2, max(L, 0.3), max(W, 0.3),
                            max(z1 - z0, 0.3), 0.0],
                    "n": int(m.sum()), "x_near": float(lo[0])})

    for k in range(1, n + 1):
        m = pl == k
        if m.sum() < 5:
            continue
        q = p[m]
        lo, hi = q.min(0), q.max(0)
        L, W = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        if max(L, W) > MAX_FOOT:
            if not split_long:
                continue
            ax = 0 if L >= W else 1  # N4c: cut along the longer side into pieces of at most SPLIT_M
            pieces = int(np.ceil(max(L, W) / SPLIT_M))
            edges = np.linspace(lo[ax], hi[ax], pieces + 1)
            idx = np.nonzero(m)[0]
            part = np.clip(np.searchsorted(edges, p[idx, ax], side="right") - 1, 0, pieces - 1)
            for j in range(pieces):
                mj = np.zeros_like(m)
                mj[idx[part == j]] = True
                if mj.any():
                    emit(mj)
            continue
        emit(m)
    return out


CAR_L, CAR_W, CAR_H = 4.5, 1.9, 1.6


def full_size(box: list) -> list:
    """N4b: a vehicle-sized cluster's box grown to at least a whole car, away from us (the visible near side kept)."""
    x, y, z, L, W, H, yaw = box
    L2, W2, H2 = max(L, CAR_L), max(W, CAR_W), max(H, CAR_H)
    x0 = x - L / 2 if x >= 0 else x + L / 2  # near face along x
    cx = x0 + L2 / 2 if x >= 0 else x0 - L2 / 2
    if abs(y) <= W / 2:  # straddles our centre line: grow both ways
        cy = y
    else:
        y0 = y - W / 2 if y > 0 else y + W / 2  # near face sideways
        cy = y0 + W2 / 2 if y > 0 else y0 - W2 / 2
    z0 = z - H / 2
    return [cx, cy, z0 + H2 / 2, L2, W2, H2, yaw]


def scene_record(frame, sensor: str, grow: bool = False, split_long: bool = False, adaptive: bool = False) -> dict:
    from narr_scenes import camera
    from lidar_lead import load_pc

    cam = camera(frame)
    xyz = load_pc(os.path.join(sensor, frame["lidar_path"]))
    cl = clusters(xyz, split_long, adaptive)
    rects, objs = [], []
    for i, c in enumerate(cl):
        big = max(c["box"][3], c["box"][4]) >= BIG
        r = nm.rect_of_box(full_size(c["box"]) if (grow and big) else c["box"], cam["rot"], cam["trans"], cam["K"])
        if r is None:
            continue
        rects.append(r)
        x, y = c["box"][0], c["box"][1]
        if not (X_RANGE[0] < x < X_RANGE[1]):
            continue
        objs.append({"track": f"lidar{i}", "name": "vehicle-sized" if max(c["box"][3], c["box"][4]) >= BIG else "small",
                     "x": round(x, 2), "y": round(y, 2), "speed": None, "accel": None, "lead": False, "rect": r,
                     "size": [round(c["box"][3], 2), round(c["box"][4], 2), round(c["box"][5], 2)], "points": c["n"]})
    ahead = [o for o in objs if o["name"] == "vehicle-sized" and 0.0 < o["x"] < LEAD_X and abs(o["y"]) < LANE_Y]
    if ahead:
        min(ahead, key=lambda o: o["x"])["lead"] = True
    # amended (N4, before the masking run): clusters within NEAR_Y of our lane centre first, nearest first, so roadside
    # clutter does not crowd out what is on or beside the road
    objs.sort(key=lambda o: (abs(o["y"]) >= NEAR_Y, math.hypot(o["x"], o["y"])))
    objs = objs[:MAX_OBJECTS]
    for o in objs:
        o["ctrl"] = nm.control_rect(o["rect"], rects)
    ego = frame["ego_dynamic_state"]
    return {"ego_speed": round(float(np.hypot(ego[0], ego[1])), 2), "objects": objs, "clusters": len(cl),
            "lead_visible": any(o["lead"] for o in objs)}


def truth_users(frame) -> list:
    """The recordings' road users at t = 0 (evaluation only)."""
    boxes = np.asarray(frame["anns"]["gt_boxes"], dtype=float)
    return [{"name": n, "x": round(float(b[0]), 2), "y": round(float(b[1]), 2), "length": round(float(b[3]), 2),
             "width": round(float(b[4]), 2), "track": t}
            for b, n, t in zip(boxes, frame["anns"]["gt_names"], frame["anns"]["track_tokens"])
            if n in ("vehicle", "pedestrian", "bicycle") and X_RANGE[0] < b[0] < X_RANGE[1]]


def _log_job(job):
    log, toks, logs, sensor, grow, split_long, adaptive = job
    frames = pickle.load(open(os.path.join(logs, f"{log}.pkl"), "rb"))
    idx = {f["token"]: n for n, f in enumerate(frames)}
    out = {}
    for t in toks:
        f = frames[idx[t]]
        rec = scene_record(f, sensor, grow, split_long, adaptive)
        rec["truth_users"] = truth_users(f)
        rec["log"] = log
        out[t] = rec
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--filter", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--sensor", required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--full-size", action="store_true", help="N4b: mask vehicle-sized clusters as whole cars")
    p.add_argument("--split-long", action="store_true", help="N4c: cut clusters over 15 m into pieces of at most 6 m")
    p.add_argument("--adaptive-points", action="store_true", help="N4c: fewer points needed far away")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from lidar_lead import scenes_by_log

    t0 = time.time()
    by_log = scenes_by_log(None, a.logs, a.filter)
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_log_job, [(log, toks, a.logs, a.sensor, a.full_size, a.split_long, a.adaptive_points) for log, toks in sorted(by_log.items())]):
            out.update(part)
    n_obj = [len(r["objects"]) for r in out.values()]
    settings = {"filter": os.path.abspath(a.filter), "scenes": len(out), "objects": int(sum(n_obj)),
                "objects_per_scene_mean": round(float(np.mean(n_obj)), 2) if n_obj else 0,
                "vehicle_sized": sum(1 for r in out.values() for o in r["objects"] if o["name"] == "vehicle-sized"),
                "lead_visible": sum(1 for r in out.values() if r["lead_visible"]),
                "controls_missing": sum(1 for r in out.values() for o in r["objects"] if o["ctrl"] is None),
                "seconds": round(time.time() - t0, 1), "full_size": a.full_size, "split_long": a.split_long, "adaptive_points": a.adaptive_points,
                "rules": "pilot_sft/heads/narr_lidar_objects.py (NARRATION_PLAN N4, N4b with --full-size)"}
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": settings, "scenes": out}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
