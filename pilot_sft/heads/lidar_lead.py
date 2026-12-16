"""docs/archive/CONTEXT_PLAN.md section 5, iteration 11: the car ahead's motion from the lidar a NAVSIM agent receives (CPU).

    python pilot_sft/heads/lidar_lead.py files --inputs <navtest_inputs.json> --logs <navsim_logs/test> --out <files.txt>
    python pilot_sft/heads/lidar_lead.py track --inputs <navtest_inputs.json> --logs <navsim_logs/test> \\
        --sensor <sensor_blobs/test> --paths <folder with shard_000_of_001.jsonl> --out <dir> [--workers 64]
    python pilot_sft/heads/lidar_lead.py accuracy --tracks <dir>/tracks.json --oracle <leads_oracle_corridor.json> \\
        --paths <same folder> --out <json>

``files`` lists the merged point clouds of each scene's four history frames (-1.5 to 0 s; for a selective extraction).
``track`` follows the first obstacle along the plan's path, with no learning and the settings registered in
CONTEXT_PLAN (``S`` below). The points of the four frames are moved into the current ego frame with the ego poses a
NAVSIM agent receives (x, y, heading) and projected onto the plan's path, extended as the guard extends it. Kept points
lie within ``half_width`` of the path, ``s_min`` to ``s_max`` along it, and ``z_lo`` to ``z_hi`` above the local ground
(the ``ground_q`` percentile height within ``ground_band`` of the path, per ``ground_step`` stretch). In each frame the
obstacle's rear is the smallest distance with at least ``cluster_n`` kept points within the next ``cluster_m``. Its
speed comes from the current frame and the one 0.5 s earlier (kept if within ``v_lo``..``v_hi``); the frame 1.0 s earlier
joins if within ``join_m`` of that line, the one 1.5 s earlier if within ``join_m`` of the quadratic through the first
three; with all four, speed and braking at t = 0 come from the least-squares quadratic, otherwise the line's slope. It writes
``leads_lidar.json`` (the guard's ``--leads``: a vehicle ``half_length`` beyond the rear on the path, ``length`` long) and
``tracks.json`` (each frame's rear, the frames that joined, speed and braking). ``accuracy`` compares the tracks with
the recordings' corridor lead (iteration 9's control) where both see one.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import lead_guard as lg  # noqa: E402
import postprocess as pp  # noqa: E402

S = {"half_width": 1.3, "s_min": 4.3, "s_max": 60.0, "z_lo": 0.4, "z_hi": 2.5, "ground_band": 4.0,
     "ground_step": 5.0, "ground_q": 10.0, "cluster_m": 1.0, "cluster_n": 8, "v_lo": -1.0, "v_hi": 35.0,
     "join_m": 0.75, "half_length": 2.25, "length": 4.5,
     "h_floor": 99.0, "n_min": 0}  # iteration 14: skip clusters that do not reach down to h_floor or have < n_min points
TIMES = (0.0, -0.5, -1.0, -1.5)


def path_of(waypoints):
    pts = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints]
    ext = lg.extended(pts, pp._arc(pts))
    return np.asarray(ext, dtype=np.float64), np.asarray(pp._arc(ext), dtype=np.float64)


def project_many(P: np.ndarray, cum: np.ndarray, xy: np.ndarray, signed: bool = False):
    """Arc length along and distance from the polyline ``P`` of each point ``xy`` [n, 2] (``signed``: + to the left)."""
    best_d = np.full(len(xy), np.inf)
    best_s = np.zeros(len(xy))
    side = np.ones(len(xy))
    for j in range(1, len(P)):
        a, ab = P[j - 1], P[j] - P[j - 1]
        L2 = float(ab @ ab)
        u = np.zeros(len(xy)) if L2 <= 1e-12 else np.clip(((xy - a) @ ab) / L2, 0.0, 1.0)
        rel = xy - (a + u[:, None] * ab)
        d = np.hypot(*rel.T)
        better = d < best_d
        best_d[better], best_s[better] = d[better], cum[j - 1] + u[better] * math.sqrt(L2)
        if signed:
            side[better] = np.where(ab[0] * rel[better, 1] - ab[1] * rel[better, 0] >= 0.0, 1.0, -1.0)
    return (best_s, best_d * side) if signed else (best_s, best_d)


def to_current(xyz: np.ndarray, pose) -> np.ndarray:
    """Points [n, 3] of a frame whose ego pose in the current ego frame is (x, y, heading), in the current frame."""
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    out = xyz.copy()
    out[:, 0] = x + c * xyz[:, 0] - s * xyz[:, 1]
    out[:, 1] = y + s * xyz[:, 0] + c * xyz[:, 1]
    return out


def obstacle_rear(xyz: np.ndarray, P: np.ndarray, cum: np.ndarray, st: dict = S):
    """The rear (distance along the path) of the first obstacle in the corridor, or None; ``xyz`` in the current frame."""
    ob = obstacle(xyz, P, cum, st)
    return None if ob is None else ob["rear"]


def obstacle(xyz: np.ndarray, P: np.ndarray, cum: np.ndarray, st: dict = S):
    """The first obstacle in the corridor: its rear along the path and, for analysis, the kept points within
    ``cluster_m`` of the rear (centroid x, y; signed lateral offsets from the path, + left; heights above the ground)."""
    near = np.hypot(xyz[:, 0], xyz[:, 1]) < st["s_max"] + 15.0
    xyz = xyz[near]
    if not len(xyz):
        return None
    s, sd = project_many(P, cum, xyz[:, :2], signed=True)
    d = np.abs(sd)
    band = (d <= st["ground_band"]) & (s <= st["s_max"] + st["ground_step"])
    if not band.any():
        return None
    nb = int(st["s_max"] // st["ground_step"]) + 2
    bins = np.minimum((s / st["ground_step"]).astype(int), nb - 1)
    ground = np.full(nb, np.nan)
    for b in range(nb):
        zb = xyz[band & (bins == b), 2]
        if len(zb) >= 10:
            ground[b] = np.percentile(zb, st["ground_q"])
    if np.isnan(ground).all():
        ground[:] = np.percentile(xyz[band, 2], st["ground_q"])
    else:  # a stretch without enough points takes the nearest stretch's ground
        ok = np.nonzero(~np.isnan(ground))[0]
        for b in np.nonzero(np.isnan(ground))[0]:
            ground[b] = ground[ok[np.argmin(np.abs(ok - b))]]
    h = xyz[:, 2] - ground[bins]
    keep = (d <= st["half_width"]) & (s >= st["s_min"]) & (s <= st["s_max"]) & (h >= st["z_lo"]) & (h <= st["z_hi"])
    ks = np.sort(s[keep])
    if len(ks) < st["cluster_n"]:
        return None
    count = np.searchsorted(ks, ks + st["cluster_m"], side="right") - np.arange(len(ks))
    first = np.nonzero(count >= st["cluster_n"])[0]
    skipped = 0
    for i in first:
        rear = float(ks[i])
        if skipped and rear <= last + st["cluster_m"]:
            continue  # still inside the cluster just skipped
        c = keep & (s >= rear) & (s <= rear + st["cluster_m"])
        ob = {"rear": rear, "n": int(c.sum()), "x": float(xyz[c, 0].mean()), "y": float(xyz[c, 1].mean()),
              "d_min": float(sd[c].min()), "d_max": float(sd[c].max()), "h_min": float(h[c].min()),
              "h_max": float(h[c].max()), "skipped": skipped}
        if ob["h_min"] <= st["h_floor"] and ob["n"] >= st["n_min"]:
            return ob
        skipped, last = skipped + 1, rear
    return None


def track(rears, st: dict = S):
    """Rears at TIMES (current first; None where none) -> {speed, accel, joined} or None (no lead)."""
    if rears[0] is None or rears[1] is None:
        return None
    v = (rears[0] - rears[1]) / 0.5
    if not st["v_lo"] <= v <= st["v_hi"]:
        return None
    t, s = [TIMES[0], TIMES[1]], [rears[0], rears[1]]
    for k in (2, 3):  # amended 09:57: the 1.5 s frame is checked against the quadratic through the first three
        if rears[k] is None:
            break
        pred = np.polyval(np.polyfit(t, s, len(t) - 1), TIMES[k])
        if abs(rears[k] - pred) > st["join_m"]:
            break
        t.append(TIMES[k])
        s.append(rears[k])
    if len(t) == 4:  # speed and braking at t = 0 from the least-squares quadratic
        c2, c1, _ = np.polyfit(t, s, 2)
        return {"speed": float(c1), "accel": float(2.0 * c2), "joined": 4}
    return {"speed": float(np.polyfit(t, s, 1)[0]), "accel": None, "joined": len(t)}


def load_pc(path: str) -> np.ndarray:
    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

    with open(path, "rb") as f:
        pc = LidarPointCloud.from_buffer(io.BytesIO(f.read()), "pcd").points
    return np.ascontiguousarray(pc[:3].T, dtype=np.float64)


def scenes_by_log(inputs: str, logs: str, scene_filter: str = None):
    """{log: [scene tokens]} from navtest-format inputs, or from a NAVSIM scene filter yaml (its logs and tokens)."""
    by_log = defaultdict(list)
    if scene_filter:
        import yaml

        sf = yaml.safe_load(open(scene_filter, encoding="utf-8"))
        want = set(sf["tokens"])
        for log in sf["log_names"]:
            for f in pickle.load(open(os.path.join(logs, f"{log}.pkl"), "rb")):
                if f["token"] in want:
                    by_log[log].append(f["token"])
        return by_log
    for r in json.load(open(inputs, encoding="utf-8")):
        by_log[r["navsim"]["log_name"]].append(r["id"])
    return by_log


def settings(overrides) -> dict:
    """``S`` with ``key=value`` overrides (iteration 13's grid)."""
    st = dict(S)
    for kv in overrides or []:
        k, v = kv.split("=", 1)
        if k not in st:
            raise SystemExit(f"unknown setting {k}")
        st[k] = type(st[k])(float(v)) if isinstance(st[k], int) else float(v)
    return st


def history(frames, i: int):
    """The frames at TIMES (current first; None where the log has none 0.5 s apart) and their poses in frame i."""
    from navsim_tools import raw_frames

    out = []
    for k in range(4):
        j = i - k
        ok = j >= 0 and abs((frames[i]["timestamp"] - frames[j]["timestamp"]) / 1e6 - 0.5 * k) < 0.1
        out.append(j if ok else None)
    have = [j for j in out if j is not None]
    window = [frames[j] for j in sorted(have)]
    poses = raw_frames.ego_history_local(window, len(window) - 1, navsim_yaw=True)
    pose_of = {j: poses[n] for n, j in enumerate(sorted(have))}
    return [(j, pose_of[j] if j is not None else None) for j in out]


def cmd_files(a) -> None:
    by_log = scenes_by_log(a.inputs, a.logs, a.filter)
    files = set()
    for log, toks in by_log.items():
        frames = pickle.load(open(os.path.join(a.logs, f"{log}.pkl"), "rb"))
        idx = {f["token"]: n for n, f in enumerate(frames)}
        for t in toks:
            for j, _ in history(frames, idx[t]):
                if j is not None:
                    files.add(frames[j]["lidar_path"])
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(files)) + "\n")
    print(json.dumps({"logs": len(by_log), "scenes": sum(map(len, by_log.values())), "files": len(files)}))


def _track_log(job):
    log, toks, logs, sensor, plans, st = job
    frames = pickle.load(open(os.path.join(logs, f"{log}.pkl"), "rb"))
    idx = {f["token"]: n for n, f in enumerate(frames)}
    cache, out = {}, {}
    for t in toks:
        P, cum = path_of(plans[t])
        rears, now = [], None
        for k, (j, pose) in enumerate(history(frames, idx[t])):
            if j is None:
                rears.append(None)
                continue
            if j not in cache:
                cache[j] = load_pc(os.path.join(sensor, frames[j]["lidar_path"]))
            ob = obstacle(to_current(cache[j], pose), P, cum, st)
            rears.append(None if ob is None else ob["rear"])
            if k == 0 and ob is not None:
                now = {key: (round(v, 3) if isinstance(v, float) else v) for key, v in ob.items()}
        out[t] = {"rears": [None if r is None else round(r, 3) for r in rears], "track": track(rears, st), "obstacle_now": now}
    return out


def cmd_track(a) -> None:
    t0 = time.time()
    by_log = scenes_by_log(a.inputs, a.logs, a.filter)
    st = settings(a.set)
    plans = {}
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                plans[r["token"]] = r["waypoints"]
    jobs = [(log, toks, a.logs, a.sensor, {t: plans[t] for t in toks}, st) for log, toks in sorted(by_log.items())]
    tracks = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_track_log, jobs):
            tracks.update(part)
    leads = {}
    for t, r in tracks.items():
        tr = r["track"]
        if tr is None:
            leads[t] = []
            continue
        P, cum = path_of(plans[t])
        x, y = pp._at(P.tolist(), cum.tolist(), r["rears"][0] + st["half_length"])
        leads[t] = [[round(x, 3), round(y, 3), st["length"], round(max(0.0, tr["speed"]), 3),
                     None if tr["accel"] is None else round(tr["accel"], 3)]]
    os.makedirs(a.out, exist_ok=True)
    info = {"what": "lidar tracker (CONTEXT_PLAN section 5, iterations 11-13)", "S": st, "paths": os.path.abspath(a.paths)}
    with open(os.path.join(a.out, "tracks.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": info, "scenes": tracks}, f)
    with open(os.path.join(a.out, "leads_lidar.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": info, "scenes": leads}, f)
    joined = [r["track"]["joined"] for r in tracks.values() if r["track"]]
    print(json.dumps({"scenes": len(tracks), "obstacle_now": sum(r["rears"][0] is not None for r in tracks.values()),
                      "tracked": len(joined), "joined_4": joined.count(4), "joined_3": joined.count(3),
                      "joined_2": joined.count(2), "seconds": round(time.time() - t0, 1)}))


def cmd_accuracy(a) -> None:
    tracks = json.load(open(a.tracks, encoding="utf-8"))["scenes"]
    oracle = json.load(open(a.oracle, encoding="utf-8"))["scenes"]
    plans = {}
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                plans[r["token"]] = r["waypoints"]
    rows, says, has = [], 0, 0
    for t, r in tracks.items():
        P, cum = path_of(plans[t])
        lead = lg.lead_of(P[:-1].tolist(), cum[:-1].tolist(), oracle.get(t, []))  # the guard's own pick
        tr = r["track"]
        says += tr is not None
        has += lead is not None
        if tr is None or lead is None:
            continue
        s0, length, v, acc = lead
        rows.append((r["rears"][0] - (s0 - length / 2.0), tr["speed"] - v,
                     None if (tr["accel"] is None or acc is None) else tr["accel"] - acc, v))
    e = np.array([[r[0], r[1]] for r in rows])
    ea = np.array([r[2] for r in rows if r[2] is not None])
    out = {"scenes": len(tracks), "lidar_lead": says, "recordings_lead_on_path": has, "both": len(rows),
           "rear_distance_error_m": {"median": round(float(np.median(e[:, 0])), 2),
                                     "mean_abs": round(float(np.mean(np.abs(e[:, 0]))), 2),
                                     "p90_abs": round(float(np.percentile(np.abs(e[:, 0]), 90)), 2)},
           "speed_error_mps": {"median": round(float(np.median(e[:, 1])), 2),
                               "mean_abs": round(float(np.mean(np.abs(e[:, 1]))), 2),
                               "p90_abs": round(float(np.percentile(np.abs(e[:, 1]), 90)), 2)},
           "accel_error_mps2": None if not len(ea) else {"n": int(len(ea)), "median": round(float(np.median(ea)), 2),
                                                         "mean_abs": round(float(np.mean(np.abs(ea))), 2)},
           "speed_error_moving_leads_mps": round(float(np.mean([abs(r[1]) for r in rows if r[3] > 1.0] or [np.nan])), 2)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def box_class(boxes, names, x: float, y: float, margin: float = 0.75) -> str:
    """The class of the annotated box nearest to (x, y) whose footprint grown by ``margin`` holds it, else ``none``.
    Boxes are OpenScene's [x, y, z, length, width, height, yaw] in the ego frame."""
    best = None
    for b, n in zip(boxes, names):
        dx, dy = x - b[0], y - b[1]
        c, s = math.cos(b[6]), math.sin(b[6])
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        d = math.hypot(max(abs(lx) - b[3] / 2.0, 0.0), max(abs(ly) - b[4] / 2.0, 0.0))
        if d <= margin and (best is None or d < best[0]):
            best = (d, n)
    return best[1] if best else "none"


def cmd_explain(a) -> None:
    """Dev analysis (iteration 14): what the guard's capped obstacles are (annotated class at the tracked rear) and
    what each class does to PDMS, progress and collisions against the unguarded paths."""
    sys.path.insert(0, HERE)
    import navtest_summary as ns

    tracks = json.load(open(a.tracks, encoding="utf-8"))["scenes"]
    by_log = scenes_by_log(a.inputs, a.logs, a.filter)
    read = lambda d: {json.loads(l)["token"]: json.loads(l)["waypoints"]
                      for l in open(os.path.join(d, "shard_000_of_001.jsonl"), encoding="utf-8") if l.strip()}
    base, guarded = read(a.paths), read(a.guarded)
    t0, t1 = ns.load(a.exp, a.score_default, a.split), ns.load(a.exp, a.score_guard, a.split)
    rows = []
    for log, toks in by_log.items():
        frames = pickle.load(open(os.path.join(a.logs, f"{log}.pkl"), "rb"))
        idx = {f["token"]: n for n, f in enumerate(frames)}
        for t in toks:
            r = tracks.get(t)
            if not r or not r["track"] or t not in t0 or t not in t1:
                continue
            capped = any(abs(p[0] - q[0]) + abs(p[1] - q[1]) > 1e-3 for p, q in zip(base[t], guarded[t]))
            ob = r.get("obstacle_now")
            if ob:
                x, y = ob["x"], ob["y"]
            else:
                P, cum = path_of(base[t])
                x, y = pp._at(P.tolist(), cum.tolist(), r["rears"][0] + 0.3)
            ann = frames[idx[t]]["anns"]
            cls = box_class(ann["gt_boxes"], ann["gt_names"], x, y)
            f = lambda tab, k: float(tab[t][k])
            rows.append({"token": t, "class": cls, "capped": capped, "speed": r["track"]["speed"], "obstacle": ob,
                         "ego_speed": float(np.hypot(*frames[idx[t]]["ego_dynamic_state"][:2])),
                         "d_score": f(t1, "score") - f(t0, "score"), "d_ep": f(t1, "ego_progress") - f(t0, "ego_progress"),
                         "coll0": f(t0, "no_at_fault_collisions") == 0, "coll1": f(t1, "no_at_fault_collisions") == 0})
    n_all = len(t0)
    out = {"scenes_scored": n_all, "tracked": len(rows), "by_class": {}}
    for cls in sorted({r["class"] for r in rows}):
        rs = [r for r in rows if r["class"] == cls]
        cp = [r for r in rs if r["capped"]]
        out["by_class"][cls] = {
            "tracked": len(rs), "capped": len(cp), "stopped_or_slow_lt_1mps": sum(r["speed"] < 1.0 for r in cp),
            "pdms_contribution": round(100 * sum(r["d_score"] for r in cp) / n_all, 3),
            "mean_d_pdms_when_capped": round(100 * float(np.mean([r["d_score"] for r in cp])), 2) if cp else None,
            "mean_d_progress_when_capped": round(100 * float(np.mean([r["d_ep"] for r in cp])), 2) if cp else None,
            "collisions_removed": sum(r["coll0"] and not r["coll1"] for r in rs),
            "collisions_added": sum(r["coll1"] and not r["coll0"] for r in rs)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({**out, "rows": rows}, f, indent=1)
    print(json.dumps(out, indent=1))


GATE_M, CONS_M, STATIC_M, MOVING_MPS = 8.0, 1.0, 0.75, 1.0
CAR_L, CAR_W, MIN_SIZE = 4.5, 1.9, 0.5


def track_clusters(frames_clusters, moving_only: bool = False) -> list:
    """Iteration 17: road users for the overlap guard from clusters of the current frame and the two earlier ones,
    all in the current ego frame (lists of dicts with x, y, L, W, big): [x, y, length, width, vx, vy, name] rows."""
    c0 = frames_clusters[0]
    c1 = frames_clusters[1] if len(frames_clusters) > 1 and frames_clusters[1] is not None else []
    c2 = frames_clusters[2] if len(frames_clusters) > 2 and frames_clusters[2] is not None else []
    out = []
    for a in c0:
        best = None
        for b in c1:
            if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > GATE_M:
                continue
            px, py = 2 * b["x"] - a["x"], 2 * b["y"] - a["y"]  # constant velocity, 1.0 s back
            near = [c for c in c2 if math.hypot(px - c["x"], py - c["y"]) <= CONS_M]
            if not near:
                continue
            c = min(near, key=lambda q: math.hypot(px - q["x"], py - q["y"]))
            e = math.hypot(px - c["x"], py - c["y"])
            if best is None or e < best[0]:
                best = (e, b, c)
        if best is not None:
            _, b, c = best
            t = np.array([0.0, -0.5, -1.0])
            vx = float(np.polyfit(t, [a["x"], b["x"], c["x"]], 1)[0])
            vy = float(np.polyfit(t, [a["y"], b["y"], c["y"]], 1)[0])
        elif any(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= STATIC_M for b in c1):
            vx = vy = 0.0
        else:
            continue  # velocity unknown
        if math.hypot(vx, vy) < MOVING_MPS:
            vx = vy = 0.0
            if moving_only:
                continue
        if a["big"] and (vx or vy):
            length, width = max(CAR_L, a["L"], a["W"]), CAR_W
        else:
            length, width = max(MIN_SIZE, a["L"]), max(MIN_SIZE, a["W"])
        out.append([round(a["x"], 2), round(a["y"], 2), round(length, 2), round(width, 2), round(vx, 2), round(vy, 2),
                    "vehicle" if a["big"] else "pedestrian"])
    return out


V2 = {"gate_m": 8.0, "size_m": 1.5, "cons_m": 0.5, "mover_mps": 1.5, "person_max_m": 1.2, "person_min_h": 1.0,
      "need_fourth": 1}


def track_clusters_v2(frames_clusters, st: dict = V2) -> list:
    """Iteration 18: movers only, from clusters of the current frame and up to three earlier ones (current first, in the
    current ego frame; dicts with x, y, L, W, H, big). Chains through the three most recent frames, size-compatible,
    each step within ``cons_m`` of constant velocity, the fourth frame agreeing when it exists; one-to-one, greedily by
    residual. Movers: at least ``mover_mps``; a small cluster only if person-shaped."""
    fc = list(frames_clusters) + [None] * (4 - len(frames_clusters))
    c0, c1, c2, c3 = ([] if f is None else f for f in fc[:4])
    has3 = fc[3] is not None and bool(st.get("need_fourth", 1))
    ok = lambda a, b: (a["big"] == b["big"] and abs(a["L"] - b["L"]) <= st["size_m"] and abs(a["W"] - b["W"]) <= st["size_m"]
                       and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) <= st["gate_m"])
    t3 = np.array([0.0, -0.5, -1.0])
    cands = []
    for ia, a in enumerate(c0):
        for ib, b in enumerate(c1):
            if not ok(a, b):
                continue
            px, py = 2 * b["x"] - a["x"], 2 * b["y"] - a["y"]
            for ic, c in enumerate(c2):
                if not ok(b, c):
                    continue
                e = math.hypot(px - c["x"], py - c["y"])
                if e > st["cons_m"]:
                    continue
                if has3:
                    fx, fy = np.polyfit(t3, [a["x"], b["x"], c["x"]], 1), np.polyfit(t3, [a["y"], b["y"], c["y"]], 1)
                    qx, qy = fx[1] - 1.5 * fx[0], fy[1] - 1.5 * fy[0]
                    if not any(ok(c, d) and math.hypot(qx - d["x"], qy - d["y"]) <= st["cons_m"] for d in c3):
                        continue
                cands.append((e, ia, ib, ic))
    cands.sort()
    used = (set(), set(), set())
    out = []
    for e, ia, ib, ic in cands:
        if ia in used[0] or ib in used[1] or ic in used[2]:
            continue
        used[0].add(ia), used[1].add(ib), used[2].add(ic)
        a, b, c = c0[ia], c1[ib], c2[ic]
        vx = float(np.polyfit(t3, [a["x"], b["x"], c["x"]], 1)[0])
        vy = float(np.polyfit(t3, [a["y"], b["y"], c["y"]], 1)[0])
        if math.hypot(vx, vy) < st["mover_mps"]:
            continue
        if not a["big"] and not (a["L"] <= st["person_max_m"] and a["W"] <= st["person_max_m"] and a.get("H", 0.0) >= st["person_min_h"]):
            continue
        if a["big"]:
            length, width = max(CAR_L, a["L"], a["W"]), CAR_W
        else:
            length, width = max(MIN_SIZE, a["L"]), max(MIN_SIZE, a["W"])
        out.append([round(a["x"], 2), round(a["y"], 2), round(length, 2), round(width, 2), round(vx, 2), round(vy, 2),
                    "vehicle" if a["big"] else "pedestrian"])
    return out


FEATURES = ("x", "y", "abs_y", "dist", "L", "W", "H", "n", "big", "speed", "resid", "step_ab", "dL_ab", "dW_ab",
            "dL_bc", "dW_bc", "n_b", "n_c")


def mover_candidates(frames_clusters) -> list:
    """Iteration 20: iteration 17's association (moving clusters only), with each candidate's features for the filter:
    [(features list in FEATURES order, user row)]."""
    c0 = frames_clusters[0]
    c1 = frames_clusters[1] if len(frames_clusters) > 1 and frames_clusters[1] is not None else []
    c2 = frames_clusters[2] if len(frames_clusters) > 2 and frames_clusters[2] is not None else []
    out = []
    t3 = np.array([0.0, -0.5, -1.0])
    for a in c0:
        best = None
        for b in c1:
            if math.hypot(a["x"] - b["x"], a["y"] - b["y"]) > GATE_M:
                continue
            px, py = 2 * b["x"] - a["x"], 2 * b["y"] - a["y"]
            near = [c for c in c2 if math.hypot(px - c["x"], py - c["y"]) <= CONS_M]
            if not near:
                continue
            c = min(near, key=lambda q: math.hypot(px - q["x"], py - q["y"]))
            e = math.hypot(px - c["x"], py - c["y"])
            if best is None or e < best[0]:
                best = (e, b, c)
        if best is None:
            continue
        e, b, c = best
        vx = float(np.polyfit(t3, [a["x"], b["x"], c["x"]], 1)[0])
        vy = float(np.polyfit(t3, [a["y"], b["y"], c["y"]], 1)[0])
        sp = math.hypot(vx, vy)
        if sp < MOVING_MPS:
            continue
        if a["big"]:
            length, width = max(CAR_L, a["L"], a["W"]), CAR_W
        else:
            length, width = max(MIN_SIZE, a["L"]), max(MIN_SIZE, a["W"])
        row = [round(a["x"], 2), round(a["y"], 2), round(length, 2), round(width, 2), round(vx, 2), round(vy, 2),
               "vehicle" if a["big"] else "pedestrian"]
        f = [a["x"], a["y"], abs(a["y"]), math.hypot(a["x"], a["y"]), a["L"], a["W"], a.get("H", 0.0), a.get("n", 0),
             float(a["big"]), sp, e, math.hypot(a["x"] - b["x"], a["y"] - b["y"]), abs(a["L"] - b["L"]), abs(a["W"] - b["W"]),
             abs(b["L"] - c["L"]), abs(b["W"] - c["W"]), b.get("n", 0), c.get("n", 0)]
        out.append((f, row))
    return out


def _users_log(job):
    import narr_lidar_objects as lo

    log, toks, logs, sensor, moving_only, version, v2, mover_model = job
    model = None
    if mover_model:
        import joblib

        model = joblib.load(mover_model)
    frames = pickle.load(open(os.path.join(logs, f"{log}.pkl"), "rb"))
    idx = {f["token"]: n for n, f in enumerate(frames)}
    cache, out = {}, {}
    for t in toks:
        fc = []
        for k, (j, pose) in enumerate(history(frames, idx[t])[: (4 if version == 2 else 3)]):
            if j is None:
                fc.append(None)
                continue
            if j not in cache:
                cache[j] = lo.clusters(load_pc(os.path.join(sensor, frames[j]["lidar_path"])))
            cl = []
            for c in cache[j]:
                x, y = to_current(np.array([[c["box"][0], c["box"][1], 0.0]]), pose)[0, :2]
                cl.append({"x": float(x), "y": float(y), "L": c["box"][3], "W": c["box"][4], "H": c["box"][5],
                           "n": c["n"], "big": max(c["box"][3], c["box"][4]) >= lo.BIG})
            fc.append(cl)
        if not fc or fc[0] is None:
            out[t] = []
        else:
            if version == 3:  # iteration 20: candidates with features (no filter: data for training)
                out[t] = [[f, row] for f, row in mover_candidates(fc)]
            elif model is not None:  # iteration 20: the learned filter on iteration 17's movers
                cands = mover_candidates(fc)
                if cands:
                    pr = model["model"].predict_proba(np.array([f for f, _ in cands]))[:, 1]
                    out[t] = [row for (f, row), q in zip(cands, pr) if q >= model["threshold"]]
                else:
                    out[t] = []
            else:
                out[t] = track_clusters_v2(fc, v2) if version == 2 else track_clusters(fc, moving_only)
    return out


def cmd_users(a) -> None:
    t0 = time.time()
    by_log = scenes_by_log(a.inputs, a.logs, a.filter)
    v2 = dict(V2)
    for kv in a.v2 or []:
        k, v = kv.split("=", 1)
        if k not in v2:
            raise SystemExit(f"unknown v2 setting {k}")
        v2[k] = float(v)
    users = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_users_log, [(log, toks, a.logs, a.sensor, a.moving_only, a.tracker, v2, a.mover_model) for log, toks in sorted(by_log.items())]):
            users.update(part)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"settings": {"what": "lidar road users (iterations 17-18)", "tracker": a.tracker, "moving_only": a.moving_only,
                                "v2": v2 if a.tracker == 2 else None}, "scenes": users}, f)
    n = [len(v) for v in users.values()]
    print(json.dumps({"scenes": len(users), "users_per_scene": round(float(np.mean(n)), 2) if n else 0,
                      "moving": sum(1 for v in users.values() for u in v if a.tracker == 3 or u[4] or u[5]),
                      "seconds": round(time.time() - t0, 1)}))


def cmd_eval_users(a) -> None:
    """Dev measure (iteration 18): the lidar movers against the recordings' road users moving at 1 m/s or more."""
    lid = json.load(open(a.users, encoding="utf-8"))["scenes"]
    rec = json.load(open(a.truth, encoding="utf-8"))["scenes"]
    tp = fp = found = real = 0
    err = []
    for t, us in lid.items():
        rm = [r for r in rec.get(t, []) if math.hypot(r[4], r[5]) >= 1.0]
        real += len(rm)
        movers = [u for u in us if math.hypot(u[4], u[5]) >= 1.0]
        for u in movers:
            m = [r for r in rm if math.hypot(u[0] - r[0], u[1] - r[1]) <= 2.5]
            if m:
                tp += 1
                r = min(m, key=lambda r: math.hypot(u[0] - r[0], u[1] - r[1]))
                err.append(math.hypot(u[4] - r[4], u[5] - r[5]))
            else:
                fp += 1
        found += sum(1 for r in rm if any(math.hypot(u[0] - r[0], u[1] - r[1]) <= 2.5 for u in movers))
    err = np.array(err) if err else np.array([np.nan])
    out = {"movers": tp + fp, "precision_pct": round(100 * tp / max(tp + fp, 1), 1), "real_movers": real,
           "recall_pct": round(100 * found / max(real, 1), 1),
           "velocity_error_mps": {"median": round(float(np.nanmedian(err)), 2), "p90": round(float(np.nanpercentile(err, 90)), 2)}}
    print(json.dumps(out))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


def cmd_train_mover(a) -> None:
    """Iteration 20: label the candidates against the recordings' movers, train the filter on the training logs, pick the
    threshold for 80% precision on the validation logs."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    cand = json.load(open(a.users, encoding="utf-8"))["scenes"]
    rec = json.load(open(a.truth, encoding="utf-8"))["scenes"]
    val_logs = set(json.load(open(a.val_logs, encoding="utf-8")))
    log_of = json.load(open(a.log_map, encoding="utf-8"))
    X, y, val = [], [], []
    for t, cs in cand.items():
        rm = [r for r in rec.get(t, []) if math.hypot(r[4], r[5]) >= 1.0]
        for f, row in cs:
            X.append(f)
            y.append(int(any(math.hypot(row[0] - r[0], row[1] - r[1]) <= 2.5 for r in rm)))
            val.append(log_of.get(t) in val_logs)
    X, y, val = np.array(X, dtype=float), np.array(y), np.array(val)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=20).fit(X[~val], y[~val])
    pv = m.predict_proba(X[val])[:, 1]
    thr, best = 1.01, None
    for q in np.unique(np.round(pv, 3))[::-1]:
        sel = pv >= q
        prec = y[val][sel].mean() if sel.any() else 0.0
        if prec >= a.precision:
            thr, best = float(q), {"precision": round(float(prec), 3), "recall": round(float(sel[y[val] == 1].mean()), 3)}
    joblib.dump({"model": m, "threshold": thr, "features": FEATURES}, a.out)
    info = {"candidates": int(len(y)), "train": int((~val).sum()), "val": int(val.sum()), "positive_share": round(float(y.mean()), 3),
            "threshold": thr, "val_at_threshold": best, "target_precision": a.precision}
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("files", "track", "accuracy", "explain", "users", "eval_users", "train_mover"))
    p.add_argument("--tracker", type=int, default=1, choices=(1, 2, 3),
                   help="users: 1 = iteration 17, 2 = iteration 18, 3 = iteration 20's candidates with features (training data)")
    p.add_argument("--mover-model", default=None, help="users: iteration 20's filter (joblib) on iteration 17's movers")
    p.add_argument("--val-logs", default=None)
    p.add_argument("--log-map", default=None, help="train_mover: {token: log}")
    p.add_argument("--precision", type=float, default=0.8)
    p.add_argument("--v2", action="append", help="users: override a tracker-2 setting, key=value (repeatable)")
    p.add_argument("--users", help="eval_users: the lidar users file")
    p.add_argument("--truth", help="eval_users: the recordings' users (states --velocity)")
    p.add_argument("--moving-only", action="store_true", help="users: only clusters moving at 1 m/s or more")
    p.add_argument("--guarded", help="explain: the guard's output folder")
    p.add_argument("--exp", help="explain: $NAVSIM_EXP_ROOT")
    p.add_argument("--score-default", help="explain: score name of the unguarded paths")
    p.add_argument("--score-guard", help="explain: score name of the guarded paths")
    p.add_argument("--split", default="navdev_all")
    p.add_argument("--inputs")
    p.add_argument("--filter", help="instead of --inputs: a NAVSIM scene filter yaml (navdev_all)")
    p.add_argument("--set", action="append", help="override a tracker setting, key=value (repeatable)")
    p.add_argument("--logs")
    p.add_argument("--sensor")
    p.add_argument("--paths")
    p.add_argument("--tracks")
    p.add_argument("--oracle")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    {"files": cmd_files, "track": cmd_track, "accuracy": cmd_accuracy, "explain": cmd_explain, "users": cmd_users,
     "eval_users": cmd_eval_users, "train_mover": cmd_train_mover}[a.step](a)


if __name__ == "__main__":
    main()
