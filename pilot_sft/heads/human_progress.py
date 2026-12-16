"""NAVSIM v1.1 sub-scores of the recorded human path on every training row of a view (v1-hard by default), plus the same
path driven faster (arc length scaled), plus constant velocity. Answers two questions:
- how is the training data distributed over the ego-progress sub-score;
- how often does a faster version of the human path stay safe and score higher (headroom for progress).

Each candidate is scored alone next to NAVSIM's PDM-Closed reference, exactly as run_pdm_score.py does.
Read-only on the caches and the view. Output: one JSON line per scene.

    python human_progress.py --view <train.jsonl> --cache <dir>,<dir>,<dir> --out <file> --workers 120 [--limit N]
"""
import argparse
import json
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from pilot_sft.heads import pdm_server as P

SCALES = (1.0, 1.05, 1.1, 1.2)
KEYS = {"no_at_fault_collisions": "nc", "drivable_area_compliance": "dac", "ego_progress": "ep",
        "time_to_collision_within_bound": "ttc", "comfort": "c", "score": "pdms"}


def faster(xy, yaw, k):
    """The same path geometry with every distance along it multiplied by k (past the end: straight on)."""
    p = np.vstack([[0.0, 0.0], xy])
    h = np.unwrap(np.concatenate([[0.0], yaw]))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 1e-3:
        return xy, yaw
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    sk, pk, hk = s[keep], p[keep], h[keep]
    t = s[1:] * k
    x, y, a = np.interp(t, sk, pk[:, 0]), np.interp(t, sk, pk[:, 1]), np.interp(t, sk, hk)
    over = np.clip(t - sk[-1], 0, None)
    return np.stack([x + over * np.cos(hk[-1]), y + over * np.sin(hk[-1])], 1), a


def score(mc, xy, yaw):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    poses = np.concatenate([xy, np.asarray(yaw)[:, None]], 1).astype(np.float32)
    traj = Trajectory(poses, TrajectorySampling(time_horizon=4, interval_length=0.5))
    r = asdict(pdm_score(metric_cache=mc, model_trajectory=traj, future_sampling=P._W["sim"].proposal_sampling,
                         simulator=P._W["sim"], scorer=P._W["scorer"]))
    d = {v: round(float(r[k]), 5) for k, v in KEYS.items()}
    raw = P._W["scorer"]._progress_raw
    d["ref_m"], d["m"] = round(float(raw[0]), 2), round(float(raw[1]), 2)
    return d


def work(row):
    tok, log, xy, yaw, speed, cmd = row
    out = {"token": tok, "log": log, "speed": speed, "command": cmd}
    if tok not in P._W["paths"]:
        return {**out, "missing": 1}
    try:
        mc = P.metric_cache(tok)
        xy, yaw = np.asarray(xy, float), np.asarray(yaw, float)
        for k in SCALES:
            out[f"h{k}"] = score(mc, *faster(xy, yaw, k)) if k != 1.0 else score(mc, xy, yaw)
        t = np.arange(1, 9) * 0.5
        out["cv"] = score(mc, np.stack([speed * t, 0 * t], 1), 0 * t)
        P._W["caches"].clear()
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)[:200]
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--view", required=True)
    a.add_argument("--cache", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--limit", type=int, default=0)
    a = a.parse_args()
    rows = []
    with open(a.view, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            _, log, tok = r["id"].split("/")
            rows.append((tok, log, r["target_xy"], r["target_yaw"], r["meta"]["speed"], r["meta"]["command"]))
            if a.limit and len(rows) >= a.limit:
                break
    t0 = time.time()
    n = miss = err = 0
    with Pool(a.workers, initializer=P.init_worker, initargs=(a.cache,)) as pool, open(a.out, "w") as f:
        for r in pool.imap_unordered(work, rows, chunksize=16):
            f.write(json.dumps(r) + "\n")
            n, miss, err = n + 1, miss + ("missing" in r), err + ("error" in r)
            if n % 10000 == 0:
                print(n, "missing", miss, "errors", err, f"{time.time() - t0:.0f}s", flush=True)
    print("done", n, "missing", miss, "errors", err, f"{time.time() - t0:.0f}s")
