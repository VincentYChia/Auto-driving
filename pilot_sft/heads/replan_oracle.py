"""docs/archive/SAFETY_STUDY_PLAN.md §10: the stitched replay's machinery floor, with no model. At every re-query (k = 0.5 s)
the "plan" is the logged human future as the camera at t sees it (relative to the logged pose at t), optionally
time-scaled, anchored by ``replan_stitch.hybrid_anchor`` (or at the simulated pose, ``--anchor sim``). A perfect
machinery would score exactly the single human plan; the difference is the replay's own cost, measured per scene.

    python pilot_sft/heads/replan_oracle.py --tokens replan_k05_tokens.json --inputs navtest_inputs.json \\
        --logs <navsim_logs/test> --metric-cache <metric_cache_navtest_v1> --speeds 1.0,0.94 --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replan_stitch as R  # noqa: E402

_A: dict = {}


def _init(cache_dir, logs, speeds, anchor, loop="reference", k=0.5):
    import pdm_server as P
    P.init_worker(cache_dir)
    R._W["sim"], R._W["paths"] = P._W["sim"], P._W["paths"]
    _A.update(P=P, logs=logs, speeds=speeds, anchor=anchor, loop=loop, m=R.per_round(k), cache={})


def one(job):
    import postprocess
    from navsim_tools import geometry, raw_frames
    tk, log = job
    c = _A["cache"]
    if log not in c:
        c.clear()
        with open(os.path.join(_A["logs"], f"{log}.pkl"), "rb") as f:
            c[log] = pickle.load(f)
    fr = c[log]
    i = next(i for i, f in enumerate(fr) if f["token"] == tk)
    if i + 16 > len(fr):
        return tk, None
    g = np.stack([raw_frames.global_ego_pose(f, navsim_yaw=True) for f in fr[i:i + 16]])
    loc = geometry.absolute_to_relative(g[0], g)
    out = {}
    for sp in _A["speeds"]:
        single = postprocess.speed(loc[1:9, :2].tolist(), sp)
        if _A["loop"] == "drive":  # each plan driven causally for 0.5 s from the real simulated state
            ex, start, anchor = [], None, [0.0, 0.0, 0.0]
            for j in range(8):
                plan = postprocess.speed(R.to_frame(loc[j], loc[j + 1:j + 9])[:, :2].tolist(), sp)
                states, origin = R.drive_segment(tk, start, 0.5 * j, plan, anchor, 5)
                ex += states.tolist() if j == 0 else states.tolist()[1:]
                start = ex[-1]
                if j < 7:
                    qsim = R.exec_local(ex, origin)[-1, :3].tolist()
                    anchor = R.hybrid_anchor(loc[j + 1], qsim) if _A["anchor"] == "hybrid" else qsim
            st = R.exec_local(ex, origin)[5::5, :2].tolist()
            a, b = (_A["P"].score_item((tk, [w]))[0] for w in (single, st))
            out[f"{sp:g}"] = {"single": a, "stitched": b}
            continue
        m = _A["m"]
        plans, qs = [], [[0.0, 0.0, 0.0]]
        for j in range(8 // m):
            b = j * m  # log index of this query (0.5-s frames)
            plans.append(np.asarray(postprocess.speed(R.to_frame(loc[b], loc[b + 1:b + 9])[:, :2].tolist(), sp)))
            if j < 8 // m - 1:
                sq = R.simulate_local(tk, R.reference(plans, qs, m))[5 * m * (j + 1), :3].tolist()
                qs.append(R.hybrid_anchor(loc[b + m], sq) if _A["anchor"] == "hybrid" else sq)
        st = R.stitched(plans, qs, m).tolist()
        a, b = (_A["P"].score_item((tk, [w]))[0] for w in (single, st))
        out[f"{sp:g}"] = {"single": a, "stitched": b}
    return tk, out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tokens", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--metric-cache", required=True)
    p.add_argument("--speeds", default="1.0,0.94")
    p.add_argument("--anchor", choices=("hybrid", "sim"), default="hybrid")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--loop", choices=("drive", "reference"), default="reference")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--k", type=float, default=0.5, help="re-plan interval (reference loop)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.tokens, encoding="utf-8") as f:
        toks = json.load(f)
    with open(a.inputs, encoding="utf-8") as f:
        logs = {r["id"]: r["navsim"]["log_name"] for r in json.load(f)}
    toks = toks[:: max(1, len(toks) // a.limit)][: a.limit] if a.limit else toks
    jobs = sorted(((t, logs[t]) for t in toks), key=lambda x: (x[1], x[0]))
    speeds = [float(v) for v in a.speeds.split(",")]
    with Pool(a.workers, initializer=_init, initargs=(a.metric_cache, a.logs, speeds, a.anchor, a.loop, a.k)) as pool:
        res = dict(pool.imap(one, jobs, chunksize=16))
    res = {t: r for t, r in res.items() if r}
    summ = {}
    for sp in speeds:
        k = f"{sp:g}"
        m = lambda which, key: round(100 * float(np.mean([r[k][which][key] for r in res.values()])), 2)
        summ[k] = {w: {key: m(w, key) for key in ("score", "no_at_fault_collisions", "drivable_area_compliance",
                                                     "ego_progress", "time_to_collision_within_bound")}
                   for w in ("single", "stitched")}
        summ[k]["collision_scenes"] = {w: int(sum(r[k][w]["no_at_fault_collisions"] == 0 for r in res.values()))
                                       for w in ("single", "stitched")}
    out = {"scenes": len(res), "anchor": a.anchor, "loop": a.loop, "k": a.k, "summary": summ, "per_scene": res}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(json.dumps({"scenes": len(res), "anchor": a.anchor, "summary": summ}, indent=1))


if __name__ == "__main__":
    main()
