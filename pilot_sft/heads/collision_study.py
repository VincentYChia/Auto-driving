"""Collision study (the researcher, 2026-12-02: "I personally care most about the collision score"): for each scene where
a path has an at-fault collision, NAVSIM's own scorer is replayed and the collision is described: when it happens, the
collision type, what was hit (type, speed, where relative to the ego) and the ego's own speed. The logged human path is
replayed on the same scenes for comparison. Analysis only, on navdev or training scenes; never used on navtest.

    python pilot_sft/heads/collision_study.py --cache <metric cache> --paths <folder with shard_000_of_001.jsonl> \\
        --human <feature cache split with target_xy> --tokens <file of tokens> --out <json>

Runs in the navsim env (``PYTHONPATH`` = the repo), like ``pdm_server.py``.
"""
from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pdm_server  # noqa: E402


def wrap(a: float) -> float:
    """An angle in radians wrapped to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def describe(token: str, waypoints, mc_path: str, sim, scorer) -> dict:
    """Score one path as NAVSIM does (proposal 1 next to PDM-Closed) and describe its first at-fault collision."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    import navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer as ps
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from navsim_eval.predictions import poses_from_waypoints

    with lzma.open(mc_path, "rb") as f:
        mc = pickle.load(f)
    traj = Trajectory(poses_from_waypoints(np.asarray(waypoints, dtype=np.float64), 8),
                      TrajectorySampling(time_horizon=4, interval_length=0.5))
    r = pdm_score(metric_cache=mc, model_trajectory=traj, future_sampling=sim.proposal_sampling, simulator=sim,
                  scorer=scorer)
    out = {"token": token, "score": float(r.score), "no_at_fault_collisions": float(r.no_at_fault_collisions)}
    t = scorer._collision_time_idcs[1]
    if not np.isfinite(t):
        return out
    t = int(t)
    st = scorer._states[1, t]
    ego_speed = math.hypot(st[StateIndex.VELOCITY_X], st[StateIndex.VELOCITY_Y])
    hits = []
    inter = scorer._observation[t].query(scorer._ego_polygons[1:2, t], predicate="intersects")
    for _, gi in zip(inter[0], inter[1]):
        tok = scorer._observation[t].tokens[gi]
        if scorer._observation.red_light_token in tok:
            hits.append({"object": "red light"})
            continue
        obj = scorer._observation.unique_objects[tok]
        ctype = ps.get_collision_type(scorer._states[1, t], scorer._ego_polygons[1, t], obj, scorer._observation[t][tok])
        vel = getattr(obj, "velocity", None)
        c = scorer._observation[t][tok].centroid
        dx, dy = c.x - st[StateIndex.X], c.y - st[StateIndex.Y]
        h = st[StateIndex.HEADING]
        center = getattr(obj, "center", None)  # the object's pose where the observation first holds it
        rel = None if center is None else math.degrees(wrap(float(center.heading) - float(h)))
        hits.append({"object": obj.tracked_object_type.name, "collision_type": ctype.name, "token": tok,
                     "object_speed_mps": round(float(vel.magnitude()), 2) if vel is not None else None,
                     "rel_heading_deg": None if rel is None else round(rel, 1),
                     "ahead_m": round(dx * math.cos(h) + dy * math.sin(h), 2),
                     "left_m": round(-dx * math.sin(h) + dy * math.cos(h), 2)})
    out.update({"time_s": t * scorer.proposal_sampling.interval_length, "ego_speed_mps": round(ego_speed, 2),
                "ego_speed_start_mps": round(math.hypot(scorer._states[1, 0][StateIndex.VELOCITY_X],
                                                        scorer._states[1, 0][StateIndex.VELOCITY_Y]), 2),
                "hits": hits})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache", required=True)
    p.add_argument("--paths", required=True, help="a folder with shard_000_of_001.jsonl ({token, waypoints} rows)")
    p.add_argument("--human", default=None, help="a feature-cache split whose meta.jsonl has target_xy (the logged path)")
    p.add_argument("--tokens", required=True, help="a file of tokens to study")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sim, scorer = pdm_server.scoring_parts()
    paths_mc = pdm_server.merged_paths(a.cache)
    toks = [t for t in open(a.tokens, encoding="utf-8").read().split() if t]
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        preds = {r["token"]: r["waypoints"] for r in map(json.loads, f) if r["token"] in set(toks)}
    human = {}
    if a.human:
        with open(os.path.join(a.human, "meta.jsonl"), encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                t = m["id"].rsplit("/", 1)[-1]
                if t in set(toks) and "target_xy" in m:
                    human[t] = m["target_xy"]
    rows = []
    for t in toks:
        row = {"model": describe(t, preds[t], str(paths_mc[t]), sim, scorer)}
        if t in human:
            row["human"] = describe(t, human[t], str(paths_mc[t]), sim, scorer)
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
