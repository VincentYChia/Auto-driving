"""NAVSIM v1.1 PDM scores for many candidate paths: the RL stage's reward (docs/archive/HEADS_PLAN.md phase 4).

Runs in the navsim env (Python 3.9; ``PYTHONPATH`` = the repo). Each candidate is scored exactly as NAVSIM's
``run_pdm_score.py`` scores a submission:
- alone, as proposal 1 next to the PDM-Closed reference (proposal 0). Scoring several candidates together would
  change the progress normalisation;
- with the simulator and scorer built from NAVSIM's own ``default_scoring_parameters.yaml``.

A scene's metric cache is loaded once per request, however many candidates it holds.

    python pilot_sft/heads/pdm_server.py serve --cache <metric cache>[,<another>...] --workers 12 --port 47411
    python pilot_sft/heads/pdm_server.py check --cache <metric cache> --predictions <dir> --csv <official scores>

``check`` re-scores saved predictions and compares every scene with NAVSIM's own CSV, then reports how many paths
per second one process and the pool score. The client is ``pdm_client.py``.

RL_PLAN B2: ``serve --ttc2 h`` also returns ``ttc_2s`` per candidate, 1.0 when NAVSIM's time-to-collision check
passes with the ego projected h seconds ahead instead of 1 s (``ttc_ok``). ``check`` verifies that ``ttc_ok`` at
1 s reproduces NAVSIM's own TTC sub-score on every scene.
"""

from __future__ import annotations

import argparse
import csv
import json
import lzma
import os
import pickle
import time
from collections import OrderedDict
from dataclasses import asdict
from multiprocessing import Pool
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

AUTHKEY = b"heads-pdm"
_W = {}  # per-worker state: simulator, scorer, cache paths, loaded caches


def scoring_parts():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import navsim

    cfg = OmegaConf.load(os.path.join(os.path.dirname(navsim.__file__),
                                      "planning/script/config/pdm_scoring/default_scoring_parameters.yaml"))
    simulator, scorer = instantiate(cfg.simulator), instantiate(cfg.scorer)
    assert simulator.proposal_sampling == scorer.proposal_sampling
    return simulator, scorer


def merged_paths(cache_dirs: str, loader=None) -> dict:
    """token -> metric cache file over a comma-separated list of caches (R24: navtrain's and the v1-hard extra
    scenes'); a token found in several keeps the first cache's file. ``loader(dir)`` returns one cache's dict."""
    if loader is None:
        from navsim.common.dataloader import MetricCacheLoader

        def loader(d):
            return MetricCacheLoader(Path(d)).metric_cache_paths
    out = {}
    for d in [x for x in cache_dirs.split(",") if x]:
        for token, path in loader(d).items():
            out.setdefault(token, path)
    return out


def init_worker(cache_dir: str, lru: int = 64, ttc2: float = 0.0) -> None:
    _W["sim"], _W["scorer"] = scoring_parts()
    _W["ttc2"] = ttc2
    _W["paths"] = merged_paths(cache_dir)
    _W["caches"], _W["lru"] = OrderedDict(), lru


def metric_cache(token: str):
    c = _W["caches"]
    if token in c:
        c.move_to_end(token)
        return c[token]
    with lzma.open(_W["paths"][token], "rb") as f:
        mc = pickle.load(f)
    c[token] = mc
    if len(c) > _W["lru"]:
        c.popitem(last=False)
    return mc


def ttc_ok(scorer, proposal_idx: int, horizon: float) -> bool:
    """NAVSIM v1.1's time-to-collision check (``PDMScorer._calculate_ttc``) for one scored proposal, with the ego
    projected at constant velocity up to ``horizon`` seconds ahead (every 0.3 s) instead of 1 s. Like v1.1 it checks
    every step of the 4-s plan; a projection past the observed horizon (about 5 s) is skipped, which never happens
    at 1 s. It reads the scorer's state after ``pdm_score`` and changes nothing; horizon 1.0 reproduces the
    scorer's own check (``check``)."""
    import copy

    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.observation.idm.utils import is_agent_ahead, is_agent_behind
    from shapely import creation

    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import BBCoordsIndex, EgoAreaIndex, StateIndex

    future_time_idcs = np.arange(0, int(round(horizon * 10)), 3)
    collided = copy.deepcopy(scorer._observation.collided_track_ids)
    coords = scorer._ego_coords[proposal_idx].copy()
    coords[:, BBCoordsIndex.CENTER, :] = coords[:, BBCoordsIndex.FRONT_LEFT, :]
    states = scorer._states[proposal_idx]
    speeds = np.hypot(states[:, StateIndex.VELOCITY_X], states[:, StateIndex.VELOCITY_Y])
    dxy = np.stack([np.cos(states[:, StateIndex.HEADING]) * speeds, np.sin(states[:, StateIndex.HEADING]) * speeds], axis=-1)
    dt = scorer.proposal_sampling.interval_length
    n_obs = len(scorer._observation._global_to_local_idcs)
    for time_idx in range(scorer.proposal_sampling.num_poses + 1):
        for future_time_idx in future_time_idcs:
            current = time_idx + int(future_time_idx)
            if current >= n_obs:
                continue
            poly = creation.polygons(coords[time_idx] + dxy[time_idx] * (float(future_time_idx) * dt))
            hits = scorer._observation[current].query(np.array([poly]), predicate="intersects")
            for geometry_idx in hits[1]:
                token = scorer._observation[current].tokens[geometry_idx]
                if (scorer._observation.red_light_token in token) or (token in collided) or (
                        speeds[time_idx] < scorer._config.stopped_speed_threshold):
                    continue
                in_multiple_lanes_or_nondrivable = (scorer._ego_areas[proposal_idx, time_idx, EgoAreaIndex.MULTIPLE_LANES]
                                                    or scorer._ego_areas[proposal_idx, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA])
                rear_axle = StateSE2(*states[time_idx, StateIndex.STATE_SE2])
                centroid = scorer._observation[current][token].centroid
                track = StateSE2(centroid.x, centroid.y, scorer._observation.unique_objects[token].box.center.heading)
                if is_agent_ahead(rear_axle, track) or (
                        (in_multiple_lanes_or_nondrivable
                         or scorer._drivable_area_map.is_in_layer(rear_axle.point, layer=SemanticMapLayer.INTERSECTION))
                        and not is_agent_behind(rear_axle, track)):
                    return False
                collided.append(token)
    return True


def score_item(item):
    """(token, [8 x 2 waypoints, ...]) -> one dict per candidate: score and sub-scores, or score 0 with an error."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim_eval.predictions import poses_from_waypoints

    token, paths = item
    sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
    try:
        mc = metric_cache(token)
    except Exception as e:  # noqa: BLE001
        return [{"score": 0.0, "error": f"metric cache: {e}"[:200]} for _ in paths]
    out = []
    for wp in paths:
        try:
            traj = Trajectory(poses_from_waypoints(np.asarray(wp, dtype=np.float64), 8), sampling)
            r = asdict(pdm_score(metric_cache=mc, model_trajectory=traj, future_sampling=_W["sim"].proposal_sampling,
                                 simulator=_W["sim"], scorer=_W["scorer"]))
            d = {k: float(v) for k, v in r.items()}
            if _W.get("ttc2", 0.0) > 0:  # RL_PLAN B2
                d["ttc_2s"] = 1.0 if ttc_ok(_W["scorer"], 1, _W["ttc2"]) else 0.0
            out.append(d)
        except Exception as e:  # noqa: BLE001
            out.append({"score": 0.0, "error": str(e)[:200]})
    return out


def serve(args) -> None:
    with Pool(args.workers, initializer=init_worker, initargs=(args.cache, 64, args.ttc2)) as pool:
        with Listener(("127.0.0.1", args.port), authkey=AUTHKEY) as listener:
            print(json.dumps({"serving": args.port, "workers": args.workers, "cache": args.cache, "ttc2": args.ttc2}),
                  flush=True)
            while True:
                conn = listener.accept()
                try:
                    while True:
                        msg = conn.recv()
                        if msg.get("op") == "close":
                            break
                        t0 = time.time()
                        res = pool.map(score_item, msg["items"], chunksize=max(1, len(msg["items"]) // (4 * args.workers)))
                        conn.send({"results": res, "seconds": time.time() - t0})
                except EOFError:
                    pass
                finally:
                    conn.close()


def check(args) -> None:
    from navsim_eval.predictions import load_predictions

    preds = load_predictions(args.predictions)
    with open(args.csv, newline="") as f:
        official = {r["token"]: r for r in csv.DictReader(f) if r["token"] != "average"}
    tokens = sorted(set(preds) & set(official))[: args.limit]
    init_worker(args.cache)
    t0 = time.time()
    mine, ttc_replica = {}, {}
    for t in tokens:
        mine[t] = score_item((t, [preds[t]]))[0]
        if "error" not in mine[t]:  # the scorer's state is this path's: the 1-s replica must match
            ttc_replica[t] = 1.0 if ttc_ok(_W["scorer"], 1, 1.0) else 0.0
    one = time.time() - t0
    keys = ["no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
            "comfort", "driving_direction_compliance", "score"]
    worst = {k: max(abs(mine[t][k] - float(official[t][k])) for t in tokens) for k in keys}
    with Pool(args.workers, initializer=init_worker, initargs=(args.cache,)) as pool:
        t0 = time.time()
        pool.map(score_item, [(t, [preds[t]] * args.k) for t in tokens], chunksize=4)
        many = time.time() - t0
    print(json.dumps({"scenes": len(tokens), "max_abs_difference_vs_official": worst,
                      "errors": sum(1 for t in tokens if "error" in mine[t]),
                      "ttc_1s_replica_mismatches": sum(1 for t in ttc_replica
                                                       if ttc_replica[t] != float(official[t]["time_to_collision_within_bound"])),
                      "ttc_1s_replica_scenes": len(ttc_replica),
                      "one_process_paths_per_s": round(len(tokens) / one, 1),
                      f"pool_{args.workers}_paths_per_s_at_k{args.k}": round(len(tokens) * args.k / many, 1)}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--cache", required=True, help="a metric cache, or several separated by commas (R24)")
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--port", type=int, default=47411)
    s.add_argument("--ttc2", type=float, default=0.0,
                   help="RL_PLAN B2: also return ttc_2s, the TTC check with this horizon in seconds; 0 = off")
    c = sub.add_parser("check")
    c.add_argument("--cache", required=True)
    c.add_argument("--predictions", required=True)
    c.add_argument("--csv", required=True)
    c.add_argument("--limit", type=int, default=500)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--k", type=int, default=8, help="candidates per scene in the pool timing")
    args = p.parse_args()
    serve(args) if args.cmd == "serve" else check(args)


if __name__ == "__main__":
    main()
