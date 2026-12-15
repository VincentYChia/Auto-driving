"""docs/archive/SAFETY_STUDY_PLAN.md §10: the stitched re-planning replay. The planner is asked again every k seconds; only the
first k seconds of each plan are driven; the pieces join into one 4-s trajectory for NAVSIM's unchanged scorer.

State lives in ``<state>/state.json``: per scene the query poses (t = 0 frame) and the plans (each in its own query
frame, after the speed step). Rounds alternate between this script (NAVSIM env: simulator, logs) and the 0.8B +
path writer (pilot env: ``cache_features.py --navtest`` then ``predict_head.py``):

    replan_stitch.py absorb  --state S --round 0 --preds <t=0 predictions folder> --speed 0.94 --k 0.5 --tokens T
    replan_stitch.py records --state S --round j --inputs navtest_inputs.json --logs <navsim_logs/test> \\
        --sensor <sensor_blobs/test> --metric-cache <metric_cache_navtest_v1> [--image live|stale|check0]
    (cache_features.py --navtest S/records_j.json ...; predict_head.py ... --only-tokens ...)
    replan_stitch.py absorb  --state S --round j --preds <round j predictions folder>
    replan_stitch.py stitch  --state S --base <t=0 predictions of the same model, all navtest> --out <folder>

``records --image check0`` (R0b) builds t = 0 records from the simulator's initial state instead of the logged
status: the plans must match the original ones closely. ``--image stale`` (R2) feeds the t = 0 image at every
re-query. Each re-query logs the gap between the logged and the simulated ego (``drift_<j>.jsonl``).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from navsim_tools import geometry  # noqa: E402

STEP = 0.5        # waypoint spacing and log frame spacing (s)
N_WP = 8          # 4 s of waypoints
SIM_DT = 0.1      # NAVSIM's simulation step (s)
HIST_T = (-1.5, -1.0, -0.5, 0.0)


# ----------------------------------------------------------------------------------------------- pure geometry

def to_frame(origin: Sequence[float], pts) -> np.ndarray:
    """(N, 2|3) points/poses in the t = 0 frame -> the frame of ``origin`` (x, y, heading in the t = 0 frame)."""
    p = np.asarray(pts, dtype=np.float64)
    if p.shape[-1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1))], 1)
        return geometry.absolute_to_relative(origin, p)[:, :2]
    return geometry.absolute_to_relative(origin, p)


def from_frame(origin: Sequence[float], pts) -> np.ndarray:
    """Inverse of :func:`to_frame`."""
    p = np.asarray(pts, dtype=np.float64)
    if p.shape[-1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1))], 1)
        return geometry.relative_to_absolute(origin, p)[:, :2]
    return geometry.relative_to_absolute(origin, p)


def per_round(k: float) -> int:
    m = int(round(k / STEP))
    if m < 1 or N_WP % m:
        raise ValueError(f"k = {k} must be a multiple of {STEP} s dividing 4 s")
    return m


def stitched(plans: List, queries: List, m: int) -> np.ndarray:
    """The executed trajectory so far (t = 0 frame): the first ``m`` waypoints of each plan."""
    out = [from_frame(q, np.asarray(p)[:m]) for p, q in zip(plans, queries)]
    return np.concatenate(out, 0) if out else np.zeros((0, 2))


def reference(plans: List, queries: List, m: int) -> np.ndarray:
    """8 waypoints (t = 0 frame) the controller is following just before the next query: the executed pieces of all
    plans but the last, then the last plan from its start. Times 0.5..4.0 s."""
    done = stitched(plans[:-1], queries[:-1], m)
    last = from_frame(queries[-1], np.asarray(plans[-1]))
    return np.concatenate([done, last], 0)[:N_WP]


def history_for_query(logged_hist, sim_local: np.ndarray, t: float) -> np.ndarray:
    """The 4 past poses (t-1.5..t) in the frame of the simulated pose at ``t``: logged poses for times <= 0
    (``logged_hist``: 4 x 3, t = -1.5..0, t = 0 frame), simulated ones after (``sim_local``: 41 x 3, t = 0 frame)."""
    logged = np.asarray(logged_hist, dtype=np.float64)
    poses = []
    for dt in HIST_T:
        tau = t + dt
        if tau <= 1e-9:
            poses.append(logged[int(round(3 + tau / STEP))])
        else:
            poses.append(sim_local[int(round(tau / SIM_DT))])
    q = sim_local[int(round(t / SIM_DT))]
    return to_frame(q, np.stack(poses))


def hybrid_anchor(logged: Sequence[float], sim_pose: Sequence[float]) -> List[float]:
    """Where a re-query's plan is anchored (§10 amendment, 2026-12-12): the logged pose at t (the pose the camera image
    was taken from: its heading and lateral position), moved along its own heading to the simulated pose's
    along-track position (so the simulated speed, e.g. a slowed ego, carries over). Anchoring at the simulated pose
    itself turns tracking errors the image cannot show into a rotated plan: the logged human's own future, stitched
    that way, scored 51.5 against 91.8 (300 scenes)."""
    lx, ly, lh = (float(v) for v in logged)
    s = (sim_pose[0] - lx) * math.cos(lh) + (sim_pose[1] - ly) * math.sin(lh)
    return [lx + s * math.cos(lh), ly + s * math.sin(lh), lh]


def speed_step(wps, f: float):
    import postprocess
    return postprocess.speed(wps, f)


# ----------------------------------------------------------------------------------------------- state

def load_state(d: str) -> dict:
    with open(os.path.join(d, "state.json"), encoding="utf-8") as f:
        return json.load(f)


def save_state(d: str, st: dict) -> None:
    tmp = os.path.join(d, "state.json.part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, os.path.join(d, "state.json"))


def read_preds(folder: str) -> Dict[str, list]:
    out = {}
    for fn in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(fn, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[r["token"]] = r["waypoints"]
    return out


def cmd_absorb(a) -> None:
    preds = read_preds(a.preds)
    if a.round == 0:
        os.makedirs(a.state, exist_ok=True)
        with open(a.tokens, encoding="utf-8") as f:
            toks = sorted(json.load(f))
        st = {"k": a.k, "speed": a.speed, "image": a.image, "anchor": a.anchor, "loop": a.loop, "scenes": {}}
        for t in toks:
            st["scenes"][t] = {"queries": [[0.0, 0.0, 0.0]], "plans": []}
    else:
        st = load_state(a.state)
    missing = 0
    for t, sc in st["scenes"].items():
        if len(sc["plans"]) != a.round:
            raise SystemExit(f"{t}: {len(sc['plans'])} plans before round {a.round}")
        if len(sc["queries"]) != a.round + 1:
            raise SystemExit(f"{t}: no query pose for round {a.round}")
        if t not in preds:
            missing += 1
            continue
        sc["plans"].append(speed_step(preds[t], st["speed"]))
    if missing:
        raise SystemExit(f"round {a.round}: {missing} scenes without a prediction")
    save_state(a.state, st)
    print(json.dumps({"round": a.round, "scenes": len(st["scenes"]), "k": st["k"], "speed": st["speed"]}))


# ----------------------------------------------------------------------------------------------- NAVSIM side

_W: dict = {}


def _init(cache_dir: str) -> None:
    import pdm_server
    _W["sim"], _ = pdm_server.scoring_parts()
    _W["paths"] = pdm_server.merged_paths(cache_dir)


def simulate_local(token: str, wps8) -> tuple:
    """NAVSIM's simulator on 8 waypoints (t = 0 frame), as ``pdm_score`` runs it: 41 states [x, y, heading in the
    t = 0 frame, vx, vy, ax, ay (body frame)]."""
    import lzma
    import pickle

    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim_eval.predictions import poses_from_waypoints

    with lzma.open(_W["paths"][token], "rb") as f:
        mc = pickle.load(f)
    sim = _W["sim"]
    init = mc.ego_state
    traj = Trajectory(poses_from_waypoints(np.asarray(wps8, dtype=np.float64), N_WP),
                      TrajectorySampling(time_horizon=4, interval_length=STEP))
    pred = transform_trajectory(traj, init)
    arr = get_trajectory_as_array(pred, sim.proposal_sampling, init.time_point)
    states = sim.simulate_proposals(arr[None], init)[0]
    ra = init.rear_axle
    loc = geometry.absolute_to_relative([ra.x, ra.y, ra.heading], states[:, :3])
    return np.concatenate([loc, states[:, 3:7]], 1)


def drive_segment(token: str, start, t_start: float, plan, anchor, steps: int):
    """Drive one plan from a real simulated state, as NAVSIM's controller would (§10 "drive" loop, 2026-12-13): the
    plan (8 x 2, in the frame of ``anchor``, a pose in the t = 0 frame) is put in the frame of the start state and
    handed to NAVSIM's LQR tracker + bicycle model, starting at that state (``start``: a global state array, or None
    for the scene's own t = 0 state). Returns (states [steps + 1, 11] global, origin = t = 0 rear-axle pose)."""
    import lzma
    import pickle

    from nuplan.common.actor_state.state_representation import TimeDuration
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        ego_state_to_state_array, state_array_to_ego_state)
    from navsim_eval.predictions import poses_from_waypoints

    with lzma.open(_W["paths"][token], "rb") as f:
        mc = pickle.load(f)
    sim, init0 = _W["sim"], mc.ego_state
    ra = init0.rear_axle
    origin = [ra.x, ra.y, ra.heading]
    if start is None:
        init = init0
        start = ego_state_to_state_array(init0)
    else:
        init = state_array_to_ego_state(np.asarray(start, dtype=np.float64),
                                        init0.time_point + TimeDuration.from_s(t_start),
                                        init0.car_footprint.vehicle_parameters)
    q_start = geometry.absolute_to_relative(origin, np.asarray(start, dtype=np.float64)[None, :3])[0]
    wps = to_frame(q_start, from_frame(anchor, np.asarray(plan, dtype=np.float64)))
    traj = Trajectory(poses_from_waypoints(wps, N_WP), TrajectorySampling(time_horizon=4, interval_length=STEP))
    arr = get_trajectory_as_array(transform_trajectory(traj, init), sim.proposal_sampling, init.time_point)
    states = sim.simulate_proposals(arr[None], init)[0][: steps + 1]
    return states, origin


def exec_local(exec_states, origin) -> np.ndarray:
    """Driven global states -> [n, 7]: x, y, heading in the t = 0 frame, then vx, vy, ax, ay (body frame)."""
    e = np.asarray(exec_states, dtype=np.float64)
    return np.concatenate([geometry.absolute_to_relative(origin, e[:, :3]), e[:, 3:7]], 1)


def _segment_item(job):
    token, start, t_start, plan, anchor, steps = job
    try:
        states, origin = drive_segment(token, start, t_start, plan, anchor, steps)
        return token, states.tolist(), origin, None
    except Exception as e:  # noqa: BLE001
        return token, None, None, str(e)[:300]


def drive_round(st: dict, toks, j: int, m: int, k: float, workers: int, cache_dir: str) -> None:
    """Drive plan j-1 for k seconds from the driven state at t_(j-1) (resume-safe: the driven states are cut back to
    t_(j-1) first). Updates st["scenes"][tk]["exec"] and ["origin"]."""
    from multiprocessing import Pool
    steps = int(round(k / SIM_DT))
    keep = 1 + steps * (j - 1)
    jobs = []
    for tk in toks:
        sc = st["scenes"][tk]
        ex = sc.get("exec") or []
        start = None if j == 1 else ex[keep - 1]
        if j > 1 and len(ex) < keep:
            raise SystemExit(f"{tk}: {len(ex)} driven states, need {keep} before round {j}")
        sc["exec"] = ex[:keep] if j > 1 else []
        jobs.append((tk, start, (j - 1) * k, sc["plans"][j - 1], sc["queries"][j - 1], steps))
    with Pool(workers, initializer=_init, initargs=(cache_dir,)) as pool:
        res = list(pool.imap_unordered(_segment_item, jobs, chunksize=8))
    errs = [(tk, e) for tk, _, _, e in res if e]
    if errs:
        raise SystemExit(f"{len(errs)} simulation errors, e.g. {errs[0]}")
    for tk, states, origin, _ in res:
        sc = st["scenes"][tk]
        sc["exec"] = sc["exec"] + (states if j == 1 else states[1:])
        sc["origin"] = origin


def _round_item(job):
    token, wps8 = job
    try:
        return token, simulate_local(token, wps8).tolist(), None
    except Exception as e:  # noqa: BLE001
        return token, None, str(e)[:300]


def log_frames(logs: str, log_name: str, token: str, cache: dict):
    import pickle
    if log_name not in cache:
        with open(os.path.join(logs, f"{log_name}.pkl"), "rb") as f:
            cache.clear()
            cache[log_name] = pickle.load(f)
    fr = cache[log_name]
    i = next(i for i, x in enumerate(fr) if x["token"] == token)
    return fr, i


def cmd_records(a) -> None:
    from multiprocessing import Pool

    from navsim_tools import raw_frames

    st = load_state(a.state)
    k, j = st["k"], a.round
    m = per_round(k)
    t = j * k
    with open(a.inputs, encoding="utf-8") as f:
        recs = {r["id"]: r for r in json.load(f)}
    toks = sorted(st["scenes"], key=lambda tk: (recs[tk]["navsim"]["log_name"], tk))  # one log file at a time
    if a.image == "check0":
        if j != 0:
            raise SystemExit("check0 is a t = 0 check")
        jobs = [(tk, [[0.5 * (i + 1), 0.0] for i in range(N_WP)]) for tk in toks]  # only the initial state is read
    else:
        if j < 1 or j * m >= N_WP:
            raise SystemExit(f"round {j}: re-queries are rounds 1..{N_WP // m - 1}")
        for tk in toks:
            if len(st["scenes"][tk]["plans"]) != j:
                raise SystemExit(f"{tk}: {len(st['scenes'][tk]['plans'])} plans before round {j}")
        jobs = [(tk, reference(st["scenes"][tk]["plans"], st["scenes"][tk]["queries"], m).tolist()) for tk in toks]
    if st.get("loop", "reference") == "drive" and a.image != "check0":
        drive_round(st, toks, j, m, k, a.workers, a.metric_cache)
        n = 1 + int(round(t / SIM_DT))
        sims = {tk: (np.concatenate([exec_local(st["scenes"][tk]["exec"], st["scenes"][tk]["origin"]),
                                     np.zeros((41 - n, 7))], 0).tolist(), None) for tk in toks}
    else:
        with Pool(a.workers, initializer=_init, initargs=(a.metric_cache,)) as pool:
            sims = {tk: (s, e) for tk, s, e in pool.imap_unordered(_round_item, jobs, chunksize=8)}
        errs = {tk: e for tk, (s, e) in sims.items() if e}
        if errs:
            raise SystemExit(f"{len(errs)} simulation errors, e.g. {next(iter(errs.items()))}")
    out, drift, lc = [], [], {}
    for tk in toks:
        sim = np.asarray(sims[tk][0])
        r = recs[tk]
        nav = dict(r["navsim"])
        fr, i = log_frames(a.logs, nav["log_name"], tk, lc)
        idx = i + int(round(t / STEP))
        origin = raw_frames.global_ego_pose(fr[i], navsim_yaw=True)
        logged = geometry.absolute_to_relative(origin, raw_frames.global_ego_pose(fr[idx], navsim_yaw=True)[None])[0]
        if a.image == "check0":
            q = qsim = [0.0, 0.0, 0.0]
            hist = np.asarray(nav["ego_history_local"])
        else:
            qsim = sim[int(round(t / SIM_DT)), :3].tolist()
            q = hybrid_anchor(logged, qsim) if st.get("anchor", "sim") == "hybrid" else qsim
            hist = history_for_query(nav["ego_history_local"], sim[:, :3], t)
            qs, n_pl = st["scenes"][tk]["queries"], len(st["scenes"][tk]["plans"])
            if n_pl != j:
                raise SystemExit(f"{tk}: {n_pl} plans before round {j}")
            if len(qs) == j + 1:  # a re-run of this round (resume): replace its query
                qs[j] = q
            else:
                qs.append(q)
        s = sim[int(round(t / SIM_DT))]
        nav["ego_history_local"] = np.round(hist, 4).tolist()
        nav["ego_velocity"] = [float(s[3]), float(s[4])]
        nav["ego_acceleration"] = [float(s[5]), float(s[6])]
        nav["driving_command"] = [int(v) for v in np.asarray(raw_frames.driving_command(fr[idx])).reshape(-1)]
        image = r["image"]
        if a.image == "live" and j > 0:
            rel = raw_frames.camera_paths(fr[idx]).get("CAM_F0")
            image = os.path.join(a.sensor, rel)
            if not os.path.exists(image):
                raise SystemExit(f"{tk}: no image at t = {t} ({image})")
        out.append({"id": tk, "image": image, "conversations": r["conversations"], "navsim": nav})
        drift.append({"token": tk, "t": t, "dpos": round(float(np.hypot(*(np.asarray(qsim[:2]) - logged[:2]))), 3),
                      "dheading": round(float(geometry.normalize_angle(qsim[2] - logged[2])), 4),
                      "dspeed": round(float(math.hypot(s[3], s[4]) - np.hypot(*raw_frames.ego_velocity(fr[idx]))), 3)})
    with open(os.path.join(a.state, f"records_{j}{'_check0' if a.image == 'check0' else ''}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    with open(os.path.join(a.state, f"drift_{j}.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d) + "\n" for d in drift)
    if a.image != "check0":
        save_state(a.state, st)
    dp = np.array([d["dpos"] for d in drift])
    print(json.dumps({"round": j, "t": t, "records": len(out), "drift_m_median": round(float(np.median(dp)), 3),
                      "drift_m_p95": round(float(np.percentile(dp, 95)), 3)}))


def cmd_stitch(a) -> None:
    st = load_state(a.state)
    m = per_round(st["k"])
    base = read_preds(a.base)
    drive = st.get("loop", "reference") == "drive"
    if drive:  # drive the last plan, then take the driven poses every 0.5 s
        R_ = N_WP // m
        toks = sorted(st["scenes"])
        for tk in toks:
            if len(st["scenes"][tk]["plans"]) != R_:
                raise SystemExit(f"{tk}: {len(st['scenes'][tk]['plans'])} plans, need {R_}")
        drive_round(st, toks, R_, m, st["k"], a.workers, a.metric_cache)
        save_state(a.state, st)
    rows, n_st = [], 0
    for tk in sorted(base):
        sc = st["scenes"].get(tk)
        if sc is not None:
            if len(sc["plans"]) != N_WP // m:
                raise SystemExit(f"{tk}: {len(sc['plans'])} plans, need {N_WP // m}")
            if drive:
                loc = exec_local(sc["exec"], sc["origin"])
                if len(loc) != 41:
                    raise SystemExit(f"{tk}: {len(loc)} driven states")
                w = loc[5::5, :2]
            else:
                w = stitched(sc["plans"], sc["queries"], m)
            n_st += 1
        else:
            w = np.asarray(speed_step(base[tk], st["speed"]))
        rows.append({"token": tk, "waypoints": np.round(w, 3).tolist()})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps({"rows": len(rows), "stitched": n_st, "out": a.out}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("absorb", "records", "stitch"))
    p.add_argument("--state", required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--preds")
    p.add_argument("--tokens", help="round 0: JSON list of the scenes to re-plan")
    p.add_argument("--k", type=float, default=0.5)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--image", choices=("live", "stale", "check0"), default="live")
    p.add_argument("--anchor", choices=("hybrid", "sim"), default="hybrid",
                   help="round 0: where re-query plans are anchored (hybrid_anchor; sim = the first runs, invalid)")
    p.add_argument("--loop", choices=("drive", "reference"), default="reference",
                   help="round 0: drive = each plan driven causally from the real simulated state, the driven poses "
                        "scored (2026-12-13); reference = the plan pieces joined and re-simulated from t = 0 (earlier runs)")
    p.add_argument("--inputs")
    p.add_argument("--logs")
    p.add_argument("--sensor")
    p.add_argument("--metric-cache")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--base")
    p.add_argument("--out")
    a = p.parse_args()
    {"absorb": cmd_absorb, "records": cmd_records, "stitch": cmd_stitch}[a.step](a)


if __name__ == "__main__":
    main()
