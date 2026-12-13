"""Safety study §10 (``pilot_sft/heads/replan_stitch.py``): frames, the stitched trajectory, the reference the
controller follows before a re-query, and the past poses of a re-query."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import replan_stitch as R  # noqa: E402


def line(v, n=8, dt=0.5, y=0.0):
    return [[v * dt * (i + 1), y] for i in range(n)]


def test_frames_round_trip():
    q = [3.0, -2.0, 0.7]
    pts = np.array([[1.0, 2.0], [5.0, -1.0]])
    assert np.allclose(R.from_frame(q, R.to_frame(q, pts)), pts)
    assert np.allclose(R.to_frame(q, [[3.0, -2.0]]), [[0.0, 0.0]])
    ahead = R.from_frame(q, [[1.0, 0.0]])[0]
    assert np.allclose(ahead, [3.0 + math.cos(0.7), -2.0 + math.sin(0.7)])


def test_per_round():
    assert R.per_round(0.5) == 1 and R.per_round(1.0) == 2 and R.per_round(4.0) == 8
    with pytest.raises(ValueError):
        R.per_round(1.5)


def test_constant_plans_stitch_to_the_same_line():
    m = 1
    queries = [[0.5 * j * 10, 0.0, 0.0] for j in range(8)]  # 10 m/s, queried exactly on the line
    plans = [line(10.0) for _ in range(8)]
    assert np.allclose(R.stitched(plans, queries, m), line(10.0))
    # k = 4: one plan is the whole trajectory
    assert np.allclose(R.stitched([line(7.0)], [[0, 0, 0]], 8), line(7.0))


def test_stitch_takes_the_first_k_seconds_of_each_plan():
    m = 2  # k = 1 s
    p0, p1 = line(10.0), line(0.0)  # second plan: stop at once
    q1 = [10.0, 0.0, 0.0]  # where the first plan put the car at t = 1
    out = R.stitched([p0, p1], [[0, 0, 0], q1], m)
    assert np.allclose(out, [[5, 0], [10, 0], [10, 0], [10, 0]])


def test_reference_continues_with_the_latest_plan():
    m = 1
    plans = [line(10.0), line(4.0)]
    queries = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    ref = R.reference(plans, queries, m)
    assert ref.shape == (8, 2)
    assert np.allclose(ref[0], [5.0, 0.0]) and np.allclose(ref[1], [7.0, 0.0]) and np.allclose(ref[7], [19.0, 0.0])
    # a turned query frame: the latest plan is rotated into the t = 0 frame
    ref2 = R.reference([line(10.0), line(4.0)], [[0, 0, 0], [5.0, 0.0, math.pi / 2]], m)
    assert np.allclose(ref2[1], [5.0, 2.0])


def test_history_mixes_logged_and_simulated_poses():
    logged = [[-15.0, 0, 0], [-10.0, 0, 0], [-5.0, 0, 0], [0.0, 0, 0]]
    sim = np.array([[i * 1.0, 0.0, 0.0] for i in range(41)])  # 10 m/s along x
    h = R.history_for_query(logged, sim, 1.0)  # t-1.5 .. t = -0.5, 0, 0.5, 1.0
    assert np.allclose(h, [[-15.0, 0, 0], [-10.0, 0, 0], [-5.0, 0, 0], [0.0, 0, 0]])
    h0 = R.history_for_query(logged, sim, 0.0)
    assert np.allclose(h0, logged)


def test_summary_pairs_and_drift_rule(tmp_path):
    import json as _j
    import replan_summary as S
    toks = [f"t{i}" for i in range(50)]
    mk = lambda nc, sc, ep: {"no_at_fault_collisions": nc, "drivable_area_compliance": 1, "ego_progress": ep,
                             "time_to_collision_within_bound": 1, "score": sc}
    run = {t: mk(1.0, 0.9, 0.8) for t in toks}
    ref = {t: mk(0.0 if i < 5 else 1.0, 0.0 if i < 5 else 0.9, 0.9) for i, t in enumerate(toks)}
    drives = {t: f"d{i // 5}" for i, t in enumerate(toks)}
    r = S.paired(run, ref, toks, drives)
    assert r["d_collision_scenes"] == -5 and r["ref"]["collision_scenes"] == 5 and r["d_progress"] == -10.0
    lo, hi = r["d_pdms_ci"]
    assert lo <= r["d_pdms"] <= hi
    (tmp_path / "drift_1.jsonl").write_text("\n".join(_j.dumps({"token": t, "t": 0.5, "dpos": 3.0 if i == 0 else 0.1,
                                                                 "dspeed": 0.0}) for i, t in enumerate(toks)))
    assert S.low_drift(str(tmp_path), toks) == toks[1:]


def test_hybrid_anchor_keeps_logged_heading_and_lane_and_simulated_progress():
    a = R.hybrid_anchor([10.0, 0.0, 0.0], [8.0, 0.7, 0.05])  # sim 2 m behind, 0.7 m to the side, turned
    assert np.allclose(a, [8.0, 0.0, 0.0])
    b = R.hybrid_anchor([0.0, 0.0, math.pi / 2], [0.3, -2.0, 1.5])  # heading north: along-track is y
    assert np.allclose(b, [0.0, -2.0, math.pi / 2])


def test_floor_adjustment_removes_the_replay_cost():
    import replan_summary as S
    toks = [f"t{i}" for i in range(40)]
    row = lambda nc, sc, ep: {"no_at_fault_collisions": nc, "drivable_area_compliance": 1, "ego_progress": ep,
                              "time_to_collision_within_bound": 1, "score": sc}
    ref = {t: row(1.0, 0.9, 0.8) for t in toks}
    run = {t: row(1.0, 0.88, 0.8) for t in toks}  # loses exactly what the human loses
    floor = {t: {"1": {"single": row(1.0, 0.95, 0.85), "stitched": row(1.0, 0.93, 0.85)}} for t in toks}
    fa = S.floor_adjusted(run, ref, toks, {t: t for t in toks}, floor, "1")
    assert fa["floor_d_pdms"] == -2.0 and abs(fa["adj_d_pdms"]) < 1e-9 and fa["adj_d_collision_scenes"] == 0
