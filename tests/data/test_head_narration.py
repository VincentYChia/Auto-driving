"""docs/archive/NARRATION_PLAN.md: object masks (``narr_mask.py``) and the what-narration (``narr_what.py``)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_mask as nm  # noqa: E402
import narr_what as nw  # noqa: E402

# A camera at the lidar origin looking along +x: camera z = lidar x, camera x = -lidar y, camera y = -lidar z.
CAM2LIDAR = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
K = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])


def test_a_point_straight_ahead_lands_on_the_principal_point():
    cam = nm.to_camera(np.array([[10.0, 0.0, 0.0]]), CAM2LIDAR, np.zeros(3))
    assert cam[0] == pytest.approx([0.0, 0.0, 10.0])
    assert nm.project(cam, K)[0] == pytest.approx([960.0, 540.0])


def test_a_car_ahead_projects_to_a_centred_rectangle_and_one_behind_to_none():
    rect = nm.rect_of_box([20.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0], CAM2LIDAR, np.zeros(3), K)
    assert rect is not None
    x0, y0, x1, y1 = rect
    assert (x0 + x1) / 2 == pytest.approx(320, abs=1) and (y0 + y1) / 2 == pytest.approx(180, abs=1)
    assert nm.rect_of_box([-20.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0], CAM2LIDAR, np.zeros(3), K) is None
    assert nm.rect_of_box([500.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0], CAM2LIDAR, np.zeros(3), K) is None  # too small


def test_a_car_to_the_left_lands_left_of_centre():
    x0, _, x1, _ = nm.rect_of_box([20.0, 5.0, 0.0, 4.5, 2.0, 1.5, 0.0], CAM2LIDAR, np.zeros(3), K)
    assert x1 < 320


def test_the_control_is_mirrored_and_never_touches_a_road_user():
    rect = [100, 150, 160, 200]
    assert nm.control_rect(rect, [rect]) == [480, 150, 540, 200]
    blocker = [470, 140, 560, 210]
    ctrl = nm.control_rect(rect, [rect, blocker])
    assert ctrl is not None and not nm.overlaps(ctrl, blocker) and not nm.overlaps(ctrl, rect)
    assert ctrl[1] == 150 and ctrl[3] == 200 and ctrl[2] - ctrl[0] == 60


def test_fill_changes_only_the_rectangle_and_reproduces_a_linear_gradient():
    H, W = 40, 60
    ramp = np.tile(np.linspace(0, 240, W)[None, :, None], (H, 1, 3)).astype(np.uint8)
    out = nm.fill_rects(ramp, [[20, 10, 40, 30]])
    assert (out[:, :20] == ramp[:, :20]).all() and (out[:, 40:] == ramp[:, 40:]).all()
    assert np.abs(out[10:30, 20:40].astype(int) - ramp[10:30, 20:40].astype(int)).max() <= 4
    flat = np.full((H, W, 3), 77, dtype=np.uint8)
    assert (nm.fill_rects(flat, [[0, 0, 30, 40]]) == 77).all()  # a rectangle on the image edge


def test_fill_removes_an_object():
    img = np.full((40, 60, 3), 100, dtype=np.uint8)
    img[15:25, 25:35] = 250  # the object
    out = nm.fill_rects(img, [[24, 14, 36, 26]])
    assert np.abs(out.astype(int) - 100).max() <= 1


def straight(speed, n=8):
    return [[speed * 0.5 * (i + 1), 0.0] for i in range(n)]


def test_what_holds_speed_slows_stops_and_starts():
    assert nw.describe(straight(10.0), 10.0)["text"] == "hold speed"
    slowing = [[sum(max(10.0 - 2.0 * 0.5 * k, 2.0) * 0.5 for k in range(i + 1)), 0.0] for i in range(8)]
    assert nw.describe(slowing, 10.0)["long"] == "slow down"
    stopping = [[min(5.0 * 0.5 * (i + 1), 8.0), 0.0] for i in range(8)]
    assert nw.describe(stopping, 5.0)["long"] == "stop"
    assert nw.describe([[0.0, 0.0]] * 8, 0.0)["long"] == "stay stopped"
    assert nw.describe(straight(2.0), 0.0)["long"] == "start off"
    assert nw.describe(straight(14.0), 8.0)["long"] == "speed up"


def test_what_turns_changes_lanes_and_nudges():
    r, pts = 15.0, []
    for i in range(8):
        a = (i + 1) * 0.5 * 8.0 / r  # 8 m/s on a 15-m left arc
        pts.append([r * math.sin(a), r * (1 - math.cos(a))])
    assert nw.describe(pts, 8.0)["lat"] == "turn left"
    lane = [[2.0 * (i + 1), -min(3.5, 0.6 * (i + 1))] for i in range(8)]
    assert nw.describe(lane, 4.0)["lat"] == "change lanes right"
    nudge = [[2.0 * (i + 1), 0.15 * (i + 1) if i < 6 else 0.9] for i in range(8)]
    assert nw.describe(nudge, 4.0)["lat"] == "nudge left"
    assert nw.describe(straight(10.0), 10.0)["lat"] == "keep lane"


def test_it4_pool_skips_trained_and_hand_cued_scenes_and_caps_each_log():
    import cue_it4_pool as cp

    thin = [{"id": f"openscene/log{l}/tok{l}_{k}"} for l in range(5) for k in range(10)]
    hard = {"openscene/log0/tok0_0", "openscene/log1/tok1_3"}
    picked = cp.pick(thin, hard, {"tok2_5"}, n=100, per_log=4, seed=4)
    ids = [it["id"] for it in picked]
    assert not set(ids) & hard and "openscene/log2/tok2_5" not in ids
    per = {}
    for i in ids:
        per[i.split("/")[1]] = per.get(i.split("/")[1], 0) + 1
    assert max(per.values()) == 4 and len(ids) == 20
    assert ids == [it["id"] for it in cp.pick(thin, hard, {"tok2_5"}, n=100, per_log=4, seed=4)]  # seeded
    y = cp.filter_yaml(picked)
    assert "log_names:" in y and "tokens:" in y and "  - 'log3'" in y


def test_n1_judges_an_object_against_its_control():
    import narr_eval as ne

    live = [[1.0 * (i + 1), 0.0] for i in range(8)]  # 8 m in 4 s
    farther = [[1.5 * (i + 1), 0.0] for i in range(8)]  # masking it lets the plan go 4 m farther
    d, along, across = ne.end_move(live, farther)
    assert d == pytest.approx(4.0) and along == pytest.approx(4.0) and across == pytest.approx(0.0)
    assert ne.how(along, across) == "held back"
    assert ne.judge(4.0, 0.3) == "causal"
    assert ne.judge(4.0, 2.5) == "not causal"  # the control moves the plan almost as much
    assert ne.judge(0.6, 0.0) == "not causal"  # under 1 m
    assert ne.judge(4.0, None) == "no control"
    side = [[1.0 * (i + 1), 0.4 * (i + 1)] for i in range(8)]
    assert ne.how(*ne.end_move(live, side)[1:]) == "sideways"


def test_out_of_view_cue_names_only_hidden_road_users_heading_for_our_lane():
    import cues_oov as co

    a = lambda tr, name, x, y, vy: {"track": tr, "name": name, "x": x, "y": y, "vy": vy, "speed": abs(vy)}
    agents = [a("c1", "vehicle", 10.0, 15.0, -5.0),   # from the left, reaches the lane in 2.6 s: yes
              a("c2", "vehicle", 10.0, 15.0, -5.0),   # the same but visible to the front camera: no
              a("c3", "vehicle", 10.0, -20.0, 1.5),   # from the right, 12 s away: no
              a("c4", "vehicle", 10.0, -8.0, 3.0),    # from the right, 2.1 s: yes
              a("p1", "pedestrian", 5.0, 6.0, 0.5),   # too slow: no
              a("c5", "vehicle", 10.0, 15.0, 4.0)]    # moving away: no
    found = co.oov(agents, visible={"c2"})
    assert [f[1] for f in found] == ["car approaching from the right", "car approaching from the left"]


def test_lead_guard_caps_the_plan_behind_a_stopped_car_and_leaves_other_scenes_alone():
    import lead_guard as lg

    plan = [[5.0 * (i + 1), 0.0] for i in range(8)]  # 10 m/s straight, 40 m in 4 s
    stopped = [[30.0, 0.3, 4.5, 0.0, None]]  # a stopped car 30 m ahead in our lane
    out, info = lg.guard(plan, stopped, tau=1.0)
    limit = 30.0 - 4.5 / 2 - lg.FRONT_M - lg.GAP_M  # 21.75 m
    assert info["capped"] and max(p[0] for p in out) == pytest.approx(limit, abs=1e-3)
    assert all(b[0] >= a[0] - 1e-9 for a, b in zip(out, out[1:]))  # never backwards
    assert all(o[0] <= p[0] + 1e-9 for o, p in zip(out, plan))  # never ahead of the plan
    same, none = lg.guard(plan, [[30.0, 6.0, 4.5, 0.0, None]], tau=1.0)  # a car in the next lane: no lead
    assert none is None and same == plan
    fast_lead = [[20.0, 0.0, 4.5, 12.0, None]]  # pulling away faster than we go: never binding
    out2, info2 = lg.guard(plan, fast_lead, tau=1.0)
    assert info2 is not None and not info2["capped"]


def test_lead_guard_follows_a_braking_lead_until_it_stops():
    import lead_guard as lg

    assert lg.lead_position(10.0, 4.0, -2.0, 1.0) == pytest.approx((13.0, 2.0))
    assert lg.lead_position(10.0, 4.0, -2.0, 4.0) == pytest.approx((14.0, 0.0))  # stopped after 2 s


def test_lead_guard_degraded_knowledge_is_repeatable_and_conservative_when_assumed_stopped():
    import lead_guard as lg

    veh = [[30.0, 0.0, 4.5, 8.0, -1.0]]
    assert lg.degrade(veh, "zero") == [[30.0, 0.0, 4.5, 0.0, None]]
    assert lg.degrade(veh, "const") == [[30.0, 0.0, 4.5, 8.0, None]]
    a = lg.degrade(veh, "track", 1.0, 1.0, "tok")
    assert a == lg.degrade(veh, "track", 1.0, 1.0, "tok") and a != veh  # seeded by the token
    plan = [[5.0 * (i + 1), 0.0] for i in range(8)]
    moving, _ = lg.guard(plan, lg.degrade(veh, "track"), tau=0.5)
    stopped, _ = lg.guard(plan, lg.degrade(veh, "zero"), tau=0.5)
    assert stopped[-1][0] <= moving[-1][0]  # assuming it stopped never lets the plan go farther


def test_corridor_guard_yields_to_crossing_traffic_and_ignores_parallel_traffic():
    import lead_guard as lg

    plan = [[5.0 * (i + 1), 0.0] for i in range(8)]  # 10 m/s straight
    crossing = [[20.0, 10.0, 4.5, 2.0, 0.0, -5.0, "vehicle"]]  # crosses our path at x = 20 m around t = 2 s
    out, info = lg.corridor_guard(plan, crossing, tau=0.5)
    assert info["capped"]
    t2 = out[3]  # waypoint at 2.0 s
    assert t2[0] < 20.0 - 4.5 / 2 - lg.FRONT_M  # held back while the car is in our path
    parallel = [[20.0, 3.6, 4.5, 2.0, 10.0, 0.0, "vehicle"]]  # next lane, same direction
    same, info2 = lg.corridor_guard(plan, parallel, tau=0.5)
    assert not info2["capped"] and same == plan
    behind = [[-8.0, 0.0, 4.5, 2.0, 12.0, 0.0, "vehicle"]]  # a faster car behind us: not ours to avoid
    assert not lg.corridor_guard(plan, behind, tau=0.5)[1]["capped"]


def test_replay_vehicles_reads_speed_and_braking_from_past_frames_only():
    import lead_guard as lg

    drive = {"replan_offset": 1, "ego": [[-5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
             "tracks": [{"type": "vehicle", "l": 4.5, "w": 2.0,
                         "p": [[20.0, 0.0, 0.0], [23.0, 0.0, 0.0], [25.0, 0.0, 0.0]]},  # slowing: 6 m/s then 4 m/s
                        {"type": "pedestrian", "l": 0.5, "w": 0.5, "p": [[8.0, 3.0, 0.0], None, None]}]}
    assert lg.replay_vehicles(drive, 0) == []  # no earlier position: speed unknown, left out
    v = lg.replay_vehicles(drive, 2)  # ego at x = 10 m (index offset 1 + 2)
    assert v == [[15.0, 0.0, 4.5, 4.0, -4.0]]


def test_tracker_noise_follows_from_differencing_positions():
    import lead_guard as lg

    p, v, a = lg.tracker_noise(0.25)
    assert p == 0.25 and v == pytest.approx(0.7071, abs=1e-3) and a == pytest.approx(2.449, abs=1e-3)
    veh = [[30.0, 0.0, 4.5, 8.0, -1.0]]
    noisy = lg.degrade(veh, "track", p, v, "tok", a)
    assert noisy != veh and noisy == lg.degrade(veh, "track", p, v, "tok", a)


def test_lead_probe_labels_loss_and_metrics():
    torch = pytest.importorskip("torch")
    import lead_probe as lp

    facts = {"a": {"lead_x": 20.0, "lead_speed": 5.0, "lead_accel": -2.0}, "b": {"lead_x": 10.0, "lead_speed": 0.0, "lead_accel": None}}
    y = lp.labels(["a", "b", "c", "d"], facts, known={"a", "b", "c"})
    assert y[0].tolist() == pytest.approx([1.0, 2.0, 1.0, -1.0, 1.0])
    assert y[1, 4] == 0.0 and y[2, 0] == 0.0 and y[3, 0] == -1.0  # d: no cue output, skipped
    m = lp.Probe(d=16, w=8, queries=2)
    feats = torch.randn(3, 3, 5, 16)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2, [True] * 5])
    out = m(feats, mask, torch.randn(3, lp.features.EGO_DIM))
    assert out.shape == (3, 4)
    loss = lp.loss_of(out, torch.from_numpy(y[:3]))
    assert torch.isfinite(loss)
    perfect = np.array([[9.0, 2.0, 1.0, -1.0], [9.0, 1.0, 0.0, 0.0], [-9.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    met = lp.metrics(perfect, y[:3], np.array([5.0, 0.0, 3.0]))
    assert met["detection"]["accuracy"] == 1.0 and met["mean_abs_error_where_both_say_a_car"]["distance_m"] == 0.0


def test_past_frames_finds_the_frames_half_a_second_and_one_second_earlier():
    import past_frames as pf

    ts = [0, 500_000, 1_000_000, 1_500_000, 2_600_000, 3_100_000]  # a 0.6 s gap before frame 4
    frames = [{"token": f"t{i}", "timestamp": t} for i, t in enumerate(ts)]
    idx = {f["token"]: i for i, f in enumerate(frames)}
    assert pf.past_tokens(frames, "t3", idx) == ["t2", "t1"]
    assert pf.past_tokens(frames, "t1", idx) == ["t0", None]  # nothing 1.0 s earlier
    assert pf.past_tokens(frames, "t4", idx) == [None, None]  # 1.1 s and 1.6 s back: not 0.5 s steps
    assert pf.past_tokens(frames, "t5", idx) == ["t4", None]
    assert pf.past_tokens(frames, "missing", idx) == [None, None]


def test_lead_probe_frames_reads_past_frames_from_either_store_and_masks_missing_ones(tmp_path):
    pytest.importorskip("torch")
    import json as js

    import features
    import lead_probe as lp

    def store(folder, ids, lengths, base):
        w = features.Writer(str(folder), [18], rows=len(ids), tokens=4, width=2, settings={})
        f = np.zeros((len(ids), 4, 2), dtype=np.uint16)
        for i, n in enumerate(lengths):
            f[i, :n] = base + i
        w.write({18: f}, lengths, [{"id": i, "ego": [0.0] * features.EGO_DIM} for i in ids])
        w.finish({})

    store(tmp_path / "cur", ["openscene/L/a", "openscene/L/b"], [4, 3], 10)
    store(tmp_path / "past", ["p1", "p2"], [2, 4], 20)
    (tmp_path / "map.json").write_text(js.dumps({"b": ["a", "p1"], "a": ["p2", None]}))
    fr = lp.Frames(str(tmp_path / "cur"), 18, 3, str(tmp_path / "past"), str(tmp_path / "map.json"))
    b = fr.batch([1, 0])
    assert b["feats"].shape == (2, 3, 4, 2)
    assert b["feats"][0, 1, 0, 0] == 10 and b["mask"][0, 1].tolist() == [True] * 4  # b's 0.5 s past = scene a
    assert b["feats"][0, 2, 0, 0] == 20 and b["mask"][0, 2].tolist() == [True, True, False, False]  # p1
    assert b["feats"][1, 1, 0, 0] == 21 and not b["mask"][1, 2].any()  # a: p2, then nothing 1.0 s earlier
    assert fr.coverage() == {"0.5s_earlier": 1.0, "1.0s_earlier": 0.5}
    import torch

    m = lp.Probe(d=2, w=8, queries=2, layers=3, per_entry=True)
    tb = {"feats": torch.from_numpy(b["feats"].view(np.int16)).view(torch.bfloat16).float(),
          "mask": torch.from_numpy(b["mask"]), "ego": torch.from_numpy(b["ego"])}
    assert m(tb["feats"], tb["mask"], tb["ego"]).shape == (2, 4)


def test_lidar_lead_finds_the_rear_of_a_box_in_the_corridor_and_tracks_its_speed():
    import lidar_lead as ll

    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(0, 70, 20000), rng.uniform(-6, 6, 20000), rng.normal(0.0, 0.03, 20000)]
    def car(rear, y=0.0):
        return np.c_[rng.uniform(rear, rear + 4.5, 400), rng.uniform(y - 0.9, y + 0.9, 400), rng.uniform(0.3, 1.5, 400)]
    side = car(12.0, y=3.5)  # a parked car beside the corridor: ignored
    P, cum = ll.path_of([[2.0 * k, 0.0] for k in range(1, 9)])  # straight ahead, 16 m, extended 60 m
    rear = ll.obstacle_rear(np.vstack([ground, side, car(20.0)]), P, cum)
    assert rear == pytest.approx(20.0, abs=0.1)
    assert ll.obstacle_rear(np.vstack([ground, side]), P, cum) is None
    # the same car seen from a frame 0.5 s earlier, when we were 5 m further back: moved into the current frame
    past = np.vstack([ground, car(16.0)])  # in that frame's coordinates: rear 16 m ahead, i.e. 11 m in ours
    moved = ll.to_current(past, (-5.0, 0.0, 0.0))
    assert ll.obstacle_rear(moved, P, cum) == pytest.approx(11.0, abs=0.1)
    tr = ll.track([20.0, 19.0, 18.0, 17.0])
    assert tr["joined"] == 4 and tr["speed"] == pytest.approx(2.0) and tr["accel"] == pytest.approx(0.0, abs=1e-9)
    assert ll.track([20.0, 19.0, 18.0, None]) == {"speed": pytest.approx(2.0), "accel": None, "joined": 3}
    assert ll.track([20.0, 19.0, 30.0, 17.0])["joined"] == 2  # a jump stops the joining
    assert ll.track([20.0, None, 18.0, 17.0]) is None  # no frame 0.5 s earlier: no lead
    assert ll.track([20.0, 40.0, None, None]) is None  # -40 m/s: rejected
    braking = ll.track([20.0 + 0.0, 20.0 - 5.0 * 0.5 - 0.5 * 2.0 * 0.25, 20.0 - 5.0 - 0.5 * 2.0 * 1.0, 20.0 - 7.5 - 0.5 * 2.0 * 2.25])
    assert braking["joined"] == 4 and braking["accel"] == pytest.approx(-2.0, abs=1e-6)
    assert braking["speed"] == pytest.approx(5.0, abs=1e-6)  # the current speed, not the window's average


def test_lidar_lead_box_class_names_the_box_under_a_point():
    import lidar_lead as ll

    boxes = [[20.0, 0.0, 0.5, 4.5, 2.0, 1.5, 0.0], [10.0, 3.0, 0.5, 0.6, 0.6, 1.7, 0.0]]
    names = ["vehicle", "pedestrian"]
    assert ll.box_class(boxes, names, 17.9, 0.1) == "vehicle"  # 0.15 m behind the rear: within the margin
    assert ll.box_class(boxes, names, 10.2, 3.1) == "pedestrian"
    assert ll.box_class(boxes, names, 30.0, 0.0) == "none"


def test_lidar_lead_skips_a_branch_over_the_road_and_finds_the_car_behind_it():
    import lidar_lead as ll

    rng = np.random.default_rng(1)
    ground = np.c_[rng.uniform(0, 70, 20000), rng.uniform(-6, 6, 20000), rng.normal(0.0, 0.03, 20000)]
    branch = np.c_[rng.uniform(12.0, 12.6, 20), rng.uniform(-0.2, 0.2, 20), rng.uniform(1.6, 2.4, 20)]
    car = np.c_[rng.uniform(25.0, 29.5, 400), rng.uniform(-0.9, 0.9, 400), rng.uniform(0.3, 1.5, 400)]
    P, cum = ll.path_of([[2.0 * k, 0.0] for k in range(1, 9)])
    pts = np.vstack([ground, branch, car])
    assert ll.obstacle_rear(pts, P, cum) == pytest.approx(12.0, abs=0.1)  # default settings: the branch counts
    st = ll.settings(["h_floor=1.0"])
    ob = ll.obstacle(pts, P, cum, st)
    assert ob["rear"] == pytest.approx(25.0, abs=0.1) and ob["skipped"] == 1
    assert ll.obstacle(pts, P, cum, ll.settings(["n_min=50"]))["rear"] == pytest.approx(25.0, abs=0.1)


def test_lidar_clusters_find_a_car_and_drop_a_branch_and_a_wall():
    pytest.importorskip("scipy")
    import narr_lidar_objects as lo

    rng = np.random.default_rng(2)
    ground = np.c_[rng.uniform(-5, 60, 30000), rng.uniform(-20, 20, 30000), rng.normal(0.0, 0.03, 30000)]
    car = np.c_[rng.uniform(15.0, 19.5, 500), rng.uniform(-0.9, 0.9, 500), rng.uniform(0.3, 1.5, 500)]
    branch = np.c_[rng.uniform(30.0, 30.8, 60), rng.uniform(-0.3, 0.3, 60), rng.uniform(1.8, 2.4, 60)]
    wall = np.c_[rng.uniform(5.0, 45.0, 3000), rng.uniform(9.0, 9.3, 3000), rng.uniform(0.3, 2.4, 3000)]
    cl = lo.clusters(np.vstack([ground, car, branch, wall]))
    assert len(cl) == 1
    b = cl[0]["box"]
    assert b[0] == pytest.approx(17.25, abs=0.2) and b[3] == pytest.approx(4.5, abs=0.3) and b[4] == pytest.approx(1.8, abs=0.2)


def test_full_size_grows_a_cars_visible_side_away_from_us():
    import narr_lidar_objects as lo

    # the visible back of a car 20 m ahead on the left: 0.6 m deep, 1.8 m wide, centred 3 m left
    b = lo.full_size([20.3, 3.0, 0.9, 0.6, 1.8, 1.2, 0.0])
    assert b[0] - b[3] / 2 == pytest.approx(20.0) and b[3] == pytest.approx(4.5)  # near face kept, grown away
    assert b[1] - b[4] / 2 == pytest.approx(2.1) and b[4] == pytest.approx(1.9)  # near side kept
    assert b[2] - b[5] / 2 == pytest.approx(0.3) and b[5] == pytest.approx(1.6)
    assert lo.full_size([10.0, 0.0, 1.0, 5.0, 2.0, 2.0, 0.0])[:2] == pytest.approx([10.0, 0.0])  # already full: unchanged


def test_overlap_guard_waits_for_crossing_traffic_only_when_the_plan_would_hit_it():
    import lead_guard as lg

    plan = [[5.0 * k, 0.0] for k in range(1, 9)]  # 10 m/s straight ahead
    # a car crossing from the right that reaches our lane 20 m ahead at t = 2 s, moving at 5 m/s
    crossing = [[20.0, -10.0, 4.5, 1.9, 0.0, 5.0, "vehicle"]]
    g, info = lg.overlap_guard(plan, crossing)
    assert info["capped"] and g[3][0] < 20.0 - 4.0  # at 2 s we wait short of the crossing point
    assert all(b[0] >= a[0] - 1e-9 for a, b in zip(g, g[1:]))  # never goes backwards
    # the same car 40 m ahead: it has crossed long before we get there
    g2, info2 = lg.overlap_guard(plan, [[40.0, -10.0, 4.5, 1.9, 0.0, 5.0, "vehicle"]])
    assert not info2["capped"] and g2 == [[round(x, 3), round(y, 3)] for x, y in plan]
    # a car in the next lane, parallel: never overlaps
    assert not lg.overlap_guard(plan, [[15.0, 3.6, 4.5, 1.9, 10.0, 0.0, "vehicle"]])[1]["capped"]


def test_track_clusters_gives_a_crossing_car_its_velocity_and_drops_unmatched_clusters():
    import lidar_lead as ll

    car = lambda x, y: {"x": x, "y": y, "L": 1.8, "W": 4.4, "big": True}
    post = lambda x, y: {"x": x, "y": y, "L": 0.3, "W": 0.3, "big": False}
    frames = [[car(20.0, -5.0), post(10.0, 3.0), post(30.0, 8.0)],   # now
              [car(20.0, -7.5), post(10.0, 3.0)],                      # 0.5 s earlier
              [car(20.0, -10.0)]]                                      # 1.0 s earlier
    users = ll.track_clusters(frames)
    c = next(u for u in users if u[6] == "vehicle")
    assert c[4] == pytest.approx(0.0, abs=1e-6) and c[5] == pytest.approx(5.0) and c[2] == 4.5 and c[3] == 1.9
    p = next(u for u in users if u[6] == "pedestrian")
    assert (p[0], p[4], p[5]) == (10.0, 0.0, 0.0)  # static: seen in the same place 0.5 s earlier
    assert len(users) == 2  # the post at 30 m was not there 0.5 s earlier: velocity unknown, left out
    assert len(ll.track_clusters(frames, moving_only=True)) == 1


def test_track_clusters_v2_keeps_a_consistent_mover_and_drops_jitter_and_bushes():
    import lidar_lead as ll

    car = lambda x, y: {"x": x, "y": y, "L": 1.8, "W": 4.4, "H": 1.4, "big": True}
    bush = lambda x, y: {"x": x, "y": y, "L": 2.0, "W": 1.6, "H": 0.8, "big": False}
    person = lambda x, y: {"x": x, "y": y, "L": 0.6, "W": 0.6, "H": 1.7, "big": False}
    frames = [[car(20.0, -5.0), bush(10.0, 3.0), person(15.0, 6.0)],
              [car(20.0, -7.5), bush(9.0, 3.2), person(15.0, 5.0)],
              [car(20.0, -10.0), bush(8.0, 3.4), person(15.0, 4.0)],
              [car(20.0, -12.5), bush(7.0, 3.6), person(15.0, 3.0)]]
    users = ll.track_clusters_v2(frames)
    names = sorted(u[6] for u in users)
    assert names == ["pedestrian", "vehicle"]  # the "moving" bush is not person-shaped
    car_u = next(u for u in users if u[6] == "vehicle")
    assert car_u[5] == pytest.approx(5.0) and car_u[2] == 4.5
    frames[3] = [car(20.0, -20.0), bush(7.0, 3.6), person(15.0, 3.0)]  # the oldest frame disagrees for the car
    assert [u[6] for u in ll.track_clusters_v2(frames)] == ["pedestrian"]


def test_split_long_cuts_a_queue_into_car_length_pieces_and_far_cars_need_fewer_points():
    pytest.importorskip("scipy")
    import narr_lidar_objects as lo

    rng = np.random.default_rng(3)
    ground = np.c_[rng.uniform(-5, 60, 30000), rng.uniform(-20, 20, 30000), rng.normal(0.0, 0.03, 30000)]
    queue = np.c_[rng.uniform(20.0, 38.0, 3000), rng.uniform(-0.9, 0.9, 3000), rng.uniform(0.3, 1.5, 3000)]  # 18 m: merged
    pts = np.vstack([ground, queue])
    assert lo.clusters(pts) == []
    pieces = lo.clusters(pts, split_long=True)
    assert len(pieces) == 3 and all(c["box"][3] <= 6.01 for c in pieces)
    assert lo.min_points(10.0, True) == 15 and lo.min_points(40.0, True) == 5 and lo.min_points(40.0, False) == 15


def test_past_frames_view_packs_past_images_oldest_first(tmp_path):
    import io
    import json as js
    import types
    import zipfile

    from PIL import Image

    import past_frames as pf

    def jpg():
        b = io.BytesIO()
        Image.new("RGB", (1920, 1080), (90, 120, 150)).save(b, format="JPEG")
        return b.getvalue()

    view, full, ext, out, plan = (tmp_path / n for n in ("view", "full", "ext", "out", "plan"))
    for d in (view, full, ext / "L" / "CAM_F0", plan):
        d.mkdir(parents=True)
    item = {"id": "openscene/L/t2", "image": "images/L/t2.jpg", "prompt": "p", "system": "s"}
    (view / "train.jsonl").write_text(js.dumps(item) + "\n")
    (view / "dev.jsonl").write_text("")
    (view / "view.json").write_text(js.dumps({"prompt_version": "pilot_v1.2"}))
    with zipfile.ZipFile(view / "images.zip", "w") as z:
        z.writestr("images/L/t2.jpg", b"current")
    with zipfile.ZipFile(full / "images.zip", "w") as z:
        z.writestr("images/L/t1.jpg", b"half-second-earlier")
    (ext / "L" / "CAM_F0" / "t0.jpg").write_bytes(jpg())
    (plan / "plan.json").write_text(js.dumps({"train": {"openscene/L/t2": [{"image": "images/L/t1.jpg"}, {"cam": "L/CAM_F0/t0.jpg"}]},
                                              "dev": {}}))
    pf.cmd_view(types.SimpleNamespace(view=str(view), full_view=str(full), plan=str(plan), extracted=str(ext), out=str(out)))
    got = js.loads((out / "train.jsonl").read_text().strip())
    assert got["past_images"] == ["past/L/t0.jpg", "images/L/t1.jpg"]  # 1.0 s earlier first
    with zipfile.ZipFile(out / "images.zip") as z:
        assert set(z.namelist()) == {"images/L/t2.jpg", "images/L/t1.jpg", "past/L/t0.jpg"}
        assert Image.open(io.BytesIO(z.read("past/L/t0.jpg"))).width == 640  # resized as views are
    assert js.loads((out / "view.json").read_text())["past_frames"]["offsets_s"] == [-1.0, -0.5]


def test_with_frames_orders_past_images_and_names_their_times():
    import importlib.util
    import os
    import sys as _sys

    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft"))
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch")
    import train_lora as tl

    it = {"image": "now.jpg", "past_images": ["m10.jpg", None], "prompt": "Front camera image (CAM_F0).\nEgo state: x."}
    assert tl.with_frames(it, 1) is it and tl.item_images(it) == ["now.jpg"]
    two = tl.with_frames(it, 2)
    assert two["frames"] == ["m10.jpg", "now.jpg"] and two["prompt"].startswith("Front camera images (CAM_F0) at -1.0 and 0 s")
    three = tl.with_frames(it, 3)
    assert three["frames"] == ["m10.jpg", "now.jpg", "now.jpg"]  # the missing 0.5 s frame repeats the current image
    assert three["prompt"].split("\n")[1] == "Ego state: x."
    msgs = tl.prompt_messages({**three, "system": "s"})
    assert [c["type"] for c in msgs[1]["content"]] == ["image", "image", "image", "text"]


def test_reason_labels_narration_gives_a_reason_only_when_slowing_for_a_road_user():
    import reason_labels as rl

    stop_path = [[0.5 * k / (k + 1), 0.0] for k in range(1, 9)]  # barely moving from 5 m/s: a stop
    item = {"target_xy": stop_path, "meta": {"speed": 5.0}}
    assert rl.narration(item, {"lead": ["car ahead braking"], "vru": [], "cut_in": []}) == "Narration: stop: car ahead braking."
    assert rl.narration(item, {"lead": [], "vru": [], "cut_in": []}) == "Narration: stop."
    cruise = {"target_xy": [[5.0 * 0.5 * k, 0.0] for k in range(1, 9)], "meta": {"speed": 5.0}}
    assert rl.narration(cruise, {"lead": ["slower car ahead"], "vru": [], "cut_in": []}) == "Narration: hold speed."


def test_reasoner_prompt_keeps_ego_and_route_and_score_counts_cues(tmp_path):
    import json as js
    import os
    import sys as _sys
    import types

    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft"))
    import reasoner as rs

    p = rs.reasoner_prompt("Front camera image (CAM_F0).\nEgo state: speed 3 m/s.\nPast poses (x ...): (0, 0).\n"
                           "Route command: turn left.\nPredict the path for the next 4 seconds.")
    assert p.split("\n") == ["Front camera images (CAM_F0) at -1.0, -0.5 and 0 s, oldest first.", "Ego state: speed 3 m/s.",
                             "Route command: turn left.", "Instructor's line:"]
    assert rs.cue_flags("Instructor: car ahead braking; pedestrian on right.") == {
        "car ahead": True, "stopped": False, "braking": True, "slower": False, "cut-in": False, "pedestrian": True, "bike": False}
    view = tmp_path / "v"
    view.mkdir()
    (view / "dev.jsonl").write_text("\n".join(js.dumps({"id": i, "target": t}) for i, t in
                                              (("a", "Instructor: car ahead stopped."), ("b", "Instructor: nothing notable."))))
    lines = tmp_path / "l.jsonl"
    lines.write_text("\n".join(js.dumps({"id": i, "line": t}) for i, t in
                               (("a", "Instructor: car ahead stopped."), ("b", "Instructor: bike on left."))))
    rs.cmd_score(types.SimpleNamespace(view=str(view), split="dev", lines=str(lines), out=str(tmp_path / "s.json")))
    s = js.loads((tmp_path / "s.json").read_text())
    assert s["exact_pct"] == 50.0 and s["nothing_notable_kept_pct"] == 0.0 and s["per_cue"]["bike"]["precision"] == 0.0


def test_pick_among_consensus_and_caution_rules():
    import pick_among as pa

    straight = np.array([[2.0 * k, 0.0] for k in range(1, 9)])
    slow = straight * 0.5
    odd = straight + np.array([0.0, 3.0])
    assert pa.consensus([straight, straight + 0.1, odd]) in (0, 1)  # the two that agree, not the outlier
    assert pa.caution([straight, slow], spread=2.0) == 1  # 8 m apart at 4 s: the one that travels least
    assert pa.caution([straight, straight * 0.95], spread=2.0) == 0  # 0.8 m apart: the default's
