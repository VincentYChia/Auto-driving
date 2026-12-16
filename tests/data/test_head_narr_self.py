"""NARRATION_PLAN N7: ``narr_detect.py`` (ground homography, N1-format records) and ``narr_self.py`` (scoring)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_detect as nd  # noqa: E402
import narr_eval as ne  # noqa: E402
import narr_mask as nm  # noqa: E402
import narr_self as ns  # noqa: E402

# a forward camera 1.5 m above flat ground, focal 500 px, centre (320, 180): u = 320 - 500 y / x, v = 180 + 750 / x
G = np.array([[320.0, -500.0, 0.0], [180.0, 0.0, 750.0], [1.0, 0.0, 0.0]])
H_TRUE = np.linalg.inv(G)


def project(x, y):
    p = G @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def test_fit_recovers_a_homography():
    rng = np.random.default_rng(0)
    scenes = {}
    for k in range(60):
        x, y = rng.uniform(5, 50), rng.uniform(-10, 10)
        u, v = project(x, y)
        scenes[f"t{k}"] = {"objects": [{"x": x, "y": y, "rect": [u - 10, v - 20, u + 10, v]}]}
    res = nd.fit(scenes)
    assert res["median_error_m"] < 0.01
    g = nd.to_ground(res["H"], *project(20.0, 3.0))
    assert abs(g[0] - 20.0) < 0.01 and abs(g[1] - 3.0) < 0.01


def test_scene_record_keeps_road_users_and_marks_the_car_ahead():
    H = H_TRUE.tolist()
    u1, v1 = project(15.0, 0.5)   # a car ahead in our lane
    u2, v2 = project(10.0, 6.0)   # a person on the left
    u3, v3 = project(80.0, 0.0)   # too far
    dets = [("car", 0.9, [u1 - 30, v1 - 30, u1 + 30, v1]), ("person", 0.8, [u2 - 5, v2 - 30, u2 + 5, v2]),
            ("car", 0.9, [u3 - 10, v3 - 10, u3 + 10, v3]), ("dog", 0.9, [10, 10, 40, 40]), ("car", 0.3, [0, 0, 50, 50])]
    rec = nd.scene_record(dets, H, 5.0, lead_x=40.0, lane_y=1.8)
    names = [(o["name"], o["lead"]) for o in rec["objects"]]
    assert names == [("pedestrian", False), ("vehicle", True)]
    assert all("ctrl" in o for o in rec["objects"])


def test_match_and_score():
    truth_objs = [{"track": "a", "rect": [100, 100, 200, 180]}, {"track": "b", "rect": [300, 100, 340, 180]}]
    assert ns.match([105, 102, 198, 178], truth_objs) == "a"
    assert ns.match([500, 100, 540, 180], truth_objs) is None
    T = {"s1": {"main": "a", "causal": {"a"}}, "s2": {"main": None, "causal": set()}, "s3": {"main": "b", "causal": {"b"}}}
    ts = {k: {"log": f"log{k}", "objects": truth_objs} for k in T}
    r = ns.score(T, {"s1": "a", "s2": None, "s3": "unlisted"}, ts)
    assert r["outcomes"] == {"right": 2, "wrong cause": 1} and r["named_unlisted"] == 1


def test_fixed_bands_and_gray_fill():
    b = {"edges": [100.0, 1000.0], "p90": {"0": 0.5, "1": 2.5, "2": 4.0}}
    edges, band, p90 = ne.fixed_bands(b)
    assert band(50) == 0 and band(500) == 1 and band(5000) == 2 and p90[1] == 2.5
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    out = nm.fill_gray(img, [[2, 3, 6, 8]])
    assert out[5, 4, 0] == 128 and out[0, 0, 0] == 0 and img[5, 4, 0] == 0


def test_box_map_and_fit():
    det = {"t": {"objects": [{"name": "vehicle", "rect": [100, 100, 140, 130]}]}}
    truth = {"t": {"objects": [{"name": "vehicle", "track": "a", "rect": [95, 96, 150, 134]}]}}
    m = nd.fit_boxes(det, truth)
    assert m["vehicle"]["w"] == round(55 / 40, 3) and m["vehicle"]["h"] == round(38 / 30, 3) and m["vehicle"]["dy"] == 4.0
    r = nd.map_box([100, 100, 140, 130], "car", m)
    assert abs((r[2] - r[0]) - 55) < 1e-6 and abs(r[3] - 134) < 1e-6
    assert nd.map_box([1, 2, 3, 4], "car", None) == [1, 2, 3, 4]


def test_attach_pairs_each_detection_once():
    truth = {"t": {"objects": [{"name": "vehicle", "rect": [100, 100, 140, 130]}, {"name": "vehicle", "rect": [102, 100, 142, 130]},
                               {"name": "pedestrian", "rect": [300, 100, 310, 130]}]}}
    det = {"t": {"objects": [{"name": "vehicle", "rect": [101, 100, 141, 130]}, {"name": "vehicle", "rect": [400, 0, 410, 10]}]}}
    assert nd.attach(truth, det) == 1
    assert sum("det_rect" in o for o in truth["t"]["objects"]) == 1


def test_control_record():
    dets = [("traffic light", 0.8, [300, 20, 310, 45]), ("car", 0.9, [100, 200, 160, 240]), ("stop sign", 0.2, [50, 50, 60, 60]),
            ("traffic light", 0.6, [400, 30, 405, 40])]
    rec = nd.control_record(dets, 5.0, 0.3)
    assert [o["name"] for o in rec["objects"]] == ["traffic light", "traffic light"]
    assert rec["objects"][0]["rect"] == [300, 20, 310, 45] and "ctrl" in rec["objects"][0]
    from narr_replay import noun
    assert noun(rec["objects"][0]) == "the traffic light"
