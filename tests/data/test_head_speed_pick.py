"""R31's speed-calibrated single model (``pilot_sft/heads/speed_pick.py``): the slowed path keeps its shape, and the
pick takes the fewest navdev_all collisions among speeds that keep navdev PDMS."""

import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import speed_pick as spk  # noqa: E402


def arc(pts):
    p = [(0.0, 0.0)] + [tuple(x) for x in pts]
    return [sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(p[: i + 1], p[1 : i + 1])) for i in range(1, len(p))]


def test_full_speed_is_the_same_path():
    wps = [[1.0, 0.0], [2.0, 0.5], [3.0, 1.5]]
    assert spk.slow_path(wps, 1.0) == wps


def test_straight_path_scales_every_waypoint():
    wps = [[2.0 * (i + 1), 0.0] for i in range(8)]
    out = spk.slow_path(wps, 0.9)
    assert out == [[round(1.8 * (i + 1), 3), 0.0] for i in range(8)]


def test_curved_path_keeps_its_shape_and_scales_arc_length():
    wps = [[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [2.0, 2.0]]  # a right-angle turn
    out = spk.slow_path(wps, 0.5)
    want = [0.5 * s for s in arc(wps)]
    assert arc(out) == pytest.approx(want, abs=2e-3)
    # every slowed point lies on the original polyline: here on y = 0 or x = 2
    assert all(abs(p[1]) < 1e-9 or abs(p[0] - 2.0) < 1e-9 for p in out)


def test_choose_skips_speeds_that_lose_navdev_pdms_then_takes_fewest_collisions():
    rows = [{"speed": 1.0, "navdev": {"pdms": 89.46}, "navdev_all": {"collision_scenes": 30}},
            {"speed": 0.97, "navdev": {"pdms": 89.41}, "navdev_all": {"collision_scenes": 10}},  # below the model
            {"speed": 0.92, "navdev": {"pdms": 90.01}, "navdev_all": {"collision_scenes": 22}},
            {"speed": 0.88, "navdev": {"pdms": 89.63}, "navdev_all": {"collision_scenes": 18}},
            {"speed": 0.85, "navdev": {"pdms": 89.61}, "navdev_all": {"collision_scenes": 18}}]
    assert spk.choose(rows, 89.46)["speed"] == 0.88  # 0.97 excluded; 0.88 and 0.85 tie on collisions, 0.88 scores more


def test_choose_can_keep_full_speed():
    rows = [{"speed": 1.0, "navdev": {"pdms": 89.46}, "navdev_all": {"collision_scenes": 5}},
            {"speed": 0.9, "navdev": {"pdms": 89.70}, "navdev_all": {"collision_scenes": 6}}]
    assert spk.choose(rows, 89.46)["speed"] == 1.0


def test_r31_distillation_teaches_the_slowed_paths_from_the_soup():
    """R31's distillation: the teacher is the soup's paths at speed f; the student starts from the soup."""
    import numpy as np
    import distill

    assert distill.speed_names(0.85) == ("distill_s085", "c-r152-l12-18-24-s2-soup-s085")
    paths = np.array([[[2.0 * (i + 1), 0.0] for i in range(8)]], dtype=np.float32)
    assert np.allclose(distill.slow_all(paths, 0.85)[0, :, 0], [1.7 * (i + 1) for i in range(8)], atol=1e-3)
    body = distill.speed_job_body(0.85)
    assert "--init $H/c-r152-l12-18-24-s2-soup/soup.pt --targets $D/teacher_paths.npy --epochs 4" in body
    assert "distill.py speed-teacher --speed 0.85" in body and "--out $H/c-r152-l12-18-24-s2-soup-s085" in body


def test_b_eval_writes_slowed_paths_next_to_the_originals(tmp_path):
    """RL_PLAN step B's measure: a run's navdev paths at speed f go to single_s<f> beside single/."""
    import json as js
    import b_eval

    src = tmp_path / "steps2" / "single"
    src.mkdir(parents=True)
    (src / "shard_000_of_001.jsonl").write_text(js.dumps({"token": "t", "waypoints": [[2.0 * (i + 1), 0.0] for i in range(8)]}) + "\n")
    dst = b_eval.slowed_folder(str(src), 0.85)
    assert dst.endswith("single_s085")
    row = js.loads(open(dst + "/shard_000_of_001.jsonl").read())
    assert row["token"] == "t" and row["waypoints"][0] == [1.7, 0.0] and row["waypoints"][-1] == [13.6, 0.0]
