"""``pilot_sft/heads/hold_cnn.py`` (RL_PLAN step H): the teacher's labels and applying predicted fractions (pure parts)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import hold_cnn as hc  # noqa: E402

STRAIGHT = [[2.0 * (k + 1), 0.0] for k in range(8)]  # 4 m/s straight ahead, 16 m at 4 s


def test_fractions_and_car_ahead():
    assert hc.fractions(STRAIGHT, STRAIGHT) == [1.0] * 8
    half = [[p[0] / 2, 0.0] for p in STRAIGHT]
    assert hc.fractions(STRAIGHT, half) == [0.5] * 8
    still = [[0.0, 0.0]] * 8
    assert hc.fractions(still, still) == [1.0] * 8  # a plan that does not move holds nothing
    assert hc.car_ahead([[30.0, 0.5, 4.5, 3.0, None], [12.0, -1.0, 4.5, 0.0, -1.5], [8.0, 3.0, 4.5, 0.0, None]]) == [12.0, 0.0, -1.5]
    assert hc.car_ahead([[50.0, 0.0, 4.5, 3.0, None]]) is None


def test_teacher_holds_behind_a_stopped_car_and_not_without_one():
    stopped = [[14.0, 0.0, 4.5, 0.0, None]]
    g = hc.teacher(STRAIGHT, stopped, [])
    fr = hc.fractions(STRAIGHT, g)
    assert abs(fr[-1] - 5.75 / 16.0) < 0.01  # capped at 14 - 4.5/2 - 4.0 (front) - 2.0 (gap) = 5.75 m
    assert fr[0] == 1.0  # the first 2 m are still allowed
    assert hc.fractions(STRAIGHT, hc.teacher(STRAIGHT, [], [])) == [1.0] * 8
    # a pedestrian standing in our path 10 m ahead: the overlap guard holds back
    ped = [[10.0, 0.0, 0.6, 0.6, 0.0, 0.0, "pedestrian"]]
    assert min(hc.fractions(STRAIGHT, hc.teacher(STRAIGHT, [], ped))) < 1.0


def test_apply_fractions():
    out = hc.apply_fractions(STRAIGHT, [0.5] * 8)
    assert [p[0] for p in out] == [1.0 * (k + 1) for k in range(8)]
    out = hc.apply_fractions(STRAIGHT, [1.0, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # never decreasing, never above the plan
    d = [p[0] for p in out]
    assert d == sorted(d) and all(x <= p[0] + 1e-9 for x, p in zip(d, STRAIGHT)) and d[1] == 2.0
    assert hc.apply_fractions(STRAIGHT, [0.5] * 7 + [0.95], below=0.9) == STRAIGHT  # 4-s fraction not below 0.9


def test_labels_command(tmp_path):
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / hc.SHARD).write_text(json.dumps({"token": "a", "waypoints": STRAIGHT}) + "\n"
                                               + json.dumps({"token": "b", "waypoints": STRAIGHT}) + "\n")
    (tmp_path / "leads.json").write_text(json.dumps({"scenes": {"a": [[14.0, 0.0, 4.5, 0.0, None]], "b": []}}))
    (tmp_path / "users.json").write_text(json.dumps({"scenes": {"a": [], "b": []}}))

    class A:
        plans, leads, users, out = str(tmp_path / "plans"), str(tmp_path / "leads.json"), str(tmp_path / "users.json"), str(tmp_path / "l.json")
        paths_out = str(tmp_path / "teacher")
    hc.cmd_labels(A)
    d = json.loads((tmp_path / "l.json").read_text())
    assert d["settings"]["scenes"] == 2 and d["settings"]["held"] == 1
    assert d["scenes"]["b"]["frac"] == [1.0] * 8 and d["scenes"]["a"]["lead"] == [14.0, 0.0, None]
    rows = [json.loads(x) for x in (tmp_path / "teacher" / hc.SHARD).read_text().splitlines()]
    assert [r["token"] for r in rows] == ["a", "b"] and rows[1]["waypoints"] == STRAIGHT and rows[0]["waypoints"][-1][0] < 6.0


def test_navtest_rows(tmp_path):
    (tmp_path / "past" / "cam_f0").mkdir(parents=True)
    (tmp_path / "past" / "cam_f0" / "p1.jpg").write_bytes(b"x")
    inputs = [{"id": "a", "image": "/img/a.jpg"}, {"id": "b", "image": "/img/b.jpg"}]
    (tmp_path / "inputs.json").write_text(json.dumps(inputs))
    # a: 0.5 s earlier is navtest scene b, 1.0 s earlier only in the past folder; b: no past frames
    (tmp_path / "past" / "past_map.json").write_text(json.dumps({"a": ["b", "p1"], "b": [None, None]}))
    (tmp_path / "meta.jsonl").write_text(json.dumps({"id": "a", "ego": [1.0] * 19}) + "\n" + json.dumps({"id": "b", "ego": [2.0] * 19}) + "\n")
    rows = hc.navtest_rows(str(tmp_path / "inputs.json"), str(tmp_path / "past"), str(tmp_path / "meta.jsonl"))
    assert rows["a"]["frames"] == [str(tmp_path / "past" / "cam_f0" / "p1.jpg"), "/img/b.jpg", "/img/a.jpg"]
    assert rows["b"]["frames"] == ["/img/b.jpg"] * 3 and rows["b"]["ego"] == [2.0] * 19
