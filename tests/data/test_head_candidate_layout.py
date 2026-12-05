"""``pilot_sft/heads/candidate_layout.py``: several models' folders laid out as one R14 candidate folder (RL_PLAN step F)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import candidate_layout as cl  # noqa: E402


def write(folder, rows):
    folder.mkdir(parents=True)
    (folder / cl.SHARD).write_text("".join(json.dumps({"token": t, "waypoints": w}) + "\n" for t, w in rows))


def read(folder):
    return [json.loads(x) for x in (folder / cl.SHARD).read_text().splitlines()]


def test_layout_names_order_and_common_scenes(tmp_path):
    straight = [[float(i), 0.0] for i in range(1, 9)]
    write(tmp_path / "a", [("t1", straight), ("t2", straight), ("t3", straight)])
    write(tmp_path / "b", [("t3", straight), ("t1", straight)])
    write(tmp_path / "c", [("t1", straight), ("t3", straight), ("t9", straight)])
    info = cl.layout([str(tmp_path / x) for x in "abc"], ["default", "e1", "e2"], 1.0, str(tmp_path / "out"))
    assert info["scenes"] == 2 and info["selector_args"] == {"scale": 1.0, "k": 2}
    assert info["dropped"] == {"default": 1, "e1": 0, "e2": 1}
    assert [info["folders"][d]["model"] for d in ("single", "sample_0", "sample_1")] == ["default", "e1", "e2"]
    for d in ("single", "sample_0", "sample_1"):
        assert [r["token"] for r in read(tmp_path / "out" / d)] == ["t1", "t3"]  # the first folder's order
    assert json.loads((tmp_path / "out" / "layout.json").read_text())["scenes"] == 2


def test_layout_speed_step(tmp_path):
    straight = [[float(i), 0.0] for i in range(1, 9)]
    write(tmp_path / "a", [("t1", straight)])
    write(tmp_path / "b", [("t1", straight)])
    cl.layout([str(tmp_path / "a"), str(tmp_path / "b")], ["default", "e1"], 0.5, str(tmp_path / "out"))
    for d in ("single", "sample_0"):
        w = read(tmp_path / "out" / d)[0]["waypoints"]
        assert [round(p[0], 3) for p in w] == [0.5 * i for i in range(1, 9)]
