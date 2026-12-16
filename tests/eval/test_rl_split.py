"""navsim_eval/rl_split.py (docs/archive/HEADS_PLAN.md R24): the v1-hard training scenes outside navtrain, as NAVSIM scene
filters in whole-log parts. Pure: no NAVSIM import."""

import json

import pytest

from navsim_eval import navdev_split, rl_split

L1 = "2021.05.12.19.36.12_veh-35_00005_00204"
L2 = "2021.05.12.19.36.12_veh-35_00215_00405"  # same drive as L1
L3 = "2021.06.07.11.59.52_veh-38_02283_02464"
L4 = "2021.09.14.13.25.10_veh-45_01100_01300"


def rows(path, pairs):
    path.write_text("".join(json.dumps({"id": f"openscene/{l}/{t}"}) + "\n" for l, t in pairs))
    return str(path)


def test_drive_is_date_and_vehicle():
    assert rl_split.drive(L1) == "2021.05.12.19.36.12_veh-35" == rl_split.drive(L2)
    assert rl_split.drive("2021.05.12.19.36.12_veh-35") == "2021.05.12.19.36.12_veh-35"
    with pytest.raises(ValueError):
        rl_split.drive("not-a-log")


def test_extra_pairs_drops_cached_tokens_excluded_drives_and_repeats():
    ids = [(L1, "a"), (L1, "b"), (L3, "c"), (L4, "d"), (L4, "d"), (L2, "e")]
    keep = rl_split.extra_pairs(ids, minus=[(L1, "a")], exclude_drives=[rl_split.drive(L3)])
    assert keep == [(L1, "b"), (L2, "e"), (L4, "d")]
    assert rl_split.extra_pairs(ids, minus=[]) == sorted(set(ids))


def test_parts_keep_whole_logs_and_balance_counts():
    pairs = [(L1, f"a{i}") for i in range(5)] + [(L2, f"b{i}") for i in range(3)] + [(L3, f"c{i}") for i in range(2)] \
        + [(L4, "d0")]
    parts = rl_split.parts_by_log(pairs, 2)
    assert sorted(p for part in parts for p in part) == sorted(pairs)
    logs = [{l for l, _ in part} for part in parts]
    assert not logs[0] & logs[1]  # no log is split across parts
    assert sorted(len(p) for p in parts) == [5, 6]
    assert rl_split.parts_by_log(pairs, 2) == parts  # deterministic
    assert rl_split.parts_by_log(pairs, 1) == [sorted(pairs)]


def test_main_writes_scene_filters_and_tokens(tmp_path, monkeypatch, capsys):
    out = tmp_path / "train_test_split"
    monkeypatch.setattr(rl_split, "OUT", str(out))
    monkeypatch.setattr(navdev_split, "OUT", str(out))
    ids = rows(tmp_path / "hard.jsonl", [(L1, "t1"), (L1, "t2"), (L3, "t3"), (L4, "t4"), (L2, "t5")])
    nav = rows(tmp_path / "nt.jsonl", [(L1, "t1")])
    dev = rows(tmp_path / "dev.jsonl", [(L3, "x9")])
    toks = tmp_path / "tokens.txt"
    monkeypatch.setattr("sys.argv", ["rl_split.py", "--ids", ids, "--minus", nav, "--exclude-drives", dev,
                                     "--name", "v1hard_extra", "--parts", "2", "--tokens-out", str(toks)])
    rl_split.main()
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert res["kept"] == 3 and res["excluded_drives"] == 1 and sum(res["parts"].values()) == 3
    assert toks.read_text().split() == ["t2", "t5", "t4"]  # sorted by (log, token)
    a = (out / "scene_filter" / "v1hard_extra_a.yaml").read_text()
    b = (out / "scene_filter" / "v1hard_extra_b.yaml").read_text()
    for y in (a, b):
        assert "num_future_frames: 10" in y and "frame_interval: 1" in y and "has_route: true" in y
        assert "t3" not in y and "t1" not in y
    assert ("'t2'" in a) != ("'t2'" in b) and ("'t5'" in a) != ("'t5'" in b)  # each scene in exactly one part
    assert (out / "v1hard_extra_a.yaml").read_text().splitlines()[1:] == [
        "defaults:", "  - scene_filter: v1hard_extra_a", "", "data_split: trainval"]
