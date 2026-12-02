"""R22's final pick (``pilot_sft/heads/final_pick.py``): which runs are candidates, their RL updates, the ensemble's
members and mean, and the tie rules."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import driver  # noqa: E402
import final_pick as fp  # noqa: E402


def make_run(root, name, start_run, start_w, updates, finished=True, saves=None):
    d = root / name
    d.mkdir(parents=True)
    j = {"args": {"updates": updates}, "start": {"run": str(root / start_run), "weights": start_w}}
    if finished:
        j["finished_updates"] = updates
    (d / "run.json").write_text(json.dumps(j))
    for u in saves if saves is not None else range(500, updates + 1, 500):
        (d / f"rl_{u}.pt").write_bytes(b"x")
    return d


@pytest.fixture
def heads(tmp_path, monkeypatch):
    monkeypatch.setitem(driver.P, "heads", str(tmp_path))
    return tmp_path


def test_candidates_follow_r22(heads):
    s0, s1, s2 = fp.SEEDS[0], fp.SEEDS[1], fp.SEEDS[2]
    make_run(heads, s0, "c-r152-l12-18-24", "epoch_10", 15000)
    make_run(heads, s1, "c-r152-l12-18-24-s1", "epoch_10", 5000)  # not continued: no plain candidate
    make_run(heads, s2, "c-r152-l12-18-24-s2", "epoch_10", 15000)
    make_run(heads, s1 + fp.CONF, s1, "rl_5000", 5000)  # R21's confirmation of seed 1
    make_run(heads, s2 + fp.CONF, s2, "rl_15000", 5000, finished=False)  # still running
    c = fp.candidates()
    assert [x["weights"] for x in c[0]] == ["avg_13000_15000"] and c[0][0]["rl_updates"] == 15000
    assert [(x["run"], x["weights"], x["rl_updates"]) for x in c[1]] == [(s1 + fp.CONF, "avg_3000_5000", 10000)]
    assert [x["run"] for x in c[2]] == [s2]


def test_r23_follow_ups_are_candidates_and_the_ensemble_takes_each_seeds_best(heads):
    s0, s1, s2 = fp.SEEDS[0], fp.SEEDS[1], fp.SEEDS[2]
    for s, run in fp.SEEDS.items():
        make_run(heads, run, f"sft{s}", "epoch_10", 15000)
        make_run(heads, run + fp.SCN, run, "avg_13000_15000", 5000)
    c = fp.candidates()
    assert [(x["run"], x["rl_updates"]) for x in c[2]] == [(s2, 15000), (s2 + fp.SCN, 20000)]
    rows = [{**x, "seed": s, "navdev": nd} for s, nd in ((0, (88.2, 88.0)), (1, (87.9, 88.4)), (2, (88.6, 88.6)))
            for x, nd in zip(c[s], nd)]
    members = fp.ensemble_members(rows)
    assert [m["run"] for m in members] == [s0, s1 + fp.SCN, s2]  # seed 2's tie goes to fewer RL updates


def test_a_confirmation_from_a_weight_average_counts_its_updates(heads):
    s2 = fp.SEEDS[2]
    make_run(heads, s2, "c-r152-l12-18-24-s2", "epoch_10", 15000)
    make_run(heads, s2 + fp.CONF, s2, "avg_13000_15000", 5000)
    c = fp.candidates()[2]
    assert [(x["run"], x["rl_updates"]) for x in c] == [(s2, 15000), (s2 + fp.CONF, 20000)]


def test_no_ensemble_without_every_seed(heads):
    make_run(heads, fp.SEEDS[0], "c-r152-l12-18-24", "epoch_10", 15000)
    make_run(heads, fp.SEEDS[2], "c-r152-l12-18-24-s2", "epoch_10", 15000)
    c = fp.candidates()
    rows = [{**x, "seed": s, "navdev": 88.0} for s in c for x in c[s]]
    assert fp.ensemble_members(rows) is None


def test_a_run_missing_one_of_its_last_saves_is_no_candidate(heads):
    make_run(heads, fp.SEEDS[2], "c-r152-l12-18-24-s2", "epoch_10", 15000, saves=[13000, 14000, 14500, 15000])
    assert fp.candidates()[2] == []


def test_each_ensemble_composition_has_its_own_folder(heads):
    a = [{"run": "r0", "weights": "avg_13000_15000"}, {"run": "r1", "weights": "avg_13000_15000"}]
    b = [{"run": "r0-scn", "weights": "avg_3000_5000"}, {"run": "r1", "weights": "avg_13000_15000"}]
    assert fp.ensemble_dir(a, "navdev") == fp.ensemble_dir(list(a), "navdev")
    assert fp.ensemble_dir(a, "navdev") != fp.ensemble_dir(b, "navdev")  # a cached score cannot be reused
    assert fp.ensemble_dir(a, "navdev") != fp.ensemble_dir(a, "navtest")


def test_choose_takes_the_highest_then_breaks_close_ties():
    rows = [{"name": "a", "navdev": 88.50, "ensemble": False, "rl_updates": 15000},
            {"name": "e", "navdev": 89.20, "ensemble": True, "rl_updates": 45000},
            {"name": "b", "navdev": 89.15, "ensemble": False, "rl_updates": 20000},
            {"name": "c", "navdev": 89.12, "ensemble": False, "rl_updates": 15000}]
    assert fp.choose(rows)["name"] == "c"  # within 0.10 of 89.20: single over ensemble, then fewer RL updates
    assert fp.choose(rows[:2])["name"] == "e"  # 0.70 apart: the higher wins


def test_write_mean_averages_waypoints_per_scene(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, x in ((a, 0.0), (b, 2.0)):
        d.mkdir()
        (d / "shard_000_of_001.jsonl").write_text(
            json.dumps({"token": "t1", "waypoints": [[x, 1.0]] * 8}) + "\n"
            + json.dumps({"token": "t2" if d == a else "t3", "waypoints": [[x, 0.0]] * 8}) + "\n")
    out = fp.write_mean([str(a), str(b)], str(tmp_path / "m"))
    rows = [json.loads(l) for l in (Path(out) / "shard_000_of_001.jsonl").read_text().splitlines()]
    assert [r["token"] for r in rows] == ["t1"]  # only scenes every member has
    assert np.allclose(rows[0]["waypoints"], [[1.0, 1.0]] * 8)


def test_r26_two_level_mean_weighs_each_seed_equally():
    """R26: each seed's members are averaged first, then the seeds, so a seed with 3 members weighs as one with 1."""
    import r26_pick

    a = {"t": np.zeros((8, 2)), "u": np.zeros((8, 2))}
    b = {"t": np.full((8, 2), 3.0)}
    c = {"t": np.full((8, 2), 6.0), "u": np.ones((8, 2))}
    got = r26_pick.two_level_mean({0: [a, b, b], 1: [c]})
    assert list(got) == ["t"]  # only scenes every member has
    assert np.allclose(got["t"], (2.0 + 6.0) / 2)  # seed 0's mean is 2, seed 1's is 6
    assert r26_pick.member("run", "avg_8000_10000") == {"run": "run", "weights": "avg_8000_10000", "lo": 8000, "hi": 10000}


def test_r26_navtest_refuses_without_a_navdev_win_or_twice(tmp_path, monkeypatch):
    import r26_pick

    monkeypatch.setitem(driver.P, "heads", str(tmp_path))
    (tmp_path / "choices").mkdir()
    out = tmp_path / "choices" / r26_pick.OUT
    out.write_text(json.dumps({"wins": False}))
    with pytest.raises(SystemExit):
        r26_pick.navtest()
    out.write_text(json.dumps({"wins": True, "navtest": 90.0}))
    with pytest.raises(SystemExit):
        r26_pick.navtest()


def test_r28_choose_takes_fewest_collisions_among_near_ties():
    """R28: highest navdev PDMS, but candidates within 0.20 tie and the fewest collision scenes wins."""
    import single_pick as sp

    rows = [{"name": "a", "rl_updates": 15000, "navdev": {"pdms": 88.58, "collision_pct": 2.0}},
            {"name": "b", "rl_updates": 25000, "navdev": {"pdms": 88.40, "collision_pct": 1.5}},
            {"name": "c", "rl_updates": 20000, "navdev": {"pdms": 88.30, "collision_pct": 0.5}}]
    assert sp.choose(rows)["name"] == "b"  # c is 0.28 below the top: not a tie
    rows[1]["navdev"]["collision_pct"] = 2.0
    assert sp.choose(rows)["name"] == "a"  # equal collisions: fewer RL updates


def test_r28_soup_is_the_uniform_average_of_checkpoints(tmp_path):
    import torch
    import single_pick as sp

    files = []
    for i, v in enumerate((1.0, 2.0, 6.0)):
        f = tmp_path / f"m{i}.pt"
        torch.save({"config": {"kind": "flow"}, "stats": {}, "model": {"w": torch.full((2,), v), "step": torch.tensor(i)}}, f)
        files.append(str(f))
    out = sp.average_files(files, str(tmp_path / "soup" / "soup.pt"))
    w = torch.load(out, weights_only=False)
    assert torch.allclose(w["model"]["w"], torch.full((2,), 3.0)) and int(w["model"]["step"]) == 2
    assert w["epoch"] == "soup" and w["averaged"] == files and w["config"] == {"kind": "flow"}
