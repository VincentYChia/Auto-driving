"""R21's RL screen (``pilot_sft/heads/rl_screen.py``): the 2^(4-1) design, its effects and adoption rule, the skip
list, the weight average, and ``rl_head.py``'s screen options end to end on CPU."""

import json
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
HEADS = HERE.parents[1] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))
sys.path.insert(0, str(HERE))

import rl_screen  # noqa: E402
from test_head_rl_train import fake_server  # noqa: E402
from test_head_train import make_split, run  # noqa: E402


def test_design_is_a_resolution_iv_half_fraction_with_the_plain_run_first():
    d = np.array(rl_screen.design(), dtype=float)
    assert d.shape == (8, 4) and tuple(d[0]) == (-1, -1, -1, -1)
    assert len({tuple(r) for r in d}) == 8
    assert np.all(d[:, 3] == d[:, 0] * d[:, 1] * d[:, 2])
    two = [d[:, i] * d[:, j] for i in range(4) for j in range(i + 1, 4)]
    for i in range(4):  # every main effect is balanced and orthogonal to the others and to every two-factor column
        assert d[:, i].sum() == 0
        assert all(abs(d[:, i] @ d[:, j]) == 0 for j in range(4) if j != i)
        assert all(abs(d[:, i] @ t) == 0 for t in two)


def test_levels_of_the_plain_run_are_c6s_recipe():
    lv = rl_screen.levels((-1, -1, -1, -1), 11.7)
    assert lv == {"lr": 1e-5, "bc": 11.7, "sde_a": 0.7, "scenes": "all"}
    assert rl_screen.levels((1, 1, 1, 1), 11.7) == {"lr": 3e-5, "bc": 11.7 / 4, "sde_a": 1.0, "scenes": "informative"}


def test_effects_recover_a_planted_main_effect_and_the_rule_adopts_only_it():
    rng = np.random.default_rng(0)
    signs = rl_screen.design()
    n = 400
    base = rng.uniform(0.7, 1.0, size=n)
    Y = np.array([base + 0.004 * s[0] + rng.normal(0, 0.001, n) for s in signs])  # lr: +0.8 points (+1 vs -1)
    groups = [f"d{i % 10}" for i in range(n)]
    eff = rl_screen.effects(Y, signs, groups)
    assert abs(eff["lr"]["effect"] - 0.8) < 0.05
    assert all(abs(eff[f]["effect"]) < 0.1 for f in ("bc", "sde_a", "scenes"))
    lo, hi = eff["lr"]["drive_interval"]
    assert lo < eff["lr"]["effect"] < hi
    assert rl_screen.adopt(eff) == {"lr": True, "bc": False, "sde_a": False, "scenes": False}


def test_a_main_effect_no_larger_than_the_interaction_noise_is_not_adopted():
    eff = {"lr": {"effect": 0.6}, "bc": {"effect": -0.7}, "sde_a": {"effect": 0.2}, "scenes": {"effect": 0.9},
           "lr x bc": {"effect": 0.1}, "lr x sde_a": {"effect": -0.7}, "lr x scenes": {"effect": 0.3}}
    assert rl_screen.adopt(eff) == {"lr": False, "bc": False, "sde_a": False, "scenes": True}


def test_all_perfect_tokens_needs_every_candidate_at_one(tmp_path):
    f = tmp_path / "c.jsonl"
    rows = [("t1", [1.0, 1.0, 1.0]), ("t2", [1.0, 0.99, 1.0]), ("t3", [0.0, 0.0, 0.0])]
    lines = [json.dumps({"token": t, "names": ["single", "s0", "s1"], "results": [{"score": x} for x in s]})
             for t, s in rows]
    lines.append(json.dumps({"token": "t4", "names": ["single"], "results": [{"score": 1.0, "error": "x"}]}))
    f.write_text("\n".join(lines) + "\n")
    assert rl_screen.all_perfect_tokens(str(f)) == ["t1"]


def test_weight_average_of_saves(tmp_path):
    import torch
    for u, x in ((500, 1.0), (1000, 2.0), (1500, 6.0)):
        torch.save({"config": {"kind": "flow"}, "stats": {}, "epoch": f"rl_{u}",
                    "model": {"w": torch.full((2,), x), "step": torch.tensor(u)}}, tmp_path / f"rl_{u}.pt")
    p = rl_screen.average(str(tmp_path), 500, 1500)
    w = torch.load(p, weights_only=False)
    assert torch.allclose(w["model"]["w"], torch.full((2,), 3.0)) and int(w["model"]["step"]) == 1500
    assert w["epoch"] == "avg_500_1500" and w["averaged"] == ["rl_500", "rl_1000", "rl_1500"]


@pytest.fixture
def queue_dirs(tmp_path, monkeypatch):
    import driver
    heads = tmp_path / "heads"
    for k, v in {"heads": heads, "queue": tmp_path / "q" / "pending", "queue_root": tmp_path / "q",
                 "queue2_root": tmp_path / "q2"}.items():
        monkeypatch.setitem(driver.P, k, str(v))
    for seed, run, _, _ in rl_screen.CONFIRM:
        (heads / run).mkdir(parents=True)
        (heads / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    (heads / rl_screen.SCREEN).mkdir(parents=True)
    return tmp_path


def test_confirm_queues_seed_2_first_with_the_adopted_levels(queue_dirs):
    adopted = {"lr": False, "bc": True, "sde_a": False, "scenes": True}
    (queue_dirs / "heads" / rl_screen.SCREEN / "r21_screen.json").write_text(json.dumps({"adopted": adopted}))
    rl_screen.confirm()
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name.split("_")[0] for j in jobs] == ["502conf1s2", "502conf2s0", "502conf3s1"]
    s2, s0, s1 = (j.read_text() for j in jobs)
    assert "--weights avg_13000_15000" in s2 and "--updates 5000" in s2 and "--seed 2" in s2
    assert "--bc-weight 3" in s2  # seed 2's own weight (12) times a quarter
    assert "--lr 1e-05" in s2 and "--sde-a 0.7" in s2 and "--skip-tokens" in s2
    assert "OUT=$H/c-r152-l12-18-24-s2-rlfull6-conf" in s2 and "--lo 3000 --hi 5000" in s2
    assert "--weights avg_3000_5000" in s1 and "--updates 10000" in s1 and "--lo 8000 --hi 10000" in s1
    assert "--bc-weight 2.75" in s1 and "--seed 1" in s1
    assert "--bc-weight 2.5" in s0 and "--seed 0" in s0


def test_followup_queues_the_informative_scenes_alone_seed_2_first(queue_dirs):
    rl_screen.followup()
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name.split("_")[0] for j in jobs] == ["503scn1s2", "503scn2s0", "503scn3s1"]
    s2, s0, s1 = (j.read_text() for j in jobs)
    for text, seed, bc in ((s2, 2, "12"), (s0, 0, "10"), (s1, 1, "11")):
        avg_line = text.index("rl_screen.py average --run $HOME/navsim_workspace/exp/heads/")
        assert avg_line < text.index("rl_head.py")  # the start's average is written before the run reads it
        assert "--lo 13000 --hi 15000 || exit 1" in text
        assert "--weights avg_13000_15000" in text and "--updates 5000" in text and f"--seed {seed}" in text
        assert f"--bc-weight {bc} " in text and "--lr 1e-05" in text and "--sde-a 0.7" in text
        assert "--skip-tokens" in text and "--lo 3000 --hi 5000" in text and "-scn" in text


def test_confirm_follows_the_stop_rule(queue_dirs):
    (queue_dirs / "heads" / rl_screen.SCREEN / "r21_screen.json").write_text(
        json.dumps({"adopted": {f: False for f in rl_screen.FACTORS}}))
    with pytest.raises(SystemExit):
        rl_screen.confirm()
    assert not (queue_dirs / "q" / "pending").exists()


def test_rl_head_screen_options_end_to_end(tmp_path):
    """--sde-a, --bc-weight and --skip-tokens on flow matching: the given BC weight is used (not measured), the
    skipped scenes leave the RL set, and a run can start from another run's RL save."""
    cache = tmp_path / "cache"
    make_split(cache / "train", 24, seed=0)
    make_split(cache / "dev", 8, seed=1)
    sft = tmp_path / "sft"
    run("train_head.py", "--cache", str(cache), "--out", str(sft), "--kind", "flow", "--width", "32", "--depth", "2",
        "--heads", "4", "--batch", "8", "--warmup", "2", "--workers", "1", "--epochs", "1")
    view = tmp_path / "rlview"
    view.mkdir()
    (view / "train.jsonl").write_text("".join(json.dumps({"id": f"t{i}"}) + "\n" for i in range(0, 24, 2)))
    skip = tmp_path / "skip.txt"
    skip.write_text("t0\nt2\n")

    def rl(out, weights, src, extra):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        stop = threading.Event()
        threading.Thread(target=fake_server, args=(port, stop), daemon=True).start()
        run("rl_head.py", "--run", str(src), "--weights", weights, "--out", str(out), "--cache", str(cache / "train"),
            "--rl-scenes", str(view), "--steps", "2", "--scale", "1.0", "--updates", "2", "--scenes-per-update", "4",
            "--g", "3", "--save-every", "2", "--port", str(port), "--adv", "dr", "--lp-sd-floor", "0.1", *extra)
        stop.set()

    first = tmp_path / "rl1"
    rl(first, "epoch_1", sft, [])
    second = tmp_path / "rl2"
    rl(second, "rl_2", first, ["--bc-weight", "0.5", "--sde-a", "1.0", "--skip-tokens", str(skip)])
    meta = json.loads((second / "run.json").read_text())
    assert meta["bc"] == {"weight": 0.5, "given": True, "rule": "docs/HEADS_PLAN.md R21"}
    assert meta["rl_scenes"] == 10 and meta["skipped_scenes"] == 2 and meta["sde_a"] == 1.0
    assert meta["start"]["weights"] == "rl_2"
    log = [json.loads(l) for l in (second / "log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in log] == [1, 2] and all(r["bc"] > 0 for r in log)
    assert json.loads((first / "run.json").read_text())["sde_a"] == 0.7  # the model's default when not given
