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
    assert meta["bc"] == {"weight": 0.5, "given": True, "rule": "docs/archive/HEADS_PLAN.md R21"}
    assert meta["rl_scenes"] == 10 and meta["skipped_scenes"] == 2 and meta["sde_a"] == 1.0
    assert meta["start"]["weights"] == "rl_2"
    log = [json.loads(l) for l in (second / "log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in log] == [1, 2] and all(r["bc"] > 0 for r in log)
    assert json.loads((first / "run.json").read_text())["sde_a"] == 0.7  # the model's default when not given


def test_pdm_server_merges_several_caches():
    """R24: the scorer takes several metric caches (navtrain's and the v1-hard extra scenes'); the first wins."""
    import pdm_server

    caches = {"A": {"t1": "A/t1.pkl", "t2": "A/t2.pkl"}, "B": {"t2": "B/t2.pkl", "t3": "B/t3.pkl"}}
    got = pdm_server.merged_paths("A,B", loader=lambda d: caches[d])
    assert got == {"t1": "A/t1.pkl", "t2": "A/t2.pkl", "t3": "B/t3.pkl"}
    assert pdm_server.merged_paths("B", loader=lambda d: caches[d]) == caches["B"]
    assert pdm_server.merged_paths("A,", loader=lambda d: caches[d]) == caches["A"]


def test_rl_job_default_body_is_unchanged_by_r24_options():
    lv = rl_screen.levels((-1, -1, -1, -1), 10.0)
    text = rl_screen.rl_job("out", "start", "rl_5000", 2500, lv, (1500, 2500))
    assert "NC=$HOME/navsim_workspace/exp/metric_cache_navtrain_v1;" in text
    assert "pilot_v1/v1-nt-p12 --steps 2" in text and "--only-tokens" not in text


def test_more_tokens_and_more_queue_seed_2_on_all_cached_scenes(queue_dirs):
    """R24: the RL scenes are the v1-hard training rows with a metric cache in any cache; seed 2 first, alone."""
    exp = queue_dirs  # driver.P["heads"] is <tmp>/heads, so exp = <tmp>
    view = exp.parent / "training_data" / "pilot_v1" / rl_screen.MORE_VIEW
    view.mkdir(parents=True)
    view.joinpath("train.jsonl").write_text("".join(json.dumps({"id": f"openscene/L{i % 2}/t{i}"}) + "\n"
                                                    for i in range(6)))
    for k, cache in enumerate(rl_screen.MORE_CACHES):
        meta = exp / cache / "metadata"
        meta.mkdir(parents=True)
        toks = [f"t{2 * k}", f"t{2 * k + 1}"] if k < 2 else ["t4", "x9"]  # x9 has a cache but no stored features
        meta.joinpath(f"{cache}_metadata_node_0.csv").write_text(
            "file_name\n" + "".join(f"/c/{cache}/L0/type/{t}/metric_cache.pkl\n" for t in toks))
    with pytest.raises(SystemExit):  # caches not marked ready yet
        rl_screen.write_more_tokens()
    for cache in rl_screen.MORE_CACHES:
        (exp / cache / ".ready").write_text("")
    rec = rl_screen.write_more_tokens()
    assert rec["rl_scenes"] == 5 and rec["view_rows"] == 6
    assert open(rl_screen.more_tokens_path()).read().split() == ["t0", "t1", "t2", "t3", "t4"]
    for seed, run, _ in rl_screen.MORE:
        (exp / "heads" / run).mkdir(parents=True, exist_ok=True)
        (exp / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    rl_screen.more([2])
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name for j in jobs] == ["504xs2_c-r152-l12-18-24-s2-rlfull6-xs.sh"]
    text = jobs[0].read_text()
    assert "NC=$HOME/navsim_workspace/exp/metric_cache_navtrain_v1,$HOME/navsim_workspace/exp/metric_cache_v1hard_extra_a_v1," in text
    assert f"pilot_v1/v1-hard-p12 --only-tokens {rl_screen.more_tokens_path()} --steps 2" in text
    assert "--weights avg_13000_15000" in text and "--updates 10000" in text and "--seed 2" in text
    assert "--bc-weight 12 " in text and "--lr 1e-05" in text and "--sde-a 0.7" in text and "--skip-tokens" not in text
    assert "--lo 8000 --hi 10000" in text and "OUT=$H/c-r152-l12-18-24-s2-rlfull6-xs" in text
    rl_screen.more([0, 1])
    names = sorted(j.name.split("_")[0] for j in (queue_dirs / "q" / "pending").iterdir())
    assert names == ["504xs0", "504xs1", "504xs2"]
    s0 = next((queue_dirs / "q" / "pending").glob("504xs0_*")).read_text()
    assert "--run $H/c-r152-l12-18-24-rlfull6-scn --weights avg_3000_5000" in s0 and "--bc-weight 10 " in s0


def test_filtered_tokens_drop_only_new_scenes_failing_navtests_filter(queue_dirs):
    """R27: navtrain's RL scenes stay; a new scene stays only if the logged path scores >= 0.8 and constant velocity <= 0.8."""
    d = queue_dirs / "heads" / rl_screen.MORE_DIR
    d.mkdir(parents=True)
    (d / "rl_tokens.txt").write_text("n1\nn2\na\nb\nc\nd\n")
    rows = [{"token": "n1", "navtrain": True, "human": 0.5, "cv": 0.9},  # navtrain: kept whatever its scores
            {"token": "a", "navtrain": False, "human": 0.9, "cv": 0.5},  # passes
            {"token": "b", "navtrain": False, "human": 0.7, "cv": 0.5},  # noisy label
            {"token": "c", "navtrain": False, "human": 0.95, "cv": 0.85},  # near-trivial
            {"token": "d", "navtrain": False, "human": 0.8, "cv": 0.8}]  # on both bounds: passes
    (d / rl_screen.FILTER_SCORES).write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = rl_screen.write_filtered_tokens()
    assert open(rl_screen.filtered_tokens_path()).read().split() == ["a", "d", "n1", "n2"]
    assert rec["new_failing"] == 2 and rec["rl_scenes"] == 4 and rec["new_kept"] == 2
    for seed, run, _ in rl_screen.MORE:
        (queue_dirs / "heads" / run).mkdir(parents=True, exist_ok=True)
        (queue_dirs / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    rl_screen.filtered([2])
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name for j in jobs] == ["505xf2_c-r152-l12-18-24-s2-rlfull6-xf.sh"]
    text = jobs[0].read_text()
    assert f"--only-tokens {rl_screen.filtered_tokens_path()} --steps 2" in text and "OUT=$H/c-r152-l12-18-24-s2-rlfull6-xf" in text
    assert "--weights avg_13000_15000" in text and "--updates 10000" in text and "--bc-weight 12 " in text


def test_collision_penalty_ranks_a_collision_below_other_failures():
    """R29: reward = PDMS - 0.5 x (1 - no_at_fault_collisions); a scorer error gets no extra penalty."""
    import torch
    import rl_head

    res = [[{"score": 0.0, "no_at_fault_collisions": 0.0}, {"score": 0.0, "no_at_fault_collisions": 1.0},
            {"score": 0.9, "no_at_fault_collisions": 1.0}, {"score": 0.0, "error": "x"}]]
    pdms = torch.tensor([[c["score"] for c in per] for per in res])
    r = rl_head.shaped_reward(pdms, res, 0.5, "cpu")
    assert torch.allclose(r, torch.tensor([[-0.5, 0.0, 0.9, 0.0]]))
    assert torch.equal(rl_head.shaped_reward(pdms, res, 0.0, "cpu"), pdms)


def test_collision_queues_r27s_run_with_the_penalty(queue_dirs):
    d = queue_dirs / "heads" / rl_screen.MORE_DIR
    d.mkdir(parents=True)
    (d / "rl_tokens_filtered.txt").write_text("a\n")
    for seed, run, _ in rl_screen.MORE:
        (queue_dirs / "heads" / run).mkdir(parents=True, exist_ok=True)
        (queue_dirs / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    rl_screen.collision([2])
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name for j in jobs] == ["504nc2_c-r152-l12-18-24-s2-rlfull6-nc.sh"]
    text = jobs[0].read_text()
    assert "--nc-penalty 0.5" in text and f"--only-tokens {rl_screen.filtered_tokens_path()}" in text
    assert "--weights avg_13000_15000" in text and "--updates 10000" in text and "OUT=$H/c-r152-l12-18-24-s2-rlfull6-nc" in text


def test_step_b_control_continues_r27s_recipe_from_the_single_model(queue_dirs):
    """docs/archive/RL_PLAN.md step B, arm b0: R27's scenes and seed 2's BC weight, from R28's soup, 5,000 updates."""
    d = queue_dirs / "heads" / rl_screen.MORE_DIR
    d.mkdir(parents=True)
    (d / "rl_tokens_filtered.txt").write_text("a\n")
    for seed, run, _ in rl_screen.MORE:
        (queue_dirs / "heads" / run).mkdir(parents=True, exist_ok=True)
        (queue_dirs / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    rl_screen.step_b(["b0"])
    jobs = sorted((queue_dirs / "q" / "pending").iterdir())
    assert [j.name for j in jobs] == ["506b0_c-r152-l12-18-24-s2-soup-b0.sh"]
    text = jobs[0].read_text()
    assert "--run $H/c-r152-l12-18-24-s2-soup --weights soup" in text and "OUT=$H/c-r152-l12-18-24-s2-soup-b0" in text
    assert "--updates 5000" in text and "--bc-weight 12 " in text and "--seed 2" in text
    assert f"--only-tokens {rl_screen.filtered_tokens_path()} --steps 2" in text
    assert "--lo 3000 --hi 5000" in text


def test_step_b_arms_pass_their_trainer_and_server_flags(queue_dirs):
    """B1: safety-first credit and replay; B2: plus the margin penalty, with the server computing the 2-s check."""
    d = queue_dirs / "heads" / rl_screen.MORE_DIR
    d.mkdir(parents=True)
    (d / "rl_tokens_filtered.txt").write_text("a\n")
    for seed, run, _ in rl_screen.MORE:
        (queue_dirs / "heads" / run).mkdir(parents=True, exist_ok=True)
        (queue_dirs / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    rl_screen.step_b(["b0", "b1", "b2"])
    jobs = {j.name: j.read_text() for j in (queue_dirs / "q" / "pending").iterdir()}
    b0, b1, b2 = (jobs[f"506{a}_c-r152-l12-18-24-s2-soup-{a}.sh"] for a in ("b0", "b1", "b2"))
    assert "--port 47411 > $OUT/server.log" in b0 and "--adv safety" not in b0
    assert "--adv safety --replay-frac 0.25 --seed 2" in b1 and "--ttc2" not in b1
    assert "--port 47411 --ttc2 2 > $OUT/server.log" in b2 and "--margin-lambda 0.5 --margin-target 0.5" in b2


def test_step_c_runs_the_whole_model_with_step_bs_recipe(queue_dirs):
    """docs/archive/RL_PLAN.md step C: rl_whole.py from R28's soup and H1's adapter, then navdev from the trained pilot."""
    d = queue_dirs / "heads" / rl_screen.MORE_DIR
    d.mkdir(parents=True)
    (d / "rl_tokens_filtered.txt").write_text("a\n")
    for seed, run, _ in rl_screen.MORE:
        (queue_dirs / "heads" / run).mkdir(parents=True, exist_ok=True)
        (queue_dirs / "heads" / run / "run.json").write_text(json.dumps({"bc": {"weight": 10.0 + seed}}))
    name, run, body = rl_screen.step_c_job("b1")
    assert name == "506c1_c-r152-l12-18-24-s2-soup-c1" and run == "c-r152-l12-18-24-s2-soup-c1"
    assert "rl_whole.py --adapter $ADAPTER" in body and "--writer-run $H/c-r152-l12-18-24-s2-soup --writer-weights soup" in body
    assert "--adv safety --replay-frac 0.25" in body and "--updates 3000 --save-every 500" in body and "--bc-weight 12" in body
    assert "--extra-adapter $OUT/lora_rl_3000" in body and "--weights rl_3000" in body
    assert "--navtest $NTIN --out $OUT/feat_navtest_rl_3000" in body
    assert "--split navtest --cache $OUT/feat_navtest_rl_3000" in body
    sname, srun, sbody = rl_screen.step_c_job("b0", smoke=True)
    assert sname.startswith("0_506c0_") and srun.endswith("-c0-smoke")
    assert "--updates 3 --scenes-per-update 4 --limit 64" in sbody and "cache_features.py" not in sbody
    rl_screen.step_c("b0", smoke=True)
    jobs = sorted(j.name for j in (queue_dirs / "q" / "pending").iterdir())
    assert jobs == ["0_506c0_c-r152-l12-18-24-s2-soup-c0-smoke.sh"]


def test_progress_reward_is_progress_alone_and_any_collision_or_road_departure_gives_zero():
    def c(nc=1.0, dac=1.0, ep=0.7, ttc=1.0):
        return {"no_at_fault_collisions": nc, "drivable_area_compliance": dac, "ego_progress": ep,
                "time_to_collision_within_bound": ttc, "comfort": 1.0, "score": 0.5}
    import torch
    import rl_head
    res = [[c(), c(ttc=0.0), c(nc=0.0), c(nc=0.5), c(dac=0.0), {"score": 0.0, "error": "x"}]]
    got = rl_head.progress_reward(res, "cpu")
    assert torch.allclose(got, torch.tensor([[0.7, 0.7, 0.0, 0.0, 0.0, 0.0]]))
