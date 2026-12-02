"""``pilot_sft/heads/rl_head.py`` end to end on CPU: a tiny trained path generator, a fake PDM server in a thread
(reward from the path), three RL updates, checkpoints in the supervised format, and ``predict_head`` loading one."""

import json
import socket
import subprocess
import sys
import threading
from multiprocessing.connection import Listener
from pathlib import Path

import pytest

pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
HEADS = HERE.parents[1] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))
sys.path.insert(0, str(HERE))

from test_head_train import make_split, run  # noqa: E402


def fake_server(port, stop, fail_first=False):
    with Listener(("127.0.0.1", port), authkey=b"heads-pdm") as listener:
        listener._listener._socket.settimeout(30)
        conn = listener.accept()
        while not stop.is_set():
            try:
                msg = conn.recv()
            except EOFError:
                break
            if msg.get("op") == "close":
                break
            res = [[{"score": min(1.0, max(0.0, p[-1][0] / 20.0)), "ego_progress": 0.5} for p in paths]
                   for _, paths in msg["items"]]
            if fail_first:  # RL_PLAN B1: the first candidate of every scene collides
                for per in res:
                    per[0].update(score=0.0, no_at_fault_collisions=0.0)
                for per in res:  # RL_PLAN B2: the first candidate also fails the 2-s check; the others pass
                    for j, c in enumerate(per):
                        c["ttc_2s"] = 0.0 if j == 0 else 1.0
            conn.send({"results": res, "seconds": 0.0})
        conn.close()


@pytest.mark.parametrize("kind,extra,rl_extra", [
    ("masked", [], []),
    ("anchor", ["--anchors", "4"], ["--kl-beta", "0.04"]),
    ("masked", [], ["--adv", "dr", "--bc-balance", "1"]),  # R13's RL6 on A
    ("anchor", ["--anchors", "4"], ["--adv", "dr", "--bc-balance", "1", "--lp-sd-floor", "0.1"]),  # R13's RL6 on D
    ("ddim", [], ["--adv", "dr", "--lp-sd-floor", "0.1"]),  # phase 4's RL4 on B
    ("flow", [], ["--adv", "dr", "--lp-sd-floor", "0.1"]),  # phase 4's RL4 on C
    ("ddim", [], ["--adv", "dr", "--bc-balance", "1", "--lp-sd-floor", "0.1"]),  # RL6 on a continuous method
    ("flow", [], ["--adv", "safety", "--replay-frac", "0.5", "--bc-weight", "1", "--lp-sd-floor", "0.1"]),  # RL_PLAN B1
    ("flow", [], ["--adv", "safety", "--replay-frac", "0.5", "--margin-lambda", "0.5", "--bc-weight", "1",
                  "--lp-sd-floor", "0.1"]),  # RL_PLAN B2
])
def test_rl_updates_and_checkpoints(tmp_path, kind, extra, rl_extra):
    cache = tmp_path / "cache"
    make_split(cache / "train", 24, seed=0)
    make_split(cache / "dev", 8, seed=1)
    out = tmp_path / "sft"
    run("train_head.py", "--cache", str(cache), "--out", str(out), "--kind", kind, "--width", "32", "--depth", "2",
        "--heads", "4", "--batch", "8", "--warmup", "2", "--workers", "1", "--epochs", "1", *extra)
    view = tmp_path / "rlview"
    view.mkdir()
    (view / "train.jsonl").write_text("".join(json.dumps({"id": f"t{i}"}) + "\n" for i in range(0, 24, 2)))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stop = threading.Event()
    th = threading.Thread(target=fake_server, args=(port, stop, "--replay-frac" in rl_extra), daemon=True)
    th.start()
    rl = tmp_path / "rl"
    run("rl_head.py", "--run", str(out), "--weights", "epoch_1", "--out", str(rl), "--cache", str(cache / "train"),
        "--rl-scenes", str(view), "--steps", "2", "--scale", "1.0", "--updates", "3", "--scenes-per-update", "4",
        "--g", "3", "--save-every", "2", "--port", str(port), *rl_extra)
    stop.set()
    log = [json.loads(l) for l in (rl / "log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in log] == [1, 2, 3]
    assert all(0.0 <= r["reward"] <= 1.0 and r["scorer_errors"] == 0 for r in log)
    if "--kl-beta" in rl_extra:  # with the KL term the policy starts at the reference, then drifts a little
        assert log[0]["kl"] < 1e-4 and all(r["kl"] >= 0 for r in log)
    meta = json.loads((rl / "run.json").read_text())
    if "--replay-frac" in rl_extra:  # RL_PLAN B1: every scene had a failure, so later updates replay 2 of 4 scenes
        assert all(r["gate_failure_samples"] > 0 and r["mixed_collision_groups"] == 1.0 for r in log)
        assert log[0]["replayed_scenes"] == 0 and all(r["replayed_scenes"] == 2 for r in log[1:])
        assert log[-1]["replay_buffer"] > 0
    if "--margin-lambda" in rl_extra:  # RL_PLAN B2: candidate 0 of 3 violates where the logged path keeps its margin
        assert all(abs(r["margin_violation"] - 1 / 3) < 1e-3 and r["human_ttc2_fail"] == 0.0 for r in log)
        assert all(r["margin_lambda"] == 0.5 and r["margin_target"] == 0.0 for r in log)  # fixed for 50 updates
    if "--bc-balance" in rl_extra:  # R13: the BC weight was measured at the start, and every update has the BC term
        assert meta["bc"]["weight"] > 0 and len(meta["bc"]["rl_grad_norms"]) == 4 and all(r["bc"] > 0 for r in log)
        assert meta["args"]["adv"] == "dr"
    elif "--bc-weight" not in rl_extra:
        assert "bc" not in meta and all("bc" not in r for r in log)
    for f in ("rl_2.pt", "rl_3.pt", "checkpoint.pt", "run.json"):
        assert (rl / f).exists(), f
    assert json.loads((rl / "run.json").read_text())["rl_scenes"] == 12
    run("predict_head.py", "--run", str(rl), "--weights", "rl_3", "--cache", str(cache / "dev"), "--split", "navdev",
        "--steps", "2", "--k", "2")
    assert (rl / "navdev_rl_3" / "steps2" / "single" / "shard_000_of_001.jsonl").exists()


def test_advantages_with_and_without_the_group_sd():
    """R13: the SD division turns a group's tiny progress gaps into full-size advantages; Dr. GRPO keeps them in reward
    units. A group whose rewards are all equal gives no gradient either way."""
    import torch

    import rl_head
    r = torch.tensor([[0.9, 0.9, 0.9, 0.9], [0.80, 0.81, 0.82, 0.83], [0.0, 1.0, 1.0, 1.0]])
    a, d = rl_head.advantages(r, "grpo"), rl_head.advantages(r, "dr")
    assert torch.all(a[0] == 0) and torch.all(d[0] == 0)
    assert a[1].abs().max() > 1.0 and d[1].abs().max() < 0.02
    assert torch.allclose(d[2], torch.tensor([-0.75, 0.25, 0.25, 0.25]))
    assert torch.allclose(a.sum(1), torch.zeros(3), atol=1e-6) and torch.allclose(d.sum(1), torch.zeros(3), atol=1e-6)


def test_safety_advantages_push_every_gate_failure_down():
    """RL_PLAN B1 (DiffusionDriveV2, AMPT): a failing candidate gets -1, the rest their Dr. GRPO advantage clamped at
    >= 0; a group where every candidate fails still gets a direction."""
    import torch

    import rl_head
    r = torch.tensor([[0.0, 0.9, 0.8, 0.7], [0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
    fail = torch.tensor([[True, False, False, False], [True, True, True, True], [False, False, False, False]])
    a = rl_head.advantages(r, "safety", fail)
    assert torch.allclose(a[0], torch.tensor([-1.0, 0.3, 0.2, 0.1]), atol=1e-6)
    assert torch.all(a[1] == -1.0) and torch.all(a[2] == 0.0)


def test_gate_failures_are_collisions_or_off_road():
    import rl_head
    res = [[{"no_at_fault_collisions": 0.5, "drivable_area_compliance": 1.0},
            {"no_at_fault_collisions": 1.0, "drivable_area_compliance": 0.0},
            {"no_at_fault_collisions": 1.0, "drivable_area_compliance": 1.0},
            {"score": 0.0, "error": "x"}]]
    assert rl_head.gate_failures(res, "cpu").tolist() == [[True, True, False, False]]


def test_margin_violations_count_only_where_the_logged_path_keeps_its_margin():
    """RL_PLAN B2: a candidate violates when it fails the 2-s check and the logged path passes it."""
    import rl_head
    res = [[{"ttc_2s": 0.0}, {"ttc_2s": 1.0}, {"score": 0.0, "error": "x"}], [{"ttc_2s": 0.0}, {"ttc_2s": 0.0}, {"ttc_2s": 1.0}]]
    human = [{"ttc_2s": 1.0}, {"ttc_2s": 0.0}]
    assert rl_head.margin_violations(res, human, "cpu").tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_lambda_rises_above_target_falls_below_and_stays_in_bounds():
    import rl_head
    assert rl_head.update_lambda(0.5, 0.2, 0.1, 0.02) > 0.5
    assert rl_head.update_lambda(0.5, 0.05, 0.1, 0.02) < 0.5
    assert rl_head.update_lambda(0.5, 0.2, 0.0, 0.02) == 0.5  # no target yet
    assert rl_head.update_lambda(1.99, 10.0, 0.01, 1.0) == 2.0 and rl_head.update_lambda(0.011, 0.0, 1.0, 1.0) == 0.01
