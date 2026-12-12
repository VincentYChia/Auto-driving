"""D4's post-training chain (``pilot_sft/heads/d4_chain.py``): each job carries the default system's exact flags on
D4's own features, the jobs sort after D4's training, and the soup averages the five planned members."""

import json
import os
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
HEADS = HERE.parents[1] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import d4_chain  # noqa: E402
import driver  # noqa: E402


@pytest.fixture
def paths(tmp_path, monkeypatch):
    p = dict(driver.P)
    for k, sub in (("heads", "heads"), ("cache", "head_cache/h1_l12-18-24"), ("queue_root", "queue"),
                   ("queue2_root", "queue2"), ("queue", "queue/pending")):
        p[k] = str(tmp_path / sub)
    monkeypatch.setattr(driver, "P", p)
    return tmp_path


def flags(body: str, script: str) -> str:
    """The command line of ``script`` in a job body (continuation lines joined)."""
    text = body.replace("\\\n", " ")
    lines = [l for l in text.splitlines() if script in l and "pkill" not in l]
    assert lines, script
    return lines[0]


def test_features_use_four_frames_d4s_adapter_and_free_only_verified_folders(paths):
    b = d4_chain.features_body()
    assert "C=" in b and b.index("C=") < b.index("cache_features.py")
    assert "--frames 4" in b and "$PILOT/adapter" in b and "--layers 12,18,24" in b
    assert "--limit 64" in b and b.index("--limit 64") < b.index("--split train")  # the smoke runs first
    assert "--past-map $H/d4_past/navtest/past_map.json --past-dir $H/d4_past/navtest" in b
    assert ".copied_to_anvil_verified ] || { echo \"keep" in b  # no marker, no delete
    assert b.index("freed $d") < b.index("--split train --out $C/train")


def test_rl6_is_the_default_members_recipe_on_d4s_features(paths):
    f = flags(d4_chain.rl6_body(), "rl_head.py")
    for want in ("--weights epoch_10", "--cache $C/train", "--rl-scenes $TD/v1-nt-p12", "--steps 2", "--scale 2",
                 "--lr 1e-05", "--g 8", "--scenes-per-update 32", "--adv dr", "--bc-balance 1", "--lp-sd-floor 0.1",
                 "--seed 2", "--updates 15000", "--save-every 500"):
        assert want in f, want
    assert "--sde-a" not in f and "--bc-weight" not in f  # as c-r152-l12-18-24-s2-rlfull6 ran
    assert "average --run $OUT --lo 13000 --hi 15000" in d4_chain.rl6_body()
    assert d4_chain.rl6_body().rstrip().endswith("d4_chain.py queue-rest || exit 1")


@pytest.mark.parametrize("suffix,updates,scenes,only,extra", [
    ("-scn", 5000, "v1-nt-p12", None, "--skip-tokens"),
    ("-xs", 10000, "v1-hard-p12", "rl_tokens.txt", None),
    ("-xf", 10000, "v1-hard-p12", "rl_tokens_filtered.txt", None),
    ("-nc", 10000, "v1-hard-p12", "rl_tokens_filtered.txt", "--nc-penalty 0.5"),
])
def test_branches_match_the_defaults_runs(paths, suffix, updates, scenes, only, extra):
    spec = [b for b in d4_chain.BRANCHES if b[0] == suffix][0]
    body = d4_chain.branch_body(*spec, bc=12.0718)
    f = flags(body, "rl_head.py")
    assert f"--run $H/{d4_chain.RL6} --weights avg_13000_15000 --out $OUT" in f
    assert f"OUT=$H/{d4_chain.RL6}{suffix}" in body
    for want in ("--cache $C/train", f"pilot_v1/{scenes} ", "--lr 1e-05", "--bc-weight 12.0718", "--sde-a 0.7",
                 "--seed 2", f"--updates {updates}", "--adv dr", "--lp-sd-floor 0.1"):
        assert want in f, want
    assert (f"rl_more{os.sep}{only}" in f.replace("/", os.sep)) if only else ("--only-tokens" not in f)
    if extra:
        assert extra in f
    assert f"average --run $OUT --lo {updates - 2000} --hi {updates}" in body
    assert body.index("C=") < body.index("--cache $C/dev")  # navdev paths from D4's features, not H1's


def test_b0_starts_from_the_soup_on_r27s_scenes(paths):
    body = d4_chain.b0_body(12.0718)
    f = flags(body, "rl_head.py")
    assert f"--run $H/{d4_chain.SOUP} --weights soup" in f and "--updates 5000" in f and "rl_tokens_filtered.txt" in f
    assert "--cache $C/train" in f and "--seed 2" in f and "--nc-penalty" not in f
    assert body.index("d4_chain.py soup") < body.index("rl_head.py")
    assert "--lo 3000 --hi 5000" in body
    nt = d4_chain.navtest_body()
    assert "--split navtest --cache $C/navtest --steps 2 --k 0" in nt.replace("\\\n", " ").replace("  ", " ")
    assert "for f in 0.94 0.9" in nt


def test_jobs_sort_after_d4s_training_and_rest_waits_for_rl6(paths):
    names = d4_chain.queue()
    assert names == ["548a_d4-features", "548b_d4-writer", "548c_d4-rl6"]
    key = lambda n: re.sub(r"[_-]", "", n)  # the desktop's locale sort ignores "_"
    assert sorted(["547d_d4-four-frames"] + names, key=key)[0] == "547d_d4-four-frames"
    assert d4_chain.queue() == []  # never written twice
    with pytest.raises(FileNotFoundError):
        d4_chain.queue_rest()  # needs RL6's measured BC weight
    rl6 = paths / "heads" / d4_chain.RL6
    rl6.mkdir(parents=True)
    (rl6 / "run.json").write_text(json.dumps({"bc": {"weight": 9.5}}))
    rest = d4_chain.queue_rest()
    assert rest == ["548d_d4-scn", "548e_d4-xs", "548f_d4-xf", "548g_d4-nc", "548h_d4-soup-b0", "548i_d4-navtest"]
    assert sorted(names + rest, key=key) == names + rest
    assert "--bc-weight 9.5" in (paths / "queue" / "pending" / "548g_d4-nc.sh").read_text()


def test_soup_is_the_uniform_average_of_the_five_members(paths):
    pytest.importorskip("pandas")
    vals = [1.0, 2.0, 3.0, 4.0, 10.0]
    for f, v in zip(d4_chain.soup_members(), vals):
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {"w": torch.full((2,), v), "n": torch.tensor(7)}, "cfg": {}}, f)
    out = d4_chain.soup()
    sd = torch.load(out["file"], weights_only=False)["model"]
    assert torch.allclose(sd["w"], torch.full((2,), 4.0)) and int(sd["n"]) == 7
    assert [Path(m).parent.name for m in out["members"]] == [d4_chain.RL6] + [d4_chain.RL6 + s for s in
                                                                               ("-scn", "-xs", "-xf", "-nc")]


def test_the_safety_studys_probe_pool_is_never_freed(paths):
    b = d4_chain.features_body()
    assert "rn_l12-18-24/train" in b and "it4_unseen" not in b and "it10_past" not in b
