"""Safety study WP4c (``pilot_sft/heads/risk_probe.py``): AUROC with ties and weights, the drive bootstrap, the
paired comparison, and the oracle-state columns."""

import sys
from pathlib import Path

import numpy as np
import pytest

HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import risk_probe as P  # noqa: E402


def brute(p, y, w=None):
    w = np.ones(len(p)) if w is None else w
    num = den = 0.0
    for i in range(len(p)):
        for j in range(len(p)):
            if y[i] and not y[j]:
                den += w[i] * w[j]
                num += w[i] * w[j] * (1.0 if p[i] > p[j] else 0.5 if p[i] == p[j] else 0.0)
    return num / den


def test_auroc_matches_the_pairwise_definition_with_ties_and_weights():
    rng = np.random.default_rng(1)
    p = rng.integers(0, 5, 60) / 4.0  # many ties
    y = rng.random(60) < 0.3
    w = rng.integers(0, 3, 60).astype(float)
    assert abs(P.auroc(p, y) - brute(p, y)) < 1e-12
    assert abs(P.auroc(p, y, w) - brute(p, y, w)) < 1e-12
    assert P.auroc([0.1, 0.9], [0, 1]) == 1.0 and P.auroc([0.9, 0.1], [0, 1]) == 0.0
    assert np.isnan(P.auroc([0.1, 0.2], [1, 1]))


def test_drive_bootstrap_weights_resample_whole_drives():
    g = ["a", "a", "b", "c", "c", "c"]
    W = P.drive_weights(g, 50)
    assert W.shape == (50, 6)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 5]).all()
    assert (W.sum(1) > 0).all()


def test_compare_pairs_readers_on_common_scenes():
    rng = np.random.default_rng(0)
    toks = [f"t{i}" for i in range(400)]
    y = rng.random(400) < 0.2
    risk = {t: {"risky": bool(v)} for t, v in zip(toks, y)}
    drives = {t: f"d{i // 10}" for i, t in enumerate(toks)}
    good = {t: float(v) + rng.normal(0, 0.5) for t, v in zip(toks, y)}
    noise = {t: rng.random() for t in toks[:-5]}  # one reader misses 5 scenes: they drop out everywhere
    out = P.compare(risk, drives, {"noise": noise, "good": good}, n=200)
    assert out["scenes"] == 395
    r = out["readers"]
    assert abs(r["noise"]["auroc"] - 0.5) < 0.1 and r["good"]["auroc"] > 0.8
    lo, hi = r["good"]["minus_noise"]["interval"]
    assert lo > 0 and lo < r["good"]["minus_noise"]["diff"] < hi


def test_oracle_state_and_labels_from_the_risk_file():
    risk = {"aa": {"risky": True, "lead0": True, "lead0_x": 12.0, "lead0_speed": 3.0, "lead0_accel": None},
            "bb": {"risky": False, "lead0": False, "lead0_x": None, "lead0_speed": None, "lead0_accel": None}}
    ids = ["openscene/log1/aa", "openscene/log2/bb", "openscene/log2/cc"]
    assert list(P.labels_for(ids, risk)) == [1, 0, -1]
    X = P.oracle_state(ids, risk)
    assert list(X[0]) == [1.0, 12.0, 3.0, 0.0, 0.0] and not X[1].any()


def test_threshold_sweep_relabels_from_the_stored_raw_values():
    r = {"risky": True, "min_ttc": 3.5, "max_brake": 1.5}
    assert P.risky(r) is True  # the stored pre-registered label
    assert P.risky(r, ttc=4.0, brake=2.0) is True
    assert P.risky(r, ttc=3.0, brake=2.0) is False
    assert P.risky(r, ttc=3.0, brake=1.0) is True
    assert P.risky({"risky": False, "min_ttc": None, "max_brake": None}, ttc=2.0, brake=1.0) is False
    lab = P.labels_for(["log/a", "log/b", "log/c"], {"a": r, "b": {"risky": False, "min_ttc": 9.0, "max_brake": 0.0}},
                       ttc=3.0, brake=1.0)
    assert lab.tolist() == [1, 0, -1]


def test_mean_probe_shapes_and_masking():
    torch = pytest.importorskip("torch")
    pytest.importorskip("features")
    m = P.mean_probe(entries=3, d=16, w=8)
    feats = torch.randn(2, 3, 5, 16)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    out = m(feats, mask, torch.randn(2, __import__("features").EGO_DIM))
    assert out.shape == (2, 4)
    feats2 = feats.clone()
    feats2[0, :, 2:] = 99.0  # masked tokens must not change the output
    m.eval()
    assert torch.allclose(m(feats, mask, torch.zeros(2, __import__("features").EGO_DIM)),
                          m(feats2, mask, torch.zeros(2, __import__("features").EGO_DIM)), atol=1e-5)
