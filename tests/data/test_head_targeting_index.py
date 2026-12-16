"""Safety study WP2 (``pilot_sft/heads/targeting_index.py``): path length, uniform slowing scores 1, targeted slowing
scores above 1, standing-still base scenes are left out."""

import sys
from pathlib import Path

HEADS = Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"
sys.path.insert(0, str(HEADS))

import targeting_index as T  # noqa: E402


def test_path_length_from_origin():
    assert abs(T.path_length([[3.0, 4.0], [3.0, 10.0]]) - 11.0) < 1e-12


def _setup(n=200):
    toks = [f"t{i}" for i in range(n)]
    risk = {t: {"risky": i % 4 == 0, "calm": i % 4 in (1, 2)} for i, t in enumerate(toks)}
    drives = {t: f"d{i // 5}" for i, t in enumerate(toks)}
    base = {t: 20.0 + i % 7 for i, t in enumerate(toks)}
    return toks, risk, drives, base


def test_uniform_slowing_scores_one():
    toks, risk, drives, base = _setup()
    model = {t: 0.94 * base[t] for t in toks}
    o = T.index(base, model, risk, drives, n=100)
    assert abs(o["index"] - 1.0) < 1e-9 and abs(o["slowdown_all"] - 0.06) < 1e-9
    assert abs(o["risky_minus_calm"]) < 1e-9


def test_targeted_slowing_scores_above_one_and_still_base_is_dropped():
    toks, risk, drives, base = _setup()
    model = {t: base[t] * (0.8 if risk[t]["risky"] else 0.98) for t in toks}
    base["t1"] = 0.5  # standing still: left out
    o = T.index(base, model, risk, drives, n=200)
    assert o["scenes"] == 199
    assert abs(o["index"] - 10.0) < 1e-6
    lo, hi = o["index_ci"]
    assert lo <= o["index"] <= hi and o["risky_minus_calm_ci"][0] > 0
