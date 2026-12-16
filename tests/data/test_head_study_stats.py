import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import study_stats as ss  # noqa: E402


def test_t_distribution_against_table_values():
    assert ss.t_quantile(0.975, 8) == pytest.approx(2.306, abs=1e-3)
    assert ss.t_quantile(0.975, 16) == pytest.approx(2.120, abs=1e-3)
    assert ss.t_quantile(0.95, 4) == pytest.approx(2.132, abs=1e-3)
    assert ss.t_cdf(-2.306, 8) == pytest.approx(0.025, abs=1e-4)


def test_holm_by_hand():
    got = ss.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert got == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}


def test_both_error_sources_enter_the_standard_error():
    r = ss.compare(1.0, 0.3, 0.08, 8, 2, 2)
    assert r["se"] == pytest.approx(np.sqrt(0.09 + 0.08)) and r["p"] == pytest.approx(2 * (1 - ss.t_cdf(1 / r["se"], 8)))


def test_wording_difference_equivalent_undecided():
    r = {"big": ss.compare(3.0, 0.2, 0.01, 16, 5, 5), "tiny": ss.compare(0.02, 0.1, 0.01, 16, 5, 5),
         "wide": ss.compare(0.5, 0.6, 0.01, 16, 5, 5)}
    out = ss.finish(r, ["big", "tiny", "wide"], margin=0.5)
    assert [out[k]["outcome"] for k in ("big", "tiny", "wide")] == ["difference", "equivalent", "undecided"]


def test_false_alarm_rate_is_near_five_percent_when_nothing_differs():
    """4 arms, 5 seeds, seed and drive noise but no true difference: about 5% of uncorrected tests should fire."""
    rng = np.random.default_rng(0)
    fired = n = 0
    g = np.repeat(np.arange(44), 20)
    cnt, inv = ss.drive_counts(g, 400)
    size = np.bincount(inv)
    for _ in range(150):
        arms = {k: rng.normal(0, 0.3, 5)[:, None] + rng.normal(0, 1.2, 44)[g] + rng.normal(0, 3, (5, len(g))) for k in "abcd"}
        var, df = ss.pooled_seed_variance({k: v.mean(1) for k, v in arms.items()})
        for x, y in (("a", "b"), ("c", "d")):
            d = arms[x].mean(0) - arms[y].mean(0)
            boot = (cnt @ np.bincount(inv, d)) / (cnt @ size)
            fired += ss.compare(d.mean(), boot.std(ddof=1), var, df, 5, 5)["p"] < 0.05
            n += 1
    assert fired / n < 0.09


def test_a_single_run_per_arm_is_refused():
    with pytest.raises(SystemExit):
        ss.pooled_seed_variance({"a": [1.0], "b": [2.0]})
