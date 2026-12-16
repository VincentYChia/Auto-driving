import pytest

from data_pipeline.v1 import difficulty_sets as d


def rec(nc=1.0, dac=1.0, pdms=1.0, cv=0.5):
    return {"h1.0": {"nc": nc, "dac": dac, "pdms": pdms}, "cv": {"pdms": cv}}


def scores():
    s = {f"t{i:03d}": rec(cv=0.0 if i % 4 == 0 else 0.9) for i in range(100)}
    s.update(hit=rec(nc=0.0, pdms=0.0, cv=0.0), static=rec(nc=0.5, pdms=0.9, cv=0.0), off=rec(dac=0.0, pdms=0.0, cv=0.0),
             poor=rec(pdms=0.79, cv=0.0), edge=rec(pdms=0.8, cv=0.0), none={"missing": 1})
    return s


def test_bad_human_paths_are_dropped_and_hard_means_constant_velocity_scores_zero():
    s = scores()
    sets = d.make_sets(list(s), s, seeds=(0, 1))
    assert {"hit", "static", "off", "poor", "none"}.isdisjoint(sets[d.CLEAN]) and len(sets[d.CLEAN]) == 101
    assert set(sets[d.HARD]) == {f"t{i:03d}" for i in range(0, 100, 4)} | {"edge"}


def test_random_sets_match_the_hard_sets_size_differ_by_seed_and_repeat():
    s = scores()
    a, b = d.make_sets(list(s), s, (0, 1)), d.make_sets(list(s), s, (0, 1))
    r0, r1 = a[d.RANDOM.format(0)], a[d.RANDOM.format(1)]
    assert a == b and len(r0) == len(r1) == len(a[d.HARD]) and r0 != r1 and set(r0) <= set(a[d.CLEAN])
    assert r0 == [t for t in s if t in set(r0)]  # parent order


def test_a_parent_token_without_a_record_stops_the_build():
    s = scores()
    with pytest.raises(ValueError, match="no score record"):
        d.make_sets(list(s) + ["unknown"], s)
