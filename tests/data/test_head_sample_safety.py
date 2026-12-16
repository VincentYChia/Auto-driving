"""docs/archive/RL_PLAN.md A2 (``pilot_sft/heads/sample_safety.py``): safe samples on the scenes where the deterministic path
collides."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import sample_safety as ss  # noqa: E402


def test_summarize_counts_collision_scenes_with_a_safe_sample():
    single = {"a": 0.0, "b": 0.0, "c": 1.0, "d": 0.5}  # a, b collide; d is a half-scored static-object hit
    samples = [{"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0},
               {"a": 0.0, "b": 0.0, "c": 0.0, "d": 1.0}]
    r = ss.summarize(single, samples)
    assert r["single_collision_scenes"] == 2 and r["with_a_safe_sample"] == 1
    assert r["colliding_samples_per_scene"] == {"a": 2, "b": 1}
    assert r["mean_colliding_samples_in_those_scenes"] == 1.5
    assert r["best_of_k_collision_scenes"] == 1  # only a collides in every sample
    assert r["mean_sample_collision_pct"] == 50.0  # 4 of 8 scene-samples
