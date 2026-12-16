import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import collision_net as cn  # noqa: E402
import collision_pool as cp  # noqa: E402


def make_pool(tmp_path, scenes=60, drives=30):
    rng = np.random.default_rng(0)
    sources = ["rule:human_x1", *cn.VAL_SOURCES, "gen:c6:scale2_sample_0"]
    tok = np.repeat(np.arange(scenes), len(sources))
    src = np.tile(np.arange(len(sources)), scenes)
    nc = np.where(rng.random(len(tok)) < 0.2, 0.0, 1.0).astype(np.float32)
    nc[5] = 0.5
    nc[7] = np.nan
    perm = rng.permutation(len(tok))
    f = tmp_path / "pool.npz"
    np.savez(f, tokens=np.array([f"t{i}" for i in range(scenes)]), sources=np.array(sources),
             logs=np.array([f"2021.06.14.18.33.{i % drives:02d}_veh-35_00001_00002" for i in range(scenes)]),
             token=tok[perm].astype(np.int32), source=src[perm].astype(np.int16),
             path=(tok[perm, None, None] + np.zeros((1, 8, 2))).astype(np.float32), nc=nc[perm])
    return cn.PoolData(str(f)), nc


def test_labels_count_static_contacts_and_drop_unscored_paths(tmp_path):
    pool, nc = make_pool(tmp_path)
    assert len(pool.y) == len(nc) - 1 and pool.y.sum() == (nc < 1).sum()
    for i in range(len(pool.tokens)):
        assert (pool.path[pool.start[i]:pool.start[i + 1]] == i).all()  # a scene's slice holds only its own paths


def test_heldout_drives_never_appear_in_training_batches(tmp_path):
    pool, _ = make_pool(tmp_path)
    held = pool.heldout(n=8)
    assert set(pool.drives[held]).isdisjoint(pool.drives[~held]) and len(set(pool.drives[held])) == 8
    s = cn.Schedule(pool, ~held, 8, 50, seed=1)
    seen = {t for u in range(50) for t, _, _ in s[u]}
    assert seen.isdisjoint({pool.tokens[i] for i in np.flatnonzero(held)})
    assert all(np.array_equal(x[1], y[1]) and x[0] == y[0] for x, y in zip(s[3], s[3]))  # same update, same draw
    val = [r for b in cn.val_items(pool, held) for r in b]
    assert {t for t, _, _ in val} <= {pool.tokens[i] for i in np.flatnonzero(held)} and all(len(p) == 4 for _, p, _ in val)


def test_at_most_half_of_a_scenes_paths_collide_unless_all_do(tmp_path):
    pool, _ = make_pool(tmp_path)
    rng = np.random.default_rng(0)
    for i in range(len(pool.tokens)):
        y = pool.y[pool.draw(i, rng)]
        all_hit = pool.y[pool.start[i]:pool.start[i + 1]].all()
        assert len(y) == cn.K and (y.sum() <= cn.K / 2 or all_hit)


def test_metrics_on_a_perfect_a_reversed_and_a_known_ranking():
    y = np.array([1, 1] + [0] * 98)
    p = np.linspace(1, 0, 100)
    m = cn.metrics(p, y)
    assert m["auroc"] == m["ap"] == m["caught_at_1pct"] == 1.0
    assert cn.metrics(-p, y)["auroc"] == 0.0
    y = np.zeros(102)
    y[[0, 50]] = 1  # one collision on top, one below 49 of 100 safe paths
    m = cn.metrics(np.linspace(1, 0, 102), y)
    assert m["auroc"] == pytest.approx((1 + 0.51) / 2) and m["ap"] == pytest.approx((1 + 2 / 51) / 2)
    assert m["caught_at_10pct"] == 0.5


def test_scaled_paths_keep_the_shape_and_go_straight_past_the_end():
    xy = np.stack([np.arange(1, 9) * 2.0, np.zeros(8)], 1)
    assert np.allclose(cp.scaled(xy, 1.5)[:, 0], np.arange(1, 9) * 3.0) and np.allclose(cp.scaled(xy, 0.5)[:, 0], np.arange(1, 9))
    assert np.allclose(cp.scaled(np.zeros((8, 2)), 1.5), 0)


def test_generator_folders_pair_the_two_halves_under_one_name(tmp_path):
    for h in (0, 1):
        (tmp_path / f"selector-c6-gen-half{h}-rl" / "navtrain_rl_4500" / "steps2" / "single").mkdir(parents=True)
    got = cp.gen_folders(str(tmp_path))
    assert [(n, h) for n, h, _ in got] == [("gen:c6:single", 0), ("gen:c6:single", 1)]


def test_network_shapes_for_the_arm_without_images():
    torch = pytest.importorskip("torch")
    m = cn.build("blind", "", 2).eval()
    path = torch.randn(3, 5, 8, 6)
    out = m(torch.zeros(3, 3, 3, cn.H, cn.W, dtype=torch.uint8), torch.randn(3, cn.EGO), path)
    assert out.shape == (3, 5)
    alone = m(torch.zeros(3, 3, 3, cn.H, cn.W, dtype=torch.uint8), torch.zeros(3, cn.EGO), path[:, :1])
    both = m(torch.zeros(3, 3, 3, cn.H, cn.W, dtype=torch.uint8), torch.zeros(3, cn.EGO), path)
    assert torch.allclose(alone[:, 0], both[:, 0], atol=1e-5)  # a path's score does not depend on the others
