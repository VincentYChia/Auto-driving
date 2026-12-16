"""docs/archive/CONTEXT_PLAN.md section 4, iteration 3: the instructor-cue branch on a frozen writer (cue_branch.py) leaves
every scene without a line exactly as the default writer drives it."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import cue_branch as cb  # noqa: E402
import model as hm  # noqa: E402


def tiny_head(seed=0):
    torch.manual_seed(seed)
    cfg = hm.HeadConfig(kind="flow", layers=[1, 2, 3], d_in=16, width=32, depth=3, heads=2, mlp=2, max_tokens=40)
    stats = {"mean": torch.zeros(16), "std": torch.ones(16)}
    head = hm.Head(cfg, stats).eval()
    for blk in head.trunk.blocks:  # non-trivial blocks (zero-init would hide differences)
        torch.nn.init.normal_(blk.ada[1].weight, std=0.05)
        torch.nn.init.normal_(blk.o2.weight, std=0.05)
    torch.nn.init.normal_(head.trunk.out_ada[1].weight, std=0.05)
    return head


def batch(b=3, t=7, n=5):
    feats = torch.randn(b, 3, t, 16)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 5:] = False
    ego = torch.randn(b, hm.EGO_DIM)
    cue_feats = torch.randn(b, 3, n, 16)
    cue_mask = torch.ones(b, n, dtype=torch.bool)
    cue_mask[1] = False  # row 1 has no line
    cue_mask[2, 3:] = False
    return feats, mask, ego, cue_feats, cue_mask


def test_parse_blocks():
    assert cb.parse_blocks("all", 4) == [0, 1, 2, 3]
    assert cb.parse_blocks("6-8", 12) == [6, 7, 8]
    assert cb.parse_blocks("1,3", 12) == [1, 3]


def test_without_branch_the_trunk_is_the_writer_itself():
    head = tiny_head()
    feats, mask, ego, _, _ = batch()
    kvs, mm = head.trunk.memory(feats, mask)
    x = torch.randn(3, hm.N_WP, 32)
    cond = head.trunk.condition(ego, torch.rand(3))
    assert torch.allclose(cb.trunk_forward(head.trunk, x, kvs, mm, cond, None, None, None),
                          head.trunk(x, kvs, mm, cond), atol=1e-6)
    want, _ = head.generate(feats, mask, ego, k=1, steps=2, temperature=0.0)
    got = cb.generate(head, None, feats, mask, ego, 2)
    assert torch.allclose(got, want[:, 0], atol=1e-5)


def test_branch_starts_as_the_identity_and_rows_without_a_line_never_change():
    head = tiny_head()
    branch = cb.CueBranch(head.cfg, [0, 2], n_layers=3).eval()
    feats, mask, ego, cf, cm = batch()
    base = cb.generate(head, branch, feats, mask, ego, 2)
    at_start = cb.generate(head, branch, feats, mask, ego, 2, cf, cm)
    assert torch.allclose(at_start, base, atol=1e-6)  # all gates 0
    with torch.no_grad():
        branch.gate.fill_(1.0)
    moved = cb.generate(head, branch, feats, mask, ego, 2, cf, cm)
    assert torch.allclose(moved[1], base[1], atol=1e-6)  # row 1 has no line: the default writer's path
    assert not torch.allclose(moved[0], base[0], atol=1e-4) and not torch.allclose(moved[2], base[2], atol=1e-4)


def test_loss_has_gradients_only_through_the_branch():
    head = tiny_head()
    for q in head.parameters():
        q.requires_grad_(False)
    branch = cb.CueBranch(head.cfg, [1], n_layers=3)
    feats, mask, ego, cf, cm = batch()
    xy = torch.randn(3, hm.N_WP, 2)
    torch.manual_seed(1)
    loss = cb.loss(head, branch, feats, mask, ego, xy, cf, cm)
    loss.backward()
    assert branch.gate.grad is not None and float(branch.gate.grad.abs().sum()) > 0
    torch.manual_seed(1)  # without a line: the writer's own flow loss on the same draws
    plain = cb.loss(head, branch, feats, mask, ego, xy)
    torch.manual_seed(1)
    ref = head.cont_loss(*head.trunk.memory(feats, mask), ego, xy)["loss"]
    assert torch.allclose(plain, ref, atol=1e-6)


def test_simulated_lines_use_the_hand_vocabulary():
    import cue_branch_eval as e

    c = {"lead": ["car ahead stopped, close"], "cut_in": ["car cutting in from left"], "vru": ["pedestrian on right"],
         "side": ["car on right"]}
    assert e.sim_line(c) == "Instructor: car ahead stopped; car merging from left; pedestrian on right."
    assert e.sim_line({"lead": ["slower car ahead"], "cut_in": [], "vru": [], "side": []}) == "Instructor: slow car ahead."
    assert e.sim_line(None) == "Instructor: nothing notable."
