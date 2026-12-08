"""``pilot_sft/heads/narr_single.py`` (NARRATION_PLAN N6): the gate that keeps the narration LoRA off the prompt."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot_sft" / "heads"))

import narr_single as ns  # noqa: E402


def test_gate_mask_right_and_left_padding():
    # two rows: 6 tokens (prompt 4) and 4 tokens (prompt 3), padded to 6
    right = ns.gate_mask([6, 4], [4, 3], 6, left_pad=False)
    assert right.tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]]
    left = ns.gate_mask([6, 4], [4, 3], 6, left_pad=True)
    assert left.tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1]]


def test_gate_hook_applies_only_to_full_sequence_calls():
    import torch
    ns.GATE["mask"] = torch.tensor([[0.0, 1.0, 1.0]])
    out = torch.ones(1, 3, 2)
    assert ns.gate_hook(None, None, out)[0, :, 0].tolist() == [0.0, 1.0, 1.0]
    step = torch.ones(1, 1, 2)  # a decoding call: one new token, the LoRA stays on
    assert ns.gate_hook(None, None, step).tolist() == step.tolist()
    ns.GATE["mask"] = None
    assert ns.gate_hook(None, None, out).tolist() == out.tolist()


def test_path_text():
    assert ns.path_text(np.array([[1.04, -0.04], [2.0, 0.26]])) == "(1.0, 0.0) (2.0, 0.3)"
