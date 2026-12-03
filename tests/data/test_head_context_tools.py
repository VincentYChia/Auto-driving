"""docs/CONTEXT_PLAN.md: the quantization selection (quant.py) and the per-row image start (cache_features.from_image)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import quant  # noqa: E402


def test_quant_eligible_layers():
    assert not quant.eligible(1024, "none")
    assert quant.eligible(1024, "int8") and quant.eligible(1000, "int8")
    assert quant.eligible(1024, "int4") and not quant.eligible(1000, "int4")  # int4 needs whole groups of 128
    assert quant.eligible(1000, "nf4") and quant.eligible(1000, "fp8")
    with pytest.raises(ValueError):
        quant.eligible(1024, "int3")


def test_quant_targets_and_language_model_lookup():
    torch = pytest.importorskip("torch")

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(256, 256)
            self.language_model = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1000, 64))

    b = Backbone()
    lm = quant.language_model(b)
    assert quant.targets(lm, "int4") == ["0"] and quant.targets(lm, "int8") == ["0", "1"]
    assert quant.targets(lm, "none") == []
    with pytest.raises(SystemExit):
        quant.language_model(torch.nn.Module())


def test_from_image_equal_starts_is_the_plain_slice_and_rows_follow_their_own_start():
    torch = pytest.importorskip("torch")
    from features import from_image
    h = torch.arange(2 * 10 * 3, dtype=torch.float32).view(2, 10, 3)
    same = from_image(h, torch.tensor([2, 2]), 5)
    assert torch.equal(same, h[:, 2:7])
    diff = from_image(h, torch.tensor([1, 4]), 5)
    assert torch.equal(diff[0], h[0, 1:6]) and torch.equal(diff[1, :5], h[1, 4:9])
    clamp = from_image(h, torch.tensor([0, 8]), 4)
    assert torch.equal(clamp[1], torch.stack([h[1, 8], h[1, 9], h[1, 9], h[1, 9]]))  # past the end: the last position
