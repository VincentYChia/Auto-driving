"""docs/archive/CONTEXT_PLAN.md section 1: quantize the 0.8B pilot's language model for the quantization benchmark.

Weight quantization of the merged pilot's language-model linear layers (the vision tower and the unused LM head stay
bf16), applied after the adapters are merged:
- ``int8``: torchao int8 weight-only;
- ``int4``: torchao int4 weight-only, group size 128, tinygemm tile-packed layout (layers whose input width is not a
  multiple of 128 stay bf16);
- ``fp8``: torchao float8 dynamic activations and float8 weights (Ada and newer GPUs);
- ``nf4``: bitsandbytes 4-bit NormalFloat, bf16 compute (applied on the CPU, quantized when moved to the GPU).
``none`` leaves the model as it is. Evaluation only: nothing is trained.
"""
from __future__ import annotations

from typing import List

KINDS = ("none", "int8", "int4", "fp8", "nf4")
INT4_GROUP = 128


def language_model(backbone):
    """The language model inside the pilot's backbone (``model.model``)."""
    for name in ("language_model", "text_model"):
        lm = getattr(backbone, name, None)
        if lm is not None:
            return lm
    raise SystemExit(f"no language model in {type(backbone).__name__}: {[n for n, _ in backbone.named_children()]}")


def eligible(in_features: int, kind: str) -> bool:
    """Whether a linear layer of this input width is quantized under ``kind``."""
    if kind not in KINDS:
        raise ValueError(f"unknown quantization {kind!r}, expected one of {KINDS}")
    if kind == "none":
        return False
    if kind == "int4":
        return in_features % INT4_GROUP == 0
    return True


def targets(module, kind: str) -> List[str]:
    """Names of the linear layers ``quantize`` changes (for the record)."""
    import torch

    return [n for n, m in module.named_modules() if isinstance(m, torch.nn.Linear) and eligible(m.in_features, kind)]


def quantize_before_device(backbone, kind: str) -> None:
    """Steps that must run while the weights are on the CPU (bitsandbytes quantizes on the move to the GPU)."""
    if kind != "nf4":
        return
    import bitsandbytes as bnb
    import torch

    def swap(module):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                new = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                        compute_dtype=torch.bfloat16, quant_type="nf4")
                new.weight = bnb.nn.Params4bit(child.weight.data.to("cpu").contiguous(), requires_grad=False,
                                               quant_type="nf4")
                if child.bias is not None:
                    new.bias = torch.nn.Parameter(child.bias.data, requires_grad=False)
                setattr(module, name, new)
            else:
                swap(child)

    swap(language_model(backbone))


def quantize_on_device(backbone, kind: str) -> None:
    """torchao settings, once the model is on the GPU."""
    if kind in ("none", "nf4"):
        return
    import torch
    from torchao.quantization import quantize_

    if kind == "int8":
        from torchao.quantization import Int8WeightOnlyConfig as Config

        cfg = Config()
    elif kind == "int4":
        from torchao.quantization import Int4WeightOnlyConfig as Config

        # the tinygemm tile-packed layout runs on torch's own int4 kernel (torchao 0.18's default "plain" layout
        # needs the separate mslk library; checked on the desktop 2026-12-02)
        cfg = Config(group_size=INT4_GROUP, int4_packing_format="tile_packed_to_4d")
    else:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig as Config

        cfg = Config()
    quantize_(language_model(backbone), cfg,
              filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear) and eligible(m.in_features, kind))
