"""docs/archive/CONTEXT_PLAN.md section 1: time the fast loop end to end, one plan at a time (batch 1), on this machine's GPU.

    python pilot_sft/heads/fast_loop_timing.py --model Qwen/Qwen3.5-0.8B --adapter <H1>/adapter \\
        --head <run>/avg_3000_5000.pt --view <dev view> --n 200 --quant int8 --out <timing.json>

Per plan: the processor (prompt text, image resize, tokens), the 0.8B prefill (no decoding), the layers the path
writer reads (from the image on), and the writer's path (2 flow steps, deterministic). Reported: median and p95 of
each stage and of the whole plan after ``--warmup`` plans, the steady plan rate (1 / median), and peak GPU memory.
Eager PyTorch, no compilation. The image is read from disk before the clock starts (a camera delivers it in memory).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import features  # noqa: E402
import quant  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--extra-adapter", default=None)
    p.add_argument("--head", required=True, help="the path writer's weights (.pt)")
    p.add_argument("--view", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--layers", default="12,18,24")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--quant", default="none", choices=quant.KINDS)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    import train_lora
    from cache_features import Encoder
    from predict_head import load_head

    layers = [int(x) for x in a.layers.split(",")]
    items = train_lora.read_jsonl(os.path.join(a.view, f"{a.split}.jsonl"))[: a.n + a.warmup]
    enc = Encoder(a.adapter, a.view)
    processor, images = enc.tools()
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    if a.extra_adapter:
        model = PeftModel.from_pretrained(model, a.extra_adapter).merge_and_unload()
    quant.quantize_before_device(model.model, a.quant)
    model = model.to("cuda").eval()
    quant.quantize_on_device(model.model, a.quant)
    backbone = model.model
    head = load_head(a.head, "cuda")
    torch.cuda.reset_peak_memory_stats()

    stages = {"processor": [], "prefill": [], "writer": [], "total": []}
    sync = torch.cuda.synchronize
    with torch.inference_mode():
        for i, it in enumerate(items):
            img = enc.image(it, images)  # read from disk before the clock: a camera hands the frame over in memory
            sync()
            t0 = time.perf_counter()
            text = train_lora.prompt_text(processor, it)
            batch = processor(text=[text], images=[img], return_tensors="pt").to("cuda")
            sync()
            t1 = time.perf_counter()
            out = backbone(**batch, output_hidden_states=True, use_cache=False)
            start = int((batch["input_ids"][0] == vision_start).int().argmax())
            feats = torch.stack([out.hidden_states[l][:, start:] for l in layers], dim=1)  # [1, L, t, d] bf16
            sync()
            t2 = time.perf_counter()
            mask = torch.ones(feats.shape[0], feats.shape[2], dtype=torch.bool, device="cuda")
            ego = torch.tensor([features.parse_ego(it["prompt"])], dtype=torch.float32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                path, _ = head.generate(feats, mask, ego, k=1, steps=a.steps, temperature=0.0)
            sync()
            t3 = time.perf_counter()
            if i >= a.warmup:
                for k, v in (("processor", t1 - t0), ("prefill", t2 - t1), ("writer", t3 - t2), ("total", t3 - t0)):
                    stages[k].append(1000 * v)
    res = {k: {"median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2)}
           for k, v in stages.items()}
    res["plans_per_s_steady"] = round(1000.0 / res["total"]["median_ms"], 1)
    res["plans_per_s_p95"] = round(1000.0 / res["total"]["p95_ms"], 1)
    res["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    res["settings"] = {"quant": a.quant, "n": len(stages["total"]), "warmup": a.warmup, "steps": a.steps,
                       "head": os.path.abspath(a.head), "gpu": torch.cuda.get_device_name(0), "eager": True}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
