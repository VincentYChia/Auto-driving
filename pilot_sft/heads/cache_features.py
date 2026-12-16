"""Store a frozen pilot's hidden states for the path generators: one prefill per sample, no text decoding.

    python pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <H1 run>/adapter \\
        --view <pilot_v1 view> --split train --out <cache>/train --layers 12,18,24
    python pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter <H1 run>/adapter \\
        --navtest <navtest_inputs.json> --out <cache>/navtest --layers 12,18,24

The model sees each sample exactly as in training and NAVSIM prediction: the chat-templated prompt (the
adapter's prompt version), ending where the answer starts, and the 640 px view image. The adapter is merged
into the base model (LoRA and the trained vision tower). For each ``--layers`` index ``l`` it keeps
``hidden_states[l]`` (0 = embeddings, 24 = the last layer of the 0.8B) for the tokens from the image on; the
layout is in ``features.py``. ``--limit`` caps the rows (timing runs). Re-running an unfinished split resumes.

RL_PLAN D4 (four camera frames): ``--frames N`` (default: the adapter's run.json) gives each sample the N-frame input
it was trained on (``train_lora.with_frames``, oldest first). The stored tokens start at the LAST image, the current
frame, so a row has the same layout and size as a one-frame pilot's and the path generators read it unchanged; the
earlier frames act through attention. For navtest, ``--past-map``/``--past-dir`` are ``past_frames.py navtest
--steps 3``'s output: a past frame that is itself a navtest scene uses that scene's image, the others the built
``cam_f0`` images, and a frame without an image repeats the current one (as in training). With N = 1 nothing changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # pilot_sft/: train_lora, predict_navsim, view_images
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # the repo: data_pipeline

import cues as cues_mod  # noqa: E402  pilot_sft/heads/
import features  # noqa: E402  pilot_sft/heads/
import predict_navsim  # noqa: E402
import quant  # noqa: E402  pilot_sft/heads/
import train_lora  # noqa: E402
from data_pipeline.v1 import pilot_view  # noqa: E402
from view_images import ViewImages  # noqa: E402


def last_index(ids: List[int], token: int) -> int:
    """Position of the last ``token`` in ``ids`` (the current frame's <|vision_start|>)."""
    return len(ids) - 1 - ids[::-1].index(token)


def navtest_past_files(records: List[Dict[str, Any]], past_map: Dict[str, list], past_dir: str) -> Dict[str, list]:
    """{navtest id: [image file of each past frame, oldest first, or None]} from ``past_frames.py navtest``'s output.
    ``past_map`` lists the frames newest first (0.5 s, 1.0 s, 1.5 s earlier)."""
    own = {r["id"]: r["image"] for r in records}
    built = {}
    path = os.path.join(past_dir, "inputs_past.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            built = {r["id"]: os.path.join(past_dir, r["image"]) for r in json.load(f)}
    out = {}
    for r in records:
        ps = past_map.get(r["id"]) or []
        out[r["id"]] = [own.get(p) or built.get(p) if p else None for p in reversed(ps)]
    return out


def load_items(args) -> Tuple[List[Dict[str, Any]], str, str]:
    """The samples in row order, the prompt version, and a description of the source."""
    version = predict_navsim.run_prompt_version(args.adapter)
    if args.navtest:
        with open(args.navtest, encoding="utf-8") as f:
            records = sorted(json.load(f), key=lambda r: r["id"])
        past = {}
        if args.frames > 1:
            if not args.past_map:
                raise SystemExit("--frames > 1 on navtest needs --past-map (past_frames.py navtest --steps 3)")
            with open(args.past_map, encoding="utf-8") as f:
                past = navtest_past_files(records, json.load(f), args.past_dir or os.path.dirname(args.past_map))
        items = []
        for r in records:
            it = predict_navsim.item(r, version)
            it["file"] = r["image"]  # the camera image on disk, resized like the view at load time
            if args.frames > 1:  # frame names are files here (Encoder.images)
                it["image"], it["past_images"] = r["image"], past[r["id"]]
            items.append(it)
        source = f"navtest {args.navtest}"
    else:
        items = train_lora.read_jsonl(os.path.join(args.view, f"{args.split}.jsonl"))
        with open(os.path.join(args.view, "view.json"), encoding="utf-8") as f:
            view_version = json.load(f).get("prompt_version") or "pilot_v1.1"
        if view_version != version:
            raise SystemExit(f"the view has prompt {view_version}, the adapter was trained on {version}")
        source = f"view {args.view} split {args.split}"
    items = items[: args.limit]
    if args.frames > 1:
        items = [train_lora.with_frames(it, args.frames) for it in items]
        source += f"; {args.frames} frames"
    return items, version, source


class Encoder:
    """Prompt text, image and processor call for one batch; one processor and image reader per thread."""

    def __init__(self, processor_dir: str, view: str):
        from transformers import AutoProcessor

        self.processor_dir, self.view, self.local = processor_dir, view, threading.local()
        self.AutoProcessor = AutoProcessor

    def tools(self):
        if not hasattr(self.local, "processor"):
            p = self.AutoProcessor.from_pretrained(self.processor_dir)
            p.tokenizer.padding_side = "right"  # causal and linear-attention layers: padding after the tokens
            self.local.processor, self.local.images = p, (ViewImages(self.view) if self.view else None)
        return self.local.processor, self.local.images

    def images(self, it: Dict[str, Any], images) -> list:
        """The sample's images in prompt order (one, or its frames, oldest first)."""
        from PIL import Image
        import io

        if "file" in it:
            out = []
            for name in (it.get("frames") or [it["file"]]):
                with open(name, "rb") as f:
                    out.append(Image.open(io.BytesIO(pilot_view.resize_bytes(f.read()))).convert("RGB"))
            return out
        return [images.open(n).convert("RGB") for n in train_lora.item_images(it)]

    def __call__(self, items: List[Dict[str, Any]]):
        processor, images = self.tools()
        texts = [train_lora.prompt_text(processor, it) for it in items]
        pictures = [im for it in items for im in self.images(it, images)]  # flat, in prompt order (as training)
        return processor(text=texts, images=pictures, padding=True, return_tensors="pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, help="the frozen pilot's adapter (H1: <run>/adapter)")
    parser.add_argument("--extra-adapter", default=None,
                        help="RL_PLAN step C: a LoRA trained on top of the merged pilot (rl_whole.py lora_rl_<u>), "
                             "merged in after it")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--view", help="pilot_v1 view folder (with --split)")
    src.add_argument("--navtest", help="navtest_inputs.json (paths rewritten for this machine)")
    parser.add_argument("--split", default="train", choices=("train", "dev"))
    parser.add_argument("--frames", type=int, default=None,
                        help="RL_PLAN D4: camera frames per sample (default: the adapter's run.json, else 1)")
    parser.add_argument("--past-map", default=None, help="navtest with --frames > 1: past_frames.py's past_map.json")
    parser.add_argument("--past-dir", default=None, help="its folder with inputs_past.json and cam_f0/ (default: "
                                                         "the past map's folder)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", default="12,18,24", help="hidden_states indices to keep [proposed]")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4, help="threads building batches ahead of the GPU")
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows (timing runs)")
    parser.add_argument("--cue-set", default=None, choices=cues_mod.CUE_SETS,
                        help="docs/archive/CONTEXT_PLAN.md: add the simulated reasoner's line to every sample")
    parser.add_argument("--cues", default=None, help="cue_gen.py output (needed unless --cue-set control)")
    parser.add_argument("--cue-place", default="system", choices=("system", "suffix"))
    parser.add_argument("--cue-lines", default=None,
                        help="hand-annotated cues (docs/training_data/cues_v0 annotations JSONL: token, cue): rows "
                             "with a line get it, the rest get none")
    parser.add_argument("--quant", default="none", choices=quant.KINDS,
                        help="docs/archive/CONTEXT_PLAN.md section 1: quantize the pilot's language model (evaluation only)")
    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    if args.frames is None:
        run_json = os.path.join(os.path.dirname(os.path.normpath(args.adapter)), "run.json")
        args.frames = 1
        if os.path.exists(run_json):
            with open(run_json, encoding="utf-8") as f:
                args.frames = int(json.load(f).get("frames") or 1)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    torch.set_num_threads(2)
    items, version, source = load_items(args)
    cue_info = None
    if args.cue_set:
        if args.cue_set != "control" and not args.cues:
            raise SystemExit("--cue-set needs --cues (cue_gen.py output) unless it is 'control'")
        table = {}
        if args.cues:
            with open(args.cues, encoding="utf-8") as f:
                table = json.load(f)["cues"]
        lines = [cues_mod.cue_text(table.get(it["id"].rsplit("/", 1)[-1]), args.cue_set) for it in items]
        items = [cues_mod.apply_cue(it, line, args.cue_place) for it, line in zip(items, lines)]
        none = f"Instructor: {cues_mod.NONE}."
        cue_info = {"cue_set": args.cue_set, "cue_place": args.cue_place,
                    "cues": os.path.abspath(args.cues) if args.cues else None,
                    "rows_with_a_cue": sum(1 for l in lines if l != none),
                    "rows_missing_from_cues": sum(1 for it in items if table and it["id"].rsplit("/", 1)[-1] not in table)}
        print(f"cues: {cue_info}", flush=True)
    elif args.cue_lines:
        with open(args.cue_lines, encoding="utf-8") as f:
            table = {r["token"]: r["cue"] for r in (json.loads(l) for l in f if l.strip())}
        hit = [it["id"].rsplit("/", 1)[-1] in table for it in items]
        items = [cues_mod.apply_cue(it, table[it["id"].rsplit("/", 1)[-1]], args.cue_place) if h else it
                 for it, h in zip(items, hit)]
        cue_info = {"cue_lines": os.path.abspath(args.cue_lines), "cue_place": args.cue_place, "rows_with_a_cue": sum(hit)}
        print(f"cues: {cue_info}", flush=True)
    encoder = Encoder(args.adapter, args.view)
    processor, _ = encoder.tools()
    tok = processor.tokenizer
    vision_start = tok.convert_tokens_to_ids("<|vision_start|>")

    # tokens per row, known before any image is read: the text's tokens from <|vision_start|> on, with the
    # image placeholder expanded to the image's visual tokens (one image size per split, checked per batch)
    # with N frames the stored tokens start at the last image; the N-1 earlier placeholders expand before it
    probe = encoder(items[:1])
    ids0 = probe["input_ids"][0].tolist()
    n_images = len(train_lora.item_images(items[0]))
    n_visual = sum(1 for i in ids0 if i == tok.convert_tokens_to_ids("<|image_pad|>")) // n_images
    texts = [train_lora.prompt_text(processor, it) for it in items]
    text_ids = tok(texts, add_special_tokens=False)["input_ids"]
    last = [last_index(ids, vision_start) for ids in text_ids]
    starts = [i + (n_images - 1) * (n_visual - 1) for i in last]  # positions after the earlier images expand
    expected = np.array([len(ids) - i + n_visual - 1 for ids, i in zip(text_ids, last)], dtype=np.int64)
    if len(set(starts)) != 1 and not ((args.cue_set or args.cue_lines) and args.cue_place == "system"):
        raise SystemExit(f"the system prefix differs between samples: {sorted(set(starts))[:5]}")
    starts_arr = np.array(starts, dtype=np.int64)  # each row's image start (equal unless the cue is in the system text)
    tokens = int(expected.max())
    print(f"{len(items)} rows from {source}; prompt {version}; {n_visual} visual tokens; "
          f"{expected.min()}-{tokens} stored tokens per row; prefix of {min(starts)}-{max(starts)} tokens dropped",
          flush=True)

    device = "cuda"
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    if args.extra_adapter:  # RL_PLAN step C: the whole-model RL's LoRA, on top of the merged pilot
        model = PeftModel.from_pretrained(model, args.extra_adapter).merge_and_unload()
    quant.quantize_before_device(model.model, args.quant)
    model = model.to(device).eval()
    quant.quantize_on_device(model.model, args.quant)
    backbone = model.model  # vision tower + language model, without the LM head (no logits over the vocabulary)
    width = model.config.get_text_config().hidden_size

    settings = {"model": args.model, "adapter": os.path.abspath(args.adapter), "source": source,
                "extra_adapter": os.path.abspath(args.extra_adapter) if args.extra_adapter else None,
                "prompt_version": version, "visual_tokens": n_visual, "frames": args.frames,
                "stored_from": "the last image (the current frame)",
                "prefix_tokens_dropped": starts[0] if len(set(starts)) == 1 else [min(starts), max(starts)],
                "hidden_states_index": "0 = embeddings, k = output of decoder layer k",
                "padding": "right", "image_width_px": pilot_view.WIDTH}
    if cue_info:
        settings["cues"] = cue_info
    if args.quant != "none":
        settings["quant"] = {"kind": args.quant, "modules": "language-model linear layers (quant.py)"}
    writer = features.Writer(args.out, layers, len(items), tokens, width, settings)
    todo = list(range(writer.done, len(items), args.batch))
    print(f"{writer.done} rows already written, {len(todo)} batches to run", flush=True)

    start, done0, checked_last = time.time(), writer.done, False
    with ThreadPoolExecutor(args.workers) as pool, torch.inference_mode():
        pending = {}
        for j, s in enumerate(todo[: 2 * args.workers]):
            pending[j] = pool.submit(encoder, items[s : s + args.batch])
        for j, s in enumerate(todo):
            batch = pending.pop(j).result()
            nxt = j + 2 * args.workers
            if nxt < len(todo):
                pending[nxt] = pool.submit(encoder, items[todo[nxt] : todo[nxt] + args.batch])
            chunk = items[s : s + args.batch]
            batch = batch.to(device)
            ids = batch["input_ids"]
            pos = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
            row_start = torch.where(ids == vision_start, pos, torch.full_like(pos, -1)).max(dim=1).values  # last image
            want = torch.as_tensor(starts_arr[s : s + len(chunk)], device=row_start.device)
            if not bool((row_start == want).all()):
                raise SystemExit(f"batch at row {s}: image starts at {row_start.tolist()}, expected {want.tolist()}")
            stored = batch["attention_mask"].sum(dim=1) - row_start
            if stored.tolist() != expected[s : s + len(chunk)].tolist():
                raise SystemExit(f"batch at row {s}: {stored.tolist()} tokens, expected "
                                 f"{expected[s : s + len(chunk)].tolist()}")
            out = backbone(**batch, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            if not checked_last:  # is the last entry the normed output? recorded, not assumed
                settings["last_index_equals_last_hidden_state"] = bool(
                    torch.equal(hs[-1], out.last_hidden_state)) if len(hs) - 1 in layers else None
                settings["hidden_states_count"] = len(hs)
                checked_last = True
            t = int(stored.max())
            feats = {l: features.from_image(hs[l], row_start, t).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
                     for l in layers}
            metas = []
            for it in chunk:
                m = {"id": it["id"], "ego": features.parse_ego(it["prompt"])}
                if "target_xy" in it:
                    m["target_xy"], m["target_yaw"] = it["target_xy"], it.get("target_yaw")
                metas.append(m)
            writer.write(feats, stored.tolist(), metas)
            if j % 50 == 0 or j == len(todo) - 1:
                rate = (writer.done - done0) / (time.time() - start)
                left = (len(items) - writer.done) / max(rate, 1e-9)
                print(f"{writer.done}/{len(items)} rows, {rate:.1f} rows/s, {left / 3600:.2f} h left", flush=True)
    elapsed = time.time() - start
    size = sum(os.path.getsize(os.path.join(args.out, f"feat_{l}.u16")) for l in layers)
    extra = {"elapsed_s": round(elapsed, 1), "rows_per_s": round((writer.done - done0) / max(elapsed, 1e-9), 2),
             "bytes": size, "last_index_equals_last_hidden_state": settings.get("last_index_equals_last_hidden_state"),
             "hidden_states_count": settings.get("hidden_states_count"),
             "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    writer.finish(extra)
    print(json.dumps(extra), flush=True)


if __name__ == "__main__":
    main()
