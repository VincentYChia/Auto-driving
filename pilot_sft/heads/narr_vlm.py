"""docs/archive/NARRATION_PLAN.md N2a: a vision-language model names the main reason for the driver's plan (GPU).

    python pilot_sft/heads/narr_vlm.py --model Qwen/Qwen3.5-2B --view <v1-hard-p12> --scenes <n1_scenes_v2.json> \\
        --paths <n1/paths.json> --out <dir>/qwen35_2b.json [--adapter <H1>/adapter]

For every dev-v2 scene with listed road users (N1): the front frame with each listed road user boxed and lettered
(A, B, ...; set-of-marks), the plan's what-narration (``narr_what``) from the live unchanged path, the ego speed, and
the options (each road user by class, side and distance, plus N: none of them). The model's answer is the option letter
with the highest next-token probability after the chat prompt (thinking off). With ``--adapter`` the adapter is merged
first (the driver's own 0.8B). Writes {token: {"letters": {letter: track or null}, "probs": {...}, "pick": letter}}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import narr_what as nw  # noqa: E402
import train_lora  # noqa: E402

LETTERS = "ABCDEFGH"
NONE = "N"
SYSTEM = "You explain the plans of a self-driving car."


def option_text(o: dict) -> str:
    word = {"vehicle": "vehicle", "pedestrian": "pedestrian", "bicycle": "bicycle"}.get(o["name"], o["name"])
    if o["x"] > 0 and abs(o["y"]) < 1.8:
        side = "ahead in our lane"
    elif o["x"] > 0:
        side = "ahead on the " + ("left" if o["y"] > 0 else "right")
    else:
        side = "beside us on the " + ("left" if o["y"] > 0 else "right")
    return f"{word} {side}, {math.hypot(o['x'], o['y']):.0f} m away"


def question(what: str, speed: float, objects: list) -> str:
    lines = [f"The self-driving car is moving at {speed:.1f} m/s. Its plan for the next 4 seconds: {what}.",
             "Which of the marked road users is the main reason for this plan?"]
    lines += [f"{LETTERS[i]}: {option_text(o)}" for i, o in enumerate(objects)]
    lines += [f"{NONE}: none of them (the road itself)", "Answer with one letter."]
    return "\n".join(lines)


def marked(frame: np.ndarray, objects: list):
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    for i, o in enumerate(objects):
        x0, y0, x1, y1 = o["rect"]
        d.rectangle([x0, y0, x1, y1], outline=(255, 30, 30), width=2)
        tx, ty = x0 + 1, max(0, y0 - 12)
        d.rectangle([tx, ty, tx + 10, ty + 11], fill=(255, 30, 30))
        d.text((tx + 2, ty), LETTERS[i], fill=(255, 255, 255))
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--view", required=True)
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from view_images import ViewImages

    device = "cuda"
    if a.adapter:
        import cue_branch_train as cbt

        model, _ = cbt.load_lm(a.model, a.adapter, device)
        processor = AutoProcessor.from_pretrained(a.adapter)
    else:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
        processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "right"
    tok = processor.tokenizer
    letter_ids = {}
    for L in LETTERS + NONE:
        ids = tok.encode(L, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"letter {L} is not one token: {ids}")
        letter_ids[L] = ids[0]
    with open(a.scenes, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    with open(a.paths, encoding="utf-8") as f:
        paths = json.load(f)
    items = {it["id"].rsplit("/", 1)[-1]: it for it in train_lora.read_jsonl(os.path.join(a.view, "dev.jsonl"))}
    images = ViewImages(a.view)
    toks = [t for t, r in scenes.items() if r["objects"] and t in items and t in paths][: a.limit]
    out = {}
    t0 = time.time()
    for k in range(0, len(toks), a.bs):
        part = toks[k : k + a.bs]
        texts, imgs = [], []
        for t in part:
            rec = scenes[t]
            what = nw.describe(paths[t]["live"], rec["ego_speed"])["text"]
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "image"},
                                                 {"type": "text", "text": question(what, rec["ego_speed"], rec["objects"])}]}]
            try:
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=False))
            except TypeError:
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(marked(np.asarray(images.open(items[t]["image"]).convert("RGB")), rec["objects"]))
        batch = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model.model(**batch, use_cache=False).last_hidden_state
            last = batch["attention_mask"].sum(dim=1) - 1
            logits = model.lm_head(hs[torch.arange(hs.shape[0], device=device), last]).float()
        for i, t in enumerate(part):
            n = len(scenes[t]["objects"])
            opts = list(LETTERS[:n]) + [NONE]
            lp = torch.log_softmax(logits[i, [letter_ids[L] for L in opts]], dim=-1).exp().cpu().numpy()
            out[t] = {"letters": {L: (scenes[t]["objects"][j]["track"] if L != NONE else None) for j, L in enumerate(opts)},
                      "probs": {L: round(float(v), 4) for L, v in zip(opts, lp)}, "pick": opts[int(np.argmax(lp))]}
        if (k // a.bs) % 50 == 0:
            print(f"{k + len(part)}/{len(toks)} scenes, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "adapter": a.adapter, "scenes": len(out), "seconds": round(time.time() - t0, 1),
                   "example_question": question("slow down", 5.0, scenes[toks[0]]["objects"]) if toks else None,
                   "answers": out}, f)
    print(json.dumps({"scenes": len(out), "picks": {L: sum(1 for v in out.values() if v["pick"] == L) for L in LETTERS + NONE}}))


if __name__ == "__main__":
    main()
