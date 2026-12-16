"""The reasoner (docs/archive/CONTEXT_PLAN.md section 6): Gemma 4 E4B, lightly fine-tuned to write the instructor's line.

    # Anvil, navsim env, CPU: the reasoner's view (three frames, the driver's ego and route lines, the line)
    python pilot_sft/reasoner.py data --labels <reason_labels> --view <v1-hard-pf-p12> --full-view <v1-full-p12> \\
        --hand docs/training_data/cues_v0 --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <reasoner-v1>
    # GPU: a LoRA on the language model (vision and audio towers frozen), then lines for a split
    python pilot_sft/reasoner.py train --view <reasoner-v1> --out <run> [--epochs 2]
    python pilot_sft/reasoner.py predict --view <reasoner-v1> --split dev --adapter <run>/adapter --out <run>/dev_lines.jsonl
    python pilot_sft/reasoner.py score --view <reasoner-v1> --split dev --lines <run>/dev_lines.jsonl --out <run>/dev_score.json

Data: the training anchors of ``reason_labels.py`` (each line written for its own frame) and the hand-written lines of
``docs/training_data/cues_v0`` (train split, three times each); dev: dev-v2 with the recordings' lines, and the hand
lines' dev scenes apart (``dev_hand.jsonl``). Every item carries ``frames`` (1.0 s and 0.5 s earlier, now; a frame the log
lacks repeats the current one), the driver's prompt lines that a reasoner may read (camera, ego state, route) and the
``target`` line. Images are copied into the view's own ``images.zip``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MODEL = "google/gemma-4-E4B-it"
SYSTEM = ("You are a calm, hands-off driving instructor riding along. Looking at the three front-camera frames (oldest "
          "first), mention in a few words anything that might need care, the way an instructor would; if nothing "
          "does, say nothing notable.")
KEEP_PREFIX = ("Ego state", "Route command")
ASK = "Instructor's line:"
CUE_WORDS = {"car ahead": ("car ahead", "slower car ahead", "car close ahead"), "stopped": ("stopped",),
             "braking": ("braking",), "slower": ("slower",), "cut-in": ("cutting in",), "pedestrian": ("pedestrian",),
             "bike": ("bike",)}


def reasoner_prompt(driver_prompt: str) -> str:
    keep = [l for l in driver_prompt.split("\n") if l.startswith(KEEP_PREFIX)]
    return "\n".join(["Front camera images (CAM_F0) at -1.0, -0.5 and 0 s, oldest first."] + keep + [ASK])


def cue_flags(line: str) -> dict:
    """The cue types a line states (for scoring against the recordings' lines)."""
    s = line.lower()
    return {k: any(w in s for w in ws) for k, ws in CUE_WORDS.items()}


# ---------------------------------------------------------------------------------------------------------------- data
def cmd_data(a) -> None:
    sys.path.insert(0, os.path.join(HERE, "heads"))
    import past_frames as pf

    labels = json.load(open(os.path.join(a.labels, "labels.json"), encoding="utf-8"))
    view = {s: {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.view, f"{s}.jsonl"), encoding="utf-8") if l.strip()}
            for s in ("train", "dev")}
    full = {}
    for s in ("train", "dev"):
        for l in open(os.path.join(a.full_view, f"{s}.jsonl"), encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                full[it["id"]] = it
    hand = []
    for f in sorted(os.listdir(a.hand)):
        if f.startswith("annotations_v0") and f.endswith(".jsonl"):
            hand += [json.loads(l) for l in open(os.path.join(a.hand, f), encoding="utf-8") if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    zv, zf = zipfile.ZipFile(os.path.join(a.view, "images.zip")), zipfile.ZipFile(os.path.join(a.full_view, "images.zip"))
    zo = zipfile.ZipFile(os.path.join(a.out, "images.zip.part"), "w", compression=zipfile.ZIP_STORED)
    written = set()

    def put(name, sources):
        if name in written:
            return name
        for z in sources:
            try:
                zo.writestr(name, z.read(name))
                written.add(name)
                return name
            except KeyError:
                continue
        return None

    def item_of(it, frames, target, iid, source):
        names = [put(n, (zv, zf)) for n in frames]
        names = [n or names[-1] for n in names]
        return {"id": iid, "frames": names, "system": SYSTEM, "prompt": reasoner_prompt(it["prompt"]),
                "target": target, "source": source}

    out = {"train": [], "dev": [], "dev_hand": []}
    for s in ("train", "dev"):
        for iid, r in sorted(labels[s].items()):
            if r["stale_s"] != 0.0 or iid not in view[s]:
                continue
            it = view[s][iid]
            past = it.get("past_images") or [None, None]
            out[s].append(item_of(it, [past[0] or it["image"], past[1] or it["image"], it["image"]], r["line"], iid, "recordings"))
    # hand lines: their frames 1.0 s and 0.5 s earlier from the logs, images from the full view
    by_log = defaultdict(list)
    for h in hand:
        by_log[h["log"]].append(h)
    for log, hs in sorted(by_log.items()):
        frames = pickle.load(open(os.path.join(a.logs, f"{log}.pkl"), "rb"))
        idx = {fr["token"]: i for i, fr in enumerate(frames)}
        for h in hs:
            iid = f"openscene/{log}/{h['token']}"
            it = full.get(iid)
            if it is None:
                continue
            ps = pf.past_tokens(frames, h["token"], idx) if h["token"] in idx else [None, None]
            past_names = [full.get(f"openscene/{log}/{p}", {}).get("image") if p else None for p in ps]  # [0.5 s, 1.0 s]
            fr3 = [past_names[1] or it["image"], past_names[0] or it["image"], it["image"]]
            rec = item_of(it, fr3, h["cue"], iid, f"hand {h.get('version', 'v0')}")
            if h.get("split") == "train":
                out["train"] += [rec] * a.hand_repeat
            else:
                out["dev_hand"].append(rec)
    zo.close()
    os.replace(os.path.join(a.out, "images.zip.part"), os.path.join(a.out, "images.zip"))
    random.Random(0).shuffle(out["train"])
    for s, rows in out.items():
        with open(os.path.join(a.out, f"{s}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    info = {"model": MODEL, "system": SYSTEM, "built_by": "pilot_sft/reasoner.py data (CONTEXT_PLAN section 6)",
            "counts": {s: len(r) for s, r in out.items()}, "images": len(written),
            "train_sources": dict(Counter(r["source"].split()[0] for r in out["train"]))}
    with open(os.path.join(a.out, "view.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


# ------------------------------------------------------------------------------------------------------------- model
def load(model_name: str, adapter: str = None, train: bool = False, rank: int = 16):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_name)
    proc.tokenizer.padding_side = "right" if train else "left"
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    elif train:
        from peft import LoraConfig, get_peft_model

        skip = ("vision", "audio", "embed_", "lm_head", "multi_modal_projector")
        targets = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
                          and "language_model" in n and not any(s in n for s in skip)})
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=targets,
                                                 task_type="CAUSAL_LM"))
    return proc, model


def messages(it, with_answer: bool):
    m = [{"role": "system", "content": [{"type": "text", "text": it["system"]}]},
         {"role": "user", "content": [{"type": "image"} for _ in it["frames"]] + [{"type": "text", "text": it["prompt"]}]}]
    if with_answer:
        m.append({"role": "assistant", "content": [{"type": "text", "text": it["target"]}]})
    return m


def encode(proc, images, items, train: bool):
    import torch

    prompts = [proc.apply_chat_template(messages(it, False), tokenize=False, add_generation_prompt=True) for it in items]
    pics = [[images.open(n).convert("RGB") for n in it["frames"]] for it in items]
    if not train:
        return proc(text=prompts, images=pics, padding=True, return_tensors="pt")
    full = [proc.apply_chat_template(messages(it, True), tokenize=False) for it in items]
    batch = proc(text=full, images=pics, padding=True, return_tensors="pt")
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for row, p in enumerate(prompts):
        n = len(proc(text=[p], images=[pics[row]], return_tensors="pt")["input_ids"][0])
        labels[row, :n] = -100
    batch["labels"] = labels
    return batch


def cmd_train(a) -> None:
    import torch

    from view_images import ViewImages

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    train = [json.loads(l) for l in open(os.path.join(a.view, "train.jsonl"), encoding="utf-8") if l.strip()][: a.limit]
    proc, model = load(a.model, train=True, rank=a.rank)
    images = ViewImages(a.view)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) * a.epochs / (a.batch * a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * steps)))
                                              * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    order = []
    while len(order) < steps * a.batch * a.accum:
        order += random.sample(range(len(train)), len(train))
    t0, step = time.time(), 0
    model.train()
    for k in range(0, steps * a.batch * a.accum, a.batch):
        batch = encode(proc, images, [train[i] for i in order[k:k + a.batch]], train=True).to("cuda")
        loss = model(**batch).loss / a.accum
        loss.backward()
        if (k // a.batch + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == steps:
                rec = {"step": step, "of": steps, "loss": round(float(loss) * a.accum, 4), "s": round(time.time() - t0, 1),
                       "samples_per_s": round(step * a.batch * a.accum / (time.time() - t0), 2)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "train": len(train), "steps": steps, "seconds": round(time.time() - t0, 1),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}, f, indent=1)


def cmd_predict(a) -> None:
    import torch

    from view_images import ViewImages

    items = [json.loads(l) for l in open(os.path.join(a.view, f"{a.split}.jsonl"), encoding="utf-8") if l.strip()][: a.limit]
    proc, model = load(a.model, a.adapter or None)
    model.eval()
    images = ViewImages(a.view)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [it for it in items if it["id"] not in done]
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            batch = encode(proc, images, chunk, train=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**batch, max_new_tokens=40, do_sample=False)
            texts = proc.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            for it, t in zip(chunk, texts):
                f.write(json.dumps({"id": it["id"], "line": t.strip().split("\n")[0]}) + "\n")
            f.flush()
            print(f"{i + len(chunk)}/{len(todo)} {(i + len(chunk)) / (time.time() - t0):.2f}/s", flush=True)


def cmd_score(a) -> None:
    items = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.view, f"{a.split}.jsonl"), encoding="utf-8") if l.strip()}
    lines = {json.loads(l)["id"]: json.loads(l)["line"] for l in open(a.lines, encoding="utf-8") if l.strip()}
    keys = list(CUE_WORDS)
    tp, fp, fn = Counter(), Counter(), Counter()
    exact = quiet_ok = quiet_n = 0
    for iid, it in items.items():
        if iid not in lines:
            continue
        t, p = cue_flags(it["target"]), cue_flags(lines[iid])
        for k in keys:
            tp[k] += t[k] and p[k]
            fp[k] += p[k] and not t[k]
            fn[k] += t[k] and not p[k]
        exact += re.sub(r"\W+", " ", lines[iid].lower()).strip() == re.sub(r"\W+", " ", it["target"].lower()).strip()
        if "nothing notable" in it["target"]:
            quiet_n += 1
            quiet_ok += "nothing notable" in lines[iid].lower()
    n = len([i for i in items if i in lines])
    out = {"split": a.split, "scored": n, "exact_pct": round(100 * exact / max(1, n), 1),
           "nothing_notable_kept_pct": round(100 * quiet_ok / max(1, quiet_n), 1),
           "per_cue": {k: {"precision": round(tp[k] / max(1, tp[k] + fp[k]), 3), "recall": round(tp[k] / max(1, tp[k] + fn[k]), 3),
                           "true": tp[k] + fn[k], "said": tp[k] + fp[k]} for k in keys}}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("data", "train", "predict", "score"))
    p.add_argument("--labels")
    p.add_argument("--view")
    p.add_argument("--full-view")
    p.add_argument("--hand")
    p.add_argument("--logs")
    p.add_argument("--hand-repeat", type=int, default=3)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--adapter", default=None)
    p.add_argument("--split", default="dev")
    p.add_argument("--lines")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"data": cmd_data, "train": cmd_train, "predict": cmd_predict, "score": cmd_score}[a.step](a)


if __name__ == "__main__":
    main()
