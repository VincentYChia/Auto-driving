"""NARRATION_PLAN N6: the single-model narrator. H1's 0.8B (its adapter merged, frozen) reads the frame once; a small
narration LoRA is active only on the answer tokens (the forced path and the narration). The prompt and the image are
therefore processed with H1's weights alone, in training as in use: the same reading the default system drives from.

    python pilot_sft/heads/narr_single.py train --view <v1-hard-p12> --labels <n6 labels.json> --h1 <H1>/adapter --out <run>
    python pilot_sft/heads/narr_single.py narrate --view <view> --split dev --paths <folder> --run <run> --out <dir>

``--labels``: ``{"scenes": {token: {"path": [[x, y] * 8], "narration": "Narration: ..."}}}`` for frames of the view's
train split (``n6_labels.py``). A training sample is the frame's prompt and image, then the path in the training answer
format, a new line and the narration; the loss covers the narration only.

The gate: every ``lora_B`` output is multiplied by a per-token mask (0 on the prompt and image positions, 1 on the
answer) whenever the call covers the whole sequence; decoding calls (one new token each) keep the LoRA on. So
``model.generate`` works unchanged after the prompt mask is set (``Narrator.narrate``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

NL = chr(10)
GATE: Dict[str, object] = {"mask": None}


def path_text(waypoints) -> str:
    xy = np.round(np.asarray(waypoints, dtype=float)[:, :2], 1) + 0.0
    return " ".join(f"({x:.1f}, {y:.1f})" for x, y in xy)


def gate_mask(lengths: List[int], prompt_lengths: List[int], total: int, left_pad: bool):
    """[B, total] float mask: 1 on each row's answer positions (after its prompt), 0 on the prompt and on padding."""
    m = np.zeros((len(lengths), total), dtype=np.float32)
    for r, (n, p) in enumerate(zip(lengths, prompt_lengths)):
        start = (total - n) if left_pad else 0
        m[r, start + p : start + n] = 1.0
    return m


def gate_hook(module, inputs, output):
    m = GATE["mask"]
    if m is not None and output.dim() == 3 and output.shape[1] == m.shape[1]:
        return output * m.to(output.dtype).unsqueeze(-1)
    return output


def load(model_name: str, h1_adapter: str, device: str, narr_adapter: Optional[str] = None, rank: int = 16,
         alpha: int = 32):
    """The base model with H1's adapter merged and frozen, plus the narration LoRA (new, or ``narr_adapter``), gated."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import train_lora
    processor = AutoProcessor.from_pretrained(h1_adapter)
    m = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, h1_adapter).merge_and_unload()
    if narr_adapter:
        m = PeftModel.from_pretrained(m, narr_adapter, is_trainable=False)
    else:
        m = get_peft_model(m, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05,
                                         target_modules=train_lora.language_linear_layers(m)))
    n = 0
    for name, mod in m.named_modules():
        if name.endswith("lora_B.default"):
            mod.register_forward_hook(gate_hook)
            n += 1
    return processor, m.to(device), n


def encode(processor, images, items, paths, narrations, end: str):
    """Training batch (right padding): inputs, labels on the narration only, and the gate mask."""
    import torch

    import train_lora
    prompts = [train_lora.prompt_text(processor, it) for it in items]
    heads = [p + path_text(w) + NL for p, w in zip(prompts, paths)]
    texts = [h + n + end for h, n in zip(heads, narrations)]
    pics = [images.open(n).convert("RGB") for it in items for n in train_lora.item_images(it)]
    batch = processor(text=texts, images=pics, padding=True, return_tensors="pt")
    n_prompt = [len(x) for x in processor(text=prompts, images=pics, padding=False)["input_ids"]]
    n_head = [len(x) for x in processor(text=heads, images=pics, padding=False)["input_ids"]]
    lengths = batch["attention_mask"].sum(1).tolist()
    total = batch["input_ids"].shape[1]
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for r, h in enumerate(n_head):
        labels[r, :h] = -100
    batch["labels"] = labels
    batch["gate"] = torch.from_numpy(gate_mask(lengths, n_prompt, total, left_pad=False))
    return batch


class Narrator:
    """The trained single-model narrator: ``narrate(items, pictures, paths)`` returns the text after ``Narration:``."""

    def __init__(self, model_name: str, h1_adapter: str, narr_adapter: str, device: str = "cuda"):
        import train_lora
        self.train_lora = train_lora
        self.processor, self.model, _ = load(model_name, h1_adapter, device, narr_adapter)
        self.model.eval()
        self.device = device
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        end = train_lora.answer_end(self.processor)
        self.stop_ids = sorted({i for i in (tok.convert_tokens_to_ids(end), tok.eos_token_id) if isinstance(i, int) and i >= 0})
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.stop_ids[0]

    def narrate(self, items, pictures, paths, max_new_tokens: int = 40) -> List[str]:
        return [t for t, _ in self.narrate_scored(items, pictures, paths, max_new_tokens)]

    def _mark_ids(self):
        """Vocabulary ids whose text starts with ``:`` (a reason follows) or ``.`` (the line ends)."""
        if not hasattr(self, "_marks"):
            tok = self.processor.tokenizer
            pieces = tok.batch_decode([[i] for i in range(len(tok))])
            self._marks = ([i for i, x in enumerate(pieces) if x.strip().startswith(":")],
                           [i for i, x in enumerate(pieces) if x.strip().startswith(".")])
        return self._marks

    def narrate_scored(self, items, pictures, paths, max_new_tokens: int = 40):
        """[(text after ``Narration:``, {"p_reason", "reason_logp", "conf"})] (NARRATION_PLAN N6b's gate).

        p_reason: at the first generated token holding ``:`` or ``.`` (the end of ``<what>``), the probability of
        ``:`` against ``.``. reason_logp: the summed log-probability of the reason's tokens after it, up to the
        counterfactual (``;``) or the end. conf = p_reason * exp(reason_logp); None when no reason is given."""
        import torch
        prompts = [self.train_lora.prompt_text(self.processor, it) for it in items]
        heads = [p + path_text(w) + NL + "Narration:" for p, w in zip(prompts, paths)]
        batch = self.processor(text=heads, images=pictures, padding=True, return_tensors="pt").to(self.device)
        n_prompt = [len(x) for x in self.processor(text=prompts, images=pictures, padding=False)["input_ids"]]
        lengths = batch["attention_mask"].sum(1).tolist()
        GATE["mask"] = torch.from_numpy(gate_mask(lengths, n_prompt, batch["input_ids"].shape[1], left_pad=True)).to(self.device)
        try:
            with torch.no_grad():
                out = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                          eos_token_id=self.stop_ids, pad_token_id=self.pad_id,
                                          output_logits=True, return_dict_in_generate=True)
        finally:
            GATE["mask"] = None
        colon, period = self._mark_ids()
        gen = out.sequences[:, batch["input_ids"].shape[1]:]
        logp = torch.stack([x.float().log_softmax(-1) for x in out.logits], 1)  # [B, T, V], raw logits
        texts = self.processor.batch_decode(gen, skip_special_tokens=True)
        res = []
        for b in range(gen.shape[0]):
            ids = gen[b].tolist()
            pieces = [self.processor.tokenizer.decode([i]) for i in ids]
            info = {"p_reason": None, "reason_logp": None, "conf": None}
            d = next((j for j, x in enumerate(pieces) if ":" in x or "." in x or ";" in x), None)
            if d is not None:
                pr = logp[b, d].exp()
                pc, pp = float(pr[colon].sum()), float(pr[period].sum())
                info["p_reason"] = round(pc / max(pc + pp, 1e-12), 6)
                if ":" in pieces[d]:
                    e = next((j for j in range(d + 1, len(ids)) if ";" in pieces[j] or "." in pieces[j]
                              or ids[j] in self.stop_ids), len(ids))
                    lp = float(sum(logp[b, j, ids[j]] for j in range(d + 1, e)))
                    info["reason_logp"] = round(lp, 6)
                    info["conf"] = round(info["p_reason"] * math.exp(lp), 6)
            res.append((texts[b].strip(), info))
        return res


def cmd_train(a) -> None:
    import torch

    import train_lora
    from view_images import ViewImages
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    lab = json.load(open(a.labels, encoding="utf-8"))["scenes"]
    rows = [json.loads(l) for l in open(os.path.join(a.view, "train.jsonl"), encoding="utf-8") if l.strip()]
    items = [r for r in rows if r["id"].rsplit("/", 1)[-1] in lab]
    random.Random(a.seed).shuffle(items)
    processor, model, n_hooks = load(a.model, a.h1, "cuda", rank=a.rank, alpha=a.alpha)
    if a.init:  # N10: start from a trained narration adapter (same rank and targets)
        import torch as _t
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        w = load_file(os.path.join(a.init, "adapter_model.safetensors"))
        before = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_B" in k}
        set_peft_model_state_dict(model, w)
        changed = sum(1 for k, v in model.state_dict().items() if k in before and not _t.equal(v, before[k]))
        print(json.dumps({"init": a.init, "tensors_in_file": len(w), "lora_B_changed": changed, "lora_B": len(before)}), flush=True)
        if changed == 0:
            raise SystemExit("--init loaded nothing")
    processor.tokenizer.padding_side = "right"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(items) / (a.batch * a.accum)) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.03 * steps))) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "checkpoint.pt")
    start = 0
    if os.path.exists(ck):
        state = torch.load(ck, map_location="cuda")
        model.load_state_dict(state["model"], strict=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
    images = ViewImages(a.view)
    end = train_lora.answer_end(processor)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    order = [i for _ in range(a.epochs) for i in range(len(items))]
    t0, step, micro = time.time(), start, start * a.accum
    model.train()
    while step < steps:
        idx = order[micro * a.batch:(micro + 1) * a.batch]
        if not idx:
            break
        its = [items[i] for i in idx]
        toks = [it["id"].rsplit("/", 1)[-1] for it in its]
        b = encode(processor, images, its, [lab[t]["path"] for t in toks], [lab[t]["narration"] for t in toks], end)
        GATE["mask"] = b.pop("gate").to("cuda")
        b = {k: v.to("cuda") for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**b).loss / a.accum
        loss.backward()
        GATE["mask"] = None
        micro += 1
        if micro % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                log.write(json.dumps({"step": step, "of": steps, "loss": round(loss.item() * a.accum, 4),
                                      "samples": micro * a.batch, "elapsed_s": round(time.time() - t0, 1)}) + NL)
                log.flush()
            if step % a.save_every == 0:
                trainable = {k: v for k, v in model.state_dict().items() if "lora_" in k}
                torch.save({"model": trainable, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, ck + ".part")
                os.replace(ck + ".part", ck)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    json.dump({"args": vars(a), "train_frames": len(items), "steps": steps, "gated_layers": n_hooks,
               "elapsed_s": round(time.time() - t0, 1), "rule": "docs/archive/NARRATION_PLAN.md N6"},
              open(os.path.join(a.out, "run.json"), "w"), indent=1)


def cmd_narrate(a) -> None:
    import narr_forced as nf
    paths = {}
    if a.labels:  # N6b calibration: the frames of a labels file, with their 94% paths
        paths = {t: v["path"] for t, v in json.load(open(a.labels, encoding="utf-8"))["scenes"].items()}
    else:
        with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    paths[r["token"]] = r["waypoints"]
    if a.navtest:
        items = nf.navtest_items(a.navtest, a.h1)
        images = nf.FileImages()
    else:
        from view_images import ViewImages
        items = [json.loads(l) for l in open(os.path.join(a.view, f"{a.split}.jsonl"), encoding="utf-8") if l.strip()]
        images = ViewImages(a.view)
    items = [it for it in items if it["id"].rsplit("/", 1)[-1] in paths]
    nar = Narrator(a.model, a.h1, os.path.join(a.run, "adapter"))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with open(os.path.join(a.out, "narrations.jsonl"), "w", encoding="utf-8") as f:
        for s in range(0, len(items), a.batch):
            chunk = items[s:s + a.batch]
            wps = [paths[it["id"].rsplit("/", 1)[-1]] for it in chunk]
            pics = [images.open(n).convert("RGB") for it in chunk for n in nar.train_lora.item_images(it)]
            for it, w, (t, info) in zip(chunk, wps, nar.narrate_scored(chunk, pics, wps)):
                row = {"id": it["id"], "speed": it["meta"]["speed"], "path": w, "narration": t, **info}
                rows.append(row)
                f.write(json.dumps(row) + NL)
    summary = nf.score(rows)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if a.lines_out:
        json.dump({r["id"].rsplit("/", 1)[-1]: nf.line_text(r["narration"]) for r in rows}, open(a.lines_out, "w"), indent=1)
    print(json.dumps(summary))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train")
    s.add_argument("--view", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--h1", required=True, help="H1's adapter folder (merged and frozen)")
    s.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--accum", type=int, default=2)
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--rank", type=int, default=16)
    s.add_argument("--alpha", type=int, default=32)
    s.add_argument("--save-every", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--init", default=None, help="N10: a narration adapter folder to start from")
    s = sub.add_parser("narrate")
    s.add_argument("--view", default=None)
    s.add_argument("--split", default="dev")
    s.add_argument("--navtest", default=None)
    s.add_argument("--paths", default=None, help="a folder with shard_000_of_001.jsonl (the default's paths)")
    s.add_argument("--labels", default=None, help="or a labels file: its frames and 94%% paths (N6b calibration)")
    s.add_argument("--run", required=True)
    s.add_argument("--h1", required=True)
    s.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--lines-out", default=None)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"train": cmd_train, "narrate": cmd_narrate}[a.cmd](a)


if __name__ == "__main__":
    main()
