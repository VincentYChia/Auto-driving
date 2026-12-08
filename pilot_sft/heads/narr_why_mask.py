"""CONTEXT_PLAN section 6, the narration's "why" by N1's masking test (GPU): is the car ahead the driver names as its
reason the car in the picture?

    python pilot_sft/heads/narr_why_mask.py --view <v1-hard-rn-p12> --adapter <driver>/adapter \\
        --scenes <heads>/narration/n1_scenes.json --answers <driver>/dev_eval.json --out <dir>

Scenes: dev-v2 items whose stored answer (with the reasoner's line) names a car ahead as the reason
(``Narration: <what>: car ahead ...`` or ``slower car ahead``) and whose N1 object list has the cue rule's car ahead
(``lead``) with a mask rectangle. Per scene and per line setting (``own``: the reasoner's line; ``nothing``: the line
replaced by "nothing notable."), three fresh answers: ``live`` (the frame unchanged), ``lead`` (the car ahead filled in
with ``narr_mask.fill_rects``) and ``ctrl`` (its control rectangle filled). Writes ``answers.jsonl`` and ``summary.json``:
per setting and variant, how often the answer still names a car ahead as its reason, and the mean change of the path's
4-s distance against ``live``. The reason refers to the car in the picture when masking the car removes it far more
often than masking the control does.

``--forced <narr_forced.py narrations.jsonl>`` (NARRATION_PLAN N5): the narrator's own setting. The same forced path is
written into every answer and only the narration is decoded; the scenes are those whose forced narration names a car
ahead; the prompt is used as it is (one setting, ``forced``).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

NL = chr(10)
CAR_AHEAD = re.compile(r"(car ahead|slower car)", re.I)


def reason(answer: str) -> Optional[str]:
    """The narration's reason (after ``what:``), or None."""
    m = re.search(r"Narration:\s*(.*)", answer)
    if not m:
        return None
    _, _, why = m.group(1).strip().rstrip(".").partition(":")
    return why.strip() or None


def names_car_ahead(answer: str) -> bool:
    r = reason(answer)
    return bool(r and CAR_AHEAD.search(r))


def with_line(prompt: str, line: str) -> str:
    return NL.join(line if x.startswith("Instructor:") else x for x in prompt.split(NL))


def masked_name(image: str, rect) -> str:
    return f"mask|{image}|{','.join(str(int(v)) for v in rect)}"


def travel(path) -> float:
    q = np.vstack([[0.0, 0.0], np.asarray(path, dtype=float)[:, :2]])
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


class MaskedImages:
    """``ViewImages`` with names ``mask|<image>|x0,y0,x1,y1``: the image with that rectangle filled (N1's mask)."""

    def __init__(self, base):
        self.base = base

    def open(self, name: str):
        from PIL import Image

        import narr_mask as nm
        if not name.startswith("mask|"):
            return self.base.open(name)
        _, img, rect = name.split("|")
        arr = np.asarray(self.base.open(img).convert("RGB"))
        return Image.fromarray(nm.fill_rects(arr.copy(), [[int(v) for v in rect.split(",")]]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--view", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--scenes", required=True)
    p.add_argument("--answers", default=None, help="the driver's dev_eval.json (answers with the reasoner's lines)")
    p.add_argument("--forced", default=None,
                   help="NARRATION_PLAN N5: a narr_forced.py narrations.jsonl; the same forced paths are written into "
                        "every answer and only the narration is decoded (the prompt is used as it is: no line setting)")
    p.add_argument("--single", default=None,
                   help="NARRATION_PLAN N6: a narr_single.py run (with --forced); --adapter is then H1's adapter")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from evaluate import HF, parse_path
    from narr_forced import path_text

    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    if a.forced:
        forced = {r["id"]: r for r in map(json.loads, open(a.forced, encoding="utf-8")) if r}
        stored = {i: "Narration: " + r["narration"] for i, r in forced.items()}
    else:
        stored = {r["id"]: r["answer"] for r in json.load(open(a.answers, encoding="utf-8"))["answers"]}
    items = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.view, "dev.jsonl"), encoding="utf-8") if l.strip()}
    chosen = []
    for iid, ans in stored.items():
        tok = iid.rsplit("/", 1)[-1]
        lead = [o for o in scenes.get(tok, {}).get("objects", []) if o.get("lead") and o.get("rect") and o.get("ctrl")]
        if names_car_ahead(ans) and lead and iid in items:
            chosen.append((iid, lead[0]))
    if a.single:
        import narr_single
        from view_images import ViewImages

        nar = narr_single.Narrator(a.model, a.adapter, os.path.join(a.single, "adapter"))
        masked_images = MaskedImages(ViewImages(a.view))
    else:
        hf = HF(a.model, a.adapter, a.view)
        hf.images = MaskedImages(hf.images)
    settings = (("forced", None),) if a.forced else (("own", None), ("nothing", "Instructor: nothing notable."))
    runs = []
    for iid, lead in chosen:
        it = items[iid]
        for setting, line in settings:
            prompt = it["prompt"] if line is None else with_line(it["prompt"], line)
            for variant, image in (("live", it["image"]), ("lead", masked_name(it["image"], lead["rect"])),
                                   ("ctrl", masked_name(it["image"], lead["ctrl"]))):
                runs.append((iid, setting, variant, dict(it, prompt=prompt, image=image)))

    def answer(chunk_items):
        if a.single:  # N6: the single-model narrator continues after the same forced path
            wps = [forced[it["id"]]["path"] for it in chunk_items]
            pics = [masked_images.open(n).convert("RGB") for it in chunk_items for n in nar.train_lora.item_images(it)]
            return [path_text(w) + NL + "Narration: " + t for w, t in zip(wps, nar.narrate(chunk_items, pics, wps))]
        if not a.forced:
            return hf.answer(chunk_items)
        prompts = [hf.train_lora.prompt_text(hf.processor, it) + path_text(forced[it["id"]]["path"]) + NL + "Narration:"
                   for it in chunk_items]
        images = [hf.images.open(n).convert("RGB") for it in chunk_items for n in hf.train_lora.item_images(it)]
        batch = hf.processor(text=prompts, images=images, padding=True, return_tensors="pt").to(hf.device)
        with hf.torch.no_grad():
            out = hf.model.generate(**batch, max_new_tokens=24, do_sample=False, eos_token_id=hf.stop_ids,
                                    pad_token_id=hf.pad_id)
        texts = hf.processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        return [path_text(forced[it["id"]]["path"]) + NL + "Narration: " + t.strip() for it, t in zip(chunk_items, texts)]

    os.makedirs(a.out, exist_ok=True)
    rows = []
    with open(os.path.join(a.out, "answers.jsonl"), "w", encoding="utf-8") as f:
        for s in range(0, len(runs), a.batch):
            chunk = runs[s:s + a.batch]
            for (iid, setting, variant, _), ans in zip(chunk, answer([r[3] for r in chunk])):
                row = {"id": iid, "setting": setting, "variant": variant, "answer": ans}
                rows.append(row)
                f.write(json.dumps(row) + NL)
    by = {}
    for r in rows:
        by.setdefault((r["id"], r["setting"]), {})[r["variant"]] = r["answer"]
    summary: Dict[str, dict] = {"scenes": len(chosen)}
    for setting, _ in settings:
        out = {}
        for variant in ("live", "lead", "ctrl"):
            named, dd = 0, []
            for (iid, st), v in by.items():
                if st != setting or variant not in v or "live" not in v:
                    continue
                named += names_car_ahead(v[variant])
                p0, p1 = parse_path(v["live"]), parse_path(v[variant])
                if p0 and p1:
                    dd.append(travel(p1) - travel(p0))
            n = sum(1 for (iid, st) in by if st == setting)
            out[variant] = {"names_car_ahead": named, "of": n, "share": round(named / max(1, n), 3),
                            "mean_change_4s_m": round(float(np.mean(dd)), 3) if dd else None,
                            "longer_over_1m": int(sum(x > 1 for x in dd))}
        summary[setting] = out
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
