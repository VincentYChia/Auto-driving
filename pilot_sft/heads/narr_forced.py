"""CONTEXT_PLAN section 6, "Use": the path writer's path is written into the narrating driver's answer and the 0.8B then
decodes the narration after it (GPU). Is the narration faithful to a path it did not write itself?

    python pilot_sft/heads/narr_forced.py --view <v1-hard-rn-p12> --adapter <driver>/adapter \\
        --paths <folder with shard_000_of_001.jsonl> --out <dir>

For every dev-v2 item that has a path in ``--paths`` (the default system's 94% paths): the prompt (with the reasoner's
line), then the path in the training answer format (``(x, y)`` to 0.1 m), a new line and ``Narration:``; greedy
decoding continues from there. ``narrations.jsonl`` holds the decoded narration per item; ``summary.json`` the share of
narrations whose "what" matches ``narr_what.describe`` of the forced path (exactly, longitudinal, lateral) and how often
a reason is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

NL = chr(10)


def path_text(waypoints) -> str:
    xy = np.round(np.asarray(waypoints, dtype=float)[:, :2], 1) + 0.0
    return " ".join(f"({x:.1f}, {y:.1f})" for x, y in xy)


def split_narration(text: str):
    """(what, why) of a decoded narration continuation (the text after ``Narration:``)."""
    t = text.strip().split(NL)[0].strip().rstrip(".")
    what, _, why = t.partition(":")
    return what.strip(), (why.strip() or None)


def score(rows: List[dict]) -> dict:
    import narr_what as nw
    n = exact = long_ok = lat_ok = why = 0
    for r in rows:
        desc = nw.describe(r["path"], r["speed"])
        what, reason = split_narration(r["narration"])
        n += 1
        exact += what == desc["text"]
        lg, _, lt = what.partition(", ")
        long_ok += lg == desc["long"]
        lat_ok += (lt or "keep lane") == desc["lat"]
        why += reason is not None
    return {"items": n, "what_exact_pct": round(100 * exact / max(1, n), 1), "longitudinal_pct": round(100 * long_ok / max(1, n), 1),
            "lateral_pct": round(100 * lat_ok / max(1, n), 1), "gives_reason": why}


def line_text(narration: str) -> str:
    """A narration continuation as one display line for the replay page: ``Slow down: car ahead stopped.``"""
    t = narration.strip().split(NL)[0].strip().rstrip(".")
    return (t[:1].upper() + t[1:] + ".") if t else ""


class FileImages:
    """Absolute camera-file paths opened as the views store them (``pilot_view.resize_bytes``, 640 px wide)."""

    def open(self, name: str):
        import io

        from PIL import Image
        sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
        from data_pipeline.v1 import pilot_view
        with open(name, "rb") as f:
            return Image.open(io.BytesIO(pilot_view.resize_bytes(f.read())))


def navtest_items(records_path: str, adapter: str) -> List[dict]:
    """NAVSIM-format records (navtest, or the replay frames) as items in the adapter's prompt version."""
    import math

    import predict_navsim
    version = predict_navsim.run_prompt_version(adapter)
    out = []
    for r in json.load(open(records_path, encoding="utf-8")):
        it = predict_navsim.item(r, version)
        it.update(image=r["image"], meta={"speed": math.hypot(*r["navsim"]["ego_velocity"][:2])})
        out.append(it)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--view", default=None, help="a view with dev.jsonl (or --navtest)")
    p.add_argument("--navtest", default=None, help="NAVSIM-format records instead of a view (e.g. the replay frames)")
    p.add_argument("--adapter", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--paths", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lines-out", default=None, help="also write {token: display line} (replay_demo.py page --narration)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from evaluate import HF

    paths = {}
    with open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                paths[r["token"]] = r["waypoints"]
    if a.navtest:
        items = navtest_items(a.navtest, a.adapter)
    else:
        items = [json.loads(l) for l in open(os.path.join(a.view, "dev.jsonl"), encoding="utf-8") if l.strip()]
    items = [it for it in items if it["id"].rsplit("/", 1)[-1] in paths]
    hf = HF(a.model, a.adapter, a.view or os.path.dirname(os.path.abspath(a.paths)))
    if a.navtest:
        hf.images = FileImages()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with open(os.path.join(a.out, "narrations.jsonl"), "w", encoding="utf-8") as f:
        for s in range(0, len(items), a.batch):
            chunk = items[s:s + a.batch]
            wps = [paths[it["id"].rsplit("/", 1)[-1]] for it in chunk]
            prompts = [hf.train_lora.prompt_text(hf.processor, it) + path_text(w) + NL + "Narration:" for it, w in zip(chunk, wps)]
            images = [hf.images.open(n).convert("RGB") for it in chunk for n in hf.train_lora.item_images(it)]
            batch = hf.processor(text=prompts, images=images, padding=True, return_tensors="pt").to(hf.device)
            with hf.torch.no_grad():
                out = hf.model.generate(**batch, max_new_tokens=24, do_sample=False, eos_token_id=hf.stop_ids,
                                        pad_token_id=hf.pad_id)
            texts = hf.processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
            for it, w, t in zip(chunk, wps, texts):
                row = {"id": it["id"], "speed": it["meta"]["speed"], "path": w, "narration": t.strip()}
                rows.append(row)
                f.write(json.dumps(row) + NL)
    summary = score(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if a.lines_out:
        with open(a.lines_out, "w", encoding="utf-8") as f:
            json.dump({r["id"].rsplit("/", 1)[-1]: line_text(r["narration"]) for r in rows}, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
