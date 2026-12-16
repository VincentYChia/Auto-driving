"""docs/archive/NARRATION_PLAN.md N1: the default system re-run with road users masked out of its camera frame (GPU).

    python pilot_sft/heads/narr_interventions.py --adapter <H1>/adapter --view <v1-hard-p12> \\
        --scenes <heads>/narration/n1_scenes.json --writer-run <heads>/c-r152-l12-18-24-s2-soup-b0 \\
        --writer-weights avg_3000_5000 --default <heads>/context_1202/p0 --out <heads>/narration/n1

Per dev-v2 scene, fresh prefills of the same pipeline as ``cue_branch_eval.py`` (H1's 0.8B with its adapter merged,
then B0's path writer, 2 steps, deterministic): ``live`` (the frame unchanged), ``obj<i>`` (road user i masked,
``narr_mask.fill_rects``), ``ctrl<i>`` (its control rectangle masked), ``all`` (every listed road user masked) and
``allctrl`` (every control). Writes ``paths.json`` ({token: {variant: 8 waypoints}}) and ``check.json`` (the live
paths against the default's stored ones). ``--draw N`` saves N frames with the rectangles drawn (local eye check);
``--timing`` measures one driver step with K masked frames batched with the unmasked one (live narration at 2 Hz).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import cue_branch as cb  # noqa: E402
import cue_branch_train as cbt  # noqa: E402
import cue_sft as cs  # noqa: E402
import features  # noqa: E402
import narr_mask as nm  # noqa: E402
import train_lora  # noqa: E402


GRID = ([[c * 80, 155, c * 80 + 80, 215] for c in range(8)]  # N2b: far band
        + [[c * 80, 195, c * 80 + 80, 315] for c in range(8)])  # near band


def grid_variants(rec: dict) -> list:
    """N2b: the unmasked frame and each of the 16 regions masked (no recordings needed)."""
    return [("live", [])] + [(f"cell{j}", [r]) for j, r in enumerate(GRID)]


def variants(rec: dict) -> list:
    """[(name, rectangles)] for one scene's record."""
    objs = rec["objects"]
    out = [("live", [])]
    for i, o in enumerate(objs):
        out.append((f"obj{i}", [o["rect"]]))
        if o.get("ctrl"):
            out.append((f"ctrl{i}", [o["ctrl"]]))
    if objs:
        out.append(("all", [o["rect"] for o in objs]))
        ctrls = [o["ctrl"] for o in objs if o.get("ctrl")]
        if ctrls:
            out.append(("allctrl", ctrls))
    return out


def nuisance_variants(rec: dict, grow: int = 4) -> list:
    """NARRATION_PLAN N7's repeatability check: the same removal with other arbitrary choices. Each road user's box grown
    by ``grow`` px on every side, and a second control (the next free place, avoiding the listed road users and the first
    controls; none where N1 found no free place, which avoided every road user); names as
    ``variants`` so ``narr_eval`` reads the run like N1's."""
    objs = rec["objects"]
    rects = [o["rect"] for o in objs] + [o["ctrl"] for o in objs if o.get("ctrl")]
    out = [("live", [])]
    for i, o in enumerate(objs):
        x0, y0, x1, y1 = o["rect"]
        out.append((f"obj{i}", [[x0 - grow, y0 - grow, x1 + grow, y1 + grow]]))
        c2 = nm.control_rect(o["rect"], rects) if o.get("ctrl") else None  # no free place for N1's: none here either
        if c2:
            out.append((f"ctrl{i}", [c2]))
    return out


BOX_GROW = (0, 4, -4, 2, -2, 6)  # NARRATION_PLAN N8: the removal's versions (px on every side); halves 0-2 and 3-5
N_CTRL = 8


def grown(rect, g: int):
    """``rect`` grown by ``g`` px on every side (shrunk if negative, never below 2 px across)."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = max(1.0, (x1 - x0) / 2.0 + g), max(1.0, (y1 - y0) / 2.0 + g)
    return [int(round(cx - hw)), int(round(cy - hh)), int(round(cx + hw)), int(round(cy + hh))]


def controls(o: dict, avoid: list, n: int = N_CTRL) -> list:
    """N8: up to ``n`` same-size control places on the object's rows: N1's own control first (free of every road user),
    then the nearest free shifts avoiding the listed road users and the controls already chosen. None if N1 had none."""
    if not o.get("ctrl"):
        return []
    out = [o["ctrl"]]
    while len(out) < n:
        c = nm.control_rect(o["rect"], avoid + out)
        if c is None:
            break
        out.append(c)
    return out


def consensus_variants(rec: dict) -> list:
    """N8: each road user removed in ``BOX_GROW`` versions (obj<i>b<k>) and its up to 8 controls (ctrl<i>c<j>)."""
    objs = rec["objects"]
    avoid = [o["rect"] for o in objs]
    out = [("live", [])]
    for i, o in enumerate(objs):
        for k, g in enumerate(BOX_GROW):
            out.append((f"obj{i}b{k}", [grown(o["rect"], g)]))
        for j, c in enumerate(controls(o, avoid)):
            out.append((f"ctrl{i}c{j}", [c]))
    return out


DET_GROW = (0, 4, -4, 2)  # N9: versions of the matched detection's box (halves 0-1 and 2-3)


def consensus3_variants(rec: dict) -> list:
    """N9: N8's variants plus the matched detection's box (``det_rect``) in ``DET_GROW`` versions (obj<i>d<k>)."""
    out = consensus_variants(rec)
    for i, o in enumerate(rec["objects"]):
        if o.get("det_rect"):
            out += [(f"obj{i}d{k}", [grown(o["det_rect"], g)]) for k, g in enumerate(DET_GROW)]
    return out


class Driver:
    """The default system from a frame: the 0.8B prefill, then the path writer."""

    def __init__(self, model: str, adapter: str, view: str, writer: str, steps: int, device: str = "cuda"):
        from cache_features import Encoder
        from predict_head import load_head

        self.device, self.steps = device, steps
        self.lm, self.backbone = cbt.load_lm(model, adapter, device)
        self.encoder = Encoder(adapter, view)
        self.processor, self.images = self.encoder.tools()
        self.vision_start = self.processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.head = load_head(writer, device)

    def frame(self, item) -> np.ndarray:
        """The frame as the driver sees it: the view's image, or a navtest-format record's file resized like the view."""
        return np.asarray(self.encoder.image(item, self.images))

    @torch.no_grad()
    def paths(self, items, frames) -> np.ndarray:
        """[B, 8, 2] paths for items with the given frames (uint8 [H, W, 3] each)."""
        from PIL import Image

        texts = [train_lora.prompt_text(self.processor, it) for it in items]
        batch = self.processor(text=texts, images=[Image.fromarray(f) for f in frames], padding=True,
                               return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats, mask = cs.batch_features(self.backbone, batch, self.vision_start)
            ego = torch.tensor([features.parse_ego(it["prompt"]) for it in items], dtype=torch.float32,
                               device=self.device)
            p = cb.generate(self.head, None, feats.to(torch.bfloat16), mask, ego, self.steps)
        return p.float().cpu().numpy()


FILL = {"fn": None}  # N7's repeatability check: --fill gray


def run(drv: Driver, items_by_token: dict, scenes: dict, bs: int, make=None) -> dict:
    make = make or variants
    fill = FILL["fn"] or nm.fill_rects
    jobs = [(tok, name, rects) for tok in scenes if tok in items_by_token for name, rects in make(scenes[tok])]
    out: dict = {}
    frames_cache: dict = {}
    t0 = time.time()
    for k in range(0, len(jobs), bs):
        part = jobs[k : k + bs]
        items, frames = [], []
        for tok, name, rects in part:
            if tok not in frames_cache:
                frames_cache.clear() if len(frames_cache) > 64 else None
                frames_cache[tok] = drv.frame(items_by_token[tok])
            base = frames_cache[tok]
            items.append(items_by_token[tok])
            frames.append(fill(base, rects) if rects else base)
        paths = drv.paths(items, frames)
        for (tok, name, _), pth in zip(part, paths):
            out.setdefault(tok, {})[name] = np.round(pth, 3).tolist()
        if (k // bs) % 100 == 0:
            print(f"{k + len(part)}/{len(jobs)} variants, {time.time() - t0:.0f} s", flush=True)
    return out


def timing(drv: Driver, items_by_token: dict, scenes: dict, steps: int = 50, ks=(0, 2, 4, 8, 16)) -> dict:
    toks = [t for t in scenes if t in items_by_token and len(scenes[t]["objects"]) >= 4]
    rng = random.Random(0)
    rng.shuffle(toks)
    toks = toks[:steps]
    res = {}
    for K in ks:
        times = []
        for n, tok in enumerate(toks):
            rec, item = scenes[tok], items_by_token[tok]
            t_start = time.perf_counter()
            base = drv.frame(item)
            objs = rec["objects"]
            frames = [base] + [nm.fill_rects(base, [objs[j % len(objs)]["rect"]]) for j in range(K)]
            drv.paths([item] * len(frames), frames)
            torch.cuda.synchronize()
            if n >= 5:  # the first steps warm up the kernels
                times.append(1000 * (time.perf_counter() - t_start))
        res[f"K={K}"] = {"median_ms": round(float(np.median(times)), 1), "p95_ms": round(float(np.percentile(times, 95)), 1),
                         "steps": len(times)}
        print(K, res[f"K={K}"], flush=True)
    return res


def draw(drv: Driver, items_by_token: dict, scenes: dict, n: int, out: str) -> None:
    from PIL import Image, ImageDraw

    toks = [t for t in scenes if t in items_by_token and scenes[t]["objects"]]
    random.Random(1).shuffle(toks)
    os.makedirs(out, exist_ok=True)
    for tok in toks[:n]:
        img = Image.fromarray(drv.frame(items_by_token[tok]))
        d = ImageDraw.Draw(img)
        for o in scenes[tok]["objects"]:
            d.rectangle(o["rect"], outline=(255, 40, 40), width=2)
            d.text((o["rect"][0] + 2, o["rect"][1] + 1), f"{o['name'][:3]} {o['x']:.0f},{o['y']:.0f}", fill=(255, 255, 0))
            if o.get("ctrl"):
                d.rectangle(o["ctrl"], outline=(60, 140, 255), width=1)
        img.save(os.path.join(out, f"{tok}.jpg"), quality=85)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter", required=True)
    p.add_argument("--view", default=None, help="the pilot view (dev.jsonl); or --navtest")
    p.add_argument("--navtest", default=None, help="N3: navtest-format records (e.g. the replay frames' inputs)")
    p.add_argument("--scenes", required=True)
    p.add_argument("--writer-run", required=True)
    p.add_argument("--writer-weights", default="avg_3000_5000")
    p.add_argument("--default", default=None, help="the default's stored dev-v2 paths (context_1202/p0) for the check")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--draw", type=int, default=0)
    p.add_argument("--draw-only", action="store_true")
    p.add_argument("--grid", action="store_true", help="N2b: the 16 region masks instead of the object masks")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="dev", help="the view's split to read (N6: train)")
    p.add_argument("--chunk", type=int, default=0,
                   help="N6: run the scenes in chunks of this many, each saved as parts/paths_<k>.json (a stopped run "
                        "resumes at the first missing chunk); paths.json is written from all chunks at the end")
    p.add_argument("--fill", default="border", choices=["border", "gray"], help="N7: the mask fill (default N1's)")
    p.add_argument("--nuisance", action="store_true", help="N7: boxes grown 4 px and second controls (repeatability)")
    p.add_argument("--consensus", action="store_true", help="N8: 6 versions of each removal and up to 8 controls")
    p.add_argument("--consensus3", action="store_true", help="N9: N8's variants plus the matched detection's box")
    a = p.parse_args()
    if a.fill == "gray":
        FILL["fn"] = nm.fill_gray
    os.makedirs(a.out, exist_ok=True)
    with open(a.scenes, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    if a.navtest:  # N3: navtest-format records (the replay frames), prompts built as cache_features.py --navtest does
        import predict_navsim

        version = predict_navsim.run_prompt_version(a.adapter)
        with open(a.navtest, encoding="utf-8") as f:
            records = json.load(f)
        items_by_token = {}
        for r in records:
            it = predict_navsim.item(r, version)
            it["file"] = r["image"]
            items_by_token[r["id"]] = it
    else:
        dev_items = train_lora.read_jsonl(os.path.join(a.view, f"{a.split}.jsonl"))
        items_by_token = {it["id"].rsplit("/", 1)[-1]: it for it in dev_items}
    if a.limit:
        scenes = dict(list(scenes.items())[: a.limit])
    drv = Driver(a.model, a.adapter, a.view, os.path.join(a.writer_run, f"{a.writer_weights}.pt"), a.steps)
    if a.draw:
        draw(drv, items_by_token, scenes, a.draw, os.path.join(a.out, "draw"))
        if a.draw_only:
            return
    if a.timing:
        res = timing(drv, items_by_token, scenes)
        with open(os.path.join(a.out, "timing.json"), "w", encoding="utf-8") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "batch": "1 unmasked + K masked frames, one prefill and one "
                       "writer call, from the decoded frame to the paths", "results": res}, f, indent=1)
        return
    missing = [t for t in scenes if t not in items_by_token]
    if a.grid:
        paths = run(drv, items_by_token, scenes, a.bs, grid_variants)
        with open(os.path.join(a.out, "paths_grid.json"), "w", encoding="utf-8") as f:
            json.dump({"grid": GRID, "paths": paths}, f)
        print(json.dumps({"grid_scenes": len(paths)}), flush=True)
        return
    make = (consensus3_variants if a.consensus3 else consensus_variants if a.consensus else
            nuisance_variants if a.nuisance else None)
    if a.chunk:
        toks = [t for t in scenes if t in items_by_token]
        os.makedirs(os.path.join(a.out, "parts"), exist_ok=True)
        paths = {}
        for k in range(0, len(toks), a.chunk):
            fn = os.path.join(a.out, "parts", f"paths_{k // a.chunk:04d}.json")
            if not os.path.exists(fn):
                part = run(drv, items_by_token, {t: scenes[t] for t in toks[k : k + a.chunk]}, a.bs, make)
                with open(fn + ".part", "w", encoding="utf-8") as f:
                    json.dump(part, f)
                os.replace(fn + ".part", fn)
                print(json.dumps({"chunk": k // a.chunk, "scenes_done": min(k + a.chunk, len(toks)), "of": len(toks)}), flush=True)
            with open(fn, encoding="utf-8") as f:
                paths.update(json.load(f))
    else:
        paths = run(drv, items_by_token, scenes, a.bs, make)
    with open(os.path.join(a.out, "paths.json"), "w", encoding="utf-8") as f:
        json.dump(paths, f)
    check = {"scenes": len(paths), "scenes_not_in_view": len(missing),
             "variants": int(sum(len(v) for v in paths.values()))}
    if a.default:
        import cue_branch_eval as cbe

        stored = cbe.read_paths(a.default)
        d = np.array([np.abs(np.array(v["live"]) - np.array(stored[t])).max() for t, v in paths.items() if t in stored])
        check.update({"live_vs_stored_max_m": round(float(d.max()), 4), "live_vs_stored_mean_m": round(float(d.mean()), 4),
                      "compared": int(len(d))})
    with open(os.path.join(a.out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, indent=1)
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
