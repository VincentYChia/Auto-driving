"""docs/archive/CONTEXT_PLAN.md section 5: out-of-view cues, what a reasoner seeing every camera could tell the front-camera driver.

    python pilot_sft/heads/cues_oov.py --filter <scene filter yaml> --logs <navsim_logs/split> --out <cues_oov.json>

From the recordings at t <= 0 only (the current frame and the two before it): road users (vehicles, bicycles,
pedestrians) whose box is not wholly visible in the front camera (``narr_mask.rect_of_box`` is None), between -5 and
40 m ahead and within 40 m, moving toward our lane: their sideways speed toward y = 0 is above 1 m/s and they would
reach the lane edge (1.8 m) within 4 s. Phrase: "<car|bike|pedestrian> approaching from the <left|right>", the two
soonest, as category ``oov``. A scene without one gets no phrase. Output like ``cue_gen.py``: {"settings", "cues":
{token: {"oov": [...]}}, "facts": {token: [...]}}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cue_gen  # noqa: E402
import cues as C  # noqa: E402
import narr_mask as nm  # noqa: E402

WORD = {"vehicle": "car", "bicycle": "bike", "pedestrian": "pedestrian"}
X_RANGE, DIST, TOWARD, HORIZON, MAX_PHRASES = (-5.0, 40.0), 40.0, 1.0, 4.0, 2


def oov(agents, visible: set) -> list:
    """[(seconds to the lane edge, phrase, agent)] for the road users out of view and heading for our lane, soonest first."""
    out = []
    for a in agents:
        if a["name"] not in WORD or a["track"] in visible or a.get("vy") is None:
            continue
        if not (X_RANGE[0] < a["x"] < X_RANGE[1]) or math.hypot(a["x"], a["y"]) > DIST or abs(a["y"]) <= C.LANE_Y:
            continue
        toward = -a["vy"] if a["y"] > 0 else a["vy"]
        if toward <= TOWARD:
            continue
        t = (abs(a["y"]) - C.LANE_Y) / toward
        if t < HORIZON:
            out.append((t, f"{WORD[a['name']]} approaching from the {'left' if a['y'] > 0 else 'right'}", a))
    return sorted(out, key=lambda x: x[0])


def scene_oov(frames, cur: int):
    import narr_scenes as ns

    f = frames[cur]
    hist = [cue_gen.frame_dict(frames[k]) for k in range(max(0, cur - 2), cur + 1)]
    agents = C.agents_from_tracks(hist)
    cam = ns.camera(f)
    boxes = np.asarray(f["anns"]["gt_boxes"], dtype=float)
    visible = {t for i, t in enumerate(f["anns"]["track_tokens"])
               if nm.rect_of_box(boxes[i], cam["rot"], cam["trans"], cam["K"]) is not None}
    found = oov(agents, visible)
    phrases = []
    for _, ph, _ in found:
        if ph not in phrases:
            phrases.append(ph)
    facts = [{"phrase": ph, "x": round(a["x"], 1), "y": round(a["y"], 1), "vy": round(a["vy"], 2), "t_s": round(t, 2)}
             for t, ph, a in found[:MAX_PHRASES]]
    return {"oov": phrases[:MAX_PHRASES]}, facts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--filter", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import filter_scenes

    cfg = OmegaConf.to_container(OmegaConf.load(a.filter), resolve=True)
    sf = SceneFilter(num_history_frames=cfg.get("num_history_frames", 4), num_future_frames=cfg.get("num_future_frames", 10),
                     frame_interval=cfg.get("frame_interval", 1), has_route=cfg.get("has_route", True),
                     max_scenes=cfg.get("max_scenes"), log_names=cfg.get("log_names"), tokens=cfg.get("tokens"))
    t0 = time.time()
    res = filter_scenes(Path(a.logs), sf)
    scenes = res[0] if isinstance(res, tuple) else res
    cur = sf.num_history_frames - 1
    cues, facts = {}, {}
    for tok in sorted(scenes):
        c, fa = scene_oov(scenes[tok], cur)
        cues[tok] = c
        if fa:
            facts[tok] = fa
    settings = {"filter": os.path.abspath(a.filter), "logs": a.logs, "scenes": len(cues),
                "scenes_with_oov": sum(1 for c in cues.values() if c["oov"]), "seconds": round(time.time() - t0, 1),
                "rules": "pilot_sft/heads/cues_oov.py (docs/archive/CONTEXT_PLAN.md section 5)"}
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": settings, "cues": cues, "facts": facts}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
