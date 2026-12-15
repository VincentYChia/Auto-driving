"""docs/archive/CONTEXT_PLAN.md: write the simulated reasoner's cues for a NAVSIM scene filter (Anvil or the desktop, navsim env).

    python pilot_sft/heads/cue_gen.py --filter navsim_eval/navsim_configs/train_test_split/scene_filter/navdev_all.yaml \\
        --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <cues_navdev_all.json>

For each scene token: the frames at -1.0, -0.5 and 0 s from the logs (no map, no sensors, nothing after t = 0), the
agents at t = 0 in the ego frame with speeds from their tracked positions (``cues.agents_from_tracks``), and the cue
phrases by category (``cues.cues``). Output: {"settings": ..., "cues": {token: {category: [phrases]}}, "facts":
{token: {...}}} with the facts behind each car-ahead cue, for checking by hand.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cues as C  # noqa: E402


def frame_dict(f) -> dict:
    """One log frame as ``cues.agents_from_tracks`` reads it (global ego pose; boxes in that frame's ego frame)."""
    from pyquaternion import Quaternion

    t = f["ego2global_translation"]
    yaw = Quaternion(*f["ego2global_rotation"]).yaw_pitch_roll[0]
    anns = f["anns"]
    return {"pose": (float(t[0]), float(t[1]), float(yaw)), "boxes": np.asarray(anns["gt_boxes"], dtype=float),
            "names": list(anns["gt_names"]), "tracks": list(anns["track_tokens"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--filter", required=True, help="a scene_filter yaml (log_names and tokens)")
    p.add_argument("--logs", required=True, help="navsim_logs/<split>")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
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
    tokens = sorted(scenes)[: a.limit]
    cur = sf.num_history_frames - 1
    out_cues, facts = {}, {}
    for tok in tokens:
        frames = scenes[tok]
        hist = [frame_dict(frames[k]) for k in range(max(0, cur - 2), cur + 1)]
        ego = frames[cur]["ego_dynamic_state"]
        ego_speed = float(np.hypot(ego[0], ego[1]))
        agents = C.agents_from_tracks(hist)
        c = C.cues(agents, ego_speed)
        out_cues[tok] = c
        ahead = [x for x in agents if x["name"] == "vehicle" and 0 < x["x"] < C.LEAD_X and abs(x["y"]) < C.LANE_Y]
        if ahead:
            lead = min(ahead, key=lambda x: x["x"])
            facts[tok] = {"ego_speed": round(ego_speed, 2), "lead_x": round(lead["x"], 1), "lead_y": round(lead["y"], 1),
                          "lead_speed": round(lead["speed"], 2),
                          "lead_accel": None if lead["accel"] is None else round(lead["accel"], 2)}
    counts = {}
    for c in out_cues.values():
        for k, v in c.items():
            for ph in v:
                key = f"{k}: {ph.split(',')[0].split(' on ')[0].split(' from ')[0]}"
                counts[key] = counts.get(key, 0) + 1
    settings = {"filter": os.path.abspath(a.filter), "logs": a.logs, "scenes": len(tokens),
                "rules": "pilot_sft/heads/cues.py (docs/archive/CONTEXT_PLAN.md section 2)", "seconds": round(time.time() - t0, 1),
                "phrase_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": settings, "cues": out_cues, "facts": facts}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
