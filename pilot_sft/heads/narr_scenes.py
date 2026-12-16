"""docs/archive/NARRATION_PLAN.md N1: the road users of each scene, located in the front camera (navsim env, CPU).

    python pilot_sft/heads/narr_scenes.py --filter navsim_eval/navsim_configs/train_test_split/scene_filter/navdev_all.yaml \\
        --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <heads>/narration/n1_scenes.json

For each scene token, from the recordings at t = 0 only: the road users (vehicles, pedestrians, bicycles) with their
position in the ego frame, speed and acceleration from their tracks (``cues.agents_from_tracks``), whether the cue rule
calls them the car ahead, and their box projected into the front camera on the view's 640-px image (``narr_mask``),
with a control rectangle. Kept: projected boxes at least 6 px each way, centre -5 to 60 m ahead, the 8 nearest.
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

ROAD_USERS = ("vehicle", "pedestrian", "bicycle")
X_RANGE = (-5.0, 60.0)
MAX_OBJECTS = 8


def camera(frame) -> dict:
    cams = frame["cams"]
    cam = cams.get("CAM_F0") or cams.get("cam_f0")
    if cam is None:
        raise KeyError(f"no CAM_F0 in {list(cams)}")
    return {"rot": np.asarray(cam["sensor2lidar_rotation"], dtype=float),
            "trans": np.asarray(cam["sensor2lidar_translation"], dtype=float),
            "K": np.asarray(cam["cam_intrinsic"], dtype=float)}


def scene_objects(frames, cur: int, x_range=X_RANGE, max_objects: int = MAX_OBJECTS) -> dict:
    """The scene's record for N1 (see the module docstring)."""
    f = frames[cur]
    hist = [cue_gen.frame_dict(frames[k]) for k in range(max(0, cur - 2), cur + 1)]
    ego = f["ego_dynamic_state"]
    ego_speed = float(np.hypot(ego[0], ego[1]))
    agents = C.agents_from_tracks(hist)
    cam = camera(f)
    boxes = np.asarray(f["anns"]["gt_boxes"], dtype=float)
    names = list(f["anns"]["gt_names"])
    tracks = list(f["anns"]["track_tokens"])
    ahead = [a for a in agents if a["name"] == "vehicle" and 0.0 < a["x"] < C.LEAD_X and abs(a["y"]) < C.LANE_Y]
    lead = min(ahead, key=lambda a: a["x"])["track"] if ahead else None
    by_track = {a["track"]: a for a in agents}
    rects = {}
    for i, t in enumerate(tracks):
        r = nm.rect_of_box(boxes[i], cam["rot"], cam["trans"], cam["K"])
        if r is not None:
            rects[t] = r
    objs = []
    for i, (t, name) in enumerate(zip(tracks, names)):
        a = by_track.get(t)
        if name not in ROAD_USERS or t not in rects or a is None or not (x_range[0] < a["x"] < x_range[1]):
            continue
        objs.append({"track": t, "name": name, "x": round(a["x"], 2), "y": round(a["y"], 2),
                     "speed": round(a["speed"], 2), "accel": None if a["accel"] is None else round(a["accel"], 2),
                     "lead": t == lead, "rect": rects[t]})
    objs.sort(key=lambda o: math.hypot(o["x"], o["y"]))
    objs = objs[:max_objects]
    all_rects = list(rects.values())
    for o in objs:
        o["ctrl"] = nm.control_rect(o["rect"], all_rects)
    kept = {o["track"] for o in objs}
    users = []  # every road user, for explaining hits on objects that were not masked
    for t, name in zip(tracks, names):
        a = by_track.get(t)
        if name not in ROAD_USERS or a is None:
            continue
        users.append({"track": t, "name": name, "x": round(a["x"], 1), "y": round(a["y"], 1),
                      "speed": round(a["speed"], 1), "in_camera": t in rects,
                      "in_range": x_range[0] < a["x"] < x_range[1], "masked": t in kept})
    return {"ego_speed": round(ego_speed, 2), "objects": objs, "users": users, "visible_road_users": sum(
        1 for t, n in zip(tracks, names) if n in ROAD_USERS and t in rects), "lead_track": lead,
        "lead_visible": any(o["lead"] for o in objs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--filter", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--x-max", type=float, default=X_RANGE[1], help="N9: farthest road user kept (m ahead)")
    p.add_argument("--max-objects", type=int, default=MAX_OBJECTS, help="N9: road users kept per scene")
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
    out = {}
    for tok in tokens:
        rec = scene_objects(scenes[tok], cur, (X_RANGE[0], a.x_max), a.max_objects)
        rec["log"] = scenes[tok][cur].get("log_name")
        out[tok] = rec
    n_obj = [len(r["objects"]) for r in out.values()]
    settings = {"filter": os.path.abspath(a.filter), "logs": a.logs, "scenes": len(out),
                "objects": int(sum(n_obj)), "objects_per_scene_mean": round(float(np.mean(n_obj)), 2) if n_obj else 0,
                "scenes_with_objects": sum(1 for n in n_obj if n), "lead_visible": sum(1 for r in out.values() if r["lead_visible"]),
                "controls_missing": sum(1 for r in out.values() for o in r["objects"] if o["ctrl"] is None),
                "seconds": round(time.time() - t0, 1), "rules": "pilot_sft/heads/narr_scenes.py (docs/archive/NARRATION_PLAN.md N1)"}
    with open(a.out + ".part", "w") as f:
        json.dump({"settings": settings, "scenes": out}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


if __name__ == "__main__":
    main()
