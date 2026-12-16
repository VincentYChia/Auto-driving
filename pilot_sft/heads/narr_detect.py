"""NARRATION_PLAN N7: camera-only proposals for the driver's self-masking, in N1's scene format.

    python pilot_sft/heads/narr_detect.py fit --scenes <n6>/train_scenes.json --out <n7>/ground.json
    python pilot_sft/heads/narr_detect.py detect --view <v1-hard-p12> --split dev --adapter <H1> --ground ground.json --out det.json
    python pilot_sft/heads/narr_detect.py detect --navtest navtest_inputs.json --view <view> --adapter <H1> --ground ground.json --out det.json

``fit`` (numpy only): a homography from a box's bottom centre in the view's 640-px image to its ground position
(x ahead, y left, metres), least squares on N1-format training scenes (the recordings' projected boxes; never dev), with
two rounds dropping points beyond 3 median residuals. ``detect`` (GPU): a public COCO detector (RT-DETR v2, R50) on the
frame as the driver sees it. Kept, as N1 keeps the recordings' road users: cars, trucks and buses (vehicle), people
(pedestrian), bicycles and motorcycles (bicycle) with score >= 0.5 and boxes >= 6 px each way, ground position -5 to 60 m
ahead, the 8 nearest; the car ahead is the nearest vehicle within ``cues.LEAD_X`` ahead and ``cues.LANE_Y`` sideways;
each box gets N1's control rectangle. Writes ``{"settings", "scenes": {token: {"ego_speed", "objects", "log"}}}``, which
``narr_interventions.py --scenes`` reads like N1's.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

DETECTOR = "PekingU/rtdetr_v2_r50vd"
CLASSES = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "person": "pedestrian", "bicycle": "bicycle",
           "motorcycle": "bicycle"}
CONTROL = {"traffic light": "traffic light", "stop sign": "stop sign"}  # N15: traffic control (elevated: no ground)
SCORE, MIN_PX = 0.5, 6
X_RANGE, MAX_OBJECTS = (-5.0, 60.0), 8


def ground_points(scenes: dict):
    """(image points [N, 2] = box bottom centres, ground points [N, 2] = (x, y)) of N1-format scenes."""
    uv, xy = [], []
    for rec in scenes.values():
        for o in rec.get("objects", []):
            x0, y0, x1, y1 = o["rect"]
            if 2.0 < o["x"] < 60.0 and abs(o["y"]) < 30.0 and x0 > 0 and x1 < 639:
                uv.append(((x0 + x1) / 2.0, float(y1)))
                xy.append((o["x"], o["y"]))
    return np.asarray(uv, dtype=float), np.asarray(xy, dtype=float)


def solve_h(uv: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The 3x3 homography H with (x, y, 1) ~ H (u, v, 1), by the normalised direct linear transform."""
    def norm(p):
        c, s = p.mean(0), np.sqrt(2) / max(np.mean(np.linalg.norm(p - p.mean(0), axis=1)), 1e-9)
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    Ta, Tb = norm(uv), norm(xy)
    a = (Ta @ np.c_[uv, np.ones(len(uv))].T).T
    b = (Tb @ np.c_[xy, np.ones(len(xy))].T).T
    rows = []
    for (u, v, _), (x, y, _) in zip(a, b):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    _, _, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
    H = np.linalg.inv(Tb) @ vt[-1].reshape(3, 3) @ Ta
    H = H / np.linalg.norm(H)
    c = np.r_[uv.mean(0), 1.0]
    return H if (H @ c)[2] > 0 else -H


def to_ground(H, u: float, v: float):
    p = np.asarray(H) @ np.array([u, v, 1.0])
    if abs(p[2]) < 1e-12:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def fit(scenes: dict) -> dict:
    uv, xy = ground_points(scenes)
    keep = np.ones(len(uv), dtype=bool)
    for _ in range(3):
        H = solve_h(uv[keep], xy[keep])
        pred = np.array([to_ground(H, u, v) or (np.inf, np.inf) for u, v in uv])
        res = np.linalg.norm(pred - xy, axis=1)
        keep = res <= 3 * np.median(res[keep])
    err = res[keep]
    return {"H": H.tolist(), "points": int(len(uv)), "kept": int(keep.sum()),
            "median_error_m": round(float(np.median(err)), 2), "p90_error_m": round(float(np.percentile(err, 90)), 2),
            "median_error_within_30m": round(float(np.median(res[keep & (xy[:, 0] < 30)])), 2)}


def map_box(r, cls: str, box_map) -> list:
    """N8c: a detection box reshaped like the recordings' projected boxes: width and height scaled by the class's
    median ratios and the bottom moved by its median offset, about the bottom centre (``fit_boxes``)."""
    if not box_map or CLASSES.get(cls) not in box_map:
        return list(r)
    m = box_map[CLASSES[cls]]
    x0, y0, x1, y1 = r
    cx, w, h, bottom = (x0 + x1) / 2.0, (x1 - x0) * m["w"], (y1 - y0) * m["h"], y1 + m["dy"]
    return [cx - w / 2.0, bottom - h, cx + w / 2.0, bottom]


def fit_boxes(det_scenes: dict, truth_scenes: dict, min_iou: float = 0.3) -> dict:
    """Per road-user class, the median width and height ratios (recordings' box / detection) and bottom offset over
    detections matched to a recordings' box (best IoU >= min_iou). Fitted on calibration frames, never dev."""
    import narr_self as ns
    acc = {}
    for tok, rec in det_scenes.items():
        truth = truth_scenes.get(tok, {}).get("objects", [])
        for o in rec["objects"]:
            best = max(truth, key=lambda t: ns.iou(o["rect"], t["rect"]), default=None)
            if best is None or ns.iou(o["rect"], best["rect"]) < min_iou or best["name"] != o["name"]:
                continue
            (a0, b0, a1, b1), (c0, d0, c1, d1) = o["rect"], best["rect"]
            acc.setdefault(o["name"], []).append(((c1 - c0) / max(a1 - a0, 1), (d1 - d0) / max(b1 - b0, 1), d1 - b1))
    out = {}
    for name, v in acc.items():
        v = np.asarray(v, dtype=float)
        out[name] = {"w": round(float(np.median(v[:, 0])), 3), "h": round(float(np.median(v[:, 1])), 3),
                     "dy": round(float(np.median(v[:, 2])), 2), "pairs": int(len(v))}
    return out


def control_record(dets: list, ego_speed: float, score_min: float, max_objects: int = 4) -> dict:
    """N15: traffic lights and stop signs (COCO) as N1-format objects, the largest boxes first (no ground position:
    they are elevated); every detected box is avoided by the controls."""
    import narr_mask as nm
    all_rects, objs = [], []
    for k, (cls, score, r) in enumerate(dets):
        x0, y0, x1, y1 = [int(round(v)) for v in r]
        x0, x1 = max(0, x0), min(639, x1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        all_rects.append([x0, y0, x1, y1])
        if cls in CONTROL and score >= score_min and (x1 - x0) * (y1 - y0) >= 16:
            objs.append({"track": f"c{k}", "name": CONTROL[cls], "cls": cls, "score": round(float(score), 3),
                         "x": 0.0, "y": 0.0, "speed": 0.0, "accel": None, "lead": False, "rect": [x0, y0, x1, y1]})
    objs.sort(key=lambda o: -(o["rect"][2] - o["rect"][0]) * (o["rect"][3] - o["rect"][1]))
    objs = objs[:max_objects]
    for o in objs:
        o["ctrl"] = nm.control_rect(o["rect"], all_rects)
    return {"ego_speed": round(float(ego_speed), 2), "objects": objs}


def scene_record(dets: list, H, ego_speed: float, lead_x: float, lane_y: float, score_min: float = SCORE,
                 box_map=None, max_objects: int = MAX_OBJECTS) -> dict:
    """N1's record from detections [(class name, score, [x0, y0, x1, y1])] in the view's image."""
    import narr_mask as nm
    objs, all_rects = [], []
    for k, (cls, score, r) in enumerate(dets):
        if cls not in CLASSES or score < score_min:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in map_box(r, cls, box_map)]
        x0, x1 = max(0, x0), min(639, x1)
        if x1 - x0 < MIN_PX or y1 - y0 < MIN_PX:
            continue
        all_rects.append([x0, y0, x1, y1])
        g = to_ground(H, (x0 + x1) / 2.0, float(y1))
        if g is None or not (X_RANGE[0] < g[0] < X_RANGE[1]):
            continue
        objs.append({"track": f"d{k}", "name": CLASSES[cls], "cls": cls, "score": round(float(score), 3),
                     "x": round(g[0], 2), "y": round(g[1], 2), "speed": 0.0, "accel": None, "lead": False,
                     "rect": [x0, y0, x1, y1]})
    objs.sort(key=lambda o: math.hypot(o["x"], o["y"]))
    objs = objs[:max_objects]
    ahead = [o for o in objs if o["name"] == "vehicle" and 0.0 < o["x"] < lead_x and abs(o["y"]) < lane_y]
    if ahead:
        min(ahead, key=lambda o: o["x"])["lead"] = True
    for o in objs:
        o["ctrl"] = nm.control_rect(o["rect"], all_rects)
    return {"ego_speed": round(float(ego_speed), 2), "objects": objs}


def cmd_fit(a) -> None:
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    res = fit(scenes)
    json.dump(dict(res, source=os.path.abspath(a.scenes), rule="docs/archive/NARRATION_PLAN.md N7"), open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "H"}))


def attach(truth_scenes: dict, det_scenes: dict, min_iou: float = 0.3) -> int:
    """N9: each recorded road user gets ``det_rect``, the best-overlapping detection of its class (IoU >= min_iou);
    returns how many got one. Each detection is used once, best overlaps first."""
    import narr_self as ns
    n = 0
    for tok, rec in truth_scenes.items():
        dets = det_scenes.get(tok, {}).get("objects", [])
        pairs = sorted(((ns.iou(o["rect"], d["rect"]), i, j) for i, o in enumerate(rec["objects"])
                        for j, d in enumerate(dets) if d["name"] == o["name"]), reverse=True)
        used_o, used_d = set(), set()
        for v, i, j in pairs:
            if v < min_iou:
                break
            if i in used_o or j in used_d:
                continue
            rec["objects"][i]["det_rect"] = dets[j]["rect"]
            used_o.add(i), used_d.add(j)
            n += 1
    return n


def cmd_attach(a) -> None:
    ts = json.load(open(a.truth_scenes, encoding="utf-8"))
    det = json.load(open(a.det, encoding="utf-8"))["scenes"]
    n = attach(ts["scenes"], det)
    ts["settings"] = dict(ts.get("settings", {}), det_attached=n, det_source=os.path.abspath(a.det))
    json.dump(ts, open(a.out, "w", encoding="utf-8"))
    print(json.dumps({"objects": sum(len(r["objects"]) for r in ts["scenes"].values()), "with_detection": n}))


def cmd_fit_boxes(a) -> None:
    det = json.load(open(a.det, encoding="utf-8"))["scenes"]
    truth = json.load(open(a.truth_scenes, encoding="utf-8"))["scenes"]
    m = fit_boxes(det, truth)
    json.dump({"map": m, "det": os.path.abspath(a.det), "truth": os.path.abspath(a.truth_scenes), "rule": "docs/archive/NARRATION_PLAN.md N8c"},
              open(a.out, "w"), indent=1)
    print(json.dumps(m))


def cmd_detect(a) -> None:
    import torch
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

    import cues as C
    import train_lora
    from cache_features import Encoder

    H = json.load(open(a.ground, encoding="utf-8"))["H"]
    if a.navtest:
        import predict_navsim
        version = predict_navsim.run_prompt_version(a.adapter)
        items = []
        for r in json.load(open(a.navtest, encoding="utf-8")):
            it = predict_navsim.item(r, version)
            it.update(file=r["image"], id=r["id"], meta={"speed": math.hypot(*r["navsim"]["ego_velocity"][:2])})
            items.append(it)
    else:
        items = train_lora.read_jsonl(os.path.join(a.view, f"{a.split}.jsonl"))
    if a.scenes:  # N8c: only the frames of a scenes file (e.g. the calibration frames of the train split)
        keep = set(json.load(open(a.scenes, encoding="utf-8"))["scenes"])
        items = [it for it in items if it["id"].rsplit("/", 1)[-1] in keep]
    if a.limit:
        items = items[: a.limit]
    box_map = json.load(open(a.box_map, encoding="utf-8"))["map"] if a.box_map else None
    enc = Encoder(a.adapter, a.view)
    _, images = enc.tools()
    proc = AutoImageProcessor.from_pretrained(DETECTOR)
    model = RTDetrV2ForObjectDetection.from_pretrained(DETECTOR).to("cuda").eval()
    id2label = model.config.id2label
    out, t0, n_det = {}, time.time(), 0
    for s in range(0, len(items), a.batch):
        chunk = items[s:s + a.batch]
        pics = [enc.image(it, images) for it in chunk]
        inp = proc(images=pics, return_tensors="pt").to("cuda")
        with torch.no_grad():
            res = model(**inp)
        post = proc.post_process_object_detection(res, target_sizes=[(p.height, p.width) for p in pics], threshold=a.score)
        for it, p in zip(chunk, post):
            dets = [(id2label[int(l)], float(sc), b.tolist()) for sc, l, b in zip(p["scores"], p["labels"], p["boxes"])]
            n_det += len(dets)
            tok = it["id"].rsplit("/", 1)[-1]
            out[tok] = (control_record(dets, it["meta"]["speed"], a.score) if a.control else
                        scene_record(dets, H, it["meta"]["speed"], C.LEAD_X, C.LANE_Y, a.score, box_map, a.max_objects))
        if (s // a.batch) % 50 == 0:
            print(f"{s + len(chunk)}/{len(items)} frames, {time.time() - t0:.0f} s", flush=True)
    n_obj = [len(r["objects"]) for r in out.values()]
    settings = {"detector": DETECTOR, "score_min": a.score, "box_map": a.box_map, "frames": len(out), "detections": n_det, "objects": int(sum(n_obj)),
                "objects_per_frame_mean": round(float(np.mean(n_obj)), 2) if n_obj else 0,
                "frames_with_objects": sum(1 for n in n_obj if n), "lead": sum(1 for r in out.values() if any(o["lead"] for o in r["objects"])),
                "controls_missing": sum(1 for r in out.values() for o in r["objects"] if o["ctrl"] is None),
                "seconds": round(time.time() - t0, 1), "rule": "docs/archive/NARRATION_PLAN.md N7"}
    with open(a.out + ".part", "w", encoding="utf-8") as f:
        json.dump({"settings": settings, "scenes": out}, f)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(settings, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fit")
    s.add_argument("--scenes", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("detect")
    s.add_argument("--view", required=True, help="the pilot view (its images and dev.jsonl)")
    s.add_argument("--split", default="dev")
    s.add_argument("--navtest", default=None)
    s.add_argument("--adapter", required=True, help="H1's adapter (its processor; the prompt version for navtest)")
    s.add_argument("--ground", required=True)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--score", type=float, default=SCORE)
    s.add_argument("--max-objects", type=int, default=MAX_OBJECTS, help="N12: detections kept per frame")
    s.add_argument("--control", action="store_true", help="N15: traffic lights and stop signs instead of road users")
    s.add_argument("--scenes", default=None, help="only these frames (a scenes file's tokens)")
    s.add_argument("--box-map", default=None, help="N8c: fit-boxes output")
    s.add_argument("--out", required=True)
    s = sub.add_parser("fit-boxes")
    s.add_argument("--det", required=True)
    s.add_argument("--truth-scenes", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("attach")
    s.add_argument("--truth-scenes", required=True)
    s.add_argument("--det", required=True, help="raw detections (no box map)")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"fit": cmd_fit, "detect": cmd_detect, "fit-boxes": cmd_fit_boxes, "attach": cmd_attach}[a.cmd](a)


if __name__ == "__main__":
    main()
