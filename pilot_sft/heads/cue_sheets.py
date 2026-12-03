"""docs/training_data/cues_v0: choose the scenes to hand-annotate and draw their review sheets (Anvil, navsim env).

    python cue_sheets.py select --train-view <v1-hard-p12> --dev-view <dev-v2-p12> --logs <navsim_logs/trainval> \\
        --dev-collisions <tokens.txt> --out <dir>
    python cue_sheets.py sheets --out <dir>

``select`` computes, for a random sample of the training view's scenes and for every dev-v2 scene, the log-based cue
flags of ``cues.py`` (only to pick candidates; they never write a cue), fills the strata of the README, shuffles each
split so the annotator does not see the strata, and writes ``scenes_v0.jsonl``. ``sheets`` draws six scenes per PNG:
the front camera at the moment of planning (large), the same camera 1 s earlier when that frame is in the view's
archive (small), and a top-down sketch of the recorded road users at t = 0 in the ego frame (ego at the bottom
centre pointing up; boxes, speed labels in m/s and 1-s motion arrows; 1 s earlier as faint dots). Sheets hold camera
images (nuPlan): they stay on Anvil and the annotator's PC and are never committed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import cues as C  # noqa: E402

COMMANDS = ("turn left", "go straight", "turn right", "no command")
TRAIN_QUOTA = {"A": 40, "B": 15, "C": 30, "D": 20, "E": 30, "F": 15, "G": 50}
DEV_QUOTA = {"A": 10, "B": 5, "C": 10, "D": 5, "E": 10, "F": 5}  # plus every listed collision scene, then G to 100
DEV_TOTAL = 100
PER_SHEET = 6


def stratum(c, ego_speed: float) -> str:
    lead = c["lead"][0] if c["lead"] else ""
    if lead.startswith("car ahead stopped"):
        return "A" if ego_speed < 2.0 else "B"
    if lead.startswith("car ahead braking") or lead.startswith("slower car ahead"):
        return "C"
    if "close" in lead or c["cut_in"]:
        return "D"
    if c["vru"]:
        return "E"
    if c["side"]:
        return "F"
    return "G"


def view_items(view: str, split: str) -> list:
    with open(os.path.join(view, f"{split}.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def frames_for(tokens_by_log: dict, logs: str) -> dict:
    from navsim.common.dataclasses import SceneFilter
    from navsim.common.dataloader import filter_scenes

    sf = SceneFilter(num_history_frames=4, num_future_frames=10, frame_interval=1, has_route=True, max_scenes=None,
                     log_names=sorted(tokens_by_log), tokens=sorted(t for ts in tokens_by_log.values() for t in ts))
    res = filter_scenes(Path(logs), sf)
    return res[0] if isinstance(res, tuple) else res


def scene_facts(frames) -> dict:
    """Everything the sheet and the strata need from one scene's frames (history 0..3, 3 = t)."""
    from cue_gen import frame_dict

    hist = [frame_dict(frames[k]) for k in (1, 2, 3)]
    ego = frames[3]["ego_dynamic_state"]
    ego_speed = float(np.hypot(ego[0], ego[1]))
    agents = C.agents_from_tracks(hist)
    cmd = int(np.argmax(frames[3]["driving_command"]))
    cur = hist[-1]
    x0, y0, h0 = cur["pose"]
    c0, s0 = math.cos(h0), math.sin(h0)
    past = {}
    xp, yp, hp = hist[0]["pose"]
    for t, b in zip(hist[0]["tracks"], np.asarray(hist[0]["boxes"], dtype=float)):
        gx = xp + math.cos(hp) * b[0] - math.sin(hp) * b[1]
        gy = yp + math.sin(hp) * b[0] + math.cos(hp) * b[1]
        dx, dy = gx - x0, gy - y0
        past[t] = (c0 * dx + s0 * dy, -s0 * dx + c0 * dy)
    boxes = np.asarray(cur["boxes"], dtype=float)
    return {"ego_speed": ego_speed, "command": COMMANDS[cmd] if cmd < len(COMMANDS) else "no command",
            "cues": C.cues(agents, ego_speed), "agents": agents, "boxes": boxes.tolist(), "names": cur["names"],
            "past": past, "token_1s": frames[1]["token"]}


def cmd_select(a) -> None:
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    exclude = set()
    if a.exclude_view:  # v0.1: scenes the default system never trained on (outside the 0.8B's training view)
        exclude = {it["id"] for it in view_items(a.exclude_view, "train")}
        print(len(exclude), "training ids excluded", flush=True)
    skip_logs = set()
    if a.exclude_logs_of:  # v0.2: no log that an earlier version already drew from
        for fn in a.exclude_logs_of.split(","):
            with open(fn) as f:
                skip_logs |= {json.loads(l)["log"] for l in f if l.strip()}
        print(len(skip_logs), "logs of earlier scene files excluded", flush=True)
    for split, view in (("train", a.train_view), ("dev", a.dev_view)):
        if not view:
            continue
        items = view_items(view, "train" if split == "train" else "dev")
        if split == "train" and exclude:
            items = [it for it in items if it["id"] not in exclude]
        if split == "train" and skip_logs:
            items = [it for it in items if it["id"].split("/")[1] not in skip_logs]
        if split == "train":  # candidates from a few hundred random logs (each log file is read once)
            per_log = defaultdict(list)
            for it in items:
                per_log[it["id"].split("/")[1]].append(it)
            logs = rng.sample(sorted(per_log), min(a.train_logs, len(per_log)))
            items = [x for lg in logs for x in rng.sample(per_log[lg], min(a.per_log, len(per_log[lg])))]
        by_log = defaultdict(list)
        for it in items:
            _, log, tok = it["id"].split("/")
            by_log[log].append(tok)
        scenes = frames_for(by_log, a.logs)
        cands = defaultdict(list)
        for it in items:
            _, log, tok = it["id"].split("/")
            if tok not in scenes:
                continue
            f = scene_facts(scenes[tok])
            cands[stratum(f["cues"], f["ego_speed"])].append({"token": tok, "log": log, "image": it["image"]})
        print(split, {k: len(v) for k, v in sorted(cands.items())}, flush=True)
        chosen = []
        if split == "train":
            for s, n in TRAIN_QUOTA.items():
                pool = [x for x in cands[s] if x not in chosen] if s != "G" else \
                    [x for v in cands.values() for x in v if x["token"] not in {c["token"] for c in chosen}]
                pick = rng.sample(pool, min(n, len(pool)))
                chosen += [{**x, "stratum": s if s != "G" else "G (random)"} for x in pick]
        else:
            coll = set(open(a.dev_collisions).read().split()) if a.dev_collisions else set()
            all_dev = [x for v in cands.values() for x in v]
            chosen = [{**x, "stratum": "collision at 90%"} for x in all_dev if x["token"] in coll]
            taken = {x["token"] for x in chosen}
            for s, n in DEV_QUOTA.items():
                pool = [x for x in cands[s] if x["token"] not in taken]
                pick = rng.sample(pool, min(n, len(pool)))
                chosen += [{**x, "stratum": s} for x in pick]
                taken |= {x["token"] for x in pick}
            rest = [x for x in all_dev if x["token"] not in taken]
            chosen += [{**x, "stratum": "G (random)"} for x in rng.sample(rest, max(0, DEV_TOTAL - len(chosen)))]
        rng.shuffle(chosen)
        for i, x in enumerate(chosen):
            rows.append({**x, "split": split, "scene": f"{(a.prefix or 'T') if split == 'train' else 'D'}{i + 1:03d}",
                         "view": view, "seed": a.seed})
    with open(out / a.scenes_file, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "scenes ->", out / a.scenes_file)


CANDIDATE_QUOTA = {"O": 120, "U": 30, "G": 50}  # v0.3: plans far farther / shorter than the human, random
PER_LOG_CAP = 3


def cmd_select_candidates(a) -> None:
    """v0.3: the scenes of ``cue_candidates.py``'s file whose frames are in the logs. O = the default system plans
    more than ``--over-m`` farther at 4 s than the human drove (at full speed it plans 2.6 m farther on average, so
    the bar sits near the top 6%), U = more than ``--under-m`` shorter, G = random among the rest; at most
    ``PER_LOG_CAP`` per log in O and U, drawn at random (not the extremes), then shuffled together."""
    rng = random.Random(a.seed)
    with open(a.candidates) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    by_log = defaultdict(list)
    for r in rows:
        by_log[r["log"]].append(r["token"])
    have = frames_for(by_log, a.logs)
    rows = [r for r in rows if r["token"] in have]
    rng.shuffle(rows)
    pools = {"O": [r for r in rows if r["over_plan_m"] > a.over_m], "U": [r for r in rows if r["over_plan_m"] < -a.under_m]}
    pools["G"] = [r for r in rows if -a.under_m <= r["over_plan_m"] <= a.over_m]
    print({k: len(v) for k, v in pools.items()}, "candidates", flush=True)
    chosen = []
    for s, n in CANDIDATE_QUOTA.items():
        per = defaultdict(int)
        for r in pools[s]:
            if len([c for c in chosen if c["stratum"].startswith(s)]) >= n:
                break
            if s != "G" and per[r["log"]] >= PER_LOG_CAP:
                continue
            per[r["log"]] += 1
            label = {"O": "O (plans farther than the human)", "U": "U (plans shorter than the human)", "G": "G (random)"}[s]
            chosen.append({"token": r["token"], "log": r["log"], "image": r["image"], "stratum": label,
                           "over_plan_m": r["over_plan_m"]})
    rng.shuffle(chosen)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / a.scenes_file, "w") as f:
        for i, x in enumerate(chosen):
            f.write(json.dumps({**x, "split": "train", "scene": f"{a.prefix or 'W'}{i + 1:03d}", "view": a.train_view,
                                "seed": a.seed}) + "\n")
    print(len(chosen), "scenes ->", out / a.scenes_file)


def bev(f, size: int = 252):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (size, size), (250, 250, 248))
    d = ImageDraw.Draw(im)
    s = size / 50.0  # metres -10..40 forward, -25..25 sideways

    def px(x, y):
        return (size / 2 - y * s, size - (x + 10) * s)

    for m in range(0, 41, 10):
        d.line([px(m, -25), px(m, 25)], fill=(232, 232, 228))
    colors = {"vehicle": (110, 110, 110), "pedestrian": (230, 120, 40), "bicycle": (40, 160, 80)}
    for x, y in f["past"].values():
        if -10 < x < 40 and abs(y) < 25:
            cx, cy = px(x, y)
            d.ellipse([cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5], fill=(200, 200, 200))
    speeds = {a["track"]: a for a in f["agents"]}
    for b, name, t in zip(f["boxes"], f["names"], [a["track"] for a in f["agents"]]):
        x, y, l, w, h = b[0], b[1], b[3], b[4], b[6]
        if not (-10 < x < 40 and abs(y) < 25):
            continue
        col = colors.get(name, (180, 180, 180))
        ch, sh = math.cos(h), math.sin(h)
        pts = [px(x + ch * dx - sh * dy, y + sh * dx + ch * dy) for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]
        d.polygon(pts, outline=col, fill=tuple(min(255, c + 90) for c in col) if name in colors else None)
        a = speeds.get(t)
        if a and name in colors and x < 32:
            cx, cy = px(x, y)
            d.text((cx + 4, cy - 6), f"{a['speed']:.1f}", fill=(30, 30, 30))
    ex, ey = px(0, 0)
    d.rectangle([ex - 0.9 * s, ey - 2.4 * s, ex + 0.9 * s, ey + 2.4 * s], outline=(40, 100, 210), fill=(150, 190, 240))
    d.text((4, 4), "top-down, 50 m", fill=(120, 120, 120))
    return im


def cmd_sheets(a) -> None:
    from PIL import Image, ImageDraw

    sys.path.insert(0, os.path.join(os.path.dirname(HERE)))
    from view_images import ViewImages

    out = Path(a.out)
    rows = [json.loads(l) for l in open(out / a.scenes_file) if l.strip()]
    (out / "sheets").mkdir(exist_ok=True)
    readers, members = {}, {}
    by_log = defaultdict(list)
    for r in rows:
        by_log[r["log"]].append(r["token"])
    scenes = frames_for(by_log, a.logs)
    W, IW, IH, PW, PH, B, HD = 940, 448, 252, 224, 126, 252, 18
    for k in range(0, len(rows), PER_SHEET):
        chunk = rows[k : k + PER_SHEET]
        sheet = Image.new("RGB", (W, len(chunk) * (IH + HD + 6)), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(chunk):
            if r["view"] not in readers:
                readers[r["view"]] = ViewImages(r["view"])
                members[r["view"]] = set(readers[r["view"]]._archive().namelist())
            vi = readers[r["view"]]
            f = scene_facts(scenes[r["token"]])
            y0 = j * (IH + HD + 6)
            d.text((4, y0 + 3), f"{r['scene']}   speed {f['ego_speed']:.1f} m/s   route: {f['command']}", fill=(0, 0, 0))
            cur = vi.open(r["image"]).convert("RGB").resize((IW, IH))
            sheet.paste(cur, (0, y0 + HD))
            past_name = f"images/{r['log']}/{f['token_1s']}.jpg"
            if past_name in members[r["view"]]:
                sheet.paste(vi.open(past_name).convert("RGB").resize((PW, PH)), (IW + 6, y0 + HD))
                d.text((IW + 10, y0 + HD + PH + 4), "1 s earlier", fill=(90, 90, 90))
            else:
                d.text((IW + 10, y0 + HD + 4), "(no 1-s frame)", fill=(150, 150, 150))
            sheet.paste(bev(f, B), (W - B - 4, y0 + HD))
        name = out / "sheets" / f"sheet_{k // PER_SHEET + 1:03d}.png"
        sheet.save(name)
    print(len(rows), "scenes on", (len(rows) + PER_SHEET - 1) // PER_SHEET, "sheets in", out / "sheets")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("select", "select-candidates", "sheets"))
    p.add_argument("--candidates", default=None, help="select-candidates: cue_candidates.py's output (v0.3)")
    p.add_argument("--over-m", type=float, default=8.0, help="select-candidates: stratum O's bar (m farther at 4 s)")
    p.add_argument("--under-m", type=float, default=4.0, help="select-candidates: stratum U's bar (m shorter at 4 s)")
    p.add_argument("--train-view")
    p.add_argument("--dev-view")
    p.add_argument("--logs", required=True)
    p.add_argument("--dev-collisions", default=None)
    p.add_argument("--train-logs", type=int, default=400, help="random training logs to draw candidates from")
    p.add_argument("--per-log", type=int, default=15, help="candidates per log")
    p.add_argument("--exclude-view", default=None, help="skip training scenes in this view's train.jsonl (v0.1: unseen)")
    p.add_argument("--exclude-logs-of", default=None,
                   help="comma-separated scenes files whose logs are skipped for training (v0.2: none of v0's or v0.1's)")
    p.add_argument("--prefix", default=None, help="scene-name prefix for the training split (v0: T; v0.1: U; v0.2: V)")
    p.add_argument("--scenes-file", default="scenes_v0.jsonl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"select": cmd_select, "select-candidates": cmd_select_candidates, "sheets": cmd_sheets}[a.cmd](a)


if __name__ == "__main__":
    main()
