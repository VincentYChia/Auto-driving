"""docs/archive/CONTEXT_PLAN.md section 5, iteration 10: the frames 0.5 s and 1.0 s before each scene (navsim env, CPU).

    python pilot_sft/heads/past_frames.py pool --pool-view <it4-unseen-p12> --full-view <v1-full-p12> \\
        --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <it10-past-pool-p12>
    python pilot_sft/heads/past_frames.py navtest --inputs <mvlad/navtest_inputs.json> \\
        --logs $OPENSCENE_DATA_ROOT/navsim_logs/test --sensor $OPENSCENE_DATA_ROOT/sensor_blobs/test --out <it10-past-navtest>

RL_PLAN D2 (the researcher, 2026-12-04: "Add in past photos, two frames, maybe 3"), a view with past frames:

    python pilot_sft/heads/past_frames.py view-plan --view <v1-hard-p12> --full-view <v1-full-p12> \
        --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval --out <plan dir>
    (extract <plan dir>/members.txt from the trainval camera archives into <extracted>, sensor_blobs layout)
    python pilot_sft/heads/past_frames.py view --view <v1-hard-p12> --full-view <v1-full-p12> --plan <plan dir> \
        --extracted <extracted> --out <v1-hard-pf-p12>

For each scene: the log's frames one and two steps earlier (0.5 s and 1.0 s, checked on the timestamps). ``pool`` takes
those frames' items (the prompt and image the driver had at that moment) from the v1-full view and writes a view of them
(``train.jsonl``, ``images.zip`` with the view's own image bytes, ``view.json``); ``navtest`` builds NAVSIM agent inputs
for them as ``export_mvlad_inputs.py`` does for navtest (history padded the same way), with their camera images copied
to ``cam_f0/``. Frames that are scenes of the set themselves are not rebuilt (their features are cached already). Both
write ``past_map.json``: {scene token: [token 0.5 s earlier or null, token 1.0 s earlier or null]}.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

STEP_S, TOL_S = 0.5, 0.1
STEPS = {"n": 2}  # past frames per scene: 2 (D2: -0.5, -1.0 s) or 3 (D4: also -1.5 s), set by --steps


def past_tokens(frames, token: str, idx: dict) -> list:
    """[token 0.5 s earlier, token 1.0 s earlier(, 1.5 s earlier)] in the log (None where missing or not 0.5 s apart)."""
    i = idx.get(token)
    out = []
    for k in range(1, STEPS["n"] + 1):
        j = None if i is None else i - k
        if j is None or j < 0:
            out.append(None)
            continue
        dt = (frames[i]["timestamp"] - frames[j]["timestamp"]) / 1e6
        out.append(frames[j]["token"] if abs(dt - STEP_S * k) < TOL_S else None)
    return out


def map_logs(log_path: Path, tokens_by_log: dict) -> dict:
    out = {}
    for log, toks in sorted(tokens_by_log.items()):
        p = log_path / f"{log}.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            frames = pickle.load(f)
        idx = {fr["token"]: i for i, fr in enumerate(frames)}
        for t in toks:
            out[t] = past_tokens(frames, t, idx)
    return out


def cmd_pool(a) -> None:
    pool = [json.loads(l)["id"] for l in open(os.path.join(a.pool_view, "train.jsonl"), encoding="utf-8") if l.strip()]
    by_log = defaultdict(list)
    for i in pool:
        by_log[i.split("/")[1]].append(i.rsplit("/", 1)[-1])
    past = map_logs(Path(a.logs), by_log)
    log_of = {i.rsplit("/", 1)[-1]: i.split("/")[1] for i in pool}
    have = set(pool)
    want = {f"openscene/{log_of[t]}/{p}" for t, ps in past.items() for p in ps if p} - have  # pool frames are cached already
    os.makedirs(a.out, exist_ok=True)
    found = {}
    with open(os.path.join(a.full_view, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["id"] in want:
                found[it["id"]] = it
    with zipfile.ZipFile(os.path.join(a.full_view, "images.zip")) as zi, \
            zipfile.ZipFile(os.path.join(a.out, "images.zip"), "w", compression=zipfile.ZIP_STORED) as zo, \
            open(os.path.join(a.out, "train.jsonl"), "w", encoding="utf-8") as fo:
        for i, it in sorted(found.items()):
            zo.writestr(it["image"], zi.read(it["image"]))
            fo.write(json.dumps(it) + "\n")
    shutil.copy(os.path.join(a.full_view, "view.json"), os.path.join(a.out, "view.json"))
    pmap = {t: [(p if p and (f"openscene/{log_of[t]}/{p}" in found or f"openscene/{log_of[t]}/{p}" in have) else None)
                for p in ps] for t, ps in past.items()}
    with open(os.path.join(a.out, "past_map.json"), "w", encoding="utf-8") as f:
        json.dump(pmap, f)
    print(json.dumps({"pool": len(pool), "mapped": len(past), "past_items": len(found),
                      "past_in_pool": sum(1 for t, ps in past.items() for p in ps if p and f"openscene/{log_of[t]}/{p}" in have),
                      "with_both": sum(1 for v in pmap.values() if v[0] and v[1]),
                      "with_0.5s_only": sum(1 for v in pmap.values() if v[0] and not v[1])}))


def cmd_navtest(a) -> None:
    from navsim.common.dataclasses import SceneFilter

    from navsim_eval.export_mvlad_inputs import build_records
    from navsim_tools import loader as nav_loader

    recs = json.load(open(a.inputs, encoding="utf-8"))
    log_of = {r["id"]: r["navsim"]["log_name"] for r in recs}
    by_log = defaultdict(list)
    for t, log in log_of.items():
        by_log[log].append(t)
    past = map_logs(Path(a.logs), by_log)
    in_navtest = set(log_of)  # navtest frames that are another scene's past are cached already
    tokens = sorted({p for ps in past.values() for p in ps if p} - in_navtest)
    sf = SceneFilter(num_history_frames=4, num_future_frames=0, frame_interval=1, has_route=False,
                     log_names=sorted(by_log), tokens=tokens)
    loader = nav_loader.make_scene_loader(Path(a.logs), Path(a.sensor), sf)
    records, missing, gap = build_records(loader, 4, Path(a.sensor), "navtest-past", "pad_cv")
    os.makedirs(os.path.join(a.out, "cam_f0"), exist_ok=True)
    kept = []
    for r in records:
        if not r["image"] or not os.path.exists(r["image"]):
            continue
        shutil.copyfile(r["image"], os.path.join(a.out, "cam_f0", f"{r['id']}.jpg"))
        r["image"] = f"cam_f0/{r['id']}.jpg"  # relative: rewritten for the machine that reads it
        kept.append(r)
    with open(os.path.join(a.out, "inputs_past.json"), "w", encoding="utf-8") as f:
        json.dump(kept, f)
    have = {r["id"] for r in kept} | in_navtest
    pmap = {t: [(p if p in have else None) for p in ps] for t, ps in past.items()}
    with open(os.path.join(a.out, "past_map.json"), "w", encoding="utf-8") as f:
        json.dump(pmap, f)
    print(json.dumps({"navtest": len(recs), "past_in_navtest": sum(1 for ps in past.values() for p in ps if p in in_navtest),
                      "past_frames_to_build": len(tokens), "records": len(records), "kept": len(kept),
                      "missing_images": missing, "max_pose_gap": gap,
                      "with_both": sum(1 for v in pmap.values() if v[0] and v[1])}))


def past_with_cams(frames, token: str, idx: dict) -> list:
    """[(token, CAM_F0 path) 0.5 s earlier, (token, path) 1.0 s earlier], None where the log has no such frame."""
    toks = past_tokens(frames, token, idx)
    return [None if t is None else (t, frames[idx[t]]["cams"]["CAM_F0"]["data_path"]) for t in toks]


def read_ids(path: str) -> list:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def cmd_view_plan(a) -> None:
    """RL_PLAN D2 (2026-12-04): for every item of --view (train and dev), its frames 0.5 s and 1.0 s earlier; those in
    --full-view's images, and the rest as camera-archive members to extract."""
    full = {}
    for split in ("train", "dev"):
        f = os.path.join(a.full_view, f"{split}.jsonl")
        if os.path.exists(f):
            for it in read_ids(f):
                full[it["id"]] = it["image"]
    plan, members = {}, set()
    for split in ("train", "dev"):
        items = read_ids(os.path.join(a.view, f"{split}.jsonl"))
        by_log = defaultdict(list)
        for it in items:
            _, log, tok = it["id"].split("/")
            by_log[log].append(tok)
        rows = {}
        for log, toks in sorted(by_log.items()):
            frames = pickle.load(open(os.path.join(a.logs, f"{log}.pkl"), "rb"))
            idx = {fr["token"]: i for i, fr in enumerate(frames)}
            for t in toks:
                ps = past_with_cams(frames, t, idx) if t in idx else [None] * STEPS["n"]
                row = []
                for p in ps:
                    if p is None:
                        row.append(None)
                        continue
                    pid = f"openscene/{log}/{p[0]}"
                    if pid in full:
                        row.append({"image": full[pid]})
                    else:
                        row.append({"cam": p[1]})
                        members.add(p[1])
                rows[f"openscene/{log}/{t}"] = row
        plan[split] = rows
        n = len(rows)
        print(json.dumps({"split": split, "items": n,
                          "0.5s_in_full": sum(1 for r in rows.values() if r[0] and "image" in r[0]),
                          "1.0s_in_full": sum(1 for r in rows.values() if r[1] and "image" in r[1]),
                          "to_extract": sum(1 for r in rows.values() for x in r if x and "cam" in x),
                          "none": sum(1 for r in rows.values() for x in r if x is None)}))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f)
    with open(os.path.join(a.out, "members.txt"), "w", encoding="utf-8") as f:
        f.write("".join(f"openscene-v1.1/sensor_blobs/trainval/{m}\n" for m in sorted(members)))
    print(json.dumps({"members_to_extract": len(members)}))


def copy_in_order(src: zipfile.ZipFile, names: set, zo: zipfile.ZipFile, written: set) -> int:
    """Copy ``names`` from ``src`` to ``zo`` in the source's stored order: sequential reads (random reads by name
    ran at about 20 images/s on Anvil's scratch)."""
    n = 0
    for info in sorted((i for i in src.infolist() if i.filename in names and i.filename not in written),
                       key=lambda i: i.header_offset):
        zo.writestr(info.filename, src.read(info))
        written.add(info.filename)
        n += 1
    return n


def cmd_view(a) -> None:
    """RL_PLAN D2: the view of --view with ``past_images`` [1.0 s earlier, 0.5 s earlier] (null where missing) per item,
    one images.zip holding the view's images and the past ones (from --full-view's zip, else extracted from the camera
    archives into --extracted and resized as views are). Images are copied in each source archive's own order."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from data_pipeline.v1 import pilot_view

    plan = json.load(open(os.path.join(a.plan, "plan.json"), encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    stats = defaultdict(int)
    rows_out = {}
    need_cur, need_full, need_ext = set(), set(), {}
    for split in ("train", "dev"):
        rows = plan[split]
        out = []
        for it in read_ids(os.path.join(a.view, f"{split}.jsonl")):
            need_cur.add(it["image"])
            past = []
            for x in reversed(rows.get(it["id"], [None] * STEPS["n"])):  # oldest first (1.5,) 1.0 s, then 0.5 s
                if x is None:
                    past.append(None)
                    stats["none"] += 1
                elif "image" in x:
                    need_full.add(x["image"])
                    past.append(x["image"])
                    stats["from_full"] += 1
                else:
                    src = os.path.join(a.extracted, x["cam"])
                    if not os.path.exists(src):
                        past.append(None)
                        stats["not_extracted"] += 1
                        continue
                    name = "past/" + x["cam"].replace("/CAM_F0/", "/")
                    need_ext[name] = src
                    past.append(name)
                    stats["from_archives"] += 1
            out.append({**it, "past_images": past})
        rows_out[split] = out
    written = set()
    with zipfile.ZipFile(os.path.join(a.view, "images.zip")) as zv, zipfile.ZipFile(os.path.join(a.full_view, "images.zip")) as zf,             zipfile.ZipFile(os.path.join(a.out, "images.zip.part"), "w", compression=zipfile.ZIP_STORED) as zo:
        stats["copied_view"] = copy_in_order(zv, need_cur, zo, written)
        stats["copied_full"] = copy_in_order(zf, need_full, zo, written)
        for name, src in sorted(need_ext.items()):
            if name not in written:
                zo.writestr(name, pilot_view.resize_bytes(open(src, "rb").read()))
                written.add(name)
                stats["copied_extracted"] += 1
    missing = sorted((need_cur | need_full | set(need_ext)) - written)
    stats["missing"] = len(missing)
    if missing:
        print(json.dumps({"missing_examples": missing[:5]}))
    for split, out in rows_out.items():
        with open(os.path.join(a.out, f"{split}.jsonl"), "w", encoding="utf-8") as fo:
            for it in out:
                if it["image"] not in written:
                    continue
                it["past_images"] = [p if p in written else None for p in it["past_images"]]
                fo.write(json.dumps(it) + chr(10))
    os.replace(os.path.join(a.out, "images.zip.part"), os.path.join(a.out, "images.zip"))
    view = json.load(open(os.path.join(a.view, "view.json"), encoding="utf-8"))
    view["past_frames"] = {"offsets_s": [-0.5 * k for k in range(STEPS["n"], 0, -1)], "field": "past_images (oldest first; null where the log has none)",
                           "built_by": "pilot_sft/heads/past_frames.py view (docs/archive/RL_PLAN.md D2, 2026-12-04)",
                           "from": {"view": os.path.abspath(a.view), "full_view": os.path.abspath(a.full_view)}}
    view["storage"] = "zip"
    with open(os.path.join(a.out, "view.json"), "w", encoding="utf-8") as f:
        json.dump(view, f, indent=1)
    print(json.dumps({"images": len(written), **stats}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("pool", "navtest", "view-plan", "view"))
    p.add_argument("--pool-view")
    p.add_argument("--full-view")
    p.add_argument("--view", help="view-plan / view: the view to extend (v1-hard)")
    p.add_argument("--plan", help="view: the view-plan folder")
    p.add_argument("--extracted", help="view: where the camera-archive members were extracted (sensor_blobs/trainval layout)")
    p.add_argument("--inputs")
    p.add_argument("--logs")
    p.add_argument("--sensor")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=2, choices=(2, 3), help="past frames per scene (3: D4, four frames in all)")
    a = p.parse_args()
    STEPS["n"] = a.steps
    {"pool": cmd_pool, "navtest": cmd_navtest, "view-plan": cmd_view_plan, "view": cmd_view}[a.step](a)


if __name__ == "__main__":
    main()
