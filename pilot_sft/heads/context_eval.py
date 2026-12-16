"""docs/archive/CONTEXT_PLAN.md section 2: score the context study's conditions on dev-v2 (desktop, CPU only).

    python pilot_sft/heads/context_eval.py --root <heads>/context_1202 --view <dev view> [--conds p0,p1,p2,p3,p4,s1,s4]

Each condition folder ``<root>/<cond>/paths/steps2/single`` holds the default system's paths with that condition's
features. At 100/94/90% speed (R31's step, ``b_eval.slowed_folder``): navdev (743 scenes) PDMS and collision
scenes, navdev_all (1,990) collision scenes and PDMS, and the difference to the condition's control at the same speed,
paired by scene with 95% intervals that resample drives (drives from the view's ids, openscene/<log>/<token>). The
registered rule (CONTEXT_PLAN): a strong candidate has, at 94%, navdev_all collision scenes at least 20% below its
control's with navdev PDMS at least the control's - 0.2, or navdev PDMS +0.3 or more with no more collision scenes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_eval  # noqa: E402
import driver  # noqa: E402
import single_pick as sp  # noqa: E402

CONTROL = {"p0": None, "p1": "p0", "p2": "p1", "p3": "p1", "p4": "p1", "s1": "p0", "s4": "s1"}
SPEEDS = (1.0, 0.94, 0.90)


def drives_of(view: str) -> dict:
    out = {}
    with open(os.path.join(view, "dev.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                _, log, tok = json.loads(line)["id"].split("/")
                out[tok] = log.rsplit("_", 2)[0]
    return out


def folder_at(root: str, cond: str, f: float) -> str:
    src = os.path.join(root, cond, "paths", "steps2", "single")
    return src if f == 1.0 else b_eval.slowed_folder(src, f)


def table(folder: str, split: str):
    name = f"{driver.score_name(folder)}_{split}_v1"
    if sp.scores_table(name) is None:
        driver.SCORER(folder, split, name)
    t = sp.scores_table(name)
    if t is None:
        raise SystemExit(f"not scored: {name}")
    return t


def measures(t) -> dict:
    nc = t["no_at_fault_collisions"].astype(float)
    return {"pdms": round(100 * float(t["score"].astype(float).mean()), 2), "collision_scenes": int((nc == 0).sum()),
            "off_road_scenes": int((t["drivable_area_compliance"].astype(float) == 0).sum()), "scenes": int(len(t))}


def paired(t, ref, drives: dict) -> dict:
    common = t.index.intersection(ref.index)
    d = 100 * (t.loc[common, "score"].astype(float) - ref.loc[common, "score"].astype(float))
    c = (t.loc[common, "no_at_fault_collisions"].astype(float) == 0).astype(float) - \
        (ref.loc[common, "no_at_fault_collisions"].astype(float) == 0).astype(float)
    g = [drives.get(k, "?") for k in common]
    return {"pdms_diff": round(float(d.mean()), 2), "pdms_interval": driver.drive_interval(d.values, g),
            "collision_scene_diff": int(c.sum()), "collision_pp_interval": driver.drive_interval(100 * c.values, g),
            "newly_colliding": int((c > 0).sum()), "no_longer_colliding": int((c < 0).sum())}


def strong(res: dict, cond: str) -> bool:
    ctrl = CONTROL.get(cond)
    if ctrl is None or ctrl not in res:
        return False
    a, b = res[cond]["speed_0.94"], res[ctrl]["speed_0.94"]
    ca, cb = a["navdev_all"]["collision_scenes"], b["navdev_all"]["collision_scenes"]
    pa, pb = a["navdev"]["pdms"], b["navdev"]["pdms"]
    return (ca <= 0.8 * cb and pa >= pb - 0.2) or (pa >= pb + 0.3 and ca <= cb)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--conds", default="p0,p1,p2,p3,p4,s1,s4")
    a = p.parse_args()
    drives = drives_of(a.view)
    conds = [c for c in a.conds.split(",") if os.path.exists(os.path.join(a.root, c, "paths", "steps2", "single",
                                                                             "shard_000_of_001.jsonl"))]
    tabs, res = {}, {}
    for c in conds:
        res[c] = {}
        for f in SPEEDS:
            fo = folder_at(a.root, c, f)
            tabs[(c, f, "navdev")], tabs[(c, f, "navdev_all")] = table(fo, "navdev"), table(fo, "navdev_all")
            res[c][f"speed_{f:.2f}"] = {"navdev": measures(tabs[(c, f, "navdev")]),
                                        "navdev_all": measures(tabs[(c, f, "navdev_all")])}
    for c in conds:
        ctrl = CONTROL.get(c)
        if ctrl in conds:
            for f in SPEEDS:
                res[c][f"speed_{f:.2f}"]["vs_" + ctrl] = {
                    "navdev": paired(tabs[(c, f, "navdev")], tabs[(ctrl, f, "navdev")], drives),
                    "navdev_all": paired(tabs[(c, f, "navdev_all")], tabs[(ctrl, f, "navdev_all")], drives)}
        res[c]["strong_candidate"] = strong(res, c)
    out = os.path.join(a.root, "context_eval.json")
    driver.write_json(out, {"conditions": res, "control_of": CONTROL, "speeds": SPEEDS})
    for c in conds:
        r = res[c]["speed_0.94"]
        v = r.get("vs_" + str(CONTROL.get(c)), {})
        print(f"{c}: 94% navdev {r['navdev']['pdms']} ({r['navdev']['collision_scenes']} coll), navdev_all "
              f"{r['navdev_all']['collision_scenes']} coll / {r['navdev_all']['pdms']}; vs {CONTROL.get(c)}: "
              f"{json.dumps(v.get('navdev_all', {}))}; strong {res[c]['strong_candidate']}", flush=True)


if __name__ == "__main__":
    main()
