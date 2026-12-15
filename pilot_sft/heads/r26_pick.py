"""R26 (docs/archive/HEADS_PLAN.md): the ensemble of every C6 candidate. Each seed's members (weight averages over each run's
last 5 saves) are averaged first, per scene, then the three seeds' means, so each seed weighs the same.

    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/r26_pick.py navdev    # its navdev against R22's pick (89.08), the rule
    python pilot_sft/heads/r26_pick.py navtest                         # only if it won: navtest paths and score, once

``navtest`` predicts the members that have no navtest paths yet (GPU), writes the ensemble's paths, scores them once
with NAVSIM's own scorer, and pairs them by scene with R22's pick and with H1, with drive intervals. It refuses to run
twice, or if R26 did not win on navdev.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import final_pick as fp  # noqa: E402

SEEDS: Dict[int, List[Tuple[str, str]]] = {
    0: [("c-r152-l12-18-24-rlfull6", "avg_13000_15000"), ("c-r152-l12-18-24-rlfull6-scn", "avg_3000_5000")],
    1: [("c-r152-l12-18-24-s1-rlfull6", "avg_13000_15000"), ("c-r152-l12-18-24-s1-rlfull6-scn", "avg_3000_5000")],
    2: [("c-r152-l12-18-24-s2-rlfull6", "avg_13000_15000"), ("c-r152-l12-18-24-s2-rlfull6-scn", "avg_3000_5000"),
        ("c-r152-l12-18-24-s2-rlfull6-xs", "avg_8000_10000")],
}
R22_PICK = os.path.join("ensembles", "r22_c6_seeds_e6c6017650")  # R22's ensemble (navdev 89.08, navtest 90.89)
R22_NAVDEV = 89.08
MARGIN = 0.10  # R26 replaces R22's pick only if higher by more than this
H1_NAVTEST = "deskcheck-h1_navtest_v1"
OUT = "r26_all_c6.json"


def member(run: str, weights: str) -> dict:
    lo, hi = (int(x) for x in weights.split("_")[1:])
    return {"run": run, "weights": weights, "lo": lo, "hi": hi}


def folder(split: str) -> str:
    key = "|".join(f"{r}/{w}" for ms in SEEDS.values() for r, w in ms)
    return fp.H("ensembles", "r26_all_c6_" + hashlib.sha1(key.encode()).hexdigest()[:10], split, f"steps{fp.STEPS}",
                "single")


def two_level_mean(per_seed: Dict[int, List[Dict[str, np.ndarray]]]) -> Dict[str, np.ndarray]:
    """Per scene: the mean of each seed's members, then the mean over seeds (scenes every member has)."""
    toks = sorted(set.intersection(*[set(p) for ps in per_seed.values() for p in ps]))
    return {t: np.mean([np.mean([p[t] for p in ps], 0) for ps in per_seed.values()], 0) for t in toks}


def write(split: str, member_folders: Dict[int, List[str]]) -> str:
    paths = two_level_mean({s: [fp.read_paths(f) for f in fs] for s, fs in member_folders.items()})
    out = folder(split)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "shard_000_of_001.jsonl.part"), "w", encoding="utf-8") as f:
        for t, wp in paths.items():
            f.write(json.dumps({"token": t, "waypoints": np.round(wp, 3).tolist()}) + "\n")
    os.replace(os.path.join(out, "shard_000_of_001.jsonl.part"), os.path.join(out, "shard_000_of_001.jsonl"))
    return out


def paired(a, b, drives) -> dict:
    d = (a - b).dropna().sort_index()
    return {"diff": round(100 * float(d.mean()), 2), "drive_interval": driver.drive_interval(100 * d.values,
                                                                                            [drives[t] for t in d.index])}


def drives_of(split: str) -> dict:
    return driver.read_json(os.path.join(os.path.dirname(driver.P["cache"]), f"drives_{split}.json"))


def navdev() -> dict:
    f = write("navdev", {s: [fp.folder(member(r, w)) for r, w in ms] for s, ms in SEEDS.items()})
    e = driver.score(f, "navdev")
    r22 = driver.score(fp.H(R22_PICK, "navdev", f"steps{fp.STEPS}", "single"), "navdev")
    res = {"rule": "docs/archive/HEADS_PLAN.md R26", "r26_all_c6": round(100 * float(e.mean()), 2),
           "r22_pick": round(100 * float(r22.mean()), 2), **paired(e, r22, drives_of("navdev")),
           "zero_pct": round(100 * float((e == 0).mean()), 2), "folder": os.path.relpath(f, driver.P["heads"]),
           "members": {s: [f"{r}/{w}" for r, w in ms] for s, ms in SEEDS.items()},
           "decided": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}
    res["wins"] = bool(res["r26_all_c6"] > R22_NAVDEV + MARGIN)
    driver.write_json(fp.H("choices", OUT), res)
    print(json.dumps(res))
    return res


def navtest() -> dict:
    out = fp.H("choices", OUT)
    ch = driver.read_json(out)
    if not ch.get("wins"):
        raise SystemExit("R26 did not win on navdev: no navtest score")
    if "navtest" in ch:
        raise SystemExit(f"R26 already scored on navtest: {ch['navtest']}")
    f = write("navtest", {s: [fp.predict(member(r, w), "navtest") for r, w in ms] for s, ms in SEEDS.items()})
    v = driver.score(f, "navtest")
    if v is None or len(v) != 12146:
        raise SystemExit(f"navtest scoring incomplete: {None if v is None else len(v)} scenes")
    drives = drives_of("navtest")
    r22 = driver.score(fp.H(R22_PICK, "navtest", f"steps{fp.STEPS}", "single"), "navtest")
    h1 = driver.load_scores(H1_NAVTEST)
    ch["navtest"] = round(100 * float(v.mean()), 2)
    ch["navtest_interval"] = driver.drive_interval(100 * v.sort_index().values, [drives[t] for t in v.sort_index().index])
    ch["navtest_zero_pct"] = round(100 * float((v == 0).mean()), 2)
    ch["navtest_minus_r22_pick"] = paired(v, r22, drives)
    ch["navtest_minus_h1"] = paired(v, h1, drives)
    ch["navtest_scored"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    ch["navtest_folder"] = os.path.relpath(f, driver.P["heads"])
    driver.write_json(out, ch)
    print(json.dumps({k: ch[k] for k in ("navtest", "navtest_interval", "navtest_zero_pct", "navtest_minus_r22_pick",
                                         "navtest_minus_h1")}))
    return ch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("navdev", "navtest"))
    a = p.parse_args()
    navdev() if a.cmd == "navdev" else navtest()


if __name__ == "__main__":
    main()
