"""Navtest results of many path sets (R32 as amended 2026-12-02: every post-processing variant on the full navtest).

Stand-alone (csv, json, numpy), so it runs on Anvil next to the scores:

    python pilot_sft/heads/navtest_summary.py --exp $NAVSIM_EXP_ROOT --names <file of names> --ref speed100 \\
        --drives <drives_navtest.json> --out <json>

Per path set: PDMS, collision and off-road scenes, progress and TTC, and the difference to ``--ref`` paired by scene
with a 95% drive-level bootstrap interval (resampling navtest's drives). Then, because choosing among many sets on
navtest makes the chosen set's own navtest score optimistic, an honest estimate of each choosing rule by 2-fold
cross-validation over drives: choose on one half of the drives, measure on the other, and swap.
- ``pdms``: the highest PDMS.
- ``collisions``: among the sets whose PDMS is at least the reference's, the fewest collision scenes (a tie: the higher
  PDMS).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np


def load(exp: str, name: str, split: str = "navtest"):
    files = sorted(glob.glob(os.path.join(exp, f"{name}_{split}_v1", "*", "*.csv")))
    if not files:
        return None
    rows = [r for r in csv.DictReader(open(files[-1])) if r["token"] != "average"]
    return {r["token"]: r for r in rows if r.get("valid", "True") != "False"}


def arrays(tab, toks):
    f = lambda k: np.array([float(tab[t][k]) for t in toks])
    return {"score": f("score"), "nc": f("no_at_fault_collisions"), "dac": f("drivable_area_compliance"),
            "ep": f("ego_progress"), "ttc": f("time_to_collision_within_bound")}


def interval(diff: np.ndarray, groups: np.ndarray, n: int = 10000, seed: int = 0):
    """95% interval of the mean difference, resampling whole drives."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    sums = np.array([diff[groups == g].sum() for g in ids])
    cnts = np.array([(groups == g).sum() for g in ids])
    pick = rng.integers(0, len(ids), size=(n, len(ids)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def stats(a, mask=None):
    m = np.ones_like(a["score"], dtype=bool) if mask is None else mask
    return {"pdms": round(100 * float(a["score"][m].mean()), 2), "collision_scenes": int((a["nc"][m] == 0).sum()),
            "collision_pct": round(100 * float((a["nc"][m] == 0).mean()), 2), "off_road_scenes": int((a["dac"][m] == 0).sum()),
            "progress": round(100 * float(a["ep"][m].mean()), 2), "ttc": round(100 * float(a["ttc"][m].mean()), 2)}


def choose(results: dict, ref: str, rule: str) -> str:
    if rule == "pdms":
        return max(results, key=lambda n: results[n]["pdms"])
    ok = [n for n in results if results[n]["pdms"] >= results[ref]["pdms"]]
    return min(ok, key=lambda n: (results[n]["collision_scenes"], -results[n]["pdms"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--drives", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="navtest", help="navdev_all: our dev split, scored by score_many.sbatch SPLIT=navdev_all")
    a = p.parse_args()
    names = [l.split()[0] for l in open(a.names) if l.strip()]
    tabs = {n: load(a.exp, n, a.split) for n in names}
    missing = [n for n, t in tabs.items() if t is None]
    tabs = {n: t for n, t in tabs.items() if t is not None}
    toks = sorted(set.intersection(*(set(t) for t in tabs.values())))
    drives = json.load(open(a.drives))
    groups = np.array([drives[t] for t in toks])
    arr = {n: arrays(t, toks) for n, t in tabs.items()}
    out = {"scenes": len(toks), "missing": missing, "ref": a.ref, "sets": {}}
    for n in names:
        if n not in arr:
            continue
        r = stats(arr[n])
        if n != a.ref and a.ref in arr:
            d = 100 * (arr[n]["score"] - arr[a.ref]["score"])
            c = 100 * ((arr[n]["nc"] == 0).astype(float) - (arr[a.ref]["nc"] == 0).astype(float))
            r["pdms_minus_ref"] = {"diff": round(float(d.mean()), 2), "interval": interval(d, groups)}
            r["collision_pp_minus_ref"] = {"diff": round(float(c.mean()), 2), "interval": interval(c, groups)}
        out["sets"][n] = r
    if a.ref in arr:
        ids = sorted(set(groups.tolist()))
        folds = [np.isin(groups, ids[0::2]), np.isin(groups, ids[1::2])]
        out["cross_validation"] = {}
        for rule in ("pdms", "collisions"):
            picks, held = [], []
            for k in (0, 1):
                fit = {n: stats(x, folds[k]) for n, x in arr.items()}
                pick = choose(fit, a.ref, rule)
                picks.append(pick)
                held.append({"pick": pick, "on_other_half": stats(arr[pick], folds[1 - k]),
                             "ref_on_other_half": stats(arr[a.ref], folds[1 - k])})
            out["cross_validation"][rule] = {"folds": held, "chosen_on_all": choose(out["sets"], a.ref, rule)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({n: {k: v for k, v in r.items() if k in ("pdms", "collision_pct", "pdms_minus_ref")} for n, r in out["sets"].items()}))


if __name__ == "__main__":
    main()
