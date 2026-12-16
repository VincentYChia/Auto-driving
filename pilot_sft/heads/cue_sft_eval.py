"""docs/archive/CONTEXT_PLAN.md section 3: measure a cue post-training run on dev-v2 (desktop, CPU only).

    python pilot_sft/heads/cue_sft_eval.py --root <run>/eval_<w> --default <heads>/context_1202/p0 \\
        --cues docs/training_data/cues_v0/annotations_v0.jsonl --view <dev view>

``<root>/nocue`` and ``<root>/cue`` hold the run's dev-v2 paths (``paths/steps2/single``) without any instructor line and
with the hand-written lines of the annotated dev scenes (the rest unchanged). At 100% and 90% speed:
- **The cue's effect** (paired by scene, the same weights): cue minus nocue on the annotated dev scenes, overall, on
  the default system's collision scenes among them, and by kind of cue: PDMS, collision scenes, and the change of the
  planned distance at 4 s.
- **No harm without cues:** nocue against the default system (``--default``, e.g. the context study's P0) on navdev
  (PDMS) and navdev_all (collision scenes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import context_eval as ce  # noqa: E402
import driver  # noqa: E402

SPEEDS = (1.0, 0.90)
KINDS = (("car ahead stopped or queue", ("car ahead stopped", "queue ahead")),
         ("slow or close car ahead", ("slow car ahead", "car close ahead")),
         ("pedestrian or bike", ("pedestrian", "bike")),
         ("crossing or turning traffic", ("car crossing", "car turning", "merging")),
         ("nothing notable", ("nothing notable",)))


def folder(base: str, f: float) -> str:
    src = os.path.join(base, "paths", "steps2", "single")
    import b_eval
    return src if f == 1.0 else b_eval.slowed_folder(src, f)


def lengths(fo: str) -> dict:
    out = {}
    with open(os.path.join(fo, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                w = np.vstack([[0.0, 0.0], np.asarray(r["waypoints"], dtype=float)])
                out[r["token"]] = float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum())
    return out


def subset(t, ref, toks, drives, la, lb) -> dict:
    toks = [x for x in toks if x in t.index and x in ref.index]
    if not toks:
        return {"scenes": 0}
    a, b = t.loc[toks], ref.loc[toks]
    d = 100 * (a["score"].astype(float) - b["score"].astype(float))
    ca = int((a["no_at_fault_collisions"].astype(float) == 0).sum())
    cb = int((b["no_at_fault_collisions"].astype(float) == 0).sum())
    dl = np.array([la[x] - lb[x] for x in toks if x in la and x in lb])
    g = [drives.get(x, "?") for x in toks]
    return {"scenes": len(toks), "pdms_with": round(float(a["score"].astype(float).mean()) * 100, 2),
            "pdms_without": round(float(b["score"].astype(float).mean()) * 100, 2), "pdms_diff": round(float(d.mean()), 2),
            "pdms_interval": driver.drive_interval(d.values, g) if len(set(g)) > 1 else None,
            "collision_scenes_with": ca, "collision_scenes_without": cb,
            "distance_change_m": round(float(dl.mean()), 2) if len(dl) else None,
            "shorter_paths": int((dl < -0.5).sum()), "longer_paths": int((dl > 0.5).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--default", required=True)
    p.add_argument("--cues", required=True)
    p.add_argument("--view", required=True)
    p.add_argument("--collisions", default=None, help="the default system's dev collision tokens (one per line)")
    a = p.parse_args()
    drives = ce.drives_of(a.view)
    ann = [json.loads(l) for l in open(a.cues, encoding="utf-8") if l.strip()]
    dev = {r["token"]: r["cue"] for r in ann if r["split"] == "dev"}
    coll = set(open(a.collisions).read().split()) if a.collisions else set()
    res = {"annotated_dev_scenes": len(dev)}
    for f in SPEEDS:
        fc, fn, fd = folder(os.path.join(a.root, "cue"), f), folder(os.path.join(a.root, "nocue"), f), folder(a.default, f)
        tc, tn, td = (ce.table(x, "navdev_all") for x in (fc, fn, fd))
        lc, ln = lengths(fc), lengths(fn)
        key = f"speed_{f:.2f}"
        res[key] = {"cue_effect": {"all annotated": subset(tc, tn, list(dev), drives, lc, ln)}}
        if coll:
            res[key]["cue_effect"]["default's collision scenes"] = subset(tc, tn, [x for x in dev if x in coll], drives, lc, ln)
        for name, words in KINDS:
            toks = [x for x, c in dev.items() if any(w in c for w in words)]
            res[key]["cue_effect"][name] = subset(tc, tn, toks, drives, lc, ln)
        nd_n, nd_d = ce.table(fn, "navdev"), ce.table(fd, "navdev")
        res[key]["without_cues_vs_default"] = {"navdev": ce.paired(nd_n, nd_d, drives),
                                               "navdev_all": ce.paired(tn, td, drives),
                                               "navdev_pdms": [ce.measures(nd_n)["pdms"], ce.measures(nd_d)["pdms"]],
                                               "navdev_all_collisions": [ce.measures(tn)["collision_scenes"],
                                                                         ce.measures(td)["collision_scenes"]]}
    out = os.path.join(a.root, "cue_sft_eval.json")
    driver.write_json(out, res)
    for f in SPEEDS:
        r = res[f"speed_{f:.2f}"]
        print(f"speed {f:.2f}:")
        for k, v in r["cue_effect"].items():
            print(f"  cue effect, {k}: {json.dumps(v)}")
        print(f"  without cues vs default: {json.dumps(r['without_cues_vs_default'])}")


if __name__ == "__main__":
    main()
