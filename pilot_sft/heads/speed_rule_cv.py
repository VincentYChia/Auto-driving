"""Does a state-dependent speed step beat one fixed speed? Exploratory, on the NAVSIM test's per-scene scores (Anvil).

Each scene's PDMS depends only on its own path, so a rule that picks one of the already-scored speed variants per
scene is scored exactly by picking that scene's row; nothing is rescored.

Rules compared, both chosen on one half of navtest's drives and measured on the other half (2-fold, then swapped;
the same folds as navtest_summary.py):
- global: one speed f for every scene (the current R32 step).
- split: f_lo when a scene feature is at or below a threshold, f_hi above it. Features known at planning time:
  v0 (current speed), dv (the path's own mean speed over 4 s minus v0), length (the path's length at 4 s).
  Thresholds: the feature's 10th..90th percentiles on the fitting half.
Objectives: "pdms" (the highest PDMS) and "collisions" (the fewest collision scenes with PDMS at least the unchanged
path's on the fitting half; a tie goes to the higher PDMS).

Also: where the collision scenes are (by driving command, by v0 band, by the path's own manoeuvre), for the single
model at full speed and at 94%.

Usage (navsim env): python speed_rule_cv.py <exp> <navtest_inputs.json> <drives.json> <out.json>
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

E, INPUTS, DRIVES, OUT = sys.argv[1:5]
SPEEDS = ["100", "099", "098", "097", "096", "095", "094", "093", "092", "091", "090", "089", "088", "087", "086",
          "085", "084", "082", "080"]
B0 = ["100", "097", "094", "090"]


def load(name):
    files = sorted(glob.glob(os.path.join(E, f"{name}_navtest_v1", "*", "*.csv")))
    rows = [r for r in csv.DictReader(open(files[-1])) if r["token"] != "average"]
    return {r["token"]: r for r in rows if r.get("valid", "True") != "False"}


def paths(folder):
    out = {}
    with open(os.path.join(folder, "shard_000_of_001.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["token"]] = np.array(r["waypoints"], dtype=float)
    return out


single = {s: load(f"post_1202-speed{s}") for s in SPEEDS}
b0 = {s: load(f"rlb-b0-speed{s}") for s in B0}
toks = sorted(set.intersection(*(set(t) for t in list(single.values()) + list(b0.values()))))
N = len(toks)
drives = json.load(open(DRIVES))
groups = np.array([drives[t] for t in toks])
ids = sorted(set(groups.tolist()))
folds = [np.isin(groups, ids[0::2]), np.isin(groups, ids[1::2])]


def mats(tabs, keys):
    S = np.stack([[float(tabs[k][t]["score"]) for t in toks] for k in keys], 1)
    C = np.stack([[float(tabs[k][t]["no_at_fault_collisions"]) == 0 for t in toks] for k in keys], 1).astype(float)
    return S, C


S1, C1 = mats(single, SPEEDS)
S0, C0 = mats(b0, B0)

inp = {d["id"]: d["navsim"] for d in json.load(open(INPUTS))}
v0 = np.array([math.hypot(*inp[t]["ego_velocity"]) for t in toks])
cmd = np.array([int(np.argmax(inp[t]["driving_command"])) for t in toks])
P = paths(os.path.join(E, "heads", "post_1202", "navtest_all", "speed100"))
length = np.array([float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], P[t]]), axis=0), axis=1).sum()) for t in toks])
dv = length / 4.0 - v0
lat = np.array([float(P[t][-1, 1]) for t in toks])
head = np.array([math.degrees(math.atan2(P[t][-1, 1] - P[t][-2, 1], P[t][-1, 0] - P[t][-2, 0])) if
                 np.linalg.norm(P[t][-1] - P[t][-2]) > 0.2 else 0.0 for t in toks])
manoeuvre = np.where(np.abs(head) >= 30, "turn", np.where(np.abs(lat) >= 2.0, "lane change or curve", "straight"))
FEATS = {"v0": v0, "dv": dv, "length": length}


def stat(S, C, pick, m):
    """pick: per-scene column index; m: scene mask."""
    s = S[np.arange(N), pick][m]
    c = C[np.arange(N), pick][m]
    return 100 * float(s.mean()), int(c.sum())


def best(S, C, m, objective, ref_pdms, candidates):
    """candidates: list of (label, pick array). Returns the chosen label and pick."""
    scored = [(lab, pk) + stat(S, C, pk, m) for lab, pk in candidates]
    if objective == "pdms":
        lab, pk, _, _ = max(scored, key=lambda r: r[2])
    else:
        ok = [r for r in scored if r[2] >= ref_pdms] or scored
        lab, pk, _, _ = min(ok, key=lambda r: (r[3], -r[2]))
    return lab, pk


def candidates_global(keys):
    return [(f"global {k}", np.full(N, i)) for i, k in enumerate(keys)]


def candidates_split(keys, m_fit):
    out = []
    for fname, x in FEATS.items():
        for q in range(10, 100, 10):
            thr = float(np.percentile(x[m_fit], q))
            lo = x <= thr
            for i, ki in enumerate(keys):
                for j, kj in enumerate(keys):
                    if i == j:
                        continue
                    out.append((f"{fname}<={thr:.2f} (p{q}): {ki}, else {kj}", np.where(lo, i, j)))
    return out


def cv(S, C, keys, objective):
    res = []
    for k in (0, 1):
        fit, held = folds[k], folds[1 - k]
        ref_fit = stat(S, C, np.zeros(N, dtype=int), fit)[0]
        g_lab, g_pk = best(S, C, fit, objective, ref_fit, candidates_global(keys))
        r_lab, r_pk = best(S, C, fit, objective, ref_fit, candidates_global(keys) + candidates_split(keys, fit))
        g = stat(S, C, g_pk, held)
        r = stat(S, C, r_pk, held)
        u = stat(S, C, np.zeros(N, dtype=int), held)
        d = 100 * (S[np.arange(N), r_pk] - S[np.arange(N), g_pk])[held]
        res.append({"fit_half": k, "global_pick": g_lab, "rule_pick": r_lab,
                    "held_out": {"unchanged": [round(u[0], 2), u[1]], "global": [round(g[0], 2), g[1]],
                                 "rule": [round(r[0], 2), r[1]], "rule_minus_global_pdms": round(float(d.mean()), 3)}})
    return res


out = {"scenes": N, "drives": len(ids),
       "single_model": {o: cv(S1, C1, SPEEDS, o) for o in ("pdms", "collisions")},
       "b0": {o: cv(S0, C0, B0, o) for o in ("pdms", "collisions")}}

# Where the collision scenes are (single model at 100% and 94%; B0 at 94%).
def where(c):
    rows = {}
    for lab, m in [("command left", cmd == 0), ("command straight", cmd == 1), ("command right", cmd == 2),
                   ("command unknown", cmd == 3),
                   ("v0 < 2 m/s", v0 < 2), ("v0 2-6", (v0 >= 2) & (v0 < 6)), ("v0 6-10", (v0 >= 6) & (v0 < 10)),
                   ("v0 >= 10", v0 >= 10),
                   ("straight", manoeuvre == "straight"), ("lane change or curve", manoeuvre == "lane change or curve"),
                   ("turn", manoeuvre == "turn")]:
        rows[lab] = {"scenes": int(m.sum()), "collision_scenes": int(c[m].sum()),
                     "collision_pct": round(100 * float(c[m].mean()), 2) if m.any() else None}
    return rows


out["where"] = {"single 100%": where(C1[:, 0]), "single 94%": where(C1[:, SPEEDS.index("094")]),
                "B0 94%": where(C0[:, B0.index("094")])}
json.dump(out, open(OUT, "w"), indent=1)
for who in ("single_model", "b0"):
    for o in ("pdms", "collisions"):
        for f in out[who][o]:
            h = f["held_out"]
            print(f"{who:12s} {o:10s} fit{f['fit_half']}: global {f['global_pick']:12s} -> held {h['global']}; rule "
                  f"{f['rule_pick']} -> held {h['rule']}; rule-global {h['rule_minus_global_pdms']:+.3f}; unchanged {h['unchanged']}")
for who, rows in out["where"].items():
    print(who, {k: (v["collision_scenes"], v["scenes"]) for k, v in rows.items()})
