"""docs/archive/CONTEXT_PLAN.md: is the cue information worth teaching? A cue-conditioned speed step, honest by 2-fold drive CV.

Scenes with a cue of a set get speed f_in, the rest f_out, both from the single model's 19 scored speed variants
(post_1202-speedNNN on the NAVSIM test). Nothing is rescored: each scene's PDMS depends only on its own path. Each rule
is chosen on one half of navtest's drives and measured on the other (navtest_summary.py's folds), against the fixed
speed chosen the same way. Objectives: ``pdms`` (highest PDMS) and ``collisions`` (fewest collision scenes with PDMS at
least the unchanged path's on the fitting half; a tie goes to the higher PDMS).

    python cue_rule_cv.py <exp> <cues_navtest.json> <drives.json> <out.json>   (Anvil, navsim env)
"""
import csv
import glob
import json
import os
import sys

import numpy as np

SPEEDS = ["100", "099", "098", "097", "096", "095", "094", "093", "092", "091", "090", "089", "088", "087", "086",
          "085", "084", "082", "080"]
SETS = ("lead", "stopped_close", "lead_vru", "all")


def in_set(c, name):
    if not c:
        return False
    if name == "lead":
        return bool(c["lead"])
    if name == "stopped_close":
        return any(("stopped" in p) or ("close" in p) for p in c["lead"])
    if name == "lead_vru":
        return bool(c["lead"] or c["vru"])
    return bool(c["lead"] or c["cut_in"] or c["vru"] or c["side"])


def main() -> None:
    E, CUES, DRIVES, OUT = sys.argv[1:5]
    tabs = {}
    for s in SPEEDS:
        f = sorted(glob.glob(os.path.join(E, f"post_1202-speed{s}_navtest_v1", "*", "*.csv")))[-1]
        tabs[s] = {r["token"]: r for r in csv.DictReader(open(f)) if r["token"] != "average"}
    toks = sorted(set.intersection(*(set(t) for t in tabs.values())))
    N = len(toks)
    S = np.stack([[float(tabs[s][t]["score"]) for t in toks] for s in SPEEDS], 1)
    C = np.stack([[float(tabs[s][t]["no_at_fault_collisions"]) == 0 for t in toks] for s in SPEEDS], 1).astype(float)
    cues = json.load(open(CUES))["cues"]
    drives = json.load(open(DRIVES))
    groups = np.array([drives[t] for t in toks])
    ids = sorted(set(groups.tolist()))
    folds = [np.isin(groups, ids[0::2]), np.isin(groups, ids[1::2])]
    member = {name: np.array([in_set(cues.get(t), name) for t in toks]) for name in SETS}

    def stat(pick, m):
        return 100 * float(S[np.arange(N), pick][m].mean()), int(C[np.arange(N), pick][m].sum())

    def choose(cands, m, objective):
        ref = stat(np.zeros(N, dtype=int), m)[0]
        scored = [(lab, pk) + stat(pk, m) for lab, pk in cands]
        if objective == "pdms":
            return max(scored, key=lambda r: r[2])[:2]
        ok = [r for r in scored if r[2] >= ref] or scored
        return min(ok, key=lambda r: (r[3], -r[2]))[:2]

    glob_c = [(f"fixed {s}", np.full(N, i)) for i, s in enumerate(SPEEDS)]
    out = {"scenes": N, "drives": len(ids), "set_sizes": {k: int(v.sum()) for k, v in member.items()}, "cv": {}}
    for name in SETS:
        inside = member[name]
        rule_c = [(f"{name}: in {SPEEDS[i]}, out {SPEEDS[j]}", np.where(inside, i, j))
                  for i in range(len(SPEEDS)) for j in range(len(SPEEDS)) if i != j]
        out["cv"][name] = {}
        for objective in ("pdms", "collisions"):
            rows = []
            for k in (0, 1):
                fit, held = folds[k], folds[1 - k]
                g_lab, g_pk = choose(glob_c, fit, objective)
                r_lab, r_pk = choose(glob_c + rule_c, fit, objective)
                g, r, u = stat(g_pk, held), stat(r_pk, held), stat(np.zeros(N, dtype=int), held)
                rows.append({"fit_half": k, "fixed_pick": g_lab, "rule_pick": r_lab,
                             "held_out": {"unchanged": [round(u[0], 2), u[1]], "fixed": [round(g[0], 2), g[1]],
                                          "rule": [round(r[0], 2), r[1]]}})
            out["cv"][name][objective] = rows
    json.dump(out, open(OUT, "w"), indent=1)
    print("scenes", N, "set sizes", out["set_sizes"])
    for name in SETS:
        for objective in ("pdms", "collisions"):
            for r in out["cv"][name][objective]:
                h = r["held_out"]
                print(f"{name:13s} {objective:10s} fit{r['fit_half']}: fixed {r['fixed_pick']:10s} -> {h['fixed']}; "
                      f"rule {r['rule_pick']:32s} -> {h['rule']}; unchanged {h['unchanged']}")


if __name__ == "__main__":
    main()
