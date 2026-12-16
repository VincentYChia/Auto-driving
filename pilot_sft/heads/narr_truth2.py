"""NARRATION_PLAN N8: a truth that repeats itself. The consensus of several versions of each removal and several controls
(``narr_interventions.py --consensus``), its repeatability from two disjoint halves, and narrators scored against it
(numpy only).

    python pilot_sft/heads/narr_truth2.py --scenes n1_scenes_v2.json --paths n8/paths.json --bands n7/bands.json \\
        --n1-paths n1/paths.json --narrations "n6b_gated=...,n5a=..." \\
        [--det-scenes n7/det_dev.json --det-paths n7/det_dev_interv/paths.json] --out n8/truth2.json

Per road user: its effect is the median move of the 4-s point over the removal's versions (``obj<i>b<k>``); the noise is
the median move over its controls (``ctrl<i>c<j>``). Causal when the effect is at least ``CAUSAL_M`` and at least
``CTRL_RATIO`` times the noise; with no control (N1 found no free place), when the effect reaches the size band's
fallback (the calibration bands). The main cause is the causal road user with the largest effect. Halves: versions
0-2 with controls 0, 2, 4, 6 (A) and versions 3-5 with controls 1, 3, 5, 7 (B); a scene is stable when A and B name the
same main cause (or both none).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_eval as ne  # noqa: E402
import narr_n2 as n2  # noqa: E402

N_BOX, N_CTRL = 6, 8  # as narr_interventions.BOX_GROW and N_CTRL
HALVES = {"all": (range(N_BOX), range(N_CTRL)), "A": ((0, 1, 2), (0, 2, 4, 6)), "B": ((3, 4, 5), (1, 3, 5, 7))}
DET_HALVES = {"all": range(4), "A": (0, 1), "B": (2, 3)}  # N9: the matched detection's versions (obj<i>d<k>)


def judge_object(moves: list, ctrl_moves: list, area: int, bands, k: float = 1.0, det_moves=None) -> dict:
    """moves: [(d, along, across)] over the removal's versions; ctrl_moves: [d] over the controls. ``k`` (N8c): the
    module's speaking margin, both thresholds multiplied by it (the truth uses 1)."""
    d = np.array([m[0] for m in moves])
    eff = float(np.median(d))
    al, ac = float(np.median([m[1] for m in moves])), float(np.median([m[2] for m in moves]))
    if det_moves:  # N9: the two box shapes count equally (mean of their medians)
        eff = (eff + float(np.median([m[0] for m in det_moves]))) / 2
        al = (al + float(np.median([m[1] for m in det_moves]))) / 2
        ac = (ac + float(np.median([m[2] for m in det_moves]))) / 2
    if ctrl_moves:
        noise = float(np.median(ctrl_moves))
        causal = eff >= k * ne.CAUSAL_M and eff >= k * ne.CTRL_RATIO * noise
    else:
        edges, band, p90 = bands
        noise = None
        causal = eff >= k * max(ne.CAUSAL_M, p90[band(area)])
    return {"effect_m": round(eff, 3), "noise_m": None if noise is None else round(noise, 3), "causal": bool(causal),
            "how": ne.how(al, ac), "along_m": round(al, 3), "across_m": round(ac, 3)}


def truth(scenes: dict, paths: dict, bands, half: str = "all", k: float = 1.0, union: bool = False) -> dict:
    """token -> {"main", "causal", "what", "objects": {track: judgement}} (narr_n2.truth's format, plus details)."""
    import narr_what as nw
    boxes, ctrls = HALVES[half]
    out = {}
    for tok, rec in scenes.items():
        P = paths.get(tok)
        if not rec["objects"] or not P or "live" not in P:
            continue
        live = P["live"]
        objs = {}
        for i, o in enumerate(rec["objects"]):
            moves = [ne.end_move(live, P[f"obj{i}b{b}"]) for b in boxes if f"obj{i}b{b}" in P]
            dm = [ne.end_move(live, P[f"obj{i}d{b}"]) for b in DET_HALVES[half] if f"obj{i}d{b}" in P] if union else None
            if not moves:
                continue
            cm = [ne.end_move(live, P[f"ctrl{i}c{j}"])[0] for j in ctrls if f"ctrl{i}c{j}" in P]
            objs[o["track"]] = judge_object(moves, cm, ne.area(o["rect"]), bands, k, dm)
        causal = {t: j for t, j in objs.items() if j["causal"]}
        main = max(causal, key=lambda t: causal[t]["effect_m"]) if causal else None
        out[tok] = {"main": main, "causal": set(causal), "what": nw.describe(live, rec["ego_speed"])["text"], "objects": objs}
    return out


def score(T: dict, picks: dict, scenes: dict, subset=None) -> dict:
    common = [t for t in T if t in picks and (subset is None or t in subset)]
    oc = [n2.outcome(picks[t], T[t]) for t in common]
    ok = np.array([o == "right" for o in oc], dtype=float)
    drives = np.array([str(scenes[t].get("log") or "").rsplit("_", 2)[0] for t in common])
    with_cause = [o == "right" for t, o in zip(common, oc) if T[t]["main"]]
    return {"scenes": len(common), "right_pct": round(100 * float(ok.mean()), 1) if common else None,
            "right_interval": n2.interval(ok, drives) if common else None, "outcomes": dict(Counter(oc)),
            "invented_plus_wrong": sum(1 for o in oc if o in ("invented", "wrong cause")),
            "right_when_the_cause_is_a_road_user_pct": round(100 * float(np.mean(with_cause)), 1) if with_cause else None}


def module_picks(ds: dict, dpaths: dict, scenes: dict, T: dict, bands, k: float = 1.0) -> dict:
    """N8b/N8c: the module's main cause (consensus on its detections, margin k) as the truth's track, "unlisted" or None."""
    import narr_self as ns
    TD = truth(ds, dpaths, bands, k=k)
    out = {}
    for t in T:
        if t not in scenes:
            continue
        if t not in TD or TD[t]["main"] is None:
            out[t] = None
            continue
        rect = next(o["rect"] for o in ds[t]["objects"] if o["track"] == TD[t]["main"])
        out[t] = ns.match(rect, scenes[t]["objects"]) or "unlisted"
    return out


def module_picks_agreeing(ds: dict, dpaths: dict, scenes: dict, T: dict, bands) -> dict:
    """N11: the module's main cause only when its two halves' consensus name the same road user, else None."""
    import narr_self as ns
    TA, TB = truth(ds, dpaths, bands, "A"), truth(ds, dpaths, bands, "B")
    full = module_picks(ds, dpaths, scenes, T, bands)
    out = {}
    for t, pk in full.items():
        a, b = TA.get(t, {}).get("main"), TB.get(t, {}).get("main")
        if a is None or a != b:
            out[t] = None
            continue
        rect = next(o["rect"] for o in ds[t]["objects"] if o["track"] == a)
        out[t] = ns.match(rect, scenes[t]["objects"]) or "unlisted"
    return out


def choose_margin(T: dict, ds: dict, dpaths: dict, scenes: dict, bands, max_bad: float, grid=None) -> dict:
    """N8c: the smallest margin k whose share of invented + wrong causes against the truth is at most ``max_bad``."""
    grid = grid or [round(1.0 + 0.1 * i, 2) for i in range(21)]
    curve = []
    for k in grid:
        r = score(T, module_picks(ds, dpaths, scenes, T, bands, k), scenes)
        curve.append({"k": k, "right_pct": r["right_pct"], "bad_pct": round(100 * r["invented_plus_wrong"] / max(r["scenes"], 1), 2),
                      "outcomes": r["outcomes"]})
    chosen = next((c["k"] for c in curve if c["bad_pct"] <= 100 * max_bad + 1e-9), grid[-1])
    return {"k": chosen, "max_bad_pct": round(100 * max_bad, 3), "curve": curve}


def ceiling(a: float) -> float:
    """The best agreement with one run when two runs agree at ``a`` and err independently: 1 - e, e = (1 - sqrt(2a - 1)) / 2."""
    return 1 - (1 - max(0.0, 2 * a - 1) ** 0.5) / 2


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True, help="narr_interventions.py --consensus paths.json")
    p.add_argument("--bands", required=True)
    p.add_argument("--n1-paths", default=None, help="N1's single run, scored as a narrator")
    p.add_argument("--narrations", default="", help="label=narrations.jsonl,...")
    p.add_argument("--det-scenes", default=None)
    p.add_argument("--det-paths", default=None)
    p.add_argument("--det-consensus-paths", default=None,
                   help="N8b: narr_interventions.py --consensus on the detections; the module's verdict is their consensus")
    p.add_argument("--module-margin", type=float, default=None, help="N8c: also score the module with this margin")
    p.add_argument("--union", action="store_true", help="N9: the truth also removes each road user's matched detection box")
    p.add_argument("--choose-margin", type=float, default=None,
                   help="N8c (calibration frames): choose the module's margin for this invented + wrong share; writes --out")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    paths = json.load(open(a.paths, encoding="utf-8"))
    braw = json.load(open(a.bands, encoding="utf-8"))
    bands = ne.fixed_bands(braw)
    T = truth(scenes, paths, bands, union=a.union)
    if a.choose_margin is not None:
        ds = json.load(open(a.det_scenes, encoding="utf-8"))["scenes"]
        res = choose_margin(T, ds, json.load(open(a.det_consensus_paths, encoding="utf-8")), scenes, bands, a.choose_margin)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(res, rule="docs/archive/NARRATION_PLAN.md N8c", scenes=len(T)), f, indent=1)
        print(json.dumps({k: v for k, v in res.items() if k != "curve"}))
        return
    TA, TB = truth(scenes, paths, bands, "A", union=a.union), truth(scenes, paths, bands, "B", union=a.union)
    stable = {t for t in T if t in TA and t in TB and TA[t]["main"] == TB[t]["main"]}
    halves = score(TA, {t: TB[t]["main"] for t in TB}, scenes)
    out = {"rule": "docs/archive/NARRATION_PLAN.md N8/N9", "union": a.union, "scenes": len(T),
           "truth": {"main cause is a road user": sum(1 for t in T.values() if t["main"]),
                     "none causal": sum(1 for t in T.values() if t["main"] is None)},
           "repeatability": {"half_B_scored_against_half_A": halves,
                             "ceiling_for_one_half_pct": round(100 * ceiling(halves["right_pct"] / 100), 1),
                             "stable_scenes": len(stable)},
           "narrators": {}}
    picks = {}
    if a.n1_paths:
        T1 = n2.truth(scenes, json.load(open(a.n1_paths, encoding="utf-8")))
        picks["N1's single run"] = {t: T1[t]["main"] for t in T1}
    for t in ("A", "B"):
        picks[f"consensus half {t}"] = {k: v["main"] for k, v in (TA if t == "A" else TB).items()}
    picks["plausible story (car ahead, else none)"] = {t: next((o["track"] for o in scenes[t]["objects"] if o["lead"]), None) for t in T}
    for spec in [x for x in a.narrations.split(",") if x]:
        label, fn = spec.split("=", 1)
        with open(fn, encoding="utf-8") as f:
            rows = {json.loads(l)["id"].rsplit("/", 1)[-1]: json.loads(l)["narration"] for l in f if l.strip()}
        picks[label] = {t: n2.narration_pick(rows[t], scenes[t]["objects"]) for t in T if t in rows}
    if a.det_scenes and a.det_paths:
        import n6_labels as nl
        import narr_self as ns
        ds = json.load(open(a.det_scenes, encoding="utf-8"))["scenes"]
        labels = nl.build(ds, json.load(open(a.det_paths, encoding="utf-8")), wording="v2", bands=braw)
        picks["N7 (one run on detections)"] = ns.picks(labels, ds, scenes)
    if a.det_scenes and a.det_consensus_paths:
        ds = json.load(open(a.det_scenes, encoding="utf-8"))["scenes"]
        dcp = json.load(open(a.det_consensus_paths, encoding="utf-8"))
        picks["N8b (consensus on detections)"] = module_picks(ds, dcp, scenes, T, bands)
        if a.module_margin:
            picks[f"N8c (consensus on detections, margin {a.module_margin})"] = module_picks(ds, dcp, scenes, T, bands, a.module_margin)
        picks["N11 (module, only when its halves agree)"] = module_picks_agreeing(ds, dcp, scenes, T, bands)
    for label, pk in picks.items():
        out["narrators"][label] = {"all": score(T, pk, scenes), "stable": score(T, pk, scenes, stable)}
    detail = {t: {"main": v["main"], "stable": t in stable,
                  "objects": v["objects"]} for t, v in T.items()}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(out, scenes_detail=detail), f, default=list)
    print(json.dumps(out, indent=1, default=list))


if __name__ == "__main__":
    main()
