"""docs/archive/NARRATION_PLAN.md N2a: how often each narrator names the cause the driver actually reacted to (numpy only).

    python pilot_sft/heads/narr_n2.py --scenes n1_scenes_v2.json --paths n1/paths.json \\
        --answers qwen35_2b=a.json,h1_0.8b=b.json,base_0.8b=c.json --out n2a_summary.json

Truth (N1, amended verdicts): per scene with listed road users, the main cause is the causal road user whose mask moves
the plan most, or none. Narrators: the plausible story (the car ahead, else none), the nearest road user, and each
model's answers (``narr_vlm.py``). Outcomes per scene: *right* (the main cause, or none when there is none), *another
causal road user* (causal, not the main one), *wrong cause* (a road user that is not causal), *missed* (none while there
is a cause), *invented* (a road user while nothing listed is causal). Agreement intervals resample drives (95%).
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


def truth(scenes: dict, paths: dict) -> dict:
    s = ne.summarize(scenes, paths)
    by = {}
    for o in s["objects_table"]:
        by.setdefault(o["token"], []).append(o)
    out = {}
    for tok, rec in scenes.items():
        if not rec["objects"] or tok not in by:
            continue
        causal = [o for o in by[tok] if o["verdict_amended"] == "causal"]
        main = max(causal, key=lambda o: o["move_m"])["track"] if causal else None
        out[tok] = {"main": main, "causal": {o["track"] for o in causal}, "what": by[tok][0]["what_live"]}
    return out


def grid_narrator(grid_file: str, scenes: dict, T: dict):
    """N2b: picks (the road user whose box centre is in the top qualifying region, nearest if several, else none) and
    the region outcomes against N1's truth (found / quiet / other cause)."""
    import math

    with open(grid_file, encoding="utf-8") as f:
        G = json.load(f)
    cells, P = G["grid"], G["paths"]
    picks, top = {}, {}
    for tok, v in P.items():
        if tok not in scenes or "live" not in v:
            continue
        moves = [ne.end_move(v["live"], v[f"cell{j}"])[0] for j in range(len(cells))]
        med = float(np.median(moves))
        qual = [(m, j) for j, m in enumerate(moves) if m >= ne.CAUSAL_M and m >= 2 * med]
        if not qual:
            picks[tok], top[tok] = None, None
            continue
        _, j = max(qual)
        x0, y0, x1, y1 = cells[j]
        inside = [o for o in scenes[tok]["objects"]
                  if x0 <= (o["rect"][0] + o["rect"][2]) / 2 < x1 and y0 <= (o["rect"][1] + o["rect"][3]) / 2 < y1]
        picks[tok] = min(inside, key=lambda o: math.hypot(o["x"], o["y"]))["track"] if inside else None
        top[tok] = (j, bool(inside))
    res = Counter()
    for tok, t in T.items():
        if tok not in top:
            continue
        if t["main"] is None:
            res["truth none: quiet" if top[tok] is None else ("truth none: a region with a road user qualifies" if top[tok][1]
                                                              else "truth none: other cause (no road user in the region)")] += 1
        else:
            o = next(o for o in scenes[tok]["objects"] if o["track"] == t["main"])
            cx, cy = (o["rect"][0] + o["rect"][2]) / 2, (o["rect"][1] + o["rect"][3]) / 2
            if top[tok] is None:
                res["truth a road user: quiet (missed)"] += 1
            else:
                x0, y0, x1, y1 = cells[top[tok][0]]
                res["truth a road user: found" if (x0 <= cx < x1 and y0 <= cy < y1) else "truth a road user: another region"] += 1
    return picks, dict(res)


def narration_pick(narration: str, objs: list):
    """NARRATION_PLAN N5: the road user a trained narrator's reason names, as one of N1's listed objects (nearest of its
    class first), None when it gives no reason, or "unlisted" when nothing listed fits the reason."""
    line = narration.strip().split(chr(10))[0].strip().rstrip(".")
    why = line.partition(":")[2].partition(";")[0].strip().lower()  # N6b: "; without it, ..." follows the reason
    if why in ("following the route", "following the road") or why.endswith(("the traffic light", "the stop sign")):
        why = ""  # N14/N16: the route and traffic-control clauses are not road users
    if not why:
        return None
    # N6 names road users as N3 does ("holding back for the car on the left"): match that name exactly first.
    # N6b: "the second car on the left" is the second nearest with that name.
    from narr_replay import noun
    ordinals = ("second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
    for verb in ("holding back for ", "following ", "steering around "):
        if why.startswith(verb):
            named, k = why[len(verb):].strip(), 0
            for j, w in enumerate(ordinals, start=1):
                if named.startswith(f"the {w} "):
                    named, k = "the " + named[len(f"the {w} "):], j
                    break
            exact = [o for o in objs if noun(o) == named]
            if len(exact) > k:
                return exact[k]["track"]
            if k:
                return "unlisted"
            break
    if "car ahead" in why or "slower car" in why:
        lead = [o for o in objs if o.get("lead")]
        return lead[0]["track"] if lead else "unlisted"
    for key, name in (("pedestrian", "pedestrian"), ("bike", "bicycle"), ("cut", "vehicle")):
        if key in why:
            c = [o for o in objs if o["name"] == name and not (key == "cut" and o.get("lead"))]
            return c[0]["track"] if c else "unlisted"
    return "unlisted"


def outcome(pick, t: dict) -> str:
    if pick == t["main"]:
        return "right"
    if pick is None:
        return "missed"
    if t["main"] is None:
        return "invented"
    return "another causal road user" if pick in t["causal"] else "wrong cause"


def interval(ok: np.ndarray, groups: np.ndarray, n: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    sums = np.array([ok[groups == g].sum() for g in ids])
    cnts = np.array([(groups == g).sum() for g in ids])
    pick = rng.integers(0, len(ids), size=(n, len(ids)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return [round(100 * float(np.percentile(means, 2.5)), 1), round(100 * float(np.percentile(means, 97.5)), 1)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--answers", default="", help="label=file,... from narr_vlm.py")
    p.add_argument("--grid", default=None, help="N2b: paths_grid.json from narr_interventions.py --grid")
    p.add_argument("--narrations", default="", help="N5: label=narrations.jsonl,... (narr_forced.py rows: id, narration)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.scenes, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    with open(a.paths, encoding="utf-8") as f:
        paths = json.load(f)
    T = truth(scenes, paths)
    picks = {"plausible story (car ahead, else none)": {t: next((o["track"] for o in scenes[t]["objects"] if o["lead"]), None) for t in T},
             "nearest road user": {t: scenes[t]["objects"][0]["track"] for t in T}}
    for spec in [x for x in a.answers.split(",") if x]:
        label, fn = spec.split("=", 1)
        with open(fn, encoding="utf-8") as f:
            ans = json.load(f)["answers"]
        picks[label] = {t: ans[t]["letters"][ans[t]["pick"]] for t in T if t in ans}
    for spec in [x for x in a.narrations.split(",") if x]:
        label, fn = spec.split("=", 1)
        with open(fn, encoding="utf-8") as f:
            rows = {json.loads(l)["id"].rsplit("/", 1)[-1]: json.loads(l)["narration"] for l in f if l.strip()}
        picks[label] = {t: narration_pick(rows[t], scenes[t]["objects"]) for t in T if t in rows}
    grid_regions = None
    if a.grid:
        gp, grid_regions = grid_narrator(a.grid, scenes, T)
        picks["live region masks (N2b)"] = {t: gp[t] for t in T if t in gp}
    common = sorted(set.intersection(*[set(v) for v in picks.values()]))
    drives = np.array([str(scenes[t].get("log") or "").rsplit("_", 2)[0] for t in common])
    out = {"scenes": len(common), "truth": {"main cause is a road user": sum(1 for t in common if T[t]["main"]),
                                            "none causal": sum(1 for t in common if T[t]["main"] is None)},
           "narrators": {}}
    for label, pk in picks.items():
        oc = [outcome(pk[t], T[t]) for t in common]
        ok = np.array([o == "right" for o in oc], dtype=float)
        by_what = {}
        for t, o in zip(common, oc):
            w = T[t]["what"].split(",")[0]
            j, r = by_what.get(w, (0, 0))
            by_what[w] = (j + 1, r + (o == "right"))
        out["narrators"][label] = {"right_pct": round(100 * float(ok.mean()), 1), "right_interval": interval(ok, drives),
                                   "outcomes": dict(Counter(oc)),
                                   "right_when_the_cause_is_a_road_user_pct": round(100 * float(np.mean(
                                       [o == "right" for t, o in zip(common, oc) if T[t]["main"]])), 1),
                                   "right_when_nothing_listed_is_causal_pct": round(100 * float(np.mean(
                                       [o == "right" for t, o in zip(common, oc) if T[t]["main"] is None])), 1),
                                   "right_by_what_pct": {w: round(100 * r / j, 1) for w, (j, r) in sorted(by_what.items()) if j >= 20}}
    if grid_regions is not None:
        out["live_region_outcomes"] = grid_regions
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
