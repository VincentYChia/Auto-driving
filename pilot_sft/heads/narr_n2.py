"""docs/NARRATION_PLAN.md N2a: how often each narrator names the cause the driver actually reacted to (numpy only).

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
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
