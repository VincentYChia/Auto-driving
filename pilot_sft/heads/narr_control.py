"""NARRATION_PLAN N15: does the default react to traffic lights and stop signs? The consensus verdicts (N8's procedure)
on camera detections of traffic control (``narr_detect.py detect --control``; ``narr_interventions.py --consensus``),
summarized (numpy only).

    python pilot_sft/heads/narr_control.py --scenes det_control.json --paths interv/paths.json --bands bands.json --out summary.json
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
import narr_truth2 as nt  # noqa: E402


def summarize(scenes: dict, paths: dict, bands) -> dict:
    T = nt.truth(scenes, paths, bands)
    frames = {}
    for tok, t in T.items():
        objs = {o["track"]: o for o in scenes[tok]["objects"]}
        main = t["main"]
        frames[tok] = {"what": t["what"], "detected": [objs[k]["name"] for k in t["objects"]],
                       "cause": None if main is None else {"name": objs[main]["name"], **t["objects"][main]}}
    with_det = [f for f in frames.values() if f["detected"]]
    causal = [f for f in frames.values() if f["cause"]]
    by_what = Counter(f["what"].split(",")[0] for f in causal)
    return {"frames_with_traffic_control_detected": len(with_det),
            "frames_where_it_moves_the_plan": len(causal),
            "share_of_detected_pct": round(100 * len(causal) / max(1, len(with_det)), 1),
            "cause_by_class": dict(Counter(f["cause"]["name"] for f in causal)),
            "cause_by_how": dict(Counter(f["cause"]["how"] for f in causal)),
            "what_when_causal": dict(by_what.most_common(8)),
            "median_effect_m": round(float(np.median([f["cause"]["effect_m"] for f in causal])), 2) if causal else None,
            "examples": [dict(token=t, **f) for t, f in frames.items() if f["cause"]][:12]}, frames


def said_control(narration: str):
    """("held back" | "drew forward", name) of a narration's traffic clause, or None."""
    for part in narration.partition(":")[2].split(";"):
        p = part.strip().rstrip(".").lower()
        for verb, how in (("holding back for the ", "held back"), ("going with the ", "drew forward")):
            if p.startswith(verb) and p[len(verb):] in ("traffic light", "stop sign"):
                return how, p[len(verb):]
    return None


def score_control(frames: dict, detected: dict, rows: dict) -> dict:
    """N16: against N15's verdicts on frames searched for traffic control (``detected``: the detection file's scenes)."""
    toks = [t for t in detected if t in rows]
    said = {t: said_control(rows[t]) for t in toks}
    cause = {t: (frames.get(t) or {}).get("cause") for t in toks}
    truth = {t: (c["how"] in ("held back", "drew forward")) if c else False for t, c in cause.items()}
    s_yes = [t for t in toks if said[t]]
    t_yes = [t for t in toks if truth[t]]
    return {"frames": len(toks), "says": len(s_yes), "precision_pct": round(100 * np.mean([truth[t] for t in s_yes]), 1) if s_yes else None,
            "caused": len(t_yes), "recall_pct": round(100 * np.mean([bool(said[t]) for t in t_yes]), 1) if t_yes else None,
            "right_direction_when_right": sum(1 for t in s_yes if truth[t] and said[t][0] == cause[t]["how"]),
            "agreement_pct": round(100 * np.mean([bool(said[t]) == truth[t] for t in toks]), 1) if toks else None}


def cmd_score(a) -> None:
    fr = json.load(open(a.summary, encoding="utf-8"))["frames"]
    det = json.load(open(a.detected, encoding="utf-8"))["scenes"]
    out = {}
    for spec in a.narrations.split(","):
        label, fn = spec.split("=", 1)
        rows = {json.loads(l)["id"].rsplit("/", 1)[-1]: json.loads(l)["narration"] for l in open(fn, encoding="utf-8") if l.strip()}
        out[label] = score_control(fr, det, rows)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--score", action="store_true", help="N16: score narrations (--summary --detected --narrations)")
    p.add_argument("--summary", default=None)
    p.add_argument("--detected", default=None)
    p.add_argument("--narrations", default=None)
    p.add_argument("--scenes")
    p.add_argument("--paths")
    p.add_argument("--bands")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.score:
        return cmd_score(a)
    s, frames = summarize(json.load(open(a.scenes, encoding="utf-8"))["scenes"], json.load(open(a.paths, encoding="utf-8")),
                          ne.fixed_bands(json.load(open(a.bands, encoding="utf-8"))))
    json.dump({"summary": dict(s, rule="docs/archive/NARRATION_PLAN.md N15"), "frames": frames}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
