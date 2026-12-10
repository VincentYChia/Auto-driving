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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--bands", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    s, frames = summarize(json.load(open(a.scenes, encoding="utf-8"))["scenes"], json.load(open(a.paths, encoding="utf-8")),
                          ne.fixed_bands(json.load(open(a.bands, encoding="utf-8"))))
    json.dump({"summary": dict(s, rule="docs/NARRATION_PLAN.md N15"), "frames": frames}, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "examples"}, indent=1))


if __name__ == "__main__":
    main()
