"""NARRATION_PLAN N7: the driver explains itself. Narrations from its own masked re-runs of camera detections, scored
against N1's truth (numpy only).

    python pilot_sft/heads/narr_self.py bands --scenes calib_scenes.json --paths calib_interv/paths.json --out bands.json
    python pilot_sft/heads/narr_self.py eval --truth-scenes n1_scenes_v2.json --truth-paths n1/paths.json \\
        --det-scenes det_dev.json --det-paths det_interv/paths.json --bands bands.json --out self_dev.json \\
        [--narrations-out narrations.jsonl] [--truth2-paths n1_gray/paths.json]

The module's narration is N6b's wording v2 built from its own re-runs (``n6_labels.build`` with the size bands fixed on
the calibration frames): the "what" of the driver's path at 94%, the main causal detection named, and the measured
counterfactual. Scoring (N2a's measure): the main cause is matched to the recordings' road user whose box overlaps it
most (IoU >= ``MATCH_IOU``), else it is "unlisted" (counted as naming a road user the driver did not react to, and
reported apart). Also: detector recall of the truth's main causes, and with ``--truth2-paths`` the truth's own
agreement with other runs of the same test (``label=paths.json,...``: the grey fill, an inter-method check; the
nuisance run with grown boxes and second controls, the repeatability) and the ceiling it implies if their errors are
independent: with agreement a, each run errs at e = (1 - sqrt(2a - 1)) / 2, so no narrator can exceed 1 - e.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n6_labels as nl  # noqa: E402
import narr_eval as ne  # noqa: E402
import narr_n2 as n2  # noqa: E402

MATCH_IOU = 0.3


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(rect, objs: list, min_iou: float = MATCH_IOU):
    """The track of the listed road user whose box overlaps ``rect`` most (IoU >= min_iou), else None."""
    best = max(objs, key=lambda o: iou(rect, o["rect"]), default=None)
    return best["track"] if best is not None and iou(rect, best["rect"]) >= min_iou else None


def picks(labels: dict, det_scenes: dict, truth_scenes: dict) -> dict:
    """token -> the module's pick in the truth's terms: None (no reason), a truth track, or "unlisted"."""
    out = {}
    for tok, lab in labels.items():
        if tok not in truth_scenes:
            continue
        c = lab["cause"]
        if c is None:
            out[tok] = None
            continue
        rect = next(o["rect"] for o in det_scenes[tok]["objects"] if o["track"] == c["track"])
        out[tok] = match(rect, truth_scenes[tok]["objects"]) or "unlisted"
    return out


def score(T: dict, pk: dict, truth_scenes: dict) -> dict:
    common = [t for t in T if t in pk]
    oc = [n2.outcome(pk[t], T[t]) for t in common]
    ok = np.array([o == "right" for o in oc], dtype=float)
    drives = np.array([str(truth_scenes[t].get("log") or "").rsplit("_", 2)[0] for t in common])
    named = [t for t in common if pk[t] is not None]
    return {"scenes": len(common), "right_pct": round(100 * float(ok.mean()), 1) if common else None,
            "right_interval": n2.interval(ok, drives) if common else None, "outcomes": dict(Counter(oc)),
            "right_when_the_cause_is_a_road_user_pct": round(100 * float(np.mean(
                [o == "right" for t, o in zip(common, oc) if T[t]["main"]])), 1),
            "named": len(named), "named_unlisted": sum(1 for t in named if pk[t] == "unlisted"),
            "named_and_causal_in_truth": sum(1 for t in named if pk[t] in T[t]["causal"])}


def recall(T: dict, det_scenes: dict, truth_scenes: dict, det_table: dict) -> dict:
    """Of the truth's main causes: how many have a detection (IoU >= MATCH_IOU), and how many of those it judged causal."""
    n = found = causal = 0
    for tok, t in T.items():
        if not t["main"] or tok not in det_scenes:
            continue
        n += 1
        rect = next(o["rect"] for o in truth_scenes[tok]["objects"] if o["track"] == t["main"])
        hits = [o for o in det_scenes[tok]["objects"] if iou(rect, o["rect"]) >= MATCH_IOU]
        if hits:
            found += 1
            causal += any(det_table.get((tok, o["track"])) == "causal" for o in hits)
    return {"truth_main_causes": n, "detected": found, "detected_pct": round(100 * found / max(n, 1), 1),
            "detected_and_causal": causal, "detected_and_causal_pct": round(100 * causal / max(n, 1), 1)}


def recall_at(T, ds, ts, table, thr: float) -> dict:
    global MATCH_IOU
    old, MATCH_IOU = MATCH_IOU, thr
    try:
        return recall(T, ds, ts, table)
    finally:
        MATCH_IOU = old


def cmd_bands(a) -> None:
    b = ne.bands_of(json.load(open(a.scenes, encoding="utf-8"))["scenes"], json.load(open(a.paths, encoding="utf-8")))
    json.dump(dict(b, source=os.path.abspath(a.paths)), open(a.out, "w"), indent=1)
    print(json.dumps(b))


def cmd_eval(a) -> None:
    ts = json.load(open(a.truth_scenes, encoding="utf-8"))["scenes"]
    T = n2.truth(ts, json.load(open(a.truth_paths, encoding="utf-8")))
    ds = json.load(open(a.det_scenes, encoding="utf-8"))["scenes"]
    dp = json.load(open(a.det_paths, encoding="utf-8"))
    bands = json.load(open(a.bands, encoding="utf-8"))
    labels = nl.build(ds, dp, wording="v2", bands=bands)
    table = {(o["token"], o["track"]): o["verdict_amended"] for o in ne.summarize(ds, dp, bands=bands)["objects_table"]}
    pk = picks(labels, ds, ts)
    out = {"rule": "docs/archive/NARRATION_PLAN.md N7", "module": score(T, pk, ts), "recall": recall(T, ds, ts, table),
           "recall_iou05": recall_at(T, ds, ts, table, 0.5), "frames_narrated": len(labels), "variants_per_frame_mean": round(float(np.mean([len(v) for v in dp.values()])), 2)}
    if a.truth2_paths:  # "label=paths.json,...": other runs of N1's test on the same road users
        out["truth_agreement"] = {}
        for spec in a.truth2_paths.split(","):
            label, _, fn = spec.rpartition("=")
            T2 = n2.truth(ts, json.load(open(fn, encoding="utf-8")))
            ag = score(T, {t: T2[t]["main"] for t in T2}, ts)
            a_ = ag["right_pct"] / 100.0
            ag["ceiling_if_independent_pct"] = round(100 * (1 - (1 - max(0.0, 2 * a_ - 1) ** 0.5) / 2), 1)
            out["truth_agreement"][label or "second"] = ag
    unl = [labels[t]["cause"]["move_m"] for t in pk if pk[t] == "unlisted"]
    out["unlisted_causes"] = {"n": len(unl), "median_move_m": round(float(np.median(unl)), 2) if unl else None}
    if a.narrations_out:
        with open(a.narrations_out, "w", encoding="utf-8") as f:
            for tok, lab in labels.items():
                f.write(json.dumps({"id": tok, "narration": lab["narration"].partition("Narration:")[2].strip(),
                                    "path": lab["path"], "cause": lab["cause"]}) + chr(10))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("bands")
    s.add_argument("--scenes", required=True)
    s.add_argument("--paths", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("eval")
    s.add_argument("--truth-scenes", required=True)
    s.add_argument("--truth-paths", required=True)
    s.add_argument("--det-scenes", required=True)
    s.add_argument("--det-paths", required=True)
    s.add_argument("--bands", required=True)
    s.add_argument("--truth2-paths", default=None)
    s.add_argument("--narrations-out", default=None)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"bands": cmd_bands, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
