"""NARRATION_PLAN N6b: the narrator's confidence gate, its threshold chosen on calibration frames (numpy only).

    python pilot_sft/heads/n6_gate.py --calib-scenes calib_scenes.json --calib-paths calib_interv/paths.json \\
        --calib-narrations <calib narrations.jsonl> --narrations <dev narrations.jsonl> --out <dir> \\
        [--dev-scenes n1_scenes_v2.json --dev-paths n1/paths.json]

Rows come from ``narr_single.py narrate`` (``conf`` = p(reason) x the reason's probability; None without a reason).
A reason whose confidence is below the threshold is dropped (``<what>.``); the gate never adds one.
**Threshold (fixed at registration):** the lowest one at which the calibration frames' invented + wrong-cause share is
at most ``--max-bad`` (N5a's dev share, 51 of 1,710). Writes ``<out>/narrations.jsonl`` (the dev rows, gated) and
``<out>/gate.json`` (the threshold, the calibration curve and, with ``--dev-*``, the dev curve, labelled post hoc).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_n2 as n2  # noqa: E402

MAX_BAD = 51 / 1710
BAD = ("invented", "wrong cause")


EXTRA = ("following the route", "following the road", "holding back for the traffic light", "going with the traffic light",
         "holding back for the stop sign", "going with the stop sign")


def gated(text: str, conf, t: float) -> str:
    """The narration with its road-user reason dropped when its confidence is below ``t``. N14/N16: route and
    traffic-control clauses are not gated and are kept."""
    line = text.strip().split(chr(10))[0].strip().rstrip(".")
    what, _, why = line.partition(":")
    parts = [p.strip() for p in why.split(";") if p.strip()]
    if conf is None or conf >= t or not parts or parts[0].lower() in EXTRA:
        return text
    keep = [p for p in parts if p.lower() in EXTRA]
    return f"{what.strip()}: {'; '.join(keep)}." if keep else f"{what.strip()}."


def read_rows(fn: str) -> dict:
    with open(fn, encoding="utf-8") as f:
        return {r["id"].rsplit("/", 1)[-1]: r for r in (json.loads(l) for l in f if l.strip())}


def curve(T: dict, scenes: dict, rows: dict, thresholds) -> list:
    common = [t for t in T if t in rows]
    # each scene's outcome with its reason kept and with it dropped; the threshold only switches between the two
    kept = {t: n2.outcome(n2.narration_pick(rows[t]["narration"], scenes[t]["objects"]), T[t]) for t in common}
    dropped = {t: n2.outcome(None, T[t]) for t in common}
    out = []
    for th in thresholds:
        oc = Counter(kept[t] if rows[t].get("conf") is None or rows[t]["conf"] >= th else dropped[t] for t in common)
        n = len(common)
        out.append({"threshold": th, "scenes": n, "right_pct": round(100 * oc["right"] / max(n, 1), 2),
                     "bad_pct": round(100 * sum(oc[b] for b in BAD) / max(n, 1), 2), "outcomes": dict(oc)})
    return out


def thresholds_of(rows: dict) -> list:
    confs = sorted({round(r["conf"], 6) for r in rows.values() if r.get("conf") is not None})
    return [0.0] + confs + [1.01]


def choose(cal_curve: list, max_bad: float) -> float:
    """The lowest threshold whose calibration bad share is at most ``max_bad`` (thresholds ascending)."""
    for c in cal_curve:
        if c["bad_pct"] <= 100 * max_bad + 1e-9:
            return c["threshold"]
    return cal_curve[-1]["threshold"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--calib-scenes", required=True)
    p.add_argument("--calib-paths", required=True)
    p.add_argument("--calib-narrations", required=True)
    p.add_argument("--narrations", required=True, help="the dev rows to gate")
    p.add_argument("--dev-scenes", default=None)
    p.add_argument("--dev-paths", default=None)
    p.add_argument("--max-bad", type=float, default=MAX_BAD)
    p.add_argument("--consensus-bands", default=None, help="N10: the paths are consensus runs; the truth is N8's consensus")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cs = json.load(open(a.calib_scenes, encoding="utf-8"))["scenes"]
    tr = n2.truth
    if a.consensus_bands:
        import narr_eval as ne
        import narr_truth2 as nt
        bands = ne.fixed_bands(json.load(open(a.consensus_bands, encoding="utf-8")))
        tr = lambda sc, pa: nt.truth(sc, pa, bands)
    ct = tr(cs, json.load(open(a.calib_paths, encoding="utf-8")))
    crows = read_rows(a.calib_narrations)
    cal = curve(ct, cs, crows, thresholds_of(crows))
    th = choose(cal, a.max_bad)
    drows = read_rows(a.narrations)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "narrations.jsonl"), "w", encoding="utf-8") as f:
        for r in drows.values():
            f.write(json.dumps(dict(r, narration=gated(r["narration"], r.get("conf"), th), ungated=r["narration"])) + chr(10))
    res = {"rule": "docs/archive/NARRATION_PLAN.md N6b", "max_bad_pct": round(100 * a.max_bad, 3), "threshold": th,
           "calibration_at_threshold": next(c for c in cal if c["threshold"] == th),
           "calibration_ungated": cal[0], "reasons_dropped_on_dev": sum(
               1 for r in drows.values() if r.get("conf") is not None and r["conf"] < th),
           "dev_rows": len(drows), "calibration_curve": cal[:: max(1, len(cal) // 200)]}
    if a.dev_scenes and a.dev_paths:
        ds = json.load(open(a.dev_scenes, encoding="utf-8"))["scenes"]
        dt = tr(ds, json.load(open(a.dev_paths, encoding="utf-8")))
        grid = [0.0] + [round(x / 100, 2) for x in range(5, 100, 5)] + [th]
        res["dev_curve_post_hoc"] = curve(dt, ds, drows, sorted(set(grid)))
    with open(os.path.join(a.out, "gate.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("calibration_curve", "dev_curve_post_hoc")}, indent=1))


if __name__ == "__main__":
    main()
