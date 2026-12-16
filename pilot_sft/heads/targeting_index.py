"""docs/archive/SAFETY_STUDY_PLAN.md §3 / WP2: the targeting index. Does a method slow where it is risky, or everywhere?

Per scene, slowdown = 1 - length(M's plan) / length(B's plan), lengths along the 4-s plan from the ego (0, 0).
Index = mean slowdown over risky scenes / mean slowdown over calm scenes (risk from the recordings,
``risk_labels.py``: the WP4c label, used only to measure). Uniform slowing scores 1. Drive-level bootstrap 95% interval.

    python pilot_sft/heads/targeting_index.py --base <B pred folder> --risk <risk_navtest.json> --drives <drives.json> \\
        --model name=<M pred folder> [name2=<folder> ...] --out <json>
Scenes where B's plan is shorter than 1 m (standing still) are left out: there is nothing to slow.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List

import numpy as np

MIN_BASE_M = 1.0


def path_length(wps: List[List[float]]) -> float:
    x0 = y0 = 0.0
    tot = 0.0
    for p in wps:
        tot += math.hypot(p[0] - x0, p[1] - y0)
        x0, y0 = p[0], p[1]
    return tot


def load_lengths(folder: str) -> Dict[str, float]:
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[r["token"]] = path_length(r["waypoints"])
    return out


def drive_weights(groups, n: int, seed: int = 0) -> np.ndarray:
    u, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n)])
    return cnt[:, inv]


def index(base: Dict[str, float], model: Dict[str, float], risk: Dict[str, dict], drives: Dict[str, str],
          n: int = 1000) -> dict:
    toks = sorted(t for t in set(base) & set(model) & set(risk) if base[t] >= MIN_BASE_M)
    slow = np.array([1.0 - model[t] / base[t] for t in toks])
    rk = np.array([bool(risk[t]["risky"]) for t in toks])
    cm = np.array([bool(risk[t]["calm"]) for t in toks])
    W = drive_weights([drives.get(t, t) for t in toks], n).astype(float)

    def stats(w):
        r = (w * slow * rk).sum() / max((w * rk).sum(), 1e-9)
        c = (w * slow * cm).sum() / max((w * cm).sum(), 1e-9)
        return r, c, (r / c if abs(c) > 1e-9 else float("nan"))

    r, c, i = stats(np.ones(len(toks)))
    boot = np.array([stats(w) for w in W])
    ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 4), round(float(np.nanpercentile(x, 97.5)), 4)]
    return {"scenes": len(toks), "risky": int(rk.sum()), "calm": int(cm.sum()),
            "slowdown_all": round(float(slow.mean()), 4),
            "slowdown_risky": round(float(r), 4), "slowdown_risky_ci": ci(boot[:, 0]),
            "slowdown_calm": round(float(c), 4), "slowdown_calm_ci": ci(boot[:, 1]),
            "index": round(float(i), 3), "index_ci": ci(boot[:, 2]),
            "risky_minus_calm": round(float(r - c), 4), "risky_minus_calm_ci": ci(boot[:, 0] - boot[:, 1])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True)
    p.add_argument("--risk", required=True)
    p.add_argument("--drives", required=True)
    p.add_argument("--model", nargs="+", required=True, help="name=<pred folder>")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.risk, encoding="utf-8") as f:
        risk = json.load(f)["scenes"]
    with open(a.drives, encoding="utf-8") as f:
        drives = json.load(f)
    base = load_lengths(a.base)
    out = {"base": a.base, "min_base_m": MIN_BASE_M, "models": {}}
    for spec in a.model:
        name, folder = spec.split("=", 1)
        out["models"][name] = {"folder": folder, **index(base, load_lengths(folder), risk, drives, a.bootstrap)}
        print(name, json.dumps({k: v for k, v in out["models"][name].items() if k != "folder"}), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
