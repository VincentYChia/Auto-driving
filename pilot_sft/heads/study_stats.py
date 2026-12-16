"""The comparison rule of docs/STUDY_PLAN_2026-12-15.md, for studies A, B and C. NumPy and the standard library only.

    python pilot_sft/heads/study_stats.py pdms --exp $NAVSIM_EXP_ROOT --drives <drives_navtest.json> \\
        --arm full=study-a-full-s0,study-a-full-s1,... --arm hard=... --primary hard-full hard-rand clean-full \\
        --secondary clean-rand --out <json>
    python pilot_sft/heads/study_stats.py collisions --exp $NAVSIM_EXP_ROOT --drives <drives_navtest.json> \\
        --labels b0_100=rlb-b0-speed100 ... --arm new=<npz>,<npz>,<npz> --arm frozen=... --arm blind=... \\
        --primary new-blind frozen-blind new-frozen --out <json>

For arms with several seeds, difference = difference of the seed means. Its standard error joins two parts:
- scenes: the spread of the seed-averaged difference when whole drives are resampled (10,000 draws, seed 0);
- seeds: the pooled variance of the runs' scores around their arm's mean, times (1/n1 + 1/n2).
Intervals use the t distribution with the pooled seed degrees of freedom. Primary comparisons are corrected with Holm.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DRAWS = 10000


def t_cdf(t: float, df: int) -> float:
    """Student's t by Simpson's rule on the density (no SciPy)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0, abs(t), 4001)
    f = c * (1 + x * x / df) ** (-(df + 1) / 2)
    h = x[1] - x[0]
    area = h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())
    return 0.5 + math.copysign(min(0.5, float(area)), t)


def t_quantile(p: float, df: int) -> float:
    lo, hi = -1000.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def drive_counts(groups, draws: int = DRAWS, seed: int = 0) -> np.ndarray:
    """[draws, drives] how often each drive is drawn, and each scene's drive index."""
    u, inv = np.unique(np.asarray(groups), return_inverse=True)
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(draws)]), inv


def pooled_seed_variance(scores: dict):
    """(variance, degrees of freedom) of single runs around their arm's mean."""
    ss = sum(float(((np.asarray(v) - np.mean(v)) ** 2).sum()) for v in scores.values())
    df = sum(len(v) - 1 for v in scores.values())
    if df < 1:
        raise SystemExit("no arm has two seeds: the plan allows no comparison")
    return ss / df, df


def holm(p: dict) -> dict:
    out, prev, m = {}, 0.0, len(p)
    for i, k in enumerate(sorted(p, key=p.get)):
        prev = max(prev, min(1.0, (m - i) * p[k]))
        out[k] = prev
    return out


def compare(diff: float, scene_se: float, seed_var: float, df: int, n1: int, n2: int) -> dict:
    se = math.sqrt(scene_se ** 2 + seed_var * (1 / n1 + 1 / n2))
    p = 2 * (1 - t_cdf(abs(diff) / se, df)) if se > 0 else float(diff == 0)
    q90 = t_quantile(0.95, df) * se
    return {"diff": diff, "se": se, "se_scenes": scene_se, "se_seeds": math.sqrt(seed_var * (1 / n1 + 1 / n2)), "df": df,
            "p": p, "interval90": [diff - q90, diff + q90]}


def finish(res: dict, primary, margin: float = None) -> dict:
    """Holm over the primary comparisons, the matching intervals (Bonferroni width for the primary ones) and wording."""
    adj = holm({k: res[k]["p"] for k in primary})
    for k, r in res.items():
        alpha = 0.05 / len(primary) if k in primary else 0.05
        q = t_quantile(1 - alpha / 2, r["df"]) * r["se"]
        r["interval"] = [r["diff"] - q, r["diff"] + q]
        r["interval_level"] = 1 - alpha
        r["primary"] = k in primary
        r["p_holm"] = adj.get(k)
        if (adj[k] if k in adj else r["p"]) < 0.05:
            r["outcome"] = "difference"
        elif margin and -margin < r["interval90"][0] and r["interval90"][1] < margin:
            r["outcome"] = "equivalent"
        else:
            r["outcome"] = "undecided"
        for f in ("diff", "se", "se_scenes", "se_seeds", "p", "p_holm"):
            r[f] = None if r[f] is None else round(r[f], 5)
        r["interval"], r["interval90"] = [[round(x, 4) for x in r[f]] for f in ("interval", "interval90")]
    return res


def parse_arms(specs) -> dict:
    return {s.split("=", 1)[0]: s.split("=", 1)[1].split(",") for s in specs}


def cmd_pdms(a) -> dict:
    import navtest_summary as ns
    arms = parse_arms(a.arm)
    tabs = {n: ns.load(a.exp, n) for names in arms.values() for n in names}
    missing = [n for n, t in tabs.items() if not t]
    if missing:
        raise SystemExit(f"not scored yet: {missing}")  # the plan: no comparison before every run is scored
    toks = sorted(set.intersection(*[set(t) for t in tabs.values()]))
    if any(len(t) != len(toks) for t in tabs.values()):
        raise SystemExit(f"runs cover different scenes: {({n: len(t) for n, t in tabs.items()})}")
    drives = json.load(open(a.drives, encoding="utf-8"))
    cnt, inv = drive_counts([drives[t] for t in toks])
    size = np.bincount(inv)
    out = {"scenes": len(toks), "drives": len(size), "arms": {}, "comparisons": {}}
    arr = {n: ns.arrays(t, toks) for n, t in tabs.items()}
    values = {"pdms": lambda x: 100 * x["score"], "collision_pct": lambda x: 100.0 * (x["nc"] == 0),
              "off_road_pct": lambda x: 100.0 * (x["dac"] == 0), "progress": lambda x: 100 * x["ep"], "ttc": lambda x: 100 * x["ttc"]}
    for name, f in values.items():
        per = {k: np.stack([f(arr[n]) for n in v]) for k, v in arms.items()}
        var, df = pooled_seed_variance({k: v.mean(1) for k, v in per.items()})
        for k, v in per.items():
            out["arms"].setdefault(k, {})[name] = {"mean": round(float(v.mean()), 3), "seeds": [round(float(x), 3) for x in v.mean(1)]}
        out.setdefault("seed_sd", {})[name] = round(math.sqrt(var), 4)
        res = {}
        for c in a.primary + a.secondary:
            x, y = c.split("-", 1)
            d = per[x].mean(0) - per[y].mean(0)
            s = np.bincount(inv, d)
            boot = (cnt @ s) / (cnt @ size)
            res[c] = compare(float(d.mean()), float(boot.std(ddof=1)), var, df, len(arms[x]), len(arms[y]))
        out["comparisons"][name] = finish(res, a.primary, margin=0.5 if name == "pdms" else None)
    return out


def cmd_collisions(a) -> dict:
    import navtest_summary as ns
    from collision_net import metrics
    from risk_probe import auroc
    arms = parse_arms(a.arm)
    preds = {f: np.load(f) for v in arms.values() for f in v}
    first = next(iter(preds.values()))
    toks = [str(t) for t in first["tokens"]]
    if any([str(t) for t in z["tokens"]] != toks for z in preds.values()):
        raise SystemExit("the prediction files cover different scenes")
    drives = json.load(open(a.drives, encoding="utf-8"))
    cnt, inv = drive_counts([drives[t] for t in toks], a.draws)
    out = {"scenes": len(toks), "draws": a.draws, "plans": {}}
    for spec in a.labels:
        plan, run = spec.split("=", 1)
        tab = ns.load(a.exp, run)
        y = np.array([float(tab[t]["no_at_fault_collisions"]) < 1 for t in toks])
        col = {f: [str(n) for n in z["names"]].index(plan) for f, z in preds.items()}
        p = {k: [preds[f]["logit"][:, col[f]].astype(float) for f in v] for k, v in arms.items()}
        m = {k: [metrics(x, y) for x in v] for k, v in p.items()}
        au = {k: [r["auroc"] for r in v] for k, v in m.items()}
        var, df = pooled_seed_variance(au)
        boot = {k: np.mean([[auroc(x, y, w[inv]) for w in cnt] for x in v], 0) for k, v in p.items()}
        res = {}
        for c in a.primary:
            i, j = c.split("-", 1)
            res[c] = compare(float(np.mean(au[i]) - np.mean(au[j])), float(np.nanstd(boot[i] - boot[j], ddof=1)), var, df,
                             len(au[i]), len(au[j]))
        out["plans"][plan] = {
            "collisions": int(y.sum()), "seed_sd_auroc": round(math.sqrt(var), 5),
            "arms": {k: {**{q: round(float(np.mean([r[q] for r in v])), 4) for q in v[0] if q not in ("n", "collisions")},
                         "auroc_seeds": [round(r["auroc"], 4) for r in v]} for k, v in m.items()},
            "comparisons": finish(res, a.primary)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("pdms", "collisions"))
    p.add_argument("--exp", required=True)
    p.add_argument("--drives", required=True)
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--primary", nargs="+", required=True)
    p.add_argument("--secondary", nargs="*", default=[])
    p.add_argument("--labels", nargs="*", default=[])
    p.add_argument("--draws", type=int, default=2000, help="collisions: drive resamples per AUROC")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {"pdms": cmd_pdms, "collisions": cmd_collisions}[a.cmd](a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
