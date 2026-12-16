"""Summary of human_progress.py's output."""
import json, sys
import numpy as np
R = []
for l in open(sys.argv[1]):
    try: R.append(json.loads(l))
    except ValueError: pass          # last partial line of a running job
n = len(R); ok = [r for r in R if "h1.0" in r and "cv" in r]
nav = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
out = {"rows": n, "missing_cache": sum("missing" in r for r in R), "errors": sum("error" in r for r in R), "scored": len(ok)}
T = (50, 60, 70, 80, 85, 90, 95, 99, 100)
def block(S):
    a = lambda k, f: np.array([r[k][f] for r in S], float)
    ep, pd, nc, dac, ttc = (a("h1.0", f) * 100 for f in ("ep", "pdms", "nc", "dac", "ttc"))
    ref, sp = a("h1.0", "ref_m"), np.array([r["speed"] for r in S]); cv = a("cv", "pdms") * 100
    safe = (nc == 100) & (dac == 100) & (ttc == 100)
    clean = (pd >= 80) & (cv <= 80)
    d = {"n": len(S), "mean_ep": ep.mean(), "mean_pdms": pd.mean(), "human_collides_pct": (nc < 100).mean()*100,
         "human_offroad_pct": (dac < 100).mean()*100, "human_pdms_lt80_pct": (pd < 80).mean()*100, "cv_gt80_pct": (cv > 80).mean()*100,
         "passes_navtest_filter": int(clean.sum())}
    tt = lambda t: 99.99 if t == 100 else t
    d["count_ep_ge"] = {t: int((ep >= tt(t)).sum()) for t in T}
    d["pct_ep_ge"] = {t: round((ep >= tt(t)).mean()*100, 1) for t in T}
    d["count_ep_ge_and_safe"] = {t: int(((ep >= tt(t)) & safe).sum()) for t in T}
    d["count_ep_ge_safe_ref5m"] = {t: int(((ep >= tt(t)) & safe & (ref > 5)).sum()) for t in T}
    d["count_ep_ge_and_filter"] = {t: int(((ep >= tt(t)) & safe & clean).sum()) for t in T}
    bins = [(0, 1e-9), (1e-9, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 95), (95, 99.99), (99.99, 101)]
    d["bins"] = []
    for lo, hi in bins:
        m = (ep >= lo) & (ep < hi)
        if m.sum(): d["bins"].append({"ep": f"{lo:g}-{hi:g}", "n": int(m.sum()), "speed_median": float(np.median(sp[m])), "ref_m_median": float(np.median(ref[m])),
                      "ref_le5m_pct": (ref[m] <= 5).mean()*100, "turn_pct": float(np.mean([r["command"] != "straight" for r, q in zip(S, m) if q]))*100,
                      "cv_gt80_pct": (cv[m] > 80).mean()*100})
    # faster versions of the human path, on clean scenes where the human is safe
    m = safe & clean
    d["speedup_on_clean_safe"] = {"n": int(m.sum()), "human_ep": ep[m].mean(), "human_pdms": pd[m].mean()}
    best = pd.copy()
    for k in ("1.05", "1.1", "1.2"):
        p, e, c, o, t = (a("h"+k, f) * 100 for f in ("pdms", "ep", "nc", "dac", "ttc"))
        best = np.maximum(best, p)
        d["speedup_on_clean_safe"][k] = {"pdms": p[m].mean(), "ep": e[m].mean(), "new_collision_pct": (c[m] < 100).mean()*100,
            "new_offroad_pct": (o[m] < 100).mean()*100, "ttc_fail_pct": (t[m] < 100).mean()*100, "better_pct": (p[m] > pd[m]+0.1).mean()*100, "worse_pct": (p[m] < pd[m]-0.1).mean()*100}
    d["speedup_on_clean_safe"]["best_of_4_pdms"] = best[m].mean()
    return d
out["all"] = block(ok)
if nav:
    out["navtrain"] = block([r for r in ok if r["token"] in nav]); out["extra_hard"] = block([r for r in ok if r["token"] not in nav])
def rnd(o):
    if isinstance(o, dict): return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, list): return [rnd(v) for v in o]
    return round(float(o), 2) if isinstance(o, (float, np.floating)) else o
print(json.dumps(rnd(out), indent=1))
