"""Why the pool's human-path collision labels differ from the cluster's (Study C, 610 check, 2026-12-18).

The pool scores every path from its x, y points, with headings along the direction of travel (as every model plan in
this repository is scored); the cluster scored the human path with its recorded headings. This re-scores the same
human paths both ways, on every scene where the two labels disagree plus a seeded sample of scenes where they agree.
If heading is the whole cause, recorded headings reproduce the cluster labels and derived headings reproduce the pool.

    python check_human_heading.py <study_c dir> <hp_small.json> <train.jsonl> <cache,cache,...> <out.json> [workers]
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from pilot_sft.heads import human_progress as H
from pilot_sft.heads import pdm_server as P


def work(row):
    tok, xy, yaw = row
    try:
        mc = P.metric_cache(tok)
        rec = H.score(mc, np.asarray(xy, float), np.asarray(yaw, float))["nc"]
        der = P.score_item((tok, [np.asarray(xy, float)]))[0]
        P._W["caches"].clear()
        return tok, rec, der.get("no_at_fault_collisions", float("nan")) if "error" not in der else float("nan")
    except Exception as e:  # noqa: BLE001
        return tok, float("nan"), str(e)[:100]


def main():
    d, hp, view, cache, out = sys.argv[1:6]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 12
    z = np.load(d + "/pool.npz")
    z = {k: z[k] for k in ("sources", "source", "tokens", "token", "nc")}  # read each array once, not per lookup
    s = [str(x) for x in z["sources"]]
    m = z["source"] == s.index("rule:human_x1")
    names = z["tokens"]
    toks = [str(names[i]) for i in z["token"][m]]
    pool_nc = z["nc"][m]
    h = json.load(open(hp))
    clus_nc = np.array([h[t][0] for t in toks])
    dis = np.flatnonzero((pool_nc < 1) != (clus_nc < 1))
    agr = np.flatnonzero((pool_nc < 1) == (clus_nc < 1))
    rng = np.random.default_rng(20261218)
    pick = np.concatenate([dis, rng.choice(agr, 1000, replace=False)])
    want = {toks[i]: i for i in pick}
    rows = []
    with open(view, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = r["id"].rsplit("/", 1)[-1]
            if t in want:
                rows.append((t, r["target_xy"], r["target_yaw"]))
    with Pool(workers, initializer=P.init_worker, initargs=(cache,)) as pool:
        res = {t: (a, b) for t, a, b in pool.imap_unordered(work, rows, chunksize=4)}
    report = {}
    for name, idx in (("disagree", dis), ("agree_sample", pick[len(dis):])):
        ok = [i for i in idx if toks[i] in res and isinstance(res[toks[i]][1], float) and not np.isnan(res[toks[i]][0])]
        rec = np.array([res[toks[i]][0] for i in ok]) < 1
        der = np.array([res[toks[i]][1] for i in ok]) < 1
        report[name] = {
            "scenes": int(len(idx)), "scored": len(ok),
            "pool_collides": int((pool_nc[ok] < 1).sum()), "cluster_collides": int((clus_nc[ok] < 1).sum()),
            "recorded_heading_matches_cluster": float((rec == (clus_nc[ok] < 1)).mean()) if ok else None,
            "derived_heading_matches_pool": float((der == (pool_nc[ok] < 1)).mean()) if ok else None,
            "recorded_collides": int(rec.sum()), "derived_collides": int(der.sum()),
        }
    report["errors"] = [[t, v[1]] for t, v in res.items() if isinstance(v[1], str)][:20]
    print(json.dumps(report, indent=1))
    json.dump(report, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
