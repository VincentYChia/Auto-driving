"""Study C's data (docs/STUDY_PLAN_2026-12-15.md): planned paths on training scenes and whether NAVSIM scores an at-fault
collision for each. CPU, navsim env; read-only on its inputs.

    python pilot_sft/heads/collision_pool.py build --heads <exp>/heads --view <v1-hard-p12>/train.jsonl \\
        --cache <metric cache>[,<another>...] --out <pool folder> --workers 120 [--limit N]
    python pilot_sft/heads/collision_pool.py summary --out <pool folder>

Paths:
- **Generators** (``gen``): every ``selector-*-gen-half<h>*/navtrain_*/steps*/<candidate>`` folder. Half h's generator
  (and its RL) was trained on the drives of half h and planned for the other half's scenes, so each plan is out of fold.
- **Rule paths** (``rule``): the recorded human path at ``SCALES`` times its distance along itself, and constant
  velocity, on every row of the view that has a metric cache.

``pool.npz``: ``token`` (index into ``tokens``), ``source`` (index into ``sources``), ``path`` [n, 8, 2] metres, and
NAVSIM's sub-scores ``nc``, ``dac``, ``ttc``, ``ep``, ``score``. The label is ``nc < 1``: any at-fault collision, with a
moving object (0) or a static one (0.5).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCALES = (0.8, 1.0, 1.2, 1.5)
KEYS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ttc": "time_to_collision_within_bound",
        "ep": "ego_progress", "score": "score"}


def scaled(xy: np.ndarray, k: float) -> np.ndarray:
    """The path with every distance along it multiplied by k; past its end it goes straight on."""
    p = np.vstack([[0.0, 0.0], xy])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if k == 1.0 or s[-1] < 1e-3:
        return np.asarray(xy, dtype=float)
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    sk, pk = s[keep], p[keep]
    t = s[1:] * k
    d = (pk[-1] - pk[-2]) / (sk[-1] - sk[-2])
    over = np.clip(t - sk[-1], 0, None)[:, None]
    return np.stack([np.interp(t, sk, pk[:, 0]), np.interp(t, sk, pk[:, 1])], 1) + over * d


def gen_folders(heads: str) -> list:
    """[(source name, half, folder)], the name shared by a generator's two halves."""
    out = []
    for f in sorted(glob.glob(os.path.join(heads, "selector-*-gen-half[01]*", "navtrain_*", "steps*", "*", ""))):
        m = re.search(r"selector-(.+)-gen-half([01])(-rl)?$", f.split(os.sep)[-5])
        out.append((f"gen:{m[1]}:{os.path.basename(f.rstrip(os.sep))}", int(m[2]), f))
    return out


def work(item):
    import pdm_server as P
    tok, paths = item
    res = P.score_item((tok, paths))
    P._W["caches"].clear()
    return tok, [[r.get(v, np.nan) if "error" not in r else np.nan for v in KEYS.values()] for r in res]


def build(a) -> None:
    import pdm_server as P

    per = defaultdict(list)  # token -> [(source, path)]
    sources, t0 = [], time.time()
    with open(a.view, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    rows = rows[: a.limit] if a.limit else rows
    wanted = {r["id"].rsplit("/", 1)[-1]: r["id"].split("/")[1] for r in rows}
    for name in [f"rule:human_x{k:g}" for k in SCALES] + ["rule:cv"]:
        sources.append(name)
    t = np.arange(1, 9) * 0.5
    for r in rows:
        tok = r["id"].rsplit("/", 1)[-1]
        xy = np.asarray(r["target_xy"], dtype=float)
        for i, k in enumerate(SCALES):
            per[tok].append((i, scaled(xy, k)))
        per[tok].append((len(SCALES), np.stack([r["meta"]["speed"] * t, 0 * t], 1)))
    with open(os.path.join(a.heads, "halves", "halves.json"), encoding="utf-8") as f:
        json.load(f)
    own = {h: set(open(os.path.join(a.heads, "halves", f"rl_tokens_half{h}.txt")).read().split()) for h in (0, 1)}
    for name, half, folder in gen_folders(a.heads):
        if name not in sources:
            sources.append(name)
        k, n = sources.index(name), 0
        with open(os.path.join(folder, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                if r["token"] in own[half]:
                    raise SystemExit(f"{folder} plans for its own training half: {r['token']}")
                if r["token"] in wanted:
                    per[r["token"]].append((k, np.asarray(r["waypoints"], dtype=float)[:, :2]))
                    n += 1
        print(name, half, n, flush=True)
    have = set()
    for d in a.cache.split(","):
        from pathlib import Path
        from navsim.common.dataloader import MetricCacheLoader
        have |= set(MetricCacheLoader(Path(d)).metric_cache_paths)
    items = [(tok, [p for _, p in per[tok]]) for tok in per if tok in have]
    total = sum(len(p) for _, p in items)
    print(f"{len(items)} scenes with a cache of {len(per)}, {total} paths, {len(sources)} sources", flush=True)
    toks, T, S, X, Y, done = [], [], [], [], [], 0
    with Pool(a.workers, initializer=P.init_worker, initargs=(a.cache,)) as pool:
        for tok, y in pool.imap_unordered(work, items, chunksize=8):
            T += [len(toks)] * len(y)
            toks.append(tok)
            S += [s for s, _ in per[tok]]
            X.append(np.stack([p for _, p in per[tok]]).astype(np.float32))
            Y.append(np.asarray(y, dtype=np.float32))
            done += len(y)
            if len(toks) % 5000 == 0:
                print(f"{len(toks)} scenes {done} paths {time.time() - t0:.0f}s", flush=True)
    Y = np.concatenate(Y)
    os.makedirs(a.out, exist_ok=True)
    part = os.path.join(a.out, "pool.part.npz")
    np.savez(part, tokens=np.array(toks), logs=np.array([wanted[t] for t in toks]), sources=np.array(sources),
             token=np.array(T, dtype=np.int32), source=np.array(S, dtype=np.int16), path=np.concatenate(X),
             **{k: Y[:, i] for i, k in enumerate(KEYS)})
    os.replace(part, os.path.join(a.out, "pool.npz"))
    summary(a)


def summary(a) -> None:
    z = np.load(os.path.join(a.out, "pool.npz"))
    nc, src = z["nc"], z["source"]
    out = {"scenes": len(z["tokens"]), "paths": len(nc), "scoring_errors": int(np.isnan(nc).sum()), "sources": {}}
    for i, s in enumerate(z["sources"]):
        m = (src == i) & ~np.isnan(nc)
        out["sources"][str(s)] = {"paths": int(m.sum()), "moving": int((nc[m] == 0).sum()), "static": int((nc[m] == 0.5).sum()),
                                  "share_pct": round(100 * float((nc[m] < 1).mean()), 3) if m.any() else None}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build", "summary"))
    p.add_argument("--heads")
    p.add_argument("--view")
    p.add_argument("--cache")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"build": build, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
