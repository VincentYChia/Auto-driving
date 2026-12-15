"""docs/archive/RL_PLAN.md step F: pick one path per scene among several optimized models' paths (desktop, CPU).

    python pilot_sft/heads/pick_among.py --paths <default 94% folder> <arm folders ...> --names default e1 e2 e3 \\
        --split navdev_all --out <dir>

Each folder holds shard_000_of_001.jsonl ({token, waypoints}); the first is the default. Rules, none of which looks at
the future:
- ``consensus``: the candidate with the smallest mean distance (over the 8 waypoints) to the other candidates;
- ``caution``: when the candidates' 4-s points spread more than ``--spread`` m, the candidate that travels least;
  otherwise the default's.
Each rule's paths are written to ``<out>/<rule>`` and scored on ``--split`` (``context_eval.table``, NAVSIM's scorer);
the oracle best-of-N (the highest per-scene score among the candidates' own scores: an upper bound, it uses the future)
is read from the candidates' scores. Writes ``<out>/summary.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def read(folder: str) -> dict:
    with open(os.path.join(folder, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        return {r["token"]: np.asarray(r["waypoints"], dtype=float)[:, :2] for r in map(json.loads, f) if r}


def travel(w: np.ndarray) -> float:
    p = np.vstack([[0.0, 0.0], w])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def consensus(cands: list) -> int:
    n = len(cands)
    d = [np.mean([np.linalg.norm(cands[i] - cands[j], axis=1).mean() for j in range(n) if j != i]) for i in range(n)]
    return int(np.argmin(d))


def caution(cands: list, spread: float) -> int:
    ends = np.array([c[-1] for c in cands])
    gap = max(np.linalg.norm(ends[i] - ends[j]) for i in range(len(cands)) for j in range(i + 1, len(cands)))
    return int(np.argmin([travel(c) for c in cands])) if gap > spread else 0


def write(folder: str, picks: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
        for tok, w in sorted(picks.items()):
            f.write(json.dumps({"token": tok, "waypoints": [[round(float(x), 3) for x in p] for p in w]}) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--paths", nargs="+", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--split", default="navdev_all")
    p.add_argument("--spread", type=float, default=2.0)
    p.add_argument("--out", required=True)
    p.add_argument("--no-score", action="store_true")
    a = p.parse_args()
    sets = [read(f) for f in a.paths]
    toks = sorted(set.intersection(*[set(s) for s in sets]))
    rules = {"consensus": lambda c: consensus(c), "caution": lambda c: caution(c, a.spread)}
    chosen = {r: {} for r in rules}
    counts = {r: [0] * len(sets) for r in rules}
    for t in toks:
        cands = [s[t] for s in sets]
        for r, fn in rules.items():
            i = fn(cands)
            chosen[r][t] = cands[i]
            counts[r][i] += 1
    summary = {"candidates": dict(zip(a.names, a.paths)), "scenes": len(toks), "spread_m": a.spread,
               "picked_from": {r: dict(zip(a.names, c)) for r, c in counts.items()}}
    for r in rules:
        write(os.path.join(a.out, r), chosen[r])
    if not a.no_score:
        import context_eval as ce

        tabs = [ce.table(f, a.split) for f in a.paths]
        summary["candidates_measures"] = {n: ce.measures(t) for n, t in zip(a.names, tabs)}
        common = sorted(set.intersection(*[set(t.index) for t in tabs]))
        sc = np.array([[float(t.loc[k, "score"]) for t in tabs] for k in common])
        nc = np.array([[float(t.loc[k, "no_at_fault_collisions"]) for t in tabs] for k in common])
        best = sc.argmax(1)
        summary["oracle_best_of_n"] = {"pdms": round(100 * float(sc.max(1).mean()), 2),
                                       "collision_scenes": int((nc[np.arange(len(common)), best] == 0).sum()),
                                       "scenes": len(common)}
        summary["rules"] = {r: ce.measures(ce.table(os.path.join(a.out, r), a.split)) for r in rules}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "candidates"}, indent=1))


if __name__ == "__main__":
    main()
