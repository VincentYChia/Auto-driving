"""Study A's training sets (docs/STUDY_PLAN_2026-12-15.md), cut from v1-hard by NAVSIM's own scores.

    python -m data_pipeline.v1.difficulty_sets --scores <train.jsonl of human_progress.py> \\
        --splits data/pretrain/v1.0-full/splits

* ``v1-hard-clean``: frames whose recorded human path has no at-fault collision (NC 1), stays on the road (DAC 1) and
  scores at least ``HUMAN_MIN`` PDMS. Frames without a scoring cache are left out.
* ``v1-hard-cv0``: the clean frames where the constant-velocity path (current speed and heading held) scores 0.
* ``v1-hard-rand-s<k>``: for each seed k, as many clean frames as v1-hard-cv0 has, drawn at random.

Writes ``<set>_tokens_{train,dev}.txt`` (v1-hard's order; dev = v1-hard's dev) and ``difficulty.json`` (rules, counts,
SHA-256). ``subset_view.py`` then cuts the views from v1-hard's. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from typing import Dict, List, Sequence

PARENT, CLEAN, HARD, RANDOM = "v1-hard", "v1-hard-clean", "v1-hard-cv0", "v1-hard-rand-s{}"
HUMAN_MIN = 0.8  # NAVSIM's own filter keeps scenes whose human path scores at least this
SEEDS = (0, 1, 2, 3, 4)


def is_clean(r: dict) -> bool:
    h = r.get("h1.0")
    return bool(h) and h["nc"] == 1.0 and h["dac"] == 1.0 and h["pdms"] >= HUMAN_MIN


def is_hard(r: dict) -> bool:
    return is_clean(r) and r["cv"]["pdms"] == 0.0


def make_sets(order: Sequence[str], scores: Dict[str, dict], seeds: Sequence[int] = SEEDS) -> Dict[str, List[str]]:
    """Each set's tokens in the parent's order. Every parent token must have a score record (a missing cache counts)."""
    absent = [t for t in order if t not in scores]
    if absent:
        raise ValueError(f"{len(absent)} tokens of {PARENT} have no score record, e.g. {absent[0]}")
    clean = [t for t in order if is_clean(scores[t])]
    hard = [t for t in clean if is_hard(scores[t])]
    out = {CLEAN: clean, HARD: hard}
    for s in seeds:
        pick = set(random.Random(f"{RANDOM.format(s)}").sample(clean, len(hard)))
        out[RANDOM.format(s)] = [t for t in clean if t in pick]
    return out


def read_tokens(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", required=True)
    p.add_argument("--splits", required=True, help="holds v1-hard_tokens_{train,dev}.txt; the new files go here too")
    a = p.parse_args()
    with open(a.scores, encoding="utf-8") as f:
        scores = {r["token"]: r for r in map(json.loads, f)}
    errors = sum("error" in r for r in scores.values())
    if errors:
        raise SystemExit(f"{errors} score records hold errors")
    path = lambda name, split: os.path.join(a.splits, f"{name}_tokens_{split}.txt")
    order, dev = read_tokens(path(PARENT, "train")), read_tokens(path(PARENT, "dev"))
    sets = make_sets(order, scores)
    info = {"plan": "docs/STUDY_PLAN_2026-12-15.md", "parent": PARENT, "parent_train": len(order),
            "parent_train_sha256": sha256(path(PARENT, "train")), "scores_sha256": sha256(a.scores),
            "unscored": sum("h1.0" not in scores[t] for t in order), "human_min_pdms": HUMAN_MIN, "sets": {}}
    for name, toks in sets.items():
        for split, t in (("train", toks), ("dev", dev)):
            with open(path(name, split), "w", encoding="utf-8", newline="\n") as f:
                f.write("".join(x + "\n" for x in t))
        info["sets"][name] = {"train": len(toks), "logs": len({scores[t]["log"] for t in toks}),
                              "starts_below_1_mps": sum(scores[t]["speed"] < 1 for t in toks),
                              "train_sha256": sha256(path(name, "train"))}
    with open(os.path.join(a.splits, "difficulty.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
