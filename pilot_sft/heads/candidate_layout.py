"""docs/archive/RL_PLAN.md step F: lay several models' path folders out as one candidate folder for R14's selector tools.

    python pilot_sft/heads/candidate_layout.py --paths <default> <e1> <e2> <e3> --names default e1 e2 e3 \\
        --speed 0.94 --out <dir>

Each ``--paths`` folder holds ``shard_000_of_001.jsonl`` ({token, waypoints}). The first becomes ``single`` (the own
pick, which the selector keeps unless another candidate beats it by its margin), the others ``sample_0``, ``sample_1``
... in order: the layout that ``train_selector.py``, ``apply_selector.py`` (both at ``--scale 1 --k <n - 1>``) and
``score_candidates.py`` read. With ``--speed`` below 1, every path is first driven slower along its shape (R31's step,
``speed_pick.slow_path``). Only scenes present in every folder are written, in the first folder's order;
``<out>/layout.json`` records which model each folder holds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speed_pick import slow_path  # noqa: E402

SHARD = "shard_000_of_001.jsonl"


def folder_names(n: int) -> List[str]:
    return ["single"] + [f"sample_{j}" for j in range(n - 1)]


def read(folder: str) -> Dict[str, list]:
    out: Dict[str, list] = {}
    with open(os.path.join(folder, SHARD), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["token"]] = r["waypoints"]
    return out


def layout(paths: List[str], names: List[str], speed: float, out: str) -> dict:
    if len(paths) < 2 or len(paths) != len(names):
        raise SystemExit("give at least two --paths and one --names entry per folder")
    sets = [read(p) for p in paths]
    common = [t for t in sets[0] if all(t in s for s in sets[1:])]
    dirs = folder_names(len(paths))
    for d, s in zip(dirs, sets):
        os.makedirs(os.path.join(out, d), exist_ok=True)
        dst = os.path.join(out, d, SHARD)
        with open(dst + ".part", "w", encoding="utf-8") as f:
            for t in common:
                w = slow_path(s[t], speed) if speed != 1.0 else s[t]
                f.write(json.dumps({"token": t, "waypoints": [[round(float(v), 3) for v in p] for p in w]}) + "\n")
        os.replace(dst + ".part", dst)
    info = {"folders": {d: {"model": n, "source": os.path.abspath(p)} for d, n, p in zip(dirs, names, paths)},
            "speed": speed, "scenes": len(common), "dropped": {n: len(s) - len(common) for n, s in zip(names, sets)},
            "selector_args": {"scale": 1.0, "k": len(paths) - 1}}
    with open(os.path.join(out, "layout.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--paths", nargs="+", required=True, help="path folders; the first is the own pick")
    p.add_argument("--names", nargs="+", required=True, help="one model name per folder (recorded only)")
    p.add_argument("--speed", type=float, default=1.0, help="R31's speed step applied to every path first")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    print(json.dumps(layout(args.paths, args.names, args.speed, args.out)))


if __name__ == "__main__":
    main()
