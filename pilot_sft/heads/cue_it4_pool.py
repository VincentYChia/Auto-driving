"""docs/archive/CONTEXT_PLAN.md section 5, iteration 4: the pool of training scenes outside the 0.8B's training view.

    python pilot_sft/heads/cue_it4_pool.py --thin-view <v1-full-thin-p12> --hard-view <v1-hard-p12> \\
        --exclude docs/training_data/cues_v0/scenes_v0.jsonl,... --n 24000 --per-log 40 --seed 4 --out-view <it4-unseen-p12>

Picks ``--n`` training scenes of the thin view that are not in the hard view's training split (by scene id; new frames
of drives the 0.8B has seen) and not hand-cued (``--exclude``), at most ``--per-log`` per log, and writes a view the
feature cache can read: ``train.jsonl`` (the picked items, in a seeded order), ``view.json`` (the thin view's, noted),
``images.zip`` (a link to the thin view's archive), ``val_logs.json`` (``--val-share`` of the picked logs, held out),
and ``filter.yaml`` (a NAVSIM scene filter of the picked logs and tokens, for ``cue_gen.py``).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pick(thin: list, hard_ids: set, excluded_tokens: set, n: int, per_log: int, seed: int) -> list:
    """Scenes of ``thin`` outside ``hard_ids`` and ``excluded_tokens``, at most ``per_log`` per log, ``n`` in all."""
    by_log = defaultdict(list)
    for it in thin:
        if it["id"] in hard_ids or it["id"].rsplit("/", 1)[-1] in excluded_tokens:
            continue
        by_log[it["id"].split("/")[1]].append(it)
    rng = random.Random(seed)
    cand = []
    for log in sorted(by_log):
        items = sorted(by_log[log], key=lambda it: it["id"])
        rng.shuffle(items)
        cand.extend(items[:per_log])
    rng.shuffle(cand)
    return cand[:n]


def filter_yaml(items: list) -> str:
    logs = sorted({it["id"].split("/")[1] for it in items})
    toks = sorted(it["id"].rsplit("/", 1)[-1] for it in items)
    lines = ["# CONTEXT_PLAN section 5, iteration 4: the picked scenes (cue_it4_pool.py)",
             "_target_: navsim.common.dataclasses.SceneFilter", "_convert_: 'all'", "", "num_history_frames: 4",
             "num_future_frames: 10", "frame_interval: 1", "has_route: true", "", "max_scenes: null", "log_names:"]
    lines += [f"  - '{l}'" for l in logs] + ["tokens:"] + [f"  - '{t}'" for t in toks]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--thin-view", required=True)
    p.add_argument("--hard-view", required=True)
    p.add_argument("--exclude", default="", help="scenes files of the hand-cued versions (comma-separated)")
    p.add_argument("--n", type=int, default=24000)
    p.add_argument("--per-log", type=int, default=40)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--val-share", type=float, default=0.1)
    p.add_argument("--out-view", required=True)
    a = p.parse_args()
    thin = read_jsonl(os.path.join(a.thin_view, "train.jsonl"))
    hard_ids = {it["id"] for it in read_jsonl(os.path.join(a.hard_view, "train.jsonl"))}
    excluded = set()
    for fn in [f for f in a.exclude.split(",") if f]:
        excluded |= {r["token"] for r in read_jsonl(fn)}
    items = pick(thin, hard_ids, excluded, a.n, a.per_log, a.seed)
    os.makedirs(a.out_view, exist_ok=True)
    with open(os.path.join(a.out_view, "train.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    with open(os.path.join(a.thin_view, "view.json"), encoding="utf-8") as f:
        view = json.load(f)
    view["it4_note"] = ("CONTEXT_PLAN section 5 iteration 4: a subset of this view's training scenes outside the v1-hard "
                        "training view (cue_it4_pool.py); images from the thin view's archive")
    with open(os.path.join(a.out_view, "view.json"), "w", encoding="utf-8") as f:
        json.dump(view, f, indent=1)
    link = os.path.join(a.out_view, "images.zip")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(a.thin_view, "images.zip")), link)
    logs = sorted({it["id"].split("/")[1] for it in items})
    rng = random.Random(a.seed)
    val = sorted(rng.sample(logs, int(round(a.val_share * len(logs)))))
    with open(os.path.join(a.out_view, "val_logs.json"), "w", encoding="utf-8") as f:
        json.dump(val, f)
    with open(os.path.join(a.out_view, "filter.yaml"), "w", encoding="utf-8") as f:
        f.write(filter_yaml(items))
    print(json.dumps({"thin_training_scenes": len(thin), "outside_hard": sum(1 for it in thin if it["id"] not in hard_ids),
                      "excluded_hand_cued": len(excluded), "picked": len(items), "logs": len(logs),
                      "val_logs": len(val), "val_scenes": sum(1 for it in items if it["id"].split("/")[1] in set(val))}))


if __name__ == "__main__":
    main()
