"""The reasoner's lines and the driver's narration labels for a view (the researcher's Dec 4 direction; navsim env, CPU).

    python pilot_sft/heads/reason_labels.py --view <v1-hard-pf-p12> --logs $OPENSCENE_DATA_ROOT/navsim_logs/trainval \\
        --out <reason_labels> [--share 0.10] [--seed 0]

- **Line** (the reasoner, "a very chill hands off driving instructor"): ``cues.cue_text(..., "all")`` from the recordings
  at t <= 0 (the frame and the two before it): car ahead stopped / braking / slower / close, a car cutting in, bikes and
  pedestrians near the path, cars alongside, else "nothing notable".
- **1 Hz:** the reasoner runs once a second, so a line written at an anchor frame t is also the line the driver sees at
  t + 0.5 s (``stale_s`` 0.5). Anchors are frames whose next frame is also in the view; ``--share`` of the training
  samples get a line (anchor and follower). Anchors (seeded): ``--key`` with a car-ahead, cut-in or bike/pedestrian cue,
  ``--side`` with only cars alongside, the rest "nothing notable" (amended before any training: the first build's 80%
  "notable" anchors were mostly "car on left/right").
- **Narration** (the driver's output after its path): what the logged path does next (``narr_what.describe``) and,
  when it slows, stops or stays stopped and a road user cue is present, that cue as the reason.
- Dev: every item gets its line (no staleness) and narration, for the reasoner's and the driver's evaluation.
- ``--all`` (NARRATION_PLAN N5, the narrator): the training items are labelled the same way as dev, every one of them.

Writes ``labels.json`` ({split: {id: {line, anchor, stale_s, narration, cues}}}), ``reasoner_train.jsonl`` (the anchors:
id and line), ``stats.json`` and ``preview.txt`` (200 seeded samples for review by hand).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cues as C  # noqa: E402
import narr_what as nw  # noqa: E402

SLOWING = ("stop", "slow down", "stay stopped")


def narration(item: dict, cue: dict) -> str:
    """``Narration: <what>.`` or ``Narration: <what>: <reason>.`` from the logged path and the scene's cues."""
    what = nw.describe(item["target_xy"], item["meta"]["speed"])
    text = what["text"]
    if what["long"] in SLOWING:
        for k in ("lead", "cut_in", "vru"):
            if cue.get(k):
                return f"Narration: {text}: {cue[k][0]}."
    return f"Narration: {text}."


def scene_cues(frames, i: int) -> dict:
    import cue_gen

    hist = [cue_gen.frame_dict(frames[k]) for k in range(max(0, i - 2), i + 1)]
    ego = frames[i]["ego_dynamic_state"]
    return C.cues(C.agents_from_tracks(hist), float(np.hypot(ego[0], ego[1])))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--view", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--share", type=float, default=0.10)
    p.add_argument("--key", type=float, default=0.70, help="share of anchors with a car-ahead, cut-in or bike/pedestrian cue")
    p.add_argument("--side", type=float, default=0.15, help="share of anchors with only cars alongside")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--all", action="store_true",
                   help="NARRATION_PLAN N5: every training item gets its line and narration at its own frame (no anchors)")
    a = p.parse_args()
    rng = random.Random(a.seed)
    out, stats = {}, {}
    for split in ("train", "dev"):
        items = [json.loads(l) for l in open(os.path.join(a.view, f"{split}.jsonl"), encoding="utf-8") if l.strip()]
        by_id = {it["id"]: it for it in items}
        by_log = defaultdict(list)
        for it in items:
            by_log[it["id"].split("/")[1]].append(it["id"].rsplit("/", 1)[-1])
        cue_of, nxt = {}, {}
        for log, toks in sorted(by_log.items()):
            frames = pickle.load(open(os.path.join(a.logs, f"{log}.pkl"), "rb"))
            idx = {f["token"]: n for n, f in enumerate(frames)}
            have = set(toks)
            for t in toks:
                if t not in idx:
                    continue
                i = idx[t]
                cue_of[f"openscene/{log}/{t}"] = scene_cues(frames, i)
                if i + 1 < len(frames) and frames[i + 1]["token"] in have and \
                        abs((frames[i + 1]["timestamp"] - frames[i]["timestamp"]) / 1e6 - 0.5) < 0.1:
                    nxt[f"openscene/{log}/{t}"] = f"openscene/{log}/{frames[i + 1]['token']}"
        rows = {}
        if split == "dev" or a.all:  # --all (NARRATION_PLAN N5): every training item too, each at its own frame
            for iid, c in cue_of.items():
                rows[iid] = {"line": C.cue_text(c, "all"), "anchor": iid, "stale_s": 0.0,
                             "narration": narration(by_id[iid], c), "cues": c}
            anchors = sorted(rows)
        else:
            cand = sorted(iid for iid in nxt if iid in cue_of)
            key = [iid for iid in cand if any(cue_of[iid].get(k) for k in ("lead", "cut_in", "vru"))]
            side_only = [iid for iid in cand if not any(cue_of[iid].get(k) for k in ("lead", "cut_in", "vru"))
                         and cue_of[iid].get("side")]
            quiet = [iid for iid in cand if not any(cue_of[iid].get(k) for k in ("lead", "cut_in", "vru", "side"))]
            n_anchor = int(round(a.share * len(items) / 2))
            for group in (key, side_only, quiet):
                rng.shuffle(group)
            anchors = key[: int(round(a.key * n_anchor))]
            anchors += side_only[: int(round(a.side * n_anchor))]
            anchors += quiet[: n_anchor - len(anchors)]
            used = set()
            for iid in sorted(anchors):
                follower = nxt[iid]
                if iid in used or follower in used:
                    continue
                line = C.cue_text(cue_of[iid], "all")
                rows[iid] = {"line": line, "anchor": iid, "stale_s": 0.0, "narration": narration(by_id[iid], cue_of[iid]),
                             "cues": cue_of[iid]}
                if follower in cue_of:
                    rows[follower] = {"line": line, "anchor": iid, "stale_s": 0.5,
                                      "narration": narration(by_id[follower], cue_of[follower]), "cues": cue_of[follower]}
                used.update((iid, follower))
        out[split] = rows
        lines = Counter(r["line"] for r in rows.values() if r["stale_s"] == 0.0)
        stats[split] = {"items": len(items), "labelled": len(rows), "share": round(len(rows) / max(1, len(items)), 4),
                        "anchors": sum(1 for r in rows.values() if r["stale_s"] == 0.0),
                        "notable_anchor_share": round(1 - lines.get(C.cue_text(None, "all"), 0) / max(1, sum(lines.values())), 3),
                        "key_anchor_share": round(sum(1 for r in rows.values() if r["stale_s"] == 0.0 and
                                                      any(r["cues"].get(k) for k in ("lead", "cut_in", "vru")))
                                                  / max(1, sum(1 for r in rows.values() if r["stale_s"] == 0.0)), 3),
                        "top_lines": lines.most_common(15),
                        "narrations": Counter(r["narration"].split(":")[1].strip(" .") for r in rows.values()).most_common(12),
                        "with_reason": sum(1 for r in rows.values() if r["narration"].count(":") >= 2)}
        print(json.dumps({split: {k: v for k, v in stats[split].items() if k not in ("top_lines", "narrations")}}))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    with open(os.path.join(a.out, "reasoner_train.jsonl"), "w", encoding="utf-8") as f:
        for iid, r in sorted(out["train"].items()):
            if r["stale_s"] == 0.0:
                f.write(json.dumps({"id": iid, "line": r["line"]}) + "\n")
    with open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    sample = random.Random(a.seed + 1).sample(sorted(out["train"].items()), min(200, len(out["train"])))
    with open(os.path.join(a.out, "preview.txt"), "w", encoding="utf-8") as f:
        for iid, r in sample:
            f.write(f"{iid}  stale {r['stale_s']}\n  {r['line']}\n  {r['narration']}\n")
    print(json.dumps({"out": a.out}))


if __name__ == "__main__":
    main()
