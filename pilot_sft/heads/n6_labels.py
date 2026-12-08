"""NARRATION_PLAN N6: narration labels from what the default system itself reacts to (numpy only).

    python pilot_sft/heads/n6_labels.py --scenes <n6>/train_scenes.json --paths <n6>/interv/paths.json --out <n6>/labels.json

Per training frame (``narr_interventions.py`` runs of the default with each road user and its control masked):
- **path:** the default's own unmasked path driven at 94% (``speed_pick.slow_path``), the path the narrator is given;
- **what:** ``narr_what.describe`` of that path at the frame's speed;
- **why:** N1's amended verdicts (``narr_eval.summarize``). The main cause is the causal road user whose mask moves the
  4-s point most. Its move says how: ``held back`` (without it the plan goes farther) gives "holding back for X",
  ``drew forward`` gives "following X", ``sideways`` gives "steering around X" (amendment, before any training). X is
  named as N3 did (``narr_replay.noun``: "the car ahead", "the pedestrian on the right", ...).
Writes ``{"settings", "scenes": {token: {"path", "narration", "cause"}}}`` and prints the counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_eval as ne  # noqa: E402
import narr_what as nw  # noqa: E402
from narr_replay import noun  # noqa: E402
from speed_pick import slow_path  # noqa: E402

VERB = {"held back": "holding back for", "drew forward": "following", "sideways": "steering around"}
SPEED = 0.94


def narration(what: str, cause) -> str:
    """``Narration: <what>.`` or ``Narration: <what>: <verb> <road user>.``"""
    if cause is None:
        return f"Narration: {what}."
    return f"Narration: {what}: {VERB[cause['how']]} {cause['noun']}."


def build(scenes: dict, paths: dict) -> dict:
    table = ne.summarize(scenes, paths)["objects_table"]
    by = {}
    for o in table:
        by.setdefault(o["token"], []).append(o)
    out = {}
    for tok, rec in scenes.items():
        if tok not in paths or "live" not in paths[tok]:
            continue
        path = slow_path(paths[tok]["live"], SPEED)
        what = nw.describe(path, rec["ego_speed"])["text"]
        causal = [o for o in by.get(tok, []) if o["verdict_amended"] == "causal"]
        cause = None
        if causal:
            m = max(causal, key=lambda o: o["move_m"])
            obj = rec["objects"][m["i"]]
            cause = {"track": m["track"], "how": m["how"], "move_m": m["move_m"], "noun": noun(obj), "name": obj["name"]}
        out[tok] = {"path": path, "narration": narration(what, cause), "cause": cause}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    paths = json.load(open(a.paths, encoding="utf-8"))
    labels = build(scenes, paths)
    causes = [v["cause"] for v in labels.values() if v["cause"]]
    stats = {"frames": len(labels), "with_cause": len(causes),
             "how": dict(Counter(c["how"] for c in causes)), "who": dict(Counter(c["noun"] for c in causes).most_common(8)),
             "top_narrations": Counter(v["narration"] for v in labels.values()).most_common(12)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"settings": {"rule": "docs/NARRATION_PLAN.md N6", "speed": SPEED, **{k: v for k, v in stats.items() if k != "top_narrations"}},
                   "scenes": labels}, f)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
