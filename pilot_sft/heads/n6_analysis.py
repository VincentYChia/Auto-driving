"""NARRATION_PLAN N6: where a narrator's "why" agrees with what the driver reacted to, and where not (numpy only).

    python pilot_sft/heads/n6_analysis.py --scenes n1_scenes_v2.json --paths n1/paths.json \\
        --narrations n6=<narrations.jsonl>,n5a=<narrations.jsonl> --out <analysis.json>

Truth: N1's amended verdicts on dev-v2 (``narr_n2.truth``), with the main cause's class and how it moves the plan
(``held back``, ``drew forward``, ``sideways``). Per narrator, by the truth's class (none, the car ahead, another car,
a pedestrian, a bike) and direction: right object / another causal road user / wrong road user / silent; when the right
object is named, whether the verb matches the direction ("holding back for", "following", "steering around"); silences
and inventions by the plan's "what"; and up to 8 example tokens per error type, for looking at the frames.
N6b: where the right road user is named with a counterfactual ("; without it, 6 m farther"), its N against the move the
masking re-run measured (along the path for held back / drew forward, across it for sideways).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_eval as ne  # noqa: E402
import narr_n2 as n2  # noqa: E402

VERB_OF = {"holding back for": "held back", "following": "drew forward", "steering around": "sideways"}


def truth_details(scenes: dict, paths: dict) -> dict:
    """token -> {main, causal, what, cls, how} from N1's amended verdicts."""
    table = ne.summarize(scenes, paths)["objects_table"]
    by = defaultdict(list)
    for o in table:
        by[o["token"]].append(o)
    out = {}
    for tok, rec in scenes.items():
        if not rec["objects"] or tok not in by:
            continue
        causal = [o for o in by[tok] if o["verdict_amended"] == "causal"]
        main = max(causal, key=lambda o: o["move_m"]) if causal else None
        if main is None:
            cls = "none"
        else:
            obj = rec["objects"][main["i"]]
            cls = ("the car ahead" if obj.get("lead") else {"vehicle": "another car", "pedestrian": "a pedestrian",
                                                             "bicycle": "a bike"}.get(obj["name"], obj["name"]))
        out[tok] = {"main": main["track"] if main else None, "causal": {o["track"] for o in causal},
                    "what": by[tok][0]["what_live"], "cls": cls, "how": main["how"] if main else None,
                    "along_m": main["along_m"] if main else None, "across_m": main["across_m"] if main else None}
    return out


def narrated_verb(narration: str):
    why = narration.strip().split(chr(10))[0].strip().rstrip(".").partition(":")[2].strip().lower()
    for verb, how in VERB_OF.items():
        if why.startswith(verb):
            return how
    return None


CF = re.compile(r"without it, (\d+) m (farther|shorter|more to the left|more to the right)")


def counterfactual(narration: str):
    """(N, kind) of a narration's "; without it, N m ..." or None."""
    m = CF.search(narration)
    return (int(m.group(1)), m.group(2)) if m else None


def measured(t: dict):
    """The truth's counterfactual (metres, kind) from the main cause's move at the 4-s point."""
    if t["how"] == "sideways":
        return abs(t["across_m"]), "more to the left" if t["across_m"] > 0 else "more to the right"
    return (t["along_m"], "farther") if t["how"] == "held back" else (-t["along_m"], "shorter")


def cf_summary(pairs: list) -> dict:
    """pairs: (said N, said kind, measured m, measured kind)."""
    if not pairs:
        return {"n": 0}
    import numpy as np
    err = np.array([abs(n - m) for n, _, m, _ in pairs])
    rel = np.array([abs(n - m) / max(m, 1.0) for n, _, m, _ in pairs])
    return {"n": len(pairs), "kind_matches_pct": round(100 * float(np.mean([k == mk for _, k, _, mk in pairs])), 1),
            "median_abs_error_m": round(float(np.median(err)), 2), "within_50pct_pct": round(100 * float(np.mean(rel <= 0.5)), 1),
            "median_measured_m": round(float(np.median([m for _, _, m, _ in pairs])), 2)}


def analyse(T: dict, scenes: dict, rows: dict) -> dict:
    res = {"by_truth": defaultdict(Counter), "verb_when_right": Counter(), "silent_by_what": Counter(),
           "invented_by_what": Counter(), "examples": defaultdict(list)}
    cf = []
    for tok, t in T.items():
        if tok not in rows:
            continue
        pick = n2.narration_pick(rows[tok], scenes[tok]["objects"])
        oc = n2.outcome(pick, t)
        key = t["cls"] if t["cls"] == "none" else f"{t['cls']} ({t['how']})"
        res["by_truth"][key][oc] += 1
        if oc == "right" and t["main"]:
            v = narrated_verb(rows[tok])
            res["verb_when_right"]["matches" if v == t["how"] else f"said {v}, was {t['how']}"] += 1
            said = counterfactual(rows[tok])
            if said and t.get("along_m") is not None:
                cf.append((*said, *measured(t)))
        what = t["what"].split(",")[0]
        if oc == "missed":
            res["silent_by_what"][what] += 1
        if oc == "invented":
            res["invented_by_what"][what] += 1
        if oc != "right" and len(res["examples"][oc]) < 8:
            res["examples"][oc].append({"token": tok, "truth": key, "narration": rows[tok]})
    res["by_truth"] = {k: dict(v) for k, v in sorted(res["by_truth"].items())}
    res["counterfactual_when_right"] = cf_summary(cf)
    return {k: (dict(v) if isinstance(v, Counter) else v) for k, v in res.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--narrations", required=True, help="label=narrations.jsonl,...")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    paths = json.load(open(a.paths, encoding="utf-8"))
    T = truth_details(scenes, paths)
    out = {"scenes": len(T), "truth_classes": dict(Counter(t["cls"] if t["cls"] == "none" else f"{t['cls']} ({t['how']})"
                                                           for t in T.values())), "narrators": {}}
    for spec in a.narrations.split(","):
        label, fn = spec.split("=", 1)
        rows = {}
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["id"].rsplit("/", 1)[-1]] = r["narration"]
        out["narrators"][label] = analyse(T, scenes, rows)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "narrators"}, indent=1))
    for label, r in out["narrators"].items():
        print(label, json.dumps(r["by_truth"]), json.dumps(r["verb_when_right"]))


if __name__ == "__main__":
    main()
