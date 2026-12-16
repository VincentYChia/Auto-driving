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

``--wording v2`` (N6b, registered before its runs): a cause that is not the nearest road user with its name gets an
ordinal ("the second car on the left"), and the reason ends with the masking re-run's counterfactual at the 4-s point
("; without it, 6 m farther" / "N m shorter" / "N m more to the left"), N the rounded move, at least 1. Several
``--scenes``/``--paths`` pairs (comma-separated) are merged; ``--exclude`` drops listed tokens (the calibration drives).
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
ORDINAL = ["", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
SPEED = 0.94


def ordinal_name(name: str, k: int) -> str:
    """``the car on the left`` -> ``the second car on the left`` for the (k+1)-th nearest with that name (k >= 1)."""
    if k <= 0:
        return name
    word = ORDINAL[k] if k < len(ORDINAL) else f"{k + 1}th"
    return "the " + word + " " + name[len("the "):] if name.startswith("the ") else f"{word} {name}"


def counterfactual(how: str, along: float, across: float) -> str:
    """What the masking re-run measured at the 4-s point, as the plan without the road user."""
    if how == "sideways":
        return f"without it, {max(1, int(round(abs(across))))} m more to the {'left' if across > 0 else 'right'}"
    if how == "held back":
        return f"without it, {max(1, int(round(along)))} m farther"
    return f"without it, {max(1, int(round(-along)))} m shorter"


def narration(what: str, cause) -> str:
    """``Narration: <what>.`` or ``Narration: <what>: <verb> <road user>[; <counterfactual>].``"""
    if cause is None:
        return f"Narration: {what}."
    tail = f"; {cause['counterfactual']}" if cause.get("counterfactual") else ""
    return f"Narration: {what}: {VERB[cause['how']]} {cause['noun']}{tail}."


def build(scenes: dict, paths: dict, wording: str = "v1", bands=None) -> dict:
    table = ne.summarize(scenes, paths, bands=bands)["objects_table"]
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
            if wording == "v2":
                same = [o["track"] for o in rec["objects"] if noun(o) == cause["noun"]]
                cause["noun"] = ordinal_name(cause["noun"], same.index(m["track"]) if m["track"] in same else 0)
                cause.update(along_m=m["along_m"], across_m=m["across_m"],
                             counterfactual=counterfactual(m["how"], m["along_m"], m["across_m"]))
        out[tok] = {"path": path, "narration": narration(what, cause), "cause": cause}
    return out


TRAFFIC_VERB = {"held back": "holding back for", "drew forward": "going with"}


def traffic_clause(cv) -> str:
    """N16: "holding back for / going with the traffic light (stop sign)" from N15's verdict, else nothing."""
    c = (cv or {}).get("cause")
    return f"{TRAFFIC_VERB[c['how']]} the {c['name']}" if c and c["how"] in TRAFFIC_VERB else ""


def with_clause(narr: str, clause: str) -> str:
    """The clause appended after any reason (``; clause``), or as the only reason (``: clause``)."""
    if not clause:
        return narr
    body = narr.rstrip(".")
    return f"{body}; {clause}." if ":" in body.partition("Narration:")[2] else f"{body}: {clause}."


def route_clause(what: str, rv) -> str:
    """N14: "following the route" when removing the route moved the plan by >= 1 m (N13), "following the road" when the
    plan turns but the route did not decide it, else nothing."""
    if not rv:
        return ""
    if rv["follows_route"]:
        return "following the route"
    return "following the road" if "turn" in what else ""


def with_route(narr: str, what: str, rv) -> str:
    """``Narration: <what>[: <road user reason>...].`` with the route clause appended (after ``:`` if no reason)."""
    c = route_clause(what, rv)
    if not c:
        return narr
    body = narr.rstrip(".")
    return f"{body}; {c}." if ":" in body.partition("Narration:")[2] else f"{body}: {c}."


def build_consensus(scenes: dict, paths: dict, bands: dict) -> dict:
    """NARRATION_PLAN N10: wording v2 labels from N8's consensus verdicts (``narr_interventions.py --consensus`` runs):
    the main cause is the causal road user with the largest consensus effect; its direction and the counterfactual come
    from the median move over the removal's versions."""
    import narr_truth2 as nt
    T = nt.truth(scenes, paths, ne.fixed_bands(bands))
    out = {}
    for tok, rec in scenes.items():
        P = paths.get(tok)
        if not P or "live" not in P:
            continue
        path = slow_path(P["live"], SPEED)
        what = nw.describe(path, rec["ego_speed"])["text"]
        cause = None
        t = T.get(tok)
        if t and t["main"]:
            j = t["objects"][t["main"]]
            obj = next(o for o in rec["objects"] if o["track"] == t["main"])
            same = [o["track"] for o in rec["objects"] if noun(o) == noun(obj)]
            cause = {"track": t["main"], "how": j["how"], "move_m": j["effect_m"], "name": obj["name"],
                     "noun": ordinal_name(noun(obj), same.index(t["main"])), "along_m": j["along_m"], "across_m": j["across_m"],
                     "counterfactual": counterfactual(j["how"], j["along_m"], j["across_m"])}
        out[tok] = {"path": path, "narration": narration(what, cause), "cause": cause}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wording", default="v1", choices=["v1", "v2"])
    p.add_argument("--exclude", default=None, help="a file of tokens to leave out (one per line)")
    p.add_argument("--consensus-bands", default=None, help="N10: --paths are consensus runs; labels from N8's consensus")
    p.add_argument("--route", default=None, help="N14: narr_route.py summary.json; adds the route clause")
    p.add_argument("--control", default=None, help="N16: narr_control.py summary of the same frames; adds the traffic clause")
    p.add_argument("--control-frames", default=None, help="N16: the detections (det json): frames without one have no clause")
    a = p.parse_args()
    labels = {}
    for sf, pf in zip(a.scenes.split(","), a.paths.split(",")):
        scenes = json.load(open(sf, encoding="utf-8"))["scenes"]
        paths = json.load(open(pf, encoding="utf-8"))
        if a.consensus_bands:
            labels.update(build_consensus(scenes, paths, json.load(open(a.consensus_bands, encoding="utf-8"))))
        else:
            labels.update(build(scenes, paths, a.wording))
    if a.exclude:
        drop = set(open(a.exclude, encoding="utf-8").read().split())
        labels = {t: v for t, v in labels.items() if t not in drop}
    if a.control:
        cv = json.load(open(a.control, encoding="utf-8"))["frames"]
        have = json.load(open(a.control_frames, encoding="utf-8"))["scenes"]
        labels = {t: dict(v, narration=with_clause(v["narration"], traffic_clause(cv.get(t))), control=cv.get(t))
                  for t, v in labels.items() if t in have}  # every frame was searched for lights; no detection = no clause
    if a.route:
        rv = json.load(open(a.route, encoding="utf-8"))["frames"]
        labels = {t: dict(v, narration=with_route(v["narration"], v["narration"].partition("Narration:")[2].strip().split(":")[0].rstrip("."), rv.get(t)),
                          route=rv.get(t)) for t, v in labels.items() if t in rv}
    causes = [v["cause"] for v in labels.values() if v["cause"]]
    stats = {"frames": len(labels), "with_cause": len(causes),
             "how": dict(Counter(c["how"] for c in causes)), "who": dict(Counter(c["noun"] for c in causes).most_common(8)),
             "top_narrations": Counter(v["narration"] for v in labels.values()).most_common(12)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"settings": {"rule": "docs/archive/NARRATION_PLAN.md N6/N6b", "speed": SPEED, "wording": a.wording, **{k: v for k, v in stats.items() if k != "top_narrations"}},
                   "scenes": labels}, f)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
