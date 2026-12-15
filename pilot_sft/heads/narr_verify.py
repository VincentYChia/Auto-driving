"""NARRATION_PLAN priority 3: every narrated reason verified in post by N1's masking re-runs (numpy only).

    python pilot_sft/heads/narr_verify.py --scenes replay_scenes.json --paths n3/paths.json \\
        --narrations <narrations.jsonl> --out <verify.json> [--lines-out <lines.json>]

Nothing here runs live. For each narration that names a road user (``narr_n2.narration_pick``), the masking re-run of
that frame says whether the driver's plan depends on it (N1's amended verdict: its mask moves the 4-s point by at
least 1 m, and twice its control's move or the size band's 90th percentile). Tags:
- **verified:** the named road user is causal (its measured move is given; N6b's "without it, N m" is compared);
- **not confirmed:** it is listed but not causal (its move is given);
- **not checkable:** nothing listed fits the name, or the frame has no re-run.
``--lines-out`` writes ``{token: display line + tag}`` for ``replay_demo.py page --narration``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n6_analysis as na  # noqa: E402
import narr_eval as ne  # noqa: E402
import narr_n2 as n2  # noqa: E402
from narr_forced import line_text  # noqa: E402


def verify(narration: str, rec, objs_by_track: dict) -> dict:
    """The tag of one narration. ``rec``: the frame's scene record (None without one); ``objs_by_track``: its rows of
    ``narr_eval.summarize``'s objects table by track."""
    if not narration.strip().split(chr(10))[0].partition(":")[2].strip():
        return {"tag": "no reason"}
    if rec is None or not objs_by_track:
        return {"tag": "not checkable", "why": "no masking re-run of this frame"}
    pick = n2.narration_pick(narration, rec["objects"])
    if pick is None:
        return {"tag": "no reason"}
    if pick == "unlisted" or pick not in objs_by_track:
        return {"tag": "not checkable", "why": "no listed road user fits the name"}
    o = objs_by_track[pick]
    out = {"tag": "verified" if o["verdict_amended"] == "causal" else "not confirmed", "track": pick,
           "move_m": o["move_m"], "how": o["how"]}
    said = na.counterfactual(narration)
    if said and out["tag"] == "verified":
        m = na.measured({"how": o["how"], "along_m": o["along_m"], "across_m": o["across_m"]})
        out["counterfactual"] = {"said_m": said[0], "said": said[1], "measured_m": round(m[0], 2), "measured": m[1]}
    return out


def route_tag(narration: str, rv):
    """N14: a route statement checked against the exact route test (narr_route.py): None if none is made."""
    t = narration.lower()
    said = "route" if "following the route" in t else "road" if "following the road" in t else None
    if said is None or rv is None:
        return None
    ok = rv["follows_route"] == (said == "route")
    return {"said": said, "verified": ok, "route_move_m": rv["move_m"]}


def display(narration: str, v: dict) -> str:
    line = line_text(narration)
    r = v.get("route")
    if r:
        line += (" [route: verified" if r["verified"] else " [route: not confirmed") + f", without it the plan moves {r['route_move_m']:.1f} m]"
    if v["tag"] == "verified":
        return f"{line} [verified in post: masking it moves the plan {v['move_m']:.1f} m]"
    if v["tag"] == "not confirmed":
        return f"{line} [not confirmed in post: masking it moves the plan {v['move_m']:.1f} m]"
    if v["tag"] == "not checkable":
        return f"{line} [not checkable in post: {v['why']}]"
    return line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--narrations", required=True, help="rows with id and narration (narr_single.py, n6_gate.py)")
    p.add_argument("--out", required=True)
    p.add_argument("--lines-out", default=None)
    p.add_argument("--route", default=None, help="N14: narr_route.py summary.json of the same frames")
    a = p.parse_args()
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    table = ne.summarize(scenes, json.load(open(a.paths, encoding="utf-8")))["objects_table"]
    by = {}
    for o in table:
        by.setdefault(o["token"], {})[o["track"]] = o
    rows = [json.loads(l) for l in open(a.narrations, encoding="utf-8") if l.strip()]
    RV = json.load(open(a.route, encoding="utf-8"))["frames"] if a.route else {}
    res, lines = {}, {}
    for r in rows:
        tok = r["id"].rsplit("/", 1)[-1]
        v = verify(r["narration"], scenes.get(tok), by.get(tok, {}))
        rt = route_tag(r["narration"], RV.get(tok))
        if rt:
            v["route"] = rt
        res[tok] = dict(v, narration=r["narration"])
        lines[tok] = display(r["narration"], v)
    tags = Counter(v["tag"] for v in res.values())
    rtags = Counter((v["route"]["said"], v["route"]["verified"]) for v in res.values() if v.get("route"))
    cf = [v["counterfactual"] for v in res.values() if "counterfactual" in v]
    summary = {"rule": "docs/archive/NARRATION_PLAN.md (priority 3: verification in post)", "rows": len(rows), "tags": dict(tags),
               "verified_share_of_reasons_pct": round(100 * tags["verified"] / max(1, sum(c for t, c in tags.items() if t != "no reason")), 1),
               "route_statements": {f"{k[0]} {'verified' if k[1] else 'not confirmed'}": n for k, n in rtags.items()},
               "counterfactual": na.cf_summary([(c["said_m"], c["said"], c["measured_m"], c["measured"]) for c in cf])}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": res}, f, indent=1)
    if a.lines_out:
        with open(a.lines_out, "w", encoding="utf-8") as f:
            json.dump(lines, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
