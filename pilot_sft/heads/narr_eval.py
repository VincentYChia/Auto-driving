"""docs/NARRATION_PLAN.md N1: which road users the default system reacts to (numpy only; runs anywhere).

    python pilot_sft/heads/narr_eval.py --scenes n1_scenes.json --paths n1/paths.json \\
        --collisions n1_collisions_094.json --out n1_summary.json

The plan change of a mask is the move of the 4-s waypoint against the live unchanged run, split along and across the
live path's final direction (along > 0: without the object the plan goes farther, so the object held the driver
back). A road user is causal when its mask moves the 4-s waypoint by at least ``CAUSAL_M`` and by at least
``CTRL_RATIO`` times its control's move (NARRATION_PLAN N1, fixed before any result); without a control it is not
judged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_what as nw  # noqa: E402

CAUSAL_M, CTRL_RATIO = 1.0, 2.0
LANE_Y = 1.8


def end_move(live, other):
    """(magnitude, along, across) of the 4-s waypoint's move from ``live`` to ``other``."""
    live, other = np.asarray(live, dtype=float), np.asarray(other, dtype=float)
    d = other[-1] - live[-1]
    u = live[-1] - live[-2]
    if np.linalg.norm(u) < 0.2:  # nearly standing: use the ego's forward axis
        u = np.array([1.0, 0.0])
    u = u / np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    return float(np.linalg.norm(d)), float(d @ u), float(d @ n)


def judge(d_obj: float, d_ctrl) -> str:
    if d_ctrl is None:
        return "no control"
    return "causal" if d_obj >= CAUSAL_M and d_obj >= CTRL_RATIO * d_ctrl else "not causal"


def how(along: float, across: float) -> str:
    if abs(across) > abs(along):
        return "sideways"
    return "held back" if along > 0 else "drew forward"


def place(o: dict) -> str:
    if o["lead"]:
        return "car ahead (lead)"
    if abs(o["y"]) < LANE_Y and o["x"] > 0:
        return "ahead in our lane"
    return "beside or crossing"


def pct(a, b) -> float:
    return round(100.0 * a / b, 1) if b else 0.0


def summarize(scenes: dict, paths: dict, collisions=None) -> dict:
    objs, scene_rows = [], []
    for tok, rec in scenes.items():
        if tok not in paths or "live" not in paths[tok]:
            continue
        P = paths[tok]
        live = P["live"]
        what = nw.describe(live, rec["ego_speed"])
        causal_here = []
        for i, o in enumerate(rec["objects"]):
            if f"obj{i}" not in P:
                continue
            d, al, ac = end_move(live, P[f"obj{i}"])
            dc = end_move(live, P[f"ctrl{i}"])[0] if f"ctrl{i}" in P else None
            verdict = judge(d, dc)
            row = {"token": tok, "i": i, "track": o["track"], "name": o["name"], "place": place(o), "x": o["x"],
                   "y": o["y"], "speed": o["speed"], "ego_speed": rec["ego_speed"], "move_m": round(d, 3),
                   "along_m": round(al, 3), "across_m": round(ac, 3), "ctrl_move_m": None if dc is None else round(dc, 3),
                   "verdict": verdict, "how": how(al, ac), "what_live": what["text"],
                   "what_masked": nw.describe(P[f"obj{i}"], rec["ego_speed"])["text"]}
            objs.append(row)
            if verdict == "causal":
                causal_here.append(row)
        sr = {"token": tok, "what": what["text"], "objects": len(rec["objects"]), "causal": len(causal_here),
              "ego_speed": rec["ego_speed"]}
        if "all" in P:
            d, al, ac = end_move(live, P["all"])
            dc = end_move(live, P["allctrl"])[0] if "allctrl" in P else None
            sr.update({"all_move_m": round(d, 3), "all_along_m": round(al, 3),
                       "allctrl_move_m": None if dc is None else round(dc, 3), "all_verdict": judge(d, dc)})
        scene_rows.append(sr)

    judged = [o for o in objs if o["verdict"] != "no control"]
    causal = [o for o in judged if o["verdict"] == "causal"]
    out = {"rule": {"causal_m": CAUSAL_M, "ctrl_ratio": CTRL_RATIO}, "scenes": len(scene_rows),
           "objects": len(objs), "objects_judged": len(judged), "objects_without_control": len(objs) - len(judged)}
    with_obj = [s for s in scene_rows if s["objects"]]
    out["scenes_with_objects"] = len(with_obj)
    out["scenes_with_a_causal_object"] = {"n": sum(1 for s in with_obj if s["causal"]),
                                          "pct_of_scenes_with_objects": pct(sum(1 for s in with_obj if s["causal"]), len(with_obj))}
    allj = [s for s in with_obj if s.get("all_verdict") in ("causal", "not causal")]
    out["all_road_users_masked"] = {"judged": len(allj), "causal": sum(1 for s in allj if s["all_verdict"] == "causal"),
                                    "pct": pct(sum(1 for s in allj if s["all_verdict"] == "causal"), len(allj)),
                                    "median_move_m": round(float(np.median([s["all_move_m"] for s in allj])), 3) if allj else None,
                                    "median_ctrl_move_m": round(float(np.median([s["allctrl_move_m"] for s in allj])), 3) if allj else None}
    by = defaultdict(lambda: [0, 0])
    for o in judged:
        for key in (f"class: {o['name']}", f"place: {o['place']}"):
            by[key][0] += 1
            by[key][1] += o["verdict"] == "causal"
    out["causal_share"] = {k: {"judged": v[0], "causal": v[1], "pct": pct(v[1], v[0])} for k, v in sorted(by.items())}
    out["causal_how"] = dict(Counter(o["how"] for o in causal))
    lead = [o for o in judged if o["place"] == "car ahead (lead)"]
    out["lead"] = {"judged": len(lead), "causal": sum(1 for o in lead if o["verdict"] == "causal"),
                   "pct": pct(sum(1 for o in lead if o["verdict"] == "causal"), len(lead)),
                   "how_when_causal": dict(Counter(o["how"] for o in lead if o["verdict"] == "causal")),
                   "by_lead_state": {}}
    for label, cond in (("stopped (< 0.5 m/s)", lambda o: o["speed"] < 0.5), ("moving", lambda o: o["speed"] >= 0.5)):
        sel = [o for o in lead if cond(o)]
        out["lead"]["by_lead_state"][label] = {"judged": len(sel), "causal": sum(1 for o in sel if o["verdict"] == "causal"),
                                              "pct": pct(sum(1 for o in sel if o["verdict"] == "causal"), len(sel))}
    mv = np.array([o["move_m"] for o in judged]) if judged else np.zeros(1)
    cm = np.array([o["ctrl_move_m"] for o in judged]) if judged else np.zeros(1)
    out["moves_m"] = {"object_median": round(float(np.median(mv)), 3), "object_p90": round(float(np.percentile(mv, 90)), 3),
                      "control_median": round(float(np.median(cm)), 3), "control_p90": round(float(np.percentile(cm, 90)), 3),
                      "control_over_1m_pct": pct(int((cm >= 1.0).sum()), len(cm))}
    out["what_live"] = dict(Counter(s["what"] for s in scene_rows).most_common())
    changes = Counter(f"{o['what_live']} -> {o['what_masked']}" for o in causal if o["what_live"] != o["what_masked"])
    out["what_changes_when_a_causal_object_is_masked"] = dict(changes.most_common(12))
    out["causal_objects_whose_what_stays"] = sum(1 for o in causal if o["what_live"] == o["what_masked"])

    if collisions is not None:
        by_tok = {r["token"]: r for r in objs}
        rows = []
        for row in collisions:
            m = row["model"]
            hits = [h for h in m.get("hits", []) if "token" in h]
            rec = scenes.get(m["token"], {})
            tracks = {o["track"]: i for i, o in enumerate(rec.get("objects", []))}
            for h in hits:
                i = tracks.get(h["token"])
                o = next((x for x in objs if x["token"] == m["token"] and x["i"] == i), None) if i is not None else None
                rows.append({"token": m["token"], "object": h["object"], "time_s": m.get("time_s"),
                             "ego_speed_at_hit": m.get("ego_speed_mps"), "ego_speed_start": m.get("ego_speed_start_mps"),
                             "hit_visible_and_listed": o is not None,
                             "verdict": o["verdict"] if o else "not listed (not visible, out of range or beyond the 8 nearest)",
                             "move_m": o["move_m"] if o else None, "along_m": o["along_m"] if o else None,
                             "ctrl_move_m": o["ctrl_move_m"] if o else None, "place": o["place"] if o else None,
                             "what_live": o["what_live"] if o else None, "what_masked": o["what_masked"] if o else None})
        listed = [r for r in rows if r["hit_visible_and_listed"]]
        out["collisions_094"] = {"scenes": len(collisions), "hits": len(rows), "hits_listed": len(listed),
                                 "verdicts": dict(Counter(r["verdict"] for r in rows)),
                                 "listed_causal_pct": pct(sum(1 for r in listed if r["verdict"] == "causal"),
                                                          sum(1 for r in listed if r["verdict"] != "no control")),
                                 "rows": rows}
    out["objects_table"] = objs
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--collisions", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.scenes, encoding="utf-8") as f:
        scenes = json.load(f)["scenes"]
    with open(a.paths, encoding="utf-8") as f:
        paths = json.load(f)
    coll = None
    if a.collisions:
        with open(a.collisions, encoding="utf-8") as f:
            coll = json.load(f)
    out = summarize(scenes, paths, coll)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("objects_table",) and not (k == "collisions_094")}, indent=1))
    if "collisions_094" in out:
        c = out["collisions_094"]
        print(json.dumps({k: v for k, v in c.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
