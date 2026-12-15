"""docs/archive/NARRATION_PLAN.md N1: which road users the default system reacts to (numpy only; runs anywhere).

    python pilot_sft/heads/narr_eval.py --scenes n1_scenes.json --paths n1/paths.json \\
        --collisions n1_collisions_094.json --out n1_summary.json

The plan change of a mask is the move of the 4-s waypoint against the live unchanged run, split along and across the
live path's final direction (along > 0: without the object the plan goes farther, so the object held the driver
back). **Registered rule** (NARRATION_PLAN N1, fixed before any result): a road user is causal when its mask moves the
4-s waypoint by at least ``CAUSAL_M`` and by at least ``CTRL_RATIO`` times its own control's move; without a control
it is not judged. **Amendment, after the first results (post hoc, labelled):** a quarter of the road users have no free
same-size place for a control on their rows, most often the large car ahead, so ``verdict_amended`` judges those
against the controls of similar size instead: causal when the move is at least ``CAUSAL_M`` and at least the 90th
percentile of the moves of controls in the same size band (``SIZE_BANDS`` quantiles of mask area).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narr_what as nw  # noqa: E402

CAUSAL_M, CTRL_RATIO = 1.0, 2.0
LANE_Y = 1.8
SIZE_BANDS = 5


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


def area(rect) -> int:
    return int((rect[2] - rect[0]) * (rect[3] - rect[1]))


def pct(a, b) -> float:
    return round(100.0 * a / b, 1) if b else 0.0


def size_bands(objs: list):
    """Quantile edges of mask area among controlled objects, and the 90th percentile of control moves per band."""
    ctl = [o for o in objs if o["ctrl_move_m"] is not None]
    edges = np.quantile([o["area_px"] for o in ctl], np.linspace(0, 1, SIZE_BANDS + 1)[1:-1]) if ctl else np.array([])
    band = lambda a: int(np.searchsorted(edges, a, side="right"))
    p90 = {}
    for b in range(SIZE_BANDS):
        m = [o["ctrl_move_m"] for o in ctl if band(o["area_px"]) == b]
        p90[b] = float(np.percentile(m, 90)) if m else float("inf")
    return edges, band, p90


def stats(objs: list, scene_rows: list, key: str) -> dict:
    judged = [o for o in objs if o[key] != "no control"]
    causal = [o for o in judged if o[key] == "causal"]
    causal_tokens = {o["token"] for o in causal}
    with_obj = [s for s in scene_rows if s["objects"]]
    out = {"objects_judged": len(judged), "objects_causal": len(causal),
           "scenes_with_a_causal_object": {"n": sum(1 for s in with_obj if s["token"] in causal_tokens),
                                           "pct_of_scenes_with_objects": pct(sum(1 for s in with_obj if s["token"] in causal_tokens), len(with_obj))}}
    by = {}
    for o in judged:
        for k in (f"class: {o['name']}", f"place: {o['place']}"):
            j, c = by.get(k, (0, 0))
            by[k] = (j + 1, c + (o[key] == "causal"))
    out["causal_share"] = {k: {"judged": j, "causal": c, "pct": pct(c, j)} for k, (j, c) in sorted(by.items())}
    out["causal_how"] = dict(Counter(o["how"] for o in causal))
    lead = [o for o in judged if o["place"] == "car ahead (lead)"]
    out["lead"] = {"judged": len(lead), "causal": sum(1 for o in lead if o[key] == "causal"),
                   "pct": pct(sum(1 for o in lead if o[key] == "causal"), len(lead)),
                   "how_when_causal": dict(Counter(o["how"] for o in lead if o[key] == "causal"))}
    for label, cond in (("lead stopped (< 0.5 m/s)", lambda o: o["speed"] is not None and o["speed"] < 0.5),
                        ("lead moving", lambda o: o["speed"] is not None and o["speed"] >= 0.5)):
        sel = [o for o in lead if cond(o)]
        out["lead"][label] = {"judged": len(sel), "causal": sum(1 for o in sel if o[key] == "causal"),
                              "pct": pct(sum(1 for o in sel if o[key] == "causal"), len(sel))}
    changes = Counter(f"{o['what_live']} -> {o['what_masked']}" for o in causal if o["what_live"] != o["what_masked"])
    out["what_changes_when_a_causal_object_is_masked"] = dict(changes.most_common(10))
    out["causal_objects_whose_what_stays"] = sum(1 for o in causal if o["what_live"] == o["what_masked"])
    return out


def bands_of(scenes: dict, paths: dict) -> dict:
    """NARRATION_PLAN N7: a run's size bands (area edges and the controls' 90th-percentile move per band), to fix them."""
    objs = summarize(scenes, paths)["objects_table"]
    edges, _, p90 = size_bands(objs)
    return {"edges": [float(e) for e in edges], "p90": {str(k): float(v) for k, v in p90.items()}}


def fixed_bands(b: dict):
    edges = np.asarray(b["edges"], dtype=float)
    return edges, (lambda a: int(np.searchsorted(edges, a, side="right"))), {int(k): float(v) for k, v in b["p90"].items()}


def summarize(scenes: dict, paths: dict, collisions=None, bands=None) -> dict:
    """``bands`` (N7): fixed size bands (``bands_of`` of another run) for the no-control fallback, else this run's."""
    objs, scene_rows = [], []
    for tok, rec in scenes.items():
        if tok not in paths or "live" not in paths[tok]:
            continue
        P = paths[tok]
        live = P["live"]
        what = nw.describe(live, rec["ego_speed"])
        for i, o in enumerate(rec["objects"]):
            if f"obj{i}" not in P:
                continue
            d, al, ac = end_move(live, P[f"obj{i}"])
            dc = end_move(live, P[f"ctrl{i}"])[0] if f"ctrl{i}" in P else None
            objs.append({"token": tok, "i": i, "track": o["track"], "name": o["name"], "place": place(o), "x": o["x"],
                         "y": o["y"], "speed": o["speed"], "ego_speed": rec["ego_speed"], "area_px": area(o["rect"]),
                         "move_m": round(d, 3), "along_m": round(al, 3), "across_m": round(ac, 3),
                         "ctrl_move_m": None if dc is None else round(dc, 3), "verdict": judge(d, dc),
                         "how": how(al, ac), "what_live": what["text"],
                         "what_masked": nw.describe(P[f"obj{i}"], rec["ego_speed"])["text"]})
        sr = {"token": tok, "what": what["text"], "objects": len(rec["objects"]), "ego_speed": rec["ego_speed"]}
        if "all" in P:
            d, al, ac = end_move(live, P["all"])
            dc = end_move(live, P["allctrl"])[0] if "allctrl" in P else None
            sr.update({"all_move_m": round(d, 3), "all_along_m": round(al, 3),
                       "allctrl_move_m": None if dc is None else round(dc, 3), "all_verdict": judge(d, dc)})
        scene_rows.append(sr)
    edges, band, p90 = size_bands(objs) if bands is None else fixed_bands(bands)
    for o in objs:
        if o["verdict"] != "no control":
            o["verdict_amended"] = o["verdict"]
        else:
            thr = max(CAUSAL_M, p90[band(o["area_px"])])
            o["verdict_amended"] = "causal" if o["move_m"] >= thr else "not causal"
            o["fallback_threshold_m"] = round(thr, 3)

    allj = [s for s in scene_rows if s.get("all_verdict") in ("causal", "not causal")]
    ctl = np.array([o["ctrl_move_m"] for o in objs if o["ctrl_move_m"] is not None])
    mv = np.array([o["move_m"] for o in objs])
    out = {"rule": {"causal_m": CAUSAL_M, "ctrl_ratio": CTRL_RATIO, "size_bands": SIZE_BANDS},
           "scenes": len(scene_rows), "scenes_with_objects": sum(1 for s in scene_rows if s["objects"]),
           "objects": len(objs), "objects_without_control": sum(1 for o in objs if o["ctrl_move_m"] is None),
           "objects_without_control_by_place": dict(Counter(o["place"] for o in objs if o["ctrl_move_m"] is None)),
           "size_band_edges_px": [round(float(e)) for e in edges],
           "control_p90_by_band_m": {b: round(v, 3) for b, v in p90.items()},
           "moves_m": {"object_median": round(float(np.median(mv)), 3), "object_p90": round(float(np.percentile(mv, 90)), 3),
                       "control_median": round(float(np.median(ctl)), 3), "control_p90": round(float(np.percentile(ctl, 90)), 3),
                       "controls_over_1m_pct": pct(int((ctl >= 1.0).sum()), len(ctl))},
           "all_road_users_masked": {"judged": len(allj), "causal": sum(1 for s in allj if s["all_verdict"] == "causal"),
                                     "pct": pct(sum(1 for s in allj if s["all_verdict"] == "causal"), len(allj)),
                                     "median_move_m": round(float(np.median([s["all_move_m"] for s in allj])), 3) if allj else None,
                                     "median_ctrl_move_m": round(float(np.median([s["allctrl_move_m"] for s in allj])), 3) if allj else None},
           "registered": stats(objs, scene_rows, "verdict"),
           "amended": stats(objs, scene_rows, "verdict_amended"),
           "what_live": dict(Counter(s["what"] for s in scene_rows).most_common())}

    if collisions is not None:
        rows = []
        for row in collisions:
            m = row["model"]
            rec = scenes.get(m["token"], {})
            users = {u["track"]: u for u in rec.get("users", [])}
            for h in [h for h in m.get("hits", []) if "token" in h]:
                o = next((x for x in objs if x["token"] == m["token"] and x["track"] == h["token"]), None)
                u = users.get(h["token"])
                if o is not None:
                    why_not = None
                elif u is None:
                    why_not = "not in the recordings at t = 0 (appears later)"
                elif not u["in_camera"]:
                    why_not = "outside the front camera at t = 0"
                elif not u["in_range"]:
                    why_not = "outside -5 to 60 m"
                else:
                    why_not = "beyond the 8 nearest"
                rows.append({"token": m["token"], "object": h["object"], "time_s": round(float(m.get("time_s", 0)), 1),
                             "ego_speed_start": m.get("ego_speed_start_mps"), "ego_speed_at_hit": m.get("ego_speed_mps"),
                             "masked": o is not None, "why_not_masked": why_not,
                             "hit_at_t0": None if u is None else {"x": u["x"], "y": u["y"], "speed": u["speed"]},
                             "verdict": o["verdict"] if o else None, "verdict_amended": o["verdict_amended"] if o else None,
                             "move_m": o["move_m"] if o else None, "along_m": o["along_m"] if o else None,
                             "ctrl_move_m": o["ctrl_move_m"] if o else None, "place": o["place"] if o else None,
                             "what_live": o["what_live"] if o else None, "what_masked": o["what_masked"] if o else None})
        masked = [r for r in rows if r["masked"]]
        reaction = Counter()
        for r in masked:
            if r["move_m"] < CAUSAL_M:
                reaction["little effect (< 1 m)"] += 1
            elif r["along_m"] > 0:
                reaction["held back (>= 1 m)"] += 1
            else:
                reaction["drew forward (>= 1 m)"] += 1
        out["collisions_094"] = {"scenes": len(collisions), "hits": len(rows), "hits_masked": len(masked),
                                 "why_not_masked": dict(Counter(r["why_not_masked"] for r in rows if not r["masked"])),
                                 "verdicts_registered": dict(Counter(r["verdict"] for r in masked)),
                                 "verdicts_amended": dict(Counter(r["verdict_amended"] for r in masked)),
                                 "reaction_to_the_hit_object": dict(reaction), "rows": rows}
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
    show = {k: v for k, v in out.items() if k not in ("objects_table", "collisions_094", "what_live")}
    print(json.dumps(show, indent=1))
    if "collisions_094" in out:
        print(json.dumps({k: v for k, v in out["collisions_094"].items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
