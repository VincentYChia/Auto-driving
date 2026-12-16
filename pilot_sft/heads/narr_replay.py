"""docs/archive/NARRATION_PLAN.md N3: one narration line per re-plan of the 20 s replay (numpy only).

    python pilot_sft/heads/narr_replay.py --drives <replay export>/drives.json --paths <the default's replay paths> \\
        --scenes <replay_scenes.json> --masks <replay masks paths.json> --n1 <n1_summary.json> --out <narration.json>

For each re-plan: the executed plan is the default's path at the 94% step with the car-ahead guard (``lead_guard``);
*what* is read off it (``narr_what``); *why* is the guard's own action when it capped the plan, else the road user whose
mask moves the network's plan most by N1's rule (its control, or the size-matched controls of N1 when it has none),
with the measured effect as evidence, else "following the road". Writes {token: line}.

``--leads`` (CONTEXT_PLAN iteration 14): the guard is fed by the lidar tracker's obstacle at each re-plan
(``lidar_lead.py track`` on the replay frames) instead of the recordings, and its line names what the tracker saw.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lead_guard as lg  # noqa: E402
import narr_eval as ne  # noqa: E402
import narr_what as nw  # noqa: E402
import postprocess as pp  # noqa: E402

WORD = {"vehicle": "car", "pedestrian": "pedestrian", "bicycle": "bike"}


def noun(o: dict) -> str:
    if o["name"] in ("traffic light", "stop sign"):  # N15
        return f"the {o['name']}"
    w = WORD.get(o["name"], o["name"])
    if o["lead"]:
        return "the car ahead"
    if o["x"] > 0 and abs(o["y"]) < ne.LANE_Y:
        return f"the {w} ahead in our lane"
    return f"the {w} on the {'left' if o['y'] > 0 else 'right'}"


def why_from_masks(rec: dict, P: dict, bands) -> str:
    edges, p90 = bands
    live = P.get("live")
    if live is None or not rec.get("objects"):
        return "following the road"
    best = None
    for i, o in enumerate(rec["objects"]):
        if f"obj{i}" not in P:
            continue
        d, al, ac = ne.end_move(live, P[f"obj{i}"])
        if f"ctrl{i}" in P:
            ok = ne.judge(d, ne.end_move(live, P[f"ctrl{i}"])[0]) == "causal"
        else:
            area = (o["rect"][2] - o["rect"][0]) * (o["rect"][3] - o["rect"][1])
            ok = d >= max(ne.CAUSAL_M, p90[int(np.searchsorted(edges, area, side="right"))])
        if ok and (best is None or d > best[0]):
            best = (d, al, ac, o)
    if best is None:
        return "following the road (no single road user changes the plan)"
    d, al, ac, o = best
    how = ne.how(al, ac)
    if how == "held back":
        return f"holding back for {noun(o)}: without it the plan would go {al:.1f} m farther"
    if how == "drew forward":
        return f"following {noun(o)}: without it the plan would go {-al:.1f} m less far"
    return f"steering around {noun(o)}: without it the plan would move {abs(ac):.1f} m sideways"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--drives", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--scenes", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--n1", required=True, help="N1's summary (its size bands for road users without a control)")
    p.add_argument("--leads", default=None, help="the lidar tracker's leads for the replay frames (leads_lidar.json)")
    p.add_argument("--speed", type=float, default=0.94)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    drives = json.load(open(a.drives, encoding="utf-8"))["drives"]
    raw = {r["token"]: r["waypoints"] for r in map(json.loads, open(os.path.join(a.paths, "shard_000_of_001.jsonl"), encoding="utf-8"))}
    scenes = json.load(open(a.scenes, encoding="utf-8"))["scenes"]
    masks = json.load(open(a.masks, encoding="utf-8"))
    n1 = json.load(open(a.n1, encoding="utf-8"))
    bands = (np.array(n1["size_band_edges_px"], dtype=float), [n1["control_p90_by_band_m"][str(b)] for b in range(ne.SIZE_BANDS)])
    lidar = json.load(open(a.leads, encoding="utf-8"))["scenes"] if a.leads else None
    out, kinds = {}, {"guard": 0, "road user": 0, "road": 0, "no mask data": 0}
    for d in drives:
        for j, rp in enumerate(d["replans"]):
            tok = rp["token"]
            if tok not in raw:
                continue
            wp = pp.speed(raw[tok], a.speed)
            veh = lidar.get(tok, []) if lidar is not None else lg.replay_vehicles(d, j)
            g, info = lg.guard(wp, veh, a.tau)
            what = nw.describe(g, rp["speed"])["text"]
            if info and info["capped"]:
                lead = lg.lead_of([[0.0, 0.0]] + [list(map(float, q)) for q in wp], pp._arc([[0.0, 0.0]] + [list(map(float, q)) for q in wp]), veh)
                state = "stopped" if info["lead_speed"] < 0.5 else (
                    "braking" if lead and lead[3] is not None and lead[3] < -1.0 else f"at {info['lead_speed']:.0f} m/s")
                if lidar is not None:
                    why = (f"holding back for the obstacle on our path ({state}, its rear {info['lead_s'] - lead[1] / 2.0:.0f} m "
                           f"along our path in the lidar): the guard capped the plan")
                else:
                    why = f"holding back for the car ahead ({state}, {info['lead_s']:.0f} m along our path): the guard capped the plan"
                kinds["guard"] += 1
            elif tok in scenes and tok in masks:
                why = why_from_masks(scenes[tok], masks[tok], bands)
                kinds["road" if why.startswith("following the road") else "road user"] += 1
            else:
                why = "not checked (no masking data for this frame)"
                kinds["no mask data"] += 1
            out[tok] = f"{what[0].upper()}{what[1:]}. {why[0].upper()}{why[1:]}."
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"lines": len(out), **kinds}))


if __name__ == "__main__":
    main()
