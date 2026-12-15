"""R32 (docs/archive/RL_PLAN.md): post-processing of the single model's path, a fixed step after the network (the researcher,
2026-12-02: keep the speed change as post-processing; do not train it into the weights).

The path is 8 waypoints (x forward, y left, metres, ego frame at 0.5-s steps). Four families:
- ``speed f``: the same curve, driven slower. Each waypoint moves to the fraction f of its distance along the path, so
  turns and lane changes follow the same curve but are f of the way through it at each time.
- ``forward f``: only the forward motion shrinks (x * f, y unchanged). A lane change keeps its full sideways move, over a
  shorter forward distance, so it is sharper.
- ``whole f``: the whole path shrinks toward the car (x * f, y * f). Turns and lane changes get only f of their
  sideways motion.
- ``accel k``: keep the speed the car has now and keep every braking; only the planned speed-up beyond the current speed
  is scaled by k along the path (k = 0: never faster than now).

    python pilot_sft/heads/postprocess.py sweep      # every variant on navdev and navdev_all (CPU), then the summary
    python pilot_sft/heads/postprocess.py maneuvers  # straight / lane change / turn: what each variant does to them
    python pilot_sft/heads/postprocess.py pick       # R32's rule on navdev
    python pilot_sft/heads/postprocess.py navtest    # once, for the pick
    python pilot_sft/heads/postprocess.py write-navtest  # every variant's navtest paths, for scoring on Anvil
    python pilot_sft/heads/postprocess.py run-variants --run <run> --weights <w> --variants speed100,speed094
        # another run's navtest paths with chosen variants, in heads/post_1202/runs/<run>_<w>/<variant>/
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SOUP, SOUP_W = "c-r152-l12-18-24-s2-soup", "soup"
DIR = "post_1202"  # in heads/
VARIANTS = ([("speed", f / 100) for f in (100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 82, 80)]
            + [("forward", f / 100) for f in (95, 90, 85, 80)]
            + [("whole", f / 100) for f in (95, 90, 85)]
            + [("accel", k / 100) for k in (75, 50, 25, 0)])
R31_NAVDEV_ALL_COLLISIONS = 27  # R31's pick (85% speed) on navdev_all


def name(kind: str, f: float) -> str:
    return f"{kind}{round(100 * f):03d}"


def _arc(pts):
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return cum


def _at(pts, cum, target):
    """The point at arc length ``target`` along the polyline ``pts`` (clamped to its ends)."""
    j = 1
    while j < len(cum) - 1 and cum[j] < target:
        j += 1
    seg = cum[j] - cum[j - 1]
    u = 0.0 if seg <= 1e-9 else min(max((target - cum[j - 1]) / seg, 0.0), 1.0)
    a, b = pts[j - 1], pts[j]
    return [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]


def speed(wps, f: float):
    if f == 1.0:
        return [list(map(float, p)) for p in wps]
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in wps]
    cum = _arc(pts)
    return [[round(v, 3) for v in _at(pts, cum, f * cum[i])] for i in range(1, len(pts))]


def retime(base, target, slow_only: bool = True):
    """``base``'s path travelled at ``target``'s distance profile: waypoint i is the point of ``base`` at the arc
    length ``target`` has covered by waypoint i (clamped to ``base``'s end), and with ``slow_only`` never beyond the
    arc length ``base`` itself covers by then. The shape stays ``base``'s; only how far along it the car is changes
    (CONTEXT_PLAN section 4: the cue branch's speed-only variant, where the line can only slow the default down)."""
    pb = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in base]
    pt = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in target]
    cb, ct = _arc(pb), _arc(pt)
    out = []
    for i in range(1, len(pb)):
        s = min(ct[i], cb[i]) if slow_only else ct[i]
        out.append([round(v, 3) for v in _at(pb, cb, s)])
    return out


def forward(wps, f: float):
    return [[round(float(p[0]) * f, 3), round(float(p[1]), 3)] for p in wps]


def whole(wps, f: float):
    return [[round(float(p[0]) * f, 3), round(float(p[1]) * f, 3)] for p in wps]


def accel(wps, k: float, v0: float, dt_s: float = 0.5):
    """Distance along the path at time t: s(t) if the plan is not faster than the current speed v0 there, otherwise
    v0 t + k (s(t) - v0 t). Braking and slow plans are unchanged; the result never goes backwards along the path."""
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in wps]
    cum = _arc(pts)
    out, last = [], 0.0
    for i in range(1, len(pts)):
        s, s0 = cum[i], v0 * dt_s * i
        target = s if s <= s0 else s0 + k * (s - s0)
        target = max(target, last)
        last = target
        out.append([round(v, 3) for v in _at(pts, cum, target)])
    return out


def accel_steps(wps, k: float, v0: float, dt_s: float = 0.5):
    """Per step: the plan's speed v over each 0.5-s step is kept where v <= v0 and becomes v0 + k (v - v0) above it,
    along the same path. Unlike ``accel`` (distance-based), a plan that starts slower than v0 and then speeds up never
    catches up faster than v0 (2026-12-02 check: ``accel`` with k = 0 had a step faster than v0 in 3,013 of 12,146
    navtest scenes, by up to 0.93 m per step)."""
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in wps]
    cum = _arc(pts)
    out, s = [], 0.0
    for i in range(1, len(pts)):
        v = (cum[i] - cum[i - 1]) / dt_s
        s += (v if v <= v0 else v0 + k * (v - v0)) * dt_s
        out.append([round(c, 3) for c in _at(pts, cum, s)])
    return out


def apply(kind: str, f: float, wps, v0: Optional[float] = None):
    if kind == "accelv":
        return accel_steps(wps, f, v0 if v0 is not None else 0.0)
    if kind == "speed":
        return speed(wps, f)
    if kind == "forward":
        return forward(wps, f)
    if kind == "whole":
        return whole(wps, f)
    if kind == "accel":
        return accel(wps, f, v0 if v0 is not None else 0.0)
    raise ValueError(kind)


def maneuver(wps) -> str:
    """straight / lane change / turn, from the model's own path: the heading change over the last segment and the
    sideways offset at 4 s."""
    (x7, y7), (x8, y8) = wps[-2], wps[-1]
    heading = math.degrees(math.atan2(y8 - y7, x8 - x7)) if math.hypot(x8 - x7, y8 - y7) > 0.05 else 0.0
    if abs(heading) >= 30:
        return "turn"
    if abs(y8) >= 1.5:
        return "lane change or curve"
    return "straight"


# ---------------------------------------------------------------- desktop part (driver, NAVSIM scores)

def _paths(split_cache: str, heads: str):
    src = os.path.join(heads, SOUP, f"{'navtest' if split_cache == 'navtest' else 'navdev'}_{SOUP_W}", "steps2", "single",
                       "shard_000_of_001.jsonl")
    with open(src, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _speeds(cache_split: str) -> Dict[str, float]:
    """token -> current speed (m/s), the first ego entry the pilot saw (features.parse_ego)."""
    import driver
    out = {}
    with open(os.path.join(driver.P["cache"], cache_split, "meta.jsonl"), encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            out[m["id"].rsplit("/", 1)[-1]] = float(m["ego"][0])
    return out


def write_variant(kind: str, f: float, rows, v0: Dict[str, float], folder: str) -> str:
    out = os.path.join(folder, "shard_000_of_001.jsonl")
    if not os.path.exists(out):
        os.makedirs(folder, exist_ok=True)
        with open(out + ".part", "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps({"token": r["token"], "waypoints": apply(kind, f, r["waypoints"], v0.get(r["token"]))}) + "\n")
        os.replace(out + ".part", out)
    return folder


def _measure(folder: str, split: str) -> dict:
    import driver
    import single_pick as sp
    exp = f"{driver.score_name(folder)}_{split}_v1"
    if sp.scores_table(exp) is None:
        driver.SCORER(folder, split, exp, 8)
    t = sp.scores_table(exp)
    s = t["score"].astype(float)
    nc, dac = t["no_at_fault_collisions"].astype(float), t["drivable_area_compliance"].astype(float)
    return {"scenes": int(len(t)), "pdms": round(100 * float(s.mean()), 2), "collision_scenes": int((nc == 0).sum()),
            "off_road_scenes": int((dac == 0).sum()), "progress": round(100 * float(t["ego_progress"].astype(float).mean()), 2),
            "ttc": round(100 * float(t["time_to_collision_within_bound"].astype(float).mean()), 2)}


def sweep() -> dict:
    import driver
    heads = driver.P["heads"]
    rows, v0 = _paths("dev", heads), _speeds("dev")
    res = {}
    for kind, f in VARIANTS:
        n = name(kind, f)
        r = {}
        for split in ("navdev", "navdev_all"):
            folder = write_variant(kind, f, rows, v0, os.path.join(heads, DIR, f"{split}_{n}", "steps2", "single"))
            r[split] = _measure(folder, split)
        res[n] = r
        driver.write_json(os.path.join(heads, DIR, "sweep.json"), res)
        print(n, json.dumps(r), flush=True)
    return res


def maneuvers() -> dict:
    """Per maneuver group of navdev_all (from the unchanged path): scenes, and per variant the mean change in score,
    progress, off-road and collision scenes against the unchanged path; plus how far each variant gets sideways."""
    import driver
    import single_pick as sp
    heads = driver.P["heads"]
    rows = {r["token"]: r["waypoints"] for r in _paths("dev", heads)}
    tabs = {}
    for kind, f in VARIANTS:
        n = name(kind, f)
        folder = os.path.join(heads, DIR, f"navdev_all_{n}", "steps2", "single")
        t = sp.scores_table(f"{driver.score_name(folder)}_navdev_all_v1")
        if t is not None:
            tabs[n] = t
    base = tabs[name("speed", 1.0)]
    groups: Dict[str, List[str]] = {}
    for tok in base.index:
        if tok in rows:
            groups.setdefault(maneuver(rows[tok]), []).append(tok)
    out = {g: {"scenes": len(ts)} for g, ts in groups.items()}
    v0 = _speeds("dev")
    for n, t in tabs.items():
        kind, f = n.rstrip("0123456789"), int(n[-3:]) / 100
        for g, ts in groups.items():
            d = t.loc[ts]
            b = base.loc[ts]
            side = [abs(apply(kind, f, rows[x], v0.get(x))[-1][1]) / max(abs(rows[x][-1][1]), 1e-6) for x in ts
                    if abs(rows[x][-1][1]) >= 1.0]
            out[g][n] = {"pdms": round(100 * float(d["score"].astype(float).mean() - b["score"].astype(float).mean()), 2),
                         "progress": round(100 * float(d["ego_progress"].astype(float).mean() - b["ego_progress"].astype(float).mean()), 2),
                         "off_road_scenes": int((d["drivable_area_compliance"].astype(float) == 0).sum()
                                                - (b["drivable_area_compliance"].astype(float) == 0).sum()),
                         "collision_scenes": int((d["no_at_fault_collisions"].astype(float) == 0).sum()
                                                 - (b["no_at_fault_collisions"].astype(float) == 0).sum()),
                         "sideways_reached_at_4s": round(sum(side) / len(side), 3) if side else None}
    driver.write_json(os.path.join(heads, DIR, "maneuvers.json"), out)
    print(json.dumps(out))
    return out


def parse(n: str):
    """'speed094' -> ('speed', 0.94)."""
    return n.rstrip("0123456789"), int(n[-3:]) / 100


def run_variants(run: str, weights: str, variants: List[str]) -> str:
    """A run's navtest paths (``predict_head.py --split navtest``) with each variant, for the NAVSIM test."""
    import driver
    heads = driver.P["heads"]
    src = os.path.join(heads, run, f"navtest_{weights}", "steps2", "single", "shard_000_of_001.jsonl")
    with open(src, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    v0 = _speeds("navtest")
    out = os.path.join(heads, DIR, "runs", f"{run}_{weights}")
    for n in variants:
        kind, f_ = parse(n)
        write_variant(kind, f_, rows, v0, os.path.join(out, n))
    return out


def choose(res: dict) -> str:
    """R32: among the variants with at most R31's navdev_all collision scenes, the highest navdev PDMS; within 0.20 of
    it, the fewest navdev_all collision scenes, then the smaller change (the higher factor)."""
    ok = {n: r for n, r in res.items() if r["navdev_all"]["collision_scenes"] <= R31_NAVDEV_ALL_COLLISIONS}
    top = max(r["navdev"]["pdms"] for r in ok.values())
    tied = [n for n, r in ok.items() if r["navdev"]["pdms"] >= top - 0.20]
    return min(tied, key=lambda n: (ok[n]["navdev_all"]["collision_scenes"], -int(n[-3:])))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("sweep", "maneuvers", "pick", "navtest", "write-navtest", "run-variants"))
    p.add_argument("--run")
    p.add_argument("--weights", default="avg_3000_5000")
    p.add_argument("--variants", default="speed100,speed094,speed090")
    a = p.parse_args()
    import driver
    heads = driver.P["heads"]
    if a.cmd == "sweep":
        sweep()
    elif a.cmd == "maneuvers":
        maneuvers()
    elif a.cmd == "run-variants":
        print(run_variants(a.run, a.weights, a.variants.split(",")))
    elif a.cmd == "write-navtest":  # the researcher, 2026-12-02: score every variant on navtest (Anvil)
        import shutil
        rows, v0 = _paths("navtest", heads), _speeds("navtest")
        for kind, f in VARIANTS:
            write_variant(kind, f, rows, v0, os.path.join(heads, DIR, "navtest_all", name(kind, f)))
        shutil.copy(os.path.join(os.path.dirname(driver.P["cache"]), "drives_navtest.json"),
                    os.path.join(heads, DIR, "navtest_all", "drives_navtest.json"))
        print(f"{len(VARIANTS)} variants written to {os.path.join(heads, DIR, 'navtest_all')}")
    elif a.cmd == "pick":
        out = os.path.join(heads, "choices", "r32_postprocess_pick.json")
        if os.path.exists(out):
            raise SystemExit(f"R32 already picked: {out}")
        res = driver.read_json(os.path.join(heads, DIR, "sweep.json"))
        if len(res) != len(VARIANTS):
            raise SystemExit(f"the sweep has {len(res)} of {len(VARIANTS)} variants")
        pick = choose(res)
        driver.write_json(out, {"rule": "docs/archive/RL_PLAN.md R32", "pick": pick, "sweep": res,
                                "decided": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
        print(json.dumps({"pick": pick, **res[pick]}))
    else:
        import single_pick as sp
        out = os.path.join(heads, "choices", "r32_postprocess_pick.json")
        ch = driver.read_json(out)
        if "navtest" in ch:
            raise SystemExit(f"R32's pick already scored on navtest: {ch['navtest']}")
        n = ch["pick"]
        kind, f = n.rstrip("0123456789"), int(n[-3:]) / 100
        folder = write_variant(kind, f, _paths("navtest", heads), _speeds("navtest"),
                               os.path.join(heads, DIR, f"navtest_{n}", "steps2", "single"))
        v = driver.score(folder, "navtest")
        t = sp.scores_table(f"{driver.score_name(folder)}_navtest_v1")
        drives = driver.read_json(os.path.join(os.path.dirname(driver.P["cache"]), "drives_navtest.json"))
        ref_exp = f"heads-{SOUP}-navtest_soup-steps2-single_navtest_v1"
        ref, rt = driver.load_scores(ref_exp), sp.scores_table(ref_exp)
        mine = (t["no_at_fault_collisions"].astype(float) == 0).astype(float)
        theirs = (rt["no_at_fault_collisions"].astype(float) == 0).astype(float)
        ch["navtest"] = {"pdms": round(100 * float(v.mean()), 2), "collision_pct": round(100 * float(mine.mean()), 2),
                         "collision_scenes": int(mine.sum()), "progress": round(100 * float(t["ego_progress"].astype(float).mean()), 2)}
        ch["navtest_interval"] = driver.drive_interval(100 * v.sort_index().values, [drives[k] for k in v.sort_index().index])
        ch["navtest_minus_single_model"] = {"pdms": sp.paired(v, ref, drives), "collision_pp": sp.paired(mine, theirs, drives)}
        ch["navtest_scored"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
        driver.write_json(out, ch)
        print(json.dumps({k: ch[k] for k in ("navtest", "navtest_interval", "navtest_minus_single_model")}))


if __name__ == "__main__":
    main()
