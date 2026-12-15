"""Independent check of R32's 30 navtest path files on Anvil against the unchanged paths (speed100), every scene.

- speed f: each waypoint lies on the original path, at f times the original waypoint's distance along it.
- forward f: x multiplied by f, y kept exactly.
- whole f: x and y multiplied by f.
- accel k: never farther along than the original; accel000: no step faster than the current speed (+ rounding).
Files store 3 decimals, so the tolerance is 2.5 mm per coordinate.
"""
import json
import math
import os

import numpy as np

E = os.path.expandvars("$SCRATCH/navsim_workspace/exp")
D = os.path.join(E, "heads", "post_1202", "navtest_all")
TOL = 2.5e-3


def read(v):
    out = {}
    for line in open(os.path.join(D, v, "shard_000_of_001.jsonl")):
        if line.strip():
            r = json.loads(line)
            out[r["token"]] = np.array(r["waypoints"], dtype=float)
    return out


def cum(w):
    p = np.vstack([[0.0, 0.0], w])
    return p, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def at(p, s, x):
    """The point at distance x along the polyline p (cumulative s)."""
    x = min(max(x, 0.0), s[-1])
    j = int(np.searchsorted(s, x, side="right")) - 1
    j = min(j, len(s) - 2)
    seg = s[j + 1] - s[j]
    t = 0.0 if seg <= 0 else (x - s[j]) / seg
    return p[j] + t * (p[j + 1] - p[j])


base = read("speed100")
v0 = {d["id"]: math.hypot(*d["navsim"]["ego_velocity"]) for d in json.load(open(os.path.join(E, "mvlad", "navtest_inputs.json")))}
variants = sorted(v for v in os.listdir(D) if os.path.isdir(os.path.join(D, v)))
print(len(variants), "variants;", len(base), "scenes in speed100")
for v in variants:
    w = read(v)
    kind, f = v[:-3], int(v[-3:]) / 100.0
    bad, worst, n = 0, 0.0, 0
    for t, q in w.items():
        o = base[t]
        n += 1
        if kind == "speed":
            p, s = cum(o)
            want = np.array([at(p, s, f * si) for si in s[1:]])
        elif kind == "forward":
            want = np.column_stack([f * o[:, 0], o[:, 1]])
        elif kind == "whole":
            want = f * o
        else:  # accel: only bounds
            _, sq = cum(q)
            _, so = cum(o)
            err = max(0.0, float(np.max(sq[1:] - so[1:])))
            if f == 0.0:
                steps = np.diff(sq)
                err = max(err, float(np.max(steps - v0[t] * 0.5)))
            worst = max(worst, err)
            bad += err > 0.02
            continue
        err = float(np.max(np.abs(q - want)))
        worst = max(worst, err)
        bad += err > TOL
    print(f"{v:10s} scenes {n:6d}  off by more than tolerance: {bad:5d}  worst {worst:.4f} m")
