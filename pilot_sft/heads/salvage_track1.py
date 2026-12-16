"""Salvage plan, track 1 (2026-11-30): cut seed and checkpoint noise in flow matching without new training.

    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/salvage_track1.py    (on the desktop; CPU only, beside a GPU job)

Candidates, fixed before any of them is scored:
- weight averages of late RL saves (``avg_<a>_<b>.pt`` in the run's folder): C6 seed 2 over saves 9,000-15,000 and
  13,000-15,000; C6 seeds 0 and 1 over 3,000-5,000;
- a path ensemble: the per-scene mean of the waypoints of C6 seeds 0, 1 and 2 at their chosen saves.
Each is predicted and scored on navdev (single path at the generator's 2 steps). A weight average is compared with
the mean navdev score of the saves it averages (what a randomly chosen save would give) and with the best of them
(the spike R11 picks). Prints JSON; writes nothing to navtest.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402

H = driver.P["heads"]
CACHE = os.path.expanduser("~/navsim_workspace/head_cache/h1_l12-18-24")
PY = sys.executable
STEPS = 2  # C's chosen generation steps (C_tuned.json)
C6 = {0: ("c-r152-l12-18-24-rlfull6", 4500), 1: ("c-r152-l12-18-24-s1-rlfull6", 4500),
      2: ("c-r152-l12-18-24-s2-rlfull6", 13500)}
AVERAGES = [(2, 9000, 15000), (2, 13000, 15000), (0, 3000, 5000), (1, 3000, 5000)]


def average(run, lo, hi):
    name = f"avg_{lo}_{hi}"
    path = os.path.join(H, run, f"{name}.pt")
    ups = list(range(lo, hi + 1, 500))
    if not os.path.exists(path):
        ws = [torch.load(os.path.join(H, run, f"rl_{u}.pt"), map_location="cpu", weights_only=False) for u in ups]
        sd = {}
        for k, v in ws[0]["model"].items():
            if torch.is_floating_point(v):
                sd[k] = (sum(w["model"][k].double() for w in ws) / len(ws)).to(v.dtype)
            else:
                sd[k] = ws[-1]["model"][k]
        torch.save({**ws[0], "model": sd, "epoch": name}, path + ".part")
        os.replace(path + ".part", path)
    return name, ups


def predict(run, weights):
    out = os.path.join(H, run, f"navdev_{weights}")
    if not os.path.exists(os.path.join(out, "timing.json")):
        subprocess.run([PY, "pilot_sft/heads/predict_head.py", "--run", os.path.join(H, run), "--weights", weights,
                        "--split", "navdev", "--cache", os.path.join(CACHE, "dev"), "--steps", str(STEPS), "--k", "0"],
                       check=True, stdout=subprocess.DEVNULL)
    return os.path.join(out, f"steps{STEPS}", "single")


def mean_score(folder):
    s = driver.score(folder, "navdev")
    return None if s is None else round(100 * float(s.mean()), 2)


def read_paths(folder):
    rows = {}
    with open(os.path.join(folder, "shard_000_of_001.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["token"]] = np.array(r["waypoints"], dtype=float)
    return rows


out = {"averages": {}, "ensemble": {}}
for seed, lo, hi in AVERAGES:
    run = C6[seed][0]
    name, ups = average(run, lo, hi)
    folder = predict(run, name)
    saves = [mean_score(os.path.join(H, run, f"navdev_rl_{u}", f"steps{STEPS}", "single")) for u in ups]
    saves = [x for x in saves if x is not None]
    out["averages"][f"C6 seed {seed} {name}"] = {
        "navdev": mean_score(folder), "mean_of_its_saves": round(float(np.mean(saves)), 2),
        "best_of_its_saves": max(saves), "saves": len(saves)}
    print(json.dumps({k: v for k, v in out["averages"].items() if k.endswith(name) and f"seed {seed}" in k}), flush=True)

members = {seed: read_paths(os.path.join(H, run, f"navdev_rl_{u}", f"steps{STEPS}", "single")) for seed, (run, u) in C6.items()}
toks = sorted(set.intersection(*[set(m) for m in members.values()]))
ens = os.path.join(H, "ensembles", "c6_seeds_mean", "navdev", f"steps{STEPS}", "single")
os.makedirs(ens, exist_ok=True)
with open(os.path.join(ens, "shard_000_of_001.jsonl"), "w", encoding="utf-8") as f:
    for t in toks:
        w = np.mean([members[s][t] for s in members], axis=0)
        f.write(json.dumps({"token": t, "waypoints": np.round(w, 3).tolist()}) + "\n")
out["ensemble"]["c6 seeds 0-2, mean waypoints"] = {
    "navdev": mean_score(ens), "members_navdev": {s: mean_score(os.path.join(H, run, f"navdev_rl_{u}", f"steps{STEPS}", "single"))
                                                   for s, (run, u) in C6.items()}}
print(json.dumps(out))
