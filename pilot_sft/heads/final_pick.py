"""R22 (docs/archive/HEADS_PLAN.md): the final pick among C6's weight averages and its 3-seed path ensemble, on navdev; then
navtest once for the pick.

    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/final_pick.py status    # every candidate's navdev (CPU); no choice
    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/final_pick.py pick      # R22's rule, once: choices/r22_final_pick.json
    python pilot_sft/heads/final_pick.py navtest                         # the pick's navtest paths and score, once

**Candidates** (R22): every C6 RL run trained to its planned end contributes its weight average over the last 5
saves (the last 2,000 updates). The runs are each seed's plain RL6 run, R21's confirmation runs (``<seed run>-conf``)
and R23's follow-ups (``<seed run>-scn``), which start from a weight average of the seed's run. The ensemble is the
per-scene mean of the waypoints of each seed's candidate with the highest navdev (R22 as amended with R23).
**Pick:** the highest navdev single path (2 steps); a tie within 0.10 goes to a single model over the ensemble, then
to fewer RL updates.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import rl_screen  # noqa: E402

SEEDS = {0: "c-r152-l12-18-24-rlfull6", 1: "c-r152-l12-18-24-s1-rlfull6", 2: "c-r152-l12-18-24-s2-rlfull6"}
CONF = "-conf"  # R21's confirmation run of a seed: "<seed run>-conf", started from a save of the seed's run
SCN = "-scn"  # R23's follow-up of a seed (informative scenes alone): "<seed run>-scn"
FOLLOWUPS = (CONF, SCN)
PLAIN_END = 15000  # R22: a seed's plain run counts once it reaches 15,000 updates (seed 1 only if continued)
STEPS, EVERY, LAST = 2, 500, 5  # C's generation steps; saves every 500 updates; the last 5 saves are averaged
TIE = 0.10  # points
OUT = "r22_final_pick.json"
ENSEMBLE = os.path.join("ensembles", "r22_c6_seeds")


def H(*p) -> str:
    return os.path.join(driver.P["heads"], *p)


def start_updates(run: str) -> int:
    """RL updates already in the run's start weights: 0 from a supervised epoch, u from another run's rl_<u>, and hi
    from its weight average avg_<lo>_<hi> (R21's confirmation runs start from those)."""
    j = driver.read_json(H(run, "run.json"))
    w = j["start"]["weights"]
    if w.startswith("rl_"):
        u = int(w[3:])
    elif w.startswith("avg_"):
        u = int(w.rsplit("_", 1)[1])
    else:
        return 0
    return start_updates(os.path.basename(j["start"]["run"].rstrip("/"))) + u


def candidate(run: str) -> Optional[dict]:
    """The run's R22 candidate if it reached its planned end: its last 5 saves, averaged."""
    p = H(run, "run.json")
    if not os.path.exists(p):
        return None
    j = driver.read_json(p)
    end = int(j["args"]["updates"])
    if j.get("finished_updates") != end:
        return None
    lo = end - EVERY * (LAST - 1)
    if not all(os.path.exists(H(run, f"rl_{u}.pt")) for u in range(lo, end + 1, EVERY)):
        return None
    return {"run": run, "weights": f"avg_{lo}_{end}", "lo": lo, "hi": end, "rl_updates": start_updates(run) + end}


def candidates() -> Dict[int, List[dict]]:
    out = {}
    for s, run in SEEDS.items():
        plain = candidate(run)
        if plain is not None and plain["hi"] != PLAIN_END:
            plain = None
        out[s] = [c for c in (plain, *(candidate(f"{run}{x}") for x in FOLLOWUPS)) if c is not None]
    return out


def folder(c: dict, split: str = "navdev") -> str:
    return H(c["run"], f"{split}_{c['weights']}", f"steps{STEPS}", "single")


def predict(c: dict, split: str) -> str:
    rl_screen.average(H(c["run"]), c["lo"], c["hi"])
    f = folder(c, split)
    if not os.path.exists(os.path.join(f, "shard_000_of_001.jsonl")):
        cache = os.path.join(driver.P["cache"], "dev" if split == "navdev" else split)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict_head.py"),
                        "--run", H(c["run"]), "--weights", c["weights"], "--split", split, "--cache", cache,
                        "--steps", str(STEPS), "--k", "0"], check=True, stdout=subprocess.DEVNULL)
    return f


def read_paths(f: str) -> Dict[str, np.ndarray]:
    rows = {}
    with open(os.path.join(f, "shard_000_of_001.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r["token"]] = np.array(r["waypoints"], dtype=float)
    return rows


def write_mean(members: List[str], out: str) -> str:
    """The per-scene mean of the members' waypoints, over the scenes every member has."""
    paths = [read_paths(m) for m in members]
    toks = sorted(set.intersection(*[set(p) for p in paths]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "shard_000_of_001.jsonl.part"), "w", encoding="utf-8") as f:
        for t in toks:
            f.write(json.dumps({"token": t, "waypoints": np.round(np.mean([p[t] for p in paths], 0), 3).tolist()}) + "\n")
    os.replace(os.path.join(out, "shard_000_of_001.jsonl.part"), os.path.join(out, "shard_000_of_001.jsonl"))
    return out


def ensemble_dir(members: List[dict], split: str) -> str:
    """The ensemble's path folder, named after its members, so that a new composition gets new paths and a new score
    (scores are cached by folder name)."""
    key = "|".join(f"{m['run']}/{m['weights']}" for m in members)
    return H(ENSEMBLE + "_" + hashlib.sha1(key.encode()).hexdigest()[:10], split, f"steps{STEPS}", "single")


def ensemble_members(singles: List[dict]) -> Optional[List[dict]]:
    """R22 (amended 2026-11-30, with R23): each seed's single candidate with the highest navdev, a tie going to fewer
    RL updates; None unless every seed has one."""
    by_seed = {s: [r for r in singles if r.get("seed") == s and r.get("navdev") is not None] for s in SEEDS}
    if any(not v for v in by_seed.values()):
        return None
    return [min(by_seed[s], key=lambda r: (-r["navdev"], r["rl_updates"])) for s in SEEDS]


def choose(rows: List[dict]) -> dict:
    """R22's rule over rows {name, navdev, ensemble, rl_updates}: the highest navdev; within TIE of it, a single model
    over the ensemble, then fewer RL updates."""
    top = max(r["navdev"] for r in rows)
    close = [r for r in rows if r["navdev"] >= top - TIE]
    return min(close, key=lambda r: (r["ensemble"], r["rl_updates"], -r["navdev"]))


def table(score: bool = True) -> List[dict]:
    cands = candidates()
    rows = []
    for s, cs in cands.items():
        for c in cs:
            f = predict(c, "navdev")
            v = driver.score(f, "navdev") if score else None
            rows.append({"name": f"seed {s} {c['run']} {c['weights']}", "seed": s, **c, "ensemble": False,
                         "navdev": None if v is None else round(100 * float(v.mean()), 2)})
    members = ensemble_members(rows)
    if members is not None:
        f = write_mean([folder(m) for m in members], ensemble_dir(members, "navdev"))
        v = driver.score(f, "navdev") if score else None
        rows.append({"name": "ensemble of " + ", ".join(f"{m['run']} {m['weights']}" for m in members),
                     "members": members, "ensemble": True, "rl_updates": sum(m["rl_updates"] for m in members),
                     "navdev": None if v is None else round(100 * float(v.mean()), 2)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("status", "pick", "navtest"))
    a = p.parse_args()
    out = H("choices", OUT)
    if a.cmd == "status":
        print(json.dumps(table()))
        return
    if a.cmd == "pick":
        if os.path.exists(out):
            raise SystemExit(f"R22 already picked: {out}")
        rows = table()
        if any(r["navdev"] is None for r in rows):
            raise SystemExit("a candidate has no navdev score yet")
        pick = choose(rows)
        driver.write_json(out, {"rule": "docs/archive/HEADS_PLAN.md R22", "candidates": rows, "pick": pick,
                                "decided": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
        print(json.dumps({"pick": pick["name"], "navdev": pick["navdev"]}))
        return
    ch = driver.read_json(out)  # navtest: once, for the pick only
    pick = ch["pick"]
    if pick["ensemble"]:
        f = write_mean([predict(m, "navtest") for m in pick["members"]], ensemble_dir(pick["members"], "navtest"))
    else:
        f = predict(pick, "navtest")
    v = driver.score(f, "navtest")
    ch["navtest"] = round(100 * float(v.mean()), 2)
    driver.write_json(out, ch)
    print(json.dumps({"pick": pick["name"], "navtest": ch["navtest"]}))


if __name__ == "__main__":
    main()
