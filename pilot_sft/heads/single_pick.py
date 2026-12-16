"""R28 (docs/archive/HEADS_PLAN.md): the final pick is one model. The researcher, 2026-12-02: "the goal is a single consistent
best model ... I personally care most about the collision score compared to any other score."

    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/single_pick.py status   # every candidate's navdev PDMS and collisions
    python pilot_sft/heads/single_pick.py soup                           # the seed-2 soup's weights and navdev paths (GPU)
    CUDA_VISIBLE_DEVICES= python pilot_sft/heads/single_pick.py pick     # R28's rule, once
    python pilot_sft/heads/single_pick.py navtest                        # the pick's navtest paths and score, once

**Candidates** (one set of weights each):
- every C6 RL run trained to its planned end, as its weight average over its last 5 saves: the seeds' plain runs (at
  15,000 updates), and R23's, R24's, R27's and R29's runs (suffixes ``-scn``, ``-xs``, ``-xf``, ``-nc``);
- the seed-2 soup: the uniform weight average of seed 2's plain average (saves 13,000-15,000) and of every finished seed-2
  run that starts from it. All of them descend from that one save, so their average is one model.
- R30's distilled student (amended 2026-12-02 before any R28 result): one path generator trained on R26's ensemble's
  paths, at its last epoch.
Ensembles of separately trained models are not candidates (R22's and R26's stay as references).
**Measure:** navdev single path at 2 steps: PDMS, and the share of scenes with an at-fault collision (sub-score 0).
**Pick:** the highest PDMS; every candidate within ``TIE`` of it ties, and among those the fewest collision scenes wins,
then fewer RL updates. **Then navtest once** for the pick.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import final_pick as fp  # noqa: E402

BASES = {0: "c-r152-l12-18-24-rlfull6", 1: "c-r152-l12-18-24-s1-rlfull6", 2: "c-r152-l12-18-24-s2-rlfull6"}
SUFFIXES = ("", "-scn", "-xs", "-xf", "-nc", "-scn-xf", "-scn-nc")  # plain, R23, R24, R27, R29 (seed 0 continues -scn)
SOUP_RUN, SOUP_W = "c-r152-l12-18-24-s2-soup", "soup"
DISTILL_RUN, DISTILL_W = "c-r152-l12-18-24-s2-distill", "epoch_4"  # R30's student, its last epoch (R28 as amended)
SOUP_START = ("c-r152-l12-18-24-s2-rlfull6", "avg_13000_15000")
TIE = 0.20  # points of navdev PDMS
OUT = "r28_single_pick.json"
REFS = {"R26's 7-model ensemble (91.03)": "heads-ensembles-r26_all_c6_e3eaf4352c-navtest-steps2-single_navtest_v1",
        "R22's 3-model ensemble (90.89)": "heads-ensembles-r22_c6_seeds_e6c6017650-navtest-steps2-single_navtest_v1",
        "A4, the study's final system (88.83)": "heads-a3-l12-18-24-rlfull4-navtest_rl_2500-steps2-single_navtest_v1",
        "H1 text output (85.61)": "deskcheck-h1_navtest_v1"}


def scores_table(exp_name: str) -> Optional[pd.DataFrame]:
    """NAVSIM's per-scene CSV (score and sub-scores) of one scored folder."""
    files = sorted(glob.glob(os.path.join(driver.P["exp"], exp_name, "*", "*.csv")))
    if not files:
        return None
    d = pd.read_csv(files[-1])
    return d[d.token != "average"].set_index("token")


def measure(folder: str, split: str) -> Optional[dict]:
    """PDMS and collisions of one path folder (scored first if needed)."""
    s = driver.score(folder, split)
    if s is None:
        return None
    d = scores_table(f"{driver.score_name(folder)}_{split}_v1")
    nc = d["no_at_fault_collisions"].astype(float)
    return {"pdms": round(100 * float(s.mean()), 2), "collision_pct": round(100 * float((nc == 0).mean()), 2),
            "nc": round(100 * float(nc.mean()), 2), "zero_pct": round(100 * float((s == 0).mean()), 2)}


def run_candidates() -> List[dict]:
    out = []
    for seed, base in BASES.items():
        for suf in SUFFIXES:
            c = fp.candidate(base + suf)
            if c is None or (suf == "" and c["hi"] != fp.PLAIN_END):
                continue
            out.append({**c, "seed": seed, "name": f"seed {seed} {base + suf} {c['weights']}"})
    return out


def soup_members() -> List[str]:
    """The soup's checkpoint files: seed 2's plain average and every finished seed-2 run started from it."""
    files = [fp.H(SOUP_START[0], f"{SOUP_START[1]}.pt")]
    for c in run_candidates():
        if c["seed"] != 2 or c["run"] == SOUP_START[0]:
            continue
        start = driver.read_json(fp.H(c["run"], "run.json"))["start"]
        if os.path.basename(start["run"].rstrip("/")) == SOUP_START[0] and start["weights"] == SOUP_START[1]:
            files.append(fp.H(c["run"], f"{c['weights']}.pt"))
    return files


def average_files(files: List[str], out: str) -> str:
    """Uniform weight average of checkpoints of one architecture (floats averaged in double, the rest from the last)."""
    ws = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    sd = {}
    for k, v in ws[0]["model"].items():
        sd[k] = ((sum(w["model"][k].double() for w in ws) / len(ws)).to(v.dtype) if torch.is_floating_point(v)
                 else ws[-1]["model"][k])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({**ws[-1], "model": sd, "epoch": os.path.basename(out)[:-3], "averaged": files}, out + ".part")
    os.replace(out + ".part", out)
    return out


def soup_candidate() -> dict:
    return {"run": SOUP_RUN, "weights": SOUP_W, "seed": 2, "name": f"seed 2 soup {SOUP_RUN}",
            "rl_updates": max(c["rl_updates"] for c in run_candidates() if c["seed"] == 2)}


def predict(c: dict, split: str) -> str:
    """The candidate's single-path folder on ``split``, predicted first if missing (GPU)."""
    if c["run"] not in (SOUP_RUN, DISTILL_RUN):
        return fp.predict(c, split)
    f = fp.folder(c, split)
    if not os.path.exists(os.path.join(f, "shard_000_of_001.jsonl")):
        cache = os.path.join(driver.P["cache"], "dev" if split == "navdev" else split)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict_head.py"),
                        "--run", fp.H(c["run"]), "--weights", c["weights"], "--split", split, "--cache", cache,
                        "--steps", str(fp.STEPS), "--k", "0"], check=True, stdout=subprocess.DEVNULL)
    return f


def distill_candidate() -> Optional[dict]:
    """R30's student once its last epoch exists; its RL updates are its start's (seed 2's member, 15,000)."""
    if not os.path.exists(fp.H(DISTILL_RUN, f"{DISTILL_W}.pt")):
        return None
    return {"run": DISTILL_RUN, "weights": DISTILL_W, "seed": 2, "name": f"seed 2 distilled student {DISTILL_RUN}",
            "rl_updates": 15000}


def make_soup() -> dict:
    files = soup_members()
    out = average_files(files, fp.H(SOUP_RUN, f"{SOUP_W}.pt"))
    driver.write_json(fp.H(SOUP_RUN, "soup.json"), {"rule": "docs/archive/HEADS_PLAN.md R28", "members": files, "file": out,
                                                    "made": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
    predict(soup_candidate(), "navdev")
    return {"members": [os.path.relpath(f, driver.P["heads"]) for f in files], "file": out}


def table() -> List[dict]:
    rows = []
    cands = run_candidates() + ([soup_candidate()] if os.path.exists(fp.H(SOUP_RUN, f"{SOUP_W}.pt")) else [])
    if distill_candidate() is not None:
        cands.append(distill_candidate())
    for c in cands:
        f = fp.folder(c)
        m = measure(f, "navdev") if os.path.exists(os.path.join(f, "shard_000_of_001.jsonl")) else None
        rows.append({**{k: c[k] for k in ("name", "run", "weights", "seed", "rl_updates")}, "navdev": m})
    return rows


def choose(rows: List[dict]) -> dict:
    """R28: the highest navdev PDMS; within TIE of it, the fewest collision scenes, then fewer RL updates."""
    top = max(r["navdev"]["pdms"] for r in rows)
    tied = [r for r in rows if r["navdev"]["pdms"] >= top - TIE - 1e-9]
    return min(tied, key=lambda r: (r["navdev"]["collision_pct"], r["rl_updates"], -r["navdev"]["pdms"]))


def paired(a: pd.Series, b: pd.Series, drives: dict) -> dict:
    d = (a - b).dropna().sort_index()
    return {"diff": round(100 * float(d.mean()), 2),
            "drive_interval": driver.drive_interval(100 * d.values, [drives[t] for t in d.index])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("status", "soup", "pick", "navtest"))
    a = p.parse_args()
    out = fp.H("choices", OUT)
    if a.cmd == "status":
        print(json.dumps(table()))
        return
    if a.cmd == "soup":
        print(json.dumps(make_soup()))
        return
    if a.cmd == "pick":
        if os.path.exists(out):
            raise SystemExit(f"R28 already picked: {out}")
        rows = table()
        if any(r["navdev"] is None for r in rows):
            raise SystemExit("a candidate has no navdev score yet")
        pick = choose(rows)
        driver.write_json(out, {"rule": "docs/archive/HEADS_PLAN.md R28", "candidates": rows, "pick": pick,
                                "decided": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
        print(json.dumps({"pick": pick["name"], "navdev": pick["navdev"]}))
        return
    ch = driver.read_json(out)  # navtest: once, for the pick only
    if "navtest" in ch:
        raise SystemExit(f"R28's pick already scored on navtest: {ch['navtest']}")
    pick = ch["pick"]
    f = predict(pick, "navtest")
    m = measure(f, "navtest")
    if m is None:
        raise SystemExit("navtest scoring failed")
    drives = driver.read_json(os.path.join(os.path.dirname(driver.P["cache"]), "drives_navtest.json"))
    v = driver.score(f, "navtest")
    ch["navtest"] = m
    ch["navtest_interval"] = driver.drive_interval(100 * v.sort_index().values, [drives[t] for t in v.sort_index().index])
    ch["navtest_minus_reference"] = {}
    for name, exp in REFS.items():
        ref = driver.load_scores(exp)
        if ref is not None:
            t = scores_table(exp)
            ch["navtest_minus_reference"][name] = {**paired(v, ref, drives),
                                                   "ref_collision_pct": round(100 * float((t["no_at_fault_collisions"].astype(float) == 0).mean()), 2)}
    ch["navtest_scored"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    driver.write_json(out, ch)
    print(json.dumps({k: ch[k] for k in ("navtest", "navtest_interval", "navtest_minus_reference")}))


if __name__ == "__main__":
    main()
