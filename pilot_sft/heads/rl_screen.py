"""R21 (docs/archive/HEADS_PLAN.md): the RL screen on flow matching. A 2^(4-1) design of RL6 continuations from C6 seed 0's
save at 5,000 updates, judged on navdev only.

    python pilot_sft/heads/rl_screen.py prepare      # the skip list: RL scenes where all 7 of C6's candidates score 1
    python pilot_sft/heads/rl_screen.py queue        # the 8 GPU jobs, ~/queue/pending/501scr<n>_<run>.sh
    python pilot_sft/heads/rl_screen.py average --run <dir> --lo 1500 --hi 2500
    python pilot_sft/heads/rl_screen.py analyse      # scores what has finished; effects once all 8 have
    python pilot_sft/heads/rl_screen.py confirm      # the adopted levels on each C6 seed (``CONFIRM``), seed 2 first
    python pilot_sft/heads/rl_screen.py followup     # R23: the informative scenes alone on each seed, seed 2 first
    python pilot_sft/heads/rl_screen.py more-tokens  # R24: RL scenes with a metric cache (navtrain + v1-hard extra)
    python pilot_sft/heads/rl_screen.py more --seeds 2   # R24: RL6 on all of them from the R22 member
    python pilot_sft/heads/rl_screen.py filtered-tokens  # R27: R24's scenes minus new ones failing navtest's filter
    python pilot_sft/heads/rl_screen.py filtered --seeds 2   # R27: R24's run on those scenes
    python pilot_sft/heads/rl_screen.py collision --seeds 2  # R29: R27's run with a collision penalty in the reward

**Factors** (level -1 is RL6 as C6 ran it, +1 the change):
- ``lr``: 1e-5 or 3e-5.
- ``bc``: the BC weight seed 0 measured at its start (R13, balance 1), or a quarter of it.
- ``sde_a``: C's Flow-GRPO noise level a, 0.7 or 1.0.
- ``scenes``: every RL scene, or only those where the deployed C6's 7 candidates do not all score 1 (``prepare``).
  Those all-perfect scenes are 34.3% of the 80,626, and a group of equal rewards gives no gradient.
Runs 1-8 take every sign pattern of the first three factors, and ``scenes`` = lr x bc x sde_a (resolution IV: no
main effect is aliased with a two-factor interaction). Run 1 is the plain continuation.

**Response:** navdev single path (2 steps) of each run's weight average over its saves 1,500-2,500 (``average``).
**Effects:** mean of the +1 runs minus mean of the -1 runs, per scene, with the drive interval; the three
two-factor contrasts (lr x bc = sde_a x scenes, lr x sde_a = bc x scenes, lr x scenes = bc x sde_a) measure noise.
**Adoption:** a factor's +1 level is adopted if its effect is at least +0.5 points and larger in size than every
two-factor contrast.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402

START_RUN = "c-r152-l12-18-24-rlfull6"  # C6 seed 0 (RL6 from c-r152 epoch 10)
START_WEIGHTS = "rl_5000"  # the end of its first R18 round
UPDATES, EVERY, AVG = 2500, 500, (1500, 2500)
STEPS, SCALE = 2, 2.0  # C's generation steps and RL sampling setting, as C6 ran
FACTORS = ("lr", "bc", "sde_a", "scenes")
MIN_EFFECT = 0.5  # points of navdev PDMS
SCREEN = "rl_screen"  # folder in heads/ for the skip list and the result


def design():
    """The 8 runs as sign tuples (lr, bc, sde_a, scenes), run 1 all -1; scenes = lr x bc x sde_a."""
    out = []
    for c, b, a in itertools.product((-1, 1), repeat=3):
        out.append((a, b, c, a * b * c))
    return out


def levels(signs, bc0: float) -> dict:
    lr, bc, sde, sc = signs
    return {"lr": 1e-5 if lr < 0 else 3e-5, "bc": bc0 if bc < 0 else bc0 / 4, "sde_a": 0.7 if sde < 0 else 1.0,
            "scenes": "all" if sc < 0 else "informative"}


def run_name(n: int) -> str:
    return f"{START_RUN}-scr{n}"


def skip_path() -> str:
    return os.path.join(driver.P["heads"], SCREEN, "skip_all_perfect.txt")


def start_bc_weight() -> float:
    return float(driver.read_json(os.path.join(driver.P["heads"], START_RUN, "run.json"))["bc"]["weight"])


def all_perfect_tokens(candidates: str) -> list:
    """Tokens whose every candidate scored exactly 1 (a scoring error counts as 0)."""
    out = []
    with open(candidates, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if all("error" not in x and float(x.get("score", 0.0)) >= 1.0 for x in r["results"]):
                out.append(r["token"])
    return out


def prepare() -> None:
    cand = os.path.join(driver.P["heads"], "selector-c6", "candidates_infold.jsonl")
    toks = all_perfect_tokens(cand)
    os.makedirs(os.path.dirname(skip_path()), exist_ok=True)
    with open(skip_path() + ".part", "w", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in sorted(toks)))
    os.replace(skip_path() + ".part", skip_path())
    print(json.dumps({"skip_tokens": len(toks), "from": os.path.relpath(cand, driver.P["heads"])}))


def rl_job(out_run: str, start_run: str, start_weights: str, updates: int, lv: dict, avg, rl_seed: int = 0,
           view: str = "v1-nt-p12", caches=("metric_cache_navtrain_v1",), only: str = "", extra: str = "",
           server_extra: str = "") -> str:
    """One GPU job: RL6 with the levels ``lv`` from ``start_run``/``start_weights`` into ``out_run``, then the weight
    average of saves avg[0]..avg[1] and navdev paths for every save and the average. R24: the RL scenes are the
    ``view``'s training rows (only the tokens in the file ``only``, if given), scored with every cache in ``caches``."""
    skip = f"--skip-tokens {skip_path()}" if lv["scenes"] == "informative" else ""
    restrict = f"--only-tokens {only} " if only else ""
    nc = ",".join(f"$HOME/navsim_workspace/exp/{c}" for c in caches)
    ws = " ".join([f"rl_{u}" for u in range(EVERY, updates + 1, EVERY)] + [f"avg_{avg[0]}_{avg[1]}"])
    server_extra = f"{server_extra} " if server_extra else ""
    return f"""H=$HOME/navsim_workspace/exp/heads; NC={nc}; OUT=$H/{out_run}
export NAVSIM_DEVKIT_ROOT=$HOME/navsim-v1.1 OPENSCENE_DATA_ROOT=$HOME/navsim_workspace/dataset
export NUPLAN_MAPS_ROOT=$HOME/navsim_workspace/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NAVSIM_EXP_ROOT=$HOME/navsim_workspace/exp
mkdir -p $OUT
PYTHONPATH=$HOME/Auto-driving setsid nohup taskset -c 16-31 nice -n 5 ~/miniforge3/envs/navsim/bin/python pilot_sft/heads/pdm_server.py serve --cache $NC --workers 12 --port 47411 {server_extra}> $OUT/server.log 2>&1 < /dev/null &
for i in $(seq 120); do grep -q serving $OUT/server.log && break; sleep 5; done
taskset -c 16-31 $PY pilot_sft/heads/rl_head.py --run $H/{start_run} --weights {start_weights} --out $OUT \\
  --rl-scenes $HOME/navsim_workspace/training_data/pilot_v1/{view} {restrict}--steps {STEPS} --scale {SCALE:g} \\
  --lr {lv['lr']:g} --kl-beta 0 --g 8 --scenes-per-update 32 --adv dr --bc-weight {lv['bc']:.6g} --lp-sd-floor 0.1 \\
  --sde-a {lv['sde_a']:g} {skip} {extra} --seed {rl_seed} --updates {updates} --save-every {EVERY} --resume
rc=$?
pkill -f "pdm_server.py serve --cache $NC"
[ $rc -eq 0 ] || exit $rc
taskset -c 16-31 $PY pilot_sft/heads/rl_screen.py average --run $OUT --lo {avg[0]} --hi {avg[1]}
for w in {ws}; do
  [ -f $OUT/navdev_$w/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $OUT --weights $w \\
    --split navdev --cache $C/dev --steps {STEPS} --k 0
done
"""


def job_body(n: int, lv: dict) -> str:
    return rl_job(run_name(n), START_RUN, START_WEIGHTS, UPDATES, lv, AVG)


CONF = "-conf"  # final_pick.py reads the same suffix
CONFIRM = (  # R21 (amended 08:33 Nov 30): order, start weights (R22's averages) and length of each seed's confirmation
    (2, "c-r152-l12-18-24-s2-rlfull6", "avg_13000_15000", 5000),
    (0, "c-r152-l12-18-24-rlfull6", "avg_13000_15000", 5000),
    (1, "c-r152-l12-18-24-s1-rlfull6", "avg_3000_5000", 10000),
)


def confirm() -> None:
    """R21's confirmation: the adopted levels on each C6 seed, seed 2 first. Each seed keeps its own measured BC
    weight (R13), times a quarter if that change was adopted, and its own RL seed. By R21's stop rule nothing is
    queued when nothing was adopted."""
    res = driver.read_json(os.path.join(driver.P["heads"], SCREEN, "r21_screen.json"))
    adopted = res["adopted"]
    if not any(adopted.values()):
        raise SystemExit("R21 adopted nothing: no confirmation (by its stop rule seed 1's plain continuation runs)")
    signs = tuple(1 if adopted[f] else -1 for f in FACTORS)
    for k, (seed, run, weights, updates) in enumerate(CONFIRM, 1):
        bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], run, "run.json"))["bc"]["weight"])
        lv = levels(signs, bc_seed)
        what = (f"R21 confirmation {k} of 3: C6 seed {seed} from {run} {weights}, {updates:,} updates: " +
                ", ".join(f"{f} {lv[f]:g}" if isinstance(lv[f], float) else f"{f} {lv[f]}" for f in FACTORS))
        driver.queue_job(f"502conf{k}s{seed}_{run}{CONF}", what,
                         rl_job(f"{run}{CONF}", run, weights, updates, lv, (updates - EVERY * 4, updates), seed))


SCN = "-scn"  # final_pick.py reads the same suffix
FOLLOWUP = ((2, "c-r152-l12-18-24-s2-rlfull6"), (0, "c-r152-l12-18-24-rlfull6"), (1, "c-r152-l12-18-24-s1-rlfull6"))
FOLLOWUP_UPDATES = 5000


def followup() -> None:
    """R23: the informative scenes alone (every other setting RL6 as each seed ran it: lr 1e-5, its own BC weight,
    a 0.7), continuing each seed from its weight average over saves 13,000-15,000 for 5,000 updates, seed 2 first.
    The job writes that average first, so seed 1's exists once its plain continuation (queued before) has run."""
    for k, (seed, run) in enumerate(FOLLOWUP, 1):
        bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], run, "run.json"))["bc"]["weight"])
        lv = levels((-1, -1, -1, 1), bc_seed)
        what = (f"R23 follow-up {k} of 3: C6 seed {seed} from {run} avg_13000_15000, {FOLLOWUP_UPDATES:,} updates, "
                f"the informative scenes alone (lr {lv['lr']:g}, bc {lv['bc']:g}, sde_a {lv['sde_a']:g})")
        body = (f"taskset -c 16-31 $PY pilot_sft/heads/rl_screen.py average --run $HOME/navsim_workspace/exp/heads/{run} "
                f"--lo 13000 --hi 15000 || exit 1\n" +
                rl_job(f"{run}{SCN}", run, "avg_13000_15000", FOLLOWUP_UPDATES, lv,
                       (FOLLOWUP_UPDATES - EVERY * 4, FOLLOWUP_UPDATES), seed))
        driver.queue_job(f"503scn{k}s{seed}_{run}{SCN}", what, body)


XS = "-xs"  # R24's run of a seed: "<R22 member run>-xs"; final_pick.py reads the same suffix (R25)
MORE = (  # R24: order, and each seed's R22 member (run, weights) to continue from
    (2, "c-r152-l12-18-24-s2-rlfull6", "avg_13000_15000"),
    (0, "c-r152-l12-18-24-rlfull6-scn", "avg_3000_5000"),
    (1, "c-r152-l12-18-24-s1-rlfull6", "avg_13000_15000"),
)
MORE_UPDATES = 10000
MORE_VIEW = "v1-hard-p12"  # its training rows are the stored features' rows; R24's RL scenes are those with a cache
MORE_CACHES = ("metric_cache_navtrain_v1", "metric_cache_v1hard_extra_a_v1", "metric_cache_v1hard_extra_b_v1")
MORE_DIR = "rl_more"  # folder in heads/ for R24's token file and its record


def more_tokens_path() -> str:
    return os.path.join(driver.P["heads"], MORE_DIR, "rl_tokens.txt")


def cache_tokens(cache_dir: str) -> List[str]:
    """Tokens with a metric cache, from the cache's metadata CSV (NAVSIM's MetricCacheLoader reads the same file:
    the first name in metadata/ containing ".csv"; each listed path ends in <token>/metric_cache.pkl)."""
    meta = os.path.join(cache_dir, "metadata")
    name = next(f for f in sorted(os.listdir(meta)) if ".csv" in f)
    with open(os.path.join(meta, name), encoding="utf-8") as f:
        rows = [l.strip() for l in f if l.strip()]
    return sorted({r.replace("\\", "/").split("/")[-2] for r in rows if r.endswith("metric_cache.pkl")})


def write_more_tokens() -> dict:
    """R24's RL scenes: every training row of MORE_VIEW whose token has a metric cache in one of MORE_CACHES. Every
    cache must be marked .ready (copied and checked)."""
    exp = os.path.dirname(driver.P["heads"])
    dirs = [os.path.join(exp, c) for c in MORE_CACHES]
    missing = [d for d in dirs if not os.path.exists(os.path.join(d, ".ready"))]
    if missing:
        raise SystemExit(f"not ready: {missing}")
    cached, per = set(), {}
    for d in dirs:
        t = cache_tokens(d)
        per[os.path.basename(d)] = len(t)
        cached.update(t)
    view = os.path.join(os.path.dirname(exp), "training_data", "pilot_v1", MORE_VIEW, "train.jsonl")
    with open(view, encoding="utf-8") as f:
        rows = [json.loads(l)["id"].rsplit("/", 1)[-1] for l in f if l.strip()]
    keep = sorted(set(rows) & cached)
    out = more_tokens_path()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".part", "w", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in keep))
    os.replace(out + ".part", out)
    rec = {"view_rows": len(rows), "cached_per_cache": per, "rl_scenes": len(keep), "file": out}
    driver.write_json(os.path.join(driver.P["heads"], MORE_DIR, "rl_tokens.json"), rec)
    print(json.dumps(rec))
    return rec


def more(seeds) -> None:
    """R24: RL6 on all RL scenes (navtrain's and the extra v1-hard ones), each listed seed continuing from its R22
    member for MORE_UPDATES updates, in MORE's order. By R24's stop rule seeds 0 and 1 are queued only after seed 2's
    result."""
    if not os.path.exists(more_tokens_path()):
        raise SystemExit("no token file: run rl_screen.py more-tokens once the caches are ready")
    for seed, run, weights in [m for m in MORE if m[0] in seeds]:
        bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], run, "run.json"))["bc"]["weight"])
        lv = levels((-1, -1, -1, -1), bc_seed)
        what = (f"R24 seed {seed}: C6 from {run} {weights} (R22 member), {MORE_UPDATES:,} updates on all RL scenes "
                f"(lr {lv['lr']:g}, bc {lv['bc']:g}, sde_a {lv['sde_a']:g})")
        body = rl_job(f"{run}{XS}", run, weights, MORE_UPDATES, lv, (MORE_UPDATES - EVERY * 4, MORE_UPDATES), seed,
                      view=MORE_VIEW, caches=MORE_CACHES, only=more_tokens_path())
        driver.queue_job(f"504xs{seed}_{run}{XS}", what, body)


XF = "-xf"  # R27's run of a seed: "<R22 member run>-xf"
FILTER_SCORES = "filter_scores.jsonl"  # in MORE_DIR: the logged path's and constant velocity's PDMS per new RL scene


def filtered_tokens_path() -> str:
    return os.path.join(driver.P["heads"], MORE_DIR, "rl_tokens_filtered.txt")


def write_filtered_tokens() -> dict:
    """R27's RL scenes: R24's scenes without the new (non-navtrain) ones that fail navtest's filter, i.e. every navtrain
    RL scene and the new scenes where the logged path scores PDMS >= 0.8 and constant velocity <= 0.8."""
    rl = set(open(more_tokens_path(), encoding="utf-8").read().split())
    with open(os.path.join(driver.P["heads"], MORE_DIR, FILTER_SCORES), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    new = {r["token"]: r for r in rows if not r["navtrain"]}
    fail = {t for t, r in new.items() if not (r["human"] >= 0.8 and r["cv"] <= 0.8)}
    keep = sorted(rl - fail)
    out = filtered_tokens_path()
    with open(out + ".part", "w", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in keep))
    os.replace(out + ".part", out)
    rec = {"r24_scenes": len(rl), "new_scored": len(new), "new_failing": len(fail), "rl_scenes": len(keep),
           "new_kept": len(new) - len(fail), "file": out}
    driver.write_json(os.path.join(driver.P["heads"], MORE_DIR, "rl_tokens_filtered.json"), rec)
    print(json.dumps(rec))
    return rec


def filtered(seeds) -> None:
    """R27: R24's runs again, on navtrain's scenes and the new scenes that pass navtest's filter (seed 2 first)."""
    if not os.path.exists(filtered_tokens_path()):
        raise SystemExit("no filtered token file: run rl_screen.py filtered-tokens first")
    for seed, run, weights in [m for m in MORE if m[0] in seeds]:
        bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], run, "run.json"))["bc"]["weight"])
        lv = levels((-1, -1, -1, -1), bc_seed)
        what = (f"R27 seed {seed}: C6 from {run} {weights} (R22 member), {MORE_UPDATES:,} updates on navtrain's scenes "
                f"and the new scenes passing navtest's filter (lr {lv['lr']:g}, bc {lv['bc']:g}, sde_a {lv['sde_a']:g})")
        body = rl_job(f"{run}{XF}", run, weights, MORE_UPDATES, lv, (MORE_UPDATES - EVERY * 4, MORE_UPDATES), seed,
                      view=MORE_VIEW, caches=MORE_CACHES, only=filtered_tokens_path())
        driver.queue_job(f"505xf{seed}_{run}{XF}", what, body)


NC = "-nc"  # R29's run of a seed: "<R22 member run>-nc"
NC_PENALTY = 0.5  # R29: an at-fault collision scores -0.5 instead of 0


def collision(seeds) -> None:
    """R29: R27's run with a collision penalty in the reward (PDMS - 0.5 x (1 - no_at_fault_collisions)): the same start,
    scenes and settings, so the pair isolates the reward change."""
    if not os.path.exists(filtered_tokens_path()):
        raise SystemExit("no filtered token file: run rl_screen.py filtered-tokens first")
    for seed, run, weights in [m for m in MORE if m[0] in seeds]:
        bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], run, "run.json"))["bc"]["weight"])
        lv = levels((-1, -1, -1, -1), bc_seed)
        what = (f"R29 seed {seed}: R27's run with a collision penalty {NC_PENALTY:g} in the reward, from {run} {weights}, "
                f"{MORE_UPDATES:,} updates")
        body = rl_job(f"{run}{NC}", run, weights, MORE_UPDATES, lv, (MORE_UPDATES - EVERY * 4, MORE_UPDATES), seed,
                      view=MORE_VIEW, caches=MORE_CACHES, only=filtered_tokens_path(), extra=f"--nc-penalty {NC_PENALTY:g}")
        driver.queue_job(f"504nc{seed}_{run}{NC}", what, body)


def queue() -> None:
    if not os.path.exists(skip_path()):
        raise SystemExit("run 'prepare' first")
    bc0 = start_bc_weight()
    for n, s in enumerate(design(), 1):
        lv = levels(s, bc0)
        what = (f"R21 screen run {n} of 8 from {START_RUN} {START_WEIGHTS}: " +
                ", ".join(f"{k} {lv[k]:g}" if isinstance(lv[k], float) else f"{k} {lv[k]}" for k in FACTORS))
        driver.queue_job(f"501scr{n}_{run_name(n)}", what, job_body(n, lv))


def average(run_dir: str, lo: int, hi: int) -> str:
    """Weight average of saves lo..hi (every EVERY updates): float tensors averaged in double, the rest from the last."""
    name = f"avg_{lo}_{hi}"
    path = os.path.join(run_dir, f"{name}.pt")
    if os.path.exists(path):
        return path
    ws = [torch.load(os.path.join(run_dir, f"rl_{u}.pt"), map_location="cpu", weights_only=False)
          for u in range(lo, hi + 1, EVERY)]
    sd = {}
    for k, v in ws[0]["model"].items():
        sd[k] = ((sum(w["model"][k].double() for w in ws) / len(ws)).to(v.dtype) if torch.is_floating_point(v)
                 else ws[-1]["model"][k])
    torch.save({**ws[-1], "model": sd, "epoch": name, "averaged": [f"rl_{u}" for u in range(lo, hi + 1, EVERY)]},
               path + ".part")
    os.replace(path + ".part", path)
    return path


def folder(run: str, weights: str) -> str:
    return os.path.join(driver.P["heads"], run, f"navdev_{weights}", f"steps{STEPS}", "single")


def effects(Y: np.ndarray, signs: list, groups) -> dict:
    """Main effects and two-factor contrasts (points) of per-scene responses Y [8, scenes], with drive intervals."""
    S = np.array(signs, dtype=float)  # [8, 4]
    cols = {f: S[:, i] for i, f in enumerate(FACTORS)}
    for i, j in ((0, 1), (0, 2), (0, 3)):
        cols[f"{FACTORS[i]} x {FACTORS[j]}"] = S[:, i] * S[:, j]
    out = {}
    for k, s in cols.items():
        per_scene = 100 * (s[:, None] * Y).sum(0) / 4  # mean of the +1 runs minus mean of the -1 runs
        out[k] = {"effect": round(float(per_scene.mean()), 3),
                  "drive_interval": [round(x, 3) for x in driver.drive_interval(per_scene, groups)]}
    return out


def adopt(eff: dict) -> dict:
    noise = max(abs(v["effect"]) for k, v in eff.items() if " x " in k)
    return {f: bool(eff[f]["effect"] >= MIN_EFFECT and abs(eff[f]["effect"]) > noise) for f in FACTORS}


def analyse() -> dict:
    bc0 = start_bc_weight()
    drives = driver.read_json(os.path.join(os.path.dirname(driver.P["cache"]), "drives_navdev.json"))
    res = {"rule": "docs/archive/HEADS_PLAN.md R21", "start": f"{START_RUN} {START_WEIGHTS}", "runs": {}}
    s0 = driver.score(folder(START_RUN, START_WEIGHTS), "navdev")
    res["start_navdev"] = None if s0 is None else round(100 * float(s0.mean()), 2)
    Y, signs, done = [], [], True
    for n, s in enumerate(design(), 1):
        run = run_name(n)
        sc = {w: driver.score(folder(run, w), "navdev")
              for w in [f"rl_{u}" for u in range(EVERY, UPDATES + 1, EVERY)] + [f"avg_{AVG[0]}_{AVG[1]}"]}
        row = {"levels": levels(s, bc0), "signs": s,
               "navdev": {w: (None if v is None else round(100 * float(v.mean()), 2)) for w, v in sc.items()}}
        res["runs"][run] = row
        a = sc[f"avg_{AVG[0]}_{AVG[1]}"]
        if a is None:
            done = False
            continue
        Y.append(a.sort_index().values)
        signs.append(s)
        toks = a.sort_index().index
    if done:
        groups = [drives[t] for t in toks]
        eff = effects(np.array(Y), signs, groups)
        res["effects"] = eff
        res["adopted"] = adopt(eff)
        out = os.path.join(driver.P["heads"], SCREEN, "r21_screen.json")
        driver.write_json(out, res)
    print(json.dumps(res))
    return res


SOUP_RUN, SOUP_W = "c-r152-l12-18-24-s2-soup", "soup"  # R28's single model (docs/archive/RL_PLAN.md step B starts here)
B_UPDATES = 5000
B_ARMS = {  # docs/archive/RL_PLAN.md step B: arm -> (extra rl_head.py flags, extra pdm_server.py flags, what it tests)
    "b0": ("", "", "control: R27's recipe continued"),
    "b1": ("--adv safety --replay-frac 0.25", "", "safety-first credit (a gate failure gets -1, the rest clamped at "
           ">= 0) and a quarter of each update from scenes with a failure"),
    "b2": ("--adv safety --replay-frac 0.25 --margin-lambda 0.5 --margin-target 0.5 --margin-lr 0.02", "--ttc2 2",
           "B1 plus a 2-s margin penalty where the logged path keeps that margin, its weight a Lagrange multiplier "
           "aiming at half the starting violation rate"),
    # docs/archive/RL_PLAN.md step E (2026-12-04): collision-first RL on the default, much heavier than R29's 0.5
    "e1": ("--nc-penalty 2", "", "collision penalty 2 (an at-fault collision scores -2)"),
    "e2": ("--nc-penalty 10", "", "collision penalty 10"),
    "e3": ("--nc-penalty 10 --adv safety --replay-frac 0.25", "", "collision penalty 10 with B1's safety-first credit "
           "and failure replay"),
}


def step_b(arms) -> None:
    """docs/archive/RL_PLAN.md step B: writer-only RL from R28's single model (the seed-2 soup) on R27's scenes (navtrain plus
    the new scenes passing navtest's filter), seed 2's BC weight, 5,000 updates, the average of the last 5 saves."""
    bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], MORE[0][1], "run.json"))["bc"]["weight"])
    lv = levels((-1, -1, -1, -1), bc_seed)
    for arm in arms:
        extra, server_extra, about = B_ARMS[arm]
        what = (f"RL_PLAN step B arm {arm} ({about}): C6 from {SOUP_RUN} {SOUP_W}, {B_UPDATES:,} updates on R27's scenes "
                f"(lr {lv['lr']:g}, bc {lv['bc']:g}, sde_a {lv['sde_a']:g})")
        body = rl_job(f"{SOUP_RUN}-{arm}", SOUP_RUN, SOUP_W, B_UPDATES, lv, (B_UPDATES - EVERY * 4, B_UPDATES), 2,
                      view=MORE_VIEW, caches=MORE_CACHES, only=filtered_tokens_path(), extra=extra,
                      server_extra=server_extra)
        driver.queue_job(f"{'507' if arm.startswith('e') else '506'}{arm}_{SOUP_RUN}-{arm}", what, body)


C_UPDATES, C_EVERY = 3000, 500  # docs/archive/RL_PLAN.md step C


def step_c_job(arm: str, updates: int = C_UPDATES, smoke: bool = False) -> tuple:
    """docs/archive/RL_PLAN.md step C: (job name, run, body) for RL on the whole fast model with step B's recipe ``arm``
    (b0/b1/b2), from the 0.8B pilot (H1's adapter, read from the stored features' record) and R28's soup. Its final
    save gets navdev and navtest features from the trained pilot (``cache_features.py --extra-adapter``), then
    paths; the NAVSIM test on Anvil is the official measure.
    ``smoke``: 3 updates of 4 scenes from 64, no scoring (memory and speed)."""
    extra, server_extra, _ = B_ARMS[arm]
    bc_seed = float(driver.read_json(os.path.join(driver.P["heads"], MORE[0][1], "run.json"))["bc"]["weight"])
    run = f"{SOUP_RUN}-c{arm[1:]}" + ("-smoke" if smoke else "")
    nc = ",".join(f"$HOME/navsim_workspace/exp/{c}" for c in MORE_CACHES)
    srv = f"{server_extra} " if server_extra else ""
    size = "--updates 3 --scenes-per-update 4 --limit 64 --save-every 3" if smoke else f"--updates {updates} --save-every {C_EVERY}"
    body = f"""H=$HOME/navsim_workspace/exp/heads; NC={nc}; OUT=$H/{run}
export NAVSIM_DEVKIT_ROOT=$HOME/navsim-v1.1 OPENSCENE_DATA_ROOT=$HOME/navsim_workspace/dataset
export NUPLAN_MAPS_ROOT=$HOME/navsim_workspace/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NAVSIM_EXP_ROOT=$HOME/navsim_workspace/exp
mkdir -p $OUT
ADAPTER=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); s=d.get('settings', d); print(s['adapter'])" $C/train/cache.json)
PYTHONPATH=$HOME/Auto-driving setsid nohup taskset -c 16-31 nice -n 5 ~/miniforge3/envs/navsim/bin/python pilot_sft/heads/pdm_server.py serve --cache $NC --workers 12 --port 47411 {srv}> $OUT/server.log 2>&1 < /dev/null &
for i in $(seq 120); do grep -q serving $OUT/server.log && break; sleep 5; done
taskset -c 16-31 $PY pilot_sft/heads/rl_whole.py --adapter $ADAPTER --view $HOME/navsim_workspace/training_data/pilot_v1/{MORE_VIEW} \\
  --only-tokens {filtered_tokens_path()} --writer-run $H/{SOUP_RUN} --writer-weights {SOUP_W} --out $OUT \\
  --bc-weight {bc_seed:.6g} --seed 2 {size} {extra} --resume
rc=$?
pkill -f "pdm_server.py serve --cache $NC"
[ $rc -eq 0 ] || exit $rc
"""
    if not smoke:
        body += f"""DEVVIEW=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); s=d.get('settings', d); print(s['source'].split()[1])" $C/dev/cache.json)
[ -f $OUT/feat_dev_rl_{updates}/cache.json ] || taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B \\
  --adapter $ADAPTER --extra-adapter $OUT/lora_rl_{updates} --view $DEVVIEW --split dev --out $OUT/feat_dev_rl_{updates} --layers 12,18,24
[ -f $OUT/navdev_rl_{updates}/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $OUT --weights rl_{updates} \\
  --split navdev --cache $OUT/feat_dev_rl_{updates} --steps 2 --k 0
NTIN=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); s=d.get('settings', d); print(s['source'].split()[1])" $C/navtest/cache.json)
[ -f $OUT/feat_navtest_rl_{updates}/cache.json ] || taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B \\
  --adapter $ADAPTER --extra-adapter $OUT/lora_rl_{updates} --navtest $NTIN --out $OUT/feat_navtest_rl_{updates} --layers 12,18,24
[ -f $OUT/navtest_rl_{updates}/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $OUT --weights rl_{updates} \\
  --split navtest --cache $OUT/feat_navtest_rl_{updates} --steps 2 --k 0
"""
    name = ("0_" if smoke else "") + f"506c{arm[1:]}_{run}"
    return name, run, body


def step_c(arm: str, smoke: bool = False) -> None:
    name, run, body = step_c_job(arm, smoke=smoke)
    what = (f"RL_PLAN step C ({'smoke: 3 updates' if smoke else f'{C_UPDATES:,} updates'}): the 0.8B pilot (new LoRA) and the "
            f"path generator together, step B's recipe {arm}, from {SOUP_RUN}")
    driver.queue_job(name[2:] if name.startswith("0_") else name, what, body, first=smoke)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("prepare", "queue", "average", "analyse", "confirm", "followup", "more-tokens",
                                    "more", "filtered-tokens", "filtered", "collision", "step-b", "step-c", "step-c-smoke"))
    p.add_argument("--seeds", default="2", help="more: comma-separated C6 seeds (R24 runs seed 2 first)")
    p.add_argument("--arms", default="b0", help="step-b: comma-separated arms of docs/archive/RL_PLAN.md step B")
    p.add_argument("--run")
    p.add_argument("--lo", type=int)
    p.add_argument("--hi", type=int)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "queue":
        queue()
    elif a.cmd == "average":
        print(average(a.run, a.lo, a.hi))
    elif a.cmd == "confirm":
        confirm()
    elif a.cmd == "followup":
        followup()
    elif a.cmd == "more-tokens":
        write_more_tokens()
    elif a.cmd == "more":
        more([int(x) for x in a.seeds.split(",")])
    elif a.cmd == "filtered-tokens":
        write_filtered_tokens()
    elif a.cmd == "filtered":
        filtered([int(x) for x in a.seeds.split(",")])
    elif a.cmd == "collision":
        collision([int(x) for x in a.seeds.split(",")])
    elif a.cmd == "step-b":
        step_b(a.arms.split(","))
    elif a.cmd in ("step-c", "step-c-smoke"):
        for arm in a.arms.split(","):
            step_c(arm, smoke=a.cmd == "step-c-smoke")
    else:
        analyse()


if __name__ == "__main__":
    main()
