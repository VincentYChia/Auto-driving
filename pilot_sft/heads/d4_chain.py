"""D4's post-training chain (docs/archive/RL_PLAN.md D4, registered 2026-12-11 12:10, before any D4 result): the default
system's whole recipe, every choice fixed as the default ended up, on D4's four-frame features. Desktop GPU jobs, run
in name order after D4's training (547d):

    python pilot_sft/heads/d4_chain.py queue       # 548a features, 548b path writer, 548c RL6 (548c queues the rest)
    python pilot_sft/heads/d4_chain.py queue-rest  # 548d-g the four branches, 548h soup + B0, 548i navtest paths
    python pilot_sft/heads/d4_chain.py soup        # the uniform soup of RL6's member and the four branch averages

Stages (the default's run in brackets):
1. Features: D4's adapter, layers 12/18/24, four frames, stored from the current frame (H1's row layout): dev-v2,
   navtest (``past_frames.py navtest --steps 3``'s inputs) and the 236,133 training rows (``h1_l12-18-24``).
2. Path writer: flow matching, Beta time sampling, 20 epochs, seed 2 [c-r152-l12-18-24-s2].
3. RL6 from its epoch 10: 15,000 updates, BC weight measured at the start (balance 1), seed 2; the average of saves
   13,000-15,000 is the member [c-r152-l12-18-24-s2-rlfull6].
4. Four branches from the member with the member's BC weight, RL seed 2 [-scn 5k, -xs 10k, -xf 10k, -nc 10k], each
   averaged over its last five saves.
5. The uniform soup of those five [c-r152-l12-18-24-s2-soup]; B0: 5,000 updates from it on R27's scenes, average of
   saves 3,000-5,000 [c-r152-l12-18-24-s2-soup-b0].
6. B0's navtest paths (2 steps, deterministic) at 100%, 94% and 90% speed, for the NAVSIM test on Anvil.

Every job resumes (each step is skipped once its output exists), so a failed job is re-queued as it was.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import rl_screen as rs  # noqa: E402

PILOT = "qwen35-0.8b-v1hard-pf4-p12-visfull-ep4"  # D4's training run in exp/pilot_sft
VIEW = "v1-hard-pf4-p12"  # its view: v1-hard's rows (same ids, same order) with three earlier frames each
FRAMES = 4
CACHE = "d4_l12-18-24"  # in head_cache/, next to H1's h1_l12-18-24
PAST = "d4_past/navtest"  # in heads/: past_frames.py navtest --steps 3 (Anvil job 22654635, copied and checked)
WRITER = "d4-c-r152-l12-18-24-s2"
RL6 = f"{WRITER}-rlfull6"
RL6_UPDATES, RL6_AVG = 15000, (13000, 15000)
MEMBER = f"avg_{RL6_AVG[0]}_{RL6_AVG[1]}"
SOUP = f"{WRITER}-soup"
B0 = f"{SOUP}-b0"
NC_PENALTY = rs.NC_PENALTY
SPEEDS = (0.94, 0.90)  # besides 100%; 94% is the default's step
# disk: finished feature folders whose verified Anvil copies (marker .copied_to_anvil_verified, ~/xv/d4_move_feats.sh)
# let the first job free their room on the desktop; D4's training rows need about 570 GB
# (it4_unseen and it10_past: removed from the desktop 2026-12-13 when the disk filled; Anvil-only now, verified copies)
FREE = ("rn_l12-18-24/train", "rn_l12-18-24/dev", "rn_l12-18-24/dev_nolines")
FREE_GLOBS = ()
NEED_GB = 600

# The branches: (suffix, updates, extra rl_head flags, scenes)
BRANCHES = (
    (rs.SCN, rs.FOLLOWUP_UPDATES, "", "informative"),  # R23: navtrain's scenes, all-perfect ones skipped
    (rs.XS, rs.MORE_UPDATES, "", "more"),  # R24: every view row with a metric cache
    (rs.XF, rs.MORE_UPDATES, "", "filtered"),  # R27: R24's minus new scenes failing navtest's filter
    (rs.NC, rs.MORE_UPDATES, f"--nc-penalty {NC_PENALTY:g}", "filtered"),  # R29: R27 with a collision penalty
)
LETTERS = "defg"


def env() -> str:
    """Shell lines every job starts with: D4's feature folder as $C (the header's C is H1's), its paths."""
    hc = os.path.dirname(driver.P["cache"].rstrip("/"))
    return (f"C={hc}/{CACHE}; HC={hc}; H={driver.P['heads']}\n"
            f"TD=$HOME/navsim_workspace/training_data/pilot_v1; PILOT=$HOME/navsim_workspace/exp/pilot_sft/{PILOT}\n")


def features_body() -> str:
    free = " ".join(FREE)
    globbed = (f" $(cd $HC && ls -d {' '.join(FREE_GLOBS)} 2>/dev/null | xargs -I{{}} find {{}} -mindepth 1 -maxdepth 1 "
               f"-type d ! -name '*_on_anvil')") if FREE_GLOBS else ""
    return env() + f"""[ -f $PILOT/adapter/adapter_model.safetensors ] && grep -q '"elapsed_s"' $PILOT/run.json || {{ echo "D4 training not finished"; exit 1; }}
cf() {{ for attempt in 1 2 3 4 5 6; do taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter $PILOT/adapter \\
         --frames {FRAMES} --layers 12,18,24 --batch 32 --workers 6 "$@" && return 0; echo "attempt $attempt failed, resuming"; done; return 1; }}
# a short four-frame extraction first: the script's token-layout checks stop at the first batch if the layout is wrong
if [ ! -f $C/smoke_ok ]; then
  rm -rf $C/smoke && cf --view $TD/{VIEW} --split dev --limit 64 --out $C/smoke || exit 1
  grep -q '"complete": true' $C/smoke/cache.json || {{ echo "smoke incomplete"; exit 1; }}
  cp $C/smoke/cache.json $C/smoke_ok && rm -rf $C/smoke
fi
grep -q '"complete": true' $C/dev/cache.json 2>/dev/null || cf --view $TD/{VIEW} --split dev --out $C/dev || exit 1
grep -q '"complete": true' $C/navtest/cache.json 2>/dev/null || cf --navtest $HOME/navsim_workspace/exp/mvlad/navtest_inputs.json \\
  --past-map $H/{PAST}/past_map.json --past-dir $H/{PAST} --out $C/navtest || exit 1
# disk: free finished feature folders that have a verified Anvil copy (their small files stay in <folder>_on_anvil)
if ! grep -q '"complete": true' $C/train/cache.json 2>/dev/null; then
  for d in {free}{globbed}; do
    [ -d $HC/$d ] || continue
    [ -f $HC/$d/.copied_to_anvil_verified ] || {{ echo "keep $d: no verified Anvil copy"; continue; }}
    mkdir -p $HC/${{d}}_on_anvil && cp $HC/$d/{{cache.json,meta.jsonl,lengths.i32,progress.json,.copied_to_anvil_verified}} $HC/${{d}}_on_anvil/ 2>/dev/null
    rm -f $HC/$d/feat_*.u16 && rm -rf $HC/$d && echo "freed $d"
  done
  df -h / | tail -1
  have=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  done_gb=$(du -s -BG $C/train 2>/dev/null | cut -f1 | tr -dc 0-9); done_gb=${{done_gb:-0}}
  [ $((have + done_gb)) -ge {NEED_GB} ] || {{ echo "only $have GB free (+$done_gb GB written): need {NEED_GB} GB for the training rows"; exit 1; }}
  cf --view $TD/{VIEW} --split train --out $C/train || exit 1
fi
echo "D4 features done $(date '+%F %T')"
"""


def writer_body() -> str:
    return env() + f"""grep -q '"complete": true' $C/train/cache.json || {{ echo "no training features"; exit 1; }}
for attempt in 1 2 3; do
  [ -f $H/{WRITER}/final.pt ] && break
  taskset -c 16-31 $PY pilot_sft/heads/train_head.py --cache $C --kind flow --layers 12,18,24 --out $H/{WRITER} --epochs 20 \\
    --seed 2 --time-sampling beta --resume
done
[ -f $H/{WRITER}/final.pt ] || {{ echo "no final.pt"; exit 1; }}
for w in epoch_10 final; do
  [ -f $H/{WRITER}/navdev_$w/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $H/{WRITER} --weights $w \\
    --split navdev --cache $C/dev --steps 2 --k 0 || exit 1
done
"""


def rl6_body() -> str:
    """RL6 as the default's member ran it (c-r152-l12-18-24-s2-rlfull6's run.json): BC weight measured (balance 1),
    SDE a left at the model's default, seed 2, 15,000 updates; then the queue of the rest, which needs that weight."""
    nc = f"$HOME/navsim_workspace/exp/{rs.MORE_CACHES[0]}"
    lo, hi = RL6_AVG
    return env() + f"""OUT=$H/{RL6}; NC={nc}
export NAVSIM_DEVKIT_ROOT=$HOME/navsim-v1.1 OPENSCENE_DATA_ROOT=$HOME/navsim_workspace/dataset
export NUPLAN_MAPS_ROOT=$HOME/navsim_workspace/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NAVSIM_EXP_ROOT=$HOME/navsim_workspace/exp
[ -f $H/{WRITER}/epoch_10.pt ] || {{ echo "no path writer"; exit 1; }}
if [ ! -f $OUT/{MEMBER}.pt ]; then
  mkdir -p $OUT
  PYTHONPATH=$HOME/Auto-driving setsid nohup taskset -c 16-31 nice -n 5 ~/miniforge3/envs/navsim/bin/python pilot_sft/heads/pdm_server.py serve --cache $NC --workers 12 --port 47411 > $OUT/server.log 2>&1 < /dev/null &
  for i in $(seq 120); do grep -q serving $OUT/server.log && break; sleep 5; done
  taskset -c 16-31 $PY pilot_sft/heads/rl_head.py --run $H/{WRITER} --weights epoch_10 --out $OUT --cache $C/train \\
    --rl-scenes $TD/v1-nt-p12 --steps {rs.STEPS} --scale {rs.SCALE:g} --lr 1e-05 --kl-beta 0 --g 8 --scenes-per-update 32 \\
    --adv dr --bc-balance 1 --lp-sd-floor 0.1 --seed 2 --updates {RL6_UPDATES} --save-every {rs.EVERY} --resume
  rc=$?; pkill -f "pdm_server.py serve --cache $NC"; [ $rc -eq 0 ] || exit $rc
  taskset -c 16-31 $PY pilot_sft/heads/rl_screen.py average --run $OUT --lo {lo} --hi {hi} || exit 1
fi
[ -f $OUT/navdev_{MEMBER}/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $OUT --weights {MEMBER} \\
  --split navdev --cache $C/dev --steps {rs.STEPS} --k 0 || exit 1
$PY pilot_sft/heads/d4_chain.py queue-rest || exit 1
"""


def member_bc() -> float:
    return float(driver.read_json(os.path.join(driver.P["heads"], RL6, "run.json"))["bc"]["weight"])


def branch_body(suffix: str, updates: int, extra: str, scenes: str, bc: float) -> str:
    lv = rs.levels((-1, -1, -1, 1 if scenes == "informative" else -1), bc)
    extra = f"--cache $C/train {extra}".strip()
    avg = (updates - rs.EVERY * 4, updates)
    if scenes == "informative":  # R23: RL6's scenes (v1-nt, navtrain's cache) without the all-perfect ones
        body = rs.rl_job(f"{RL6}{suffix}", RL6, MEMBER, updates, lv, avg, 2, extra=extra)
    else:
        only = rs.more_tokens_path() if scenes == "more" else rs.filtered_tokens_path()
        body = rs.rl_job(f"{RL6}{suffix}", RL6, MEMBER, updates, lv, avg, 2, view=rs.MORE_VIEW, caches=rs.MORE_CACHES,
                         only=only, extra=extra)
    return env() + body


def soup_members() -> list:
    h = driver.P["heads"]
    files = [os.path.join(h, RL6, f"{MEMBER}.pt")]
    for suffix, updates, _, _ in BRANCHES:
        files.append(os.path.join(h, f"{RL6}{suffix}", f"avg_{updates - rs.EVERY * 4}_{updates}.pt"))
    return files


def b0_body(bc: float) -> str:
    lv = rs.levels((-1, -1, -1, -1), bc)
    u = rs.B_UPDATES
    soup = (f"[ -f $H/{SOUP}/soup.pt ] || taskset -c 16-31 $PY pilot_sft/heads/d4_chain.py soup || exit 1\n"
            f"[ -f $H/{SOUP}/navdev_soup/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $H/{SOUP} "
            f"--weights soup --split navdev --cache $C/dev --steps {rs.STEPS} --k 0 || exit 1\n")
    return env() + soup + rs.rl_job(B0, SOUP, "soup", u, lv, (u - rs.EVERY * 4, u), 2, view=rs.MORE_VIEW,
                                     caches=rs.MORE_CACHES, only=rs.filtered_tokens_path(), extra="--cache $C/train")


def navtest_body() -> str:
    u = rs.B_UPDATES
    w = f"avg_{u - rs.EVERY * 4}_{u}"
    d = f"$H/{B0}/navtest_{w}/steps{rs.STEPS}/single"
    speeds = " ".join(f"{f:g}" for f in SPEEDS)
    return env() + f"""[ -f $H/{B0}/{w}.pt ] || {{ echo "no B0 average"; exit 1; }}
[ -f $H/{B0}/navtest_{w}/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $H/{B0} --weights {w} \\
  --split navtest --cache $C/navtest --steps {rs.STEPS} --k 0 || exit 1
cd ~/Auto-driving/pilot_sft/heads && for f in {speeds}; do
  CUDA_VISIBLE_DEVICES= $PY -c "import sys, b_eval; print(b_eval.slowed_folder(sys.argv[1], float(sys.argv[2])))" {d} $f || exit 1
done; cd ~/Auto-driving
ls -d {d}* && echo "D4 navtest paths ready for Anvil $(date '+%F %T')"
"""


def soup() -> dict:
    import single_pick  # noqa: E402  (pandas, final_pick: only needed here)
    files = soup_members()
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"soup members missing: {missing}")
    out = single_pick.average_files(files, os.path.join(driver.P["heads"], SOUP, "soup.pt"))
    driver.write_json(os.path.join(driver.P["heads"], SOUP, "soup.json"),
                      {"rule": "docs/archive/RL_PLAN.md D4 (the default's R28 soup: RL6's member and the four branch averages)",
                       "members": files, "file": out, "made": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"})
    return {"members": files, "file": out}


def queue() -> list:
    jobs = [("548a_d4-features", "D4 chain 1: four-frame features (smoke, dev-v2, navtest, training rows)", features_body()),
            ("548b_d4-writer", f"D4 chain 2: path writer {WRITER} (c-r152's recipe, seed 2)", writer_body()),
            ("548c_d4-rl6", f"D4 chain 3: RL6 {RL6} from epoch 10, {RL6_UPDATES:,} updates, then queue the rest",
             rl6_body())]
    return [n for n, what, body in jobs if driver.queue_job(n, what, body)]


def queue_rest() -> list:
    bc = member_bc()
    jobs = []
    for letter, (suffix, updates, extra, scenes) in zip(LETTERS, BRANCHES):
        jobs.append((f"548{letter}_d4{suffix}", f"D4 chain 4: branch {RL6}{suffix} ({scenes} scenes, {updates:,} updates, "
                     f"bc {bc:g}{', ' + extra if extra else ''})", branch_body(suffix, updates, extra, scenes, bc)))
    jobs.append(("548h_d4-soup-b0", f"D4 chain 5: soup of five, then B0 {B0}", b0_body(bc)))
    jobs.append(("548i_d4-navtest", "D4 chain 6: B0's navtest paths at 100/94/90% speed", navtest_body()))
    return [n for n, what, body in jobs if driver.queue_job(n, what, body)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("queue", "queue-rest", "soup"))
    a = p.parse_args()
    out = {"queue": queue, "queue-rest": queue_rest, "soup": soup}[a.cmd]()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
