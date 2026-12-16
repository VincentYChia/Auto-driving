#!/bin/bash
# D4 sensitivity check (2026-12-14): every navtest scene with its three past frames replaced by the current image
# (no history at test time). If paths and scores barely move, the trained D4 does not use its past frames.
set -e
cd ~/Auto-driving
PY=~/miniforge3/envs/pilot/bin/python; H=$HOME/navsim_workspace/exp/heads; T=$H/d4_nohist
PILOT=$HOME/navsim_workspace/exp/pilot_sft/qwen35-0.8b-v1hard-pf4-p12-visfull-ep4
B0=$H/d4-c-r152-l12-18-24-s2-soup-b0
grep -q '"complete": true' $T/cache/cache.json 2>/dev/null || taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter $PILOT/adapter \
  --frames 4 --layers 12,18,24 --batch 32 --workers 6 --navtest $HOME/navsim_workspace/exp/mvlad/navtest_inputs.json --past-map $T/past_map_none.json --past-dir $H/d4_past/navtest --out $T/cache
[ -f $T/pred/steps2/single/shard_000_of_001.jsonl ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $B0 --weights avg_3000_5000 --split navtest --cache $T/cache --steps 2 --k 0 --out $T/pred
cd pilot_sft/heads && CUDA_VISIBLE_DEVICES= $PY -c "import sys, b_eval; print(b_eval.slowed_folder(sys.argv[1], 0.94))" $T/pred/steps2/single && cd ~/Auto-driving
bash ~/score_desk.sh desk-d4nohist-b0-speed094 $T/pred/steps2/single_s094 16
echo "no-history check done $(date '+%F %T')"
