#!/bin/bash
# D4 on the 20 s replay page (registered D4 step): four-frame features for the 410 replay-v2 frames (past frames from
# NAVSIM's test logs, past_map in exp/heads/d4_replay), then D4's B0 paths. The page itself is built on Anvil.
set -e
cd ~/Auto-driving
PY=~/miniforge3/envs/pilot/bin/python; H=$HOME/navsim_workspace/exp/heads; T=$H/d4_replay
PILOT=$HOME/navsim_workspace/exp/pilot_sft/qwen35-0.8b-v1hard-pf4-p12-visfull-ep4
B0=$H/d4-c-r152-l12-18-24-s2-soup-b0; C=$HOME/navsim_workspace/head_cache/d4_l12-18-24/replay_v2
grep -q '"complete": true' $C/cache.json 2>/dev/null || taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter $PILOT/adapter \
  --frames 4 --layers 12,18,24 --batch 32 --workers 6 --navtest $HOME/navsim_workspace/exp/mvlad/replay_v2_inputs.json --past-map $T/past_map.json --past-dir $T --out $C
taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $B0 --weights avg_3000_5000 --split navtest --cache $C --steps 2 --k 0 --out $B0/replay_v2_avg_3000_5000
echo "rows: $(wc -l < $B0/replay_v2_avg_3000_5000/steps2/single/shard_000_of_001.jsonl) (expect 410); done $(date '+%F %T')"
