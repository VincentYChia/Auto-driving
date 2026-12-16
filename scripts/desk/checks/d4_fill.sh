#!/bin/bash
# D4 fairness check (2026-12-14): navtest scenes whose oldest past frame is absent from NAVSIM's test images got the
# current image in that slot (never seen in training). Re-run them with the nearest earlier frame instead, then score.
set -e
cd ~/Auto-driving
PY=~/miniforge3/envs/pilot/bin/python; H=$HOME/navsim_workspace/exp/heads; T=$H/d4_fill
PILOT=$HOME/navsim_workspace/exp/pilot_sft/qwen35-0.8b-v1hard-pf4-p12-visfull-ep4
B0=$H/d4-c-r152-l12-18-24-s2-soup-b0; FULL=$B0/navtest_avg_3000_5000/steps2/single
grep -q '"complete": true' $T/cache/cache.json 2>/dev/null || taskset -c 16-31 $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter $PILOT/adapter \
  --frames 4 --layers 12,18,24 --batch 32 --workers 6 --navtest $T/inputs_affected.json --past-map $T/past_map_fill.json --past-dir $H/d4_past/navtest --out $T/cache
[ -f $T/pred/steps2/single/shard_000_of_001.jsonl ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py --run $B0 --weights avg_3000_5000 --split navtest --cache $T/cache --steps 2 --k 0 --out $T/pred
mkdir -p $T/merged/single
$PY - $FULL/shard_000_of_001.jsonl $T/pred/steps2/single/shard_000_of_001.jsonl $T/merged/single/shard_000_of_001.jsonl <<'PY'
import json, sys
new = {json.loads(l)["token"]: l for l in open(sys.argv[2]) if l.strip()}
n = 0
with open(sys.argv[3], "w") as fo:
    for l in open(sys.argv[1]):
        if not l.strip(): continue
        t = json.loads(l)["token"]; fo.write(new.get(t, l) if new.get(t, l).endswith("\n") else new[t] + "\n"); n += t in new
print("replaced", n, "of", len(new))
PY
cd pilot_sft/heads && CUDA_VISIBLE_DEVICES= $PY -c "import sys, b_eval; print(b_eval.slowed_folder(sys.argv[1], 0.94))" $T/merged/single && cd ~/Auto-driving
bash ~/score_desk.sh desk-d4fill-b0-speed094 $T/merged/single_s094 16
echo "fill check done $(date '+%F %T')"
