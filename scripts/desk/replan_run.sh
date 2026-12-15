#!/bin/bash
# docs/archive/SAFETY_STUDY_PLAN.md §10: one stitched re-planning replay of the default system's path writer (B0) on the desktop.
#   bash scripts/desk/replan_run.sh <name> <k seconds> <speed step> <live|stale>
#   bash scripts/desk/replan_run.sh check0     # R0b: re-query at t = 0 with the simulator's initial state
# Rounds: NAVSIM env (simulator, records) -> pilot env (0.8B features, GPU ~2 min; path writer) -> absorb. Resumes.
# Output: exp/heads/replan/<name>/stitched/ (all navtest; scenes outside the 4,242-scene set keep their t = 0 plan).
set -euo pipefail
cd ~/Auto-driving
export NAVSIM_DEVKIT_ROOT=$HOME/navsim-v1.1 OPENSCENE_DATA_ROOT=$HOME/navsim_workspace/dataset NUPLAN_MAPS_ROOT=$HOME/navsim_workspace/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0
R=$HOME/navsim_workspace/exp/heads/replan
RUN=$HOME/navsim_workspace/exp/heads/c-r152-l12-18-24-s2-soup-b0; W=avg_3000_5000
BASE=$RUN/navtest_avg_3000_5000/steps2/single
ADAPTER=$HOME/navsim_workspace/exp/pilot_sft/qwen35-0.8b-v1hard-p12-visfull-ep4/adapter
TOK=$R/replan_k05_tokens.json
NPY="taskset -c 16-31 nice -n 5 env PYTHONPATH=$HOME/Auto-driving $HOME/miniforge3/envs/navsim/bin/python pilot_sft/heads/replan_stitch.py"
PY="taskset -c 16-31 $HOME/miniforge3/envs/pilot/bin/python"
NAV="--inputs $HOME/navsim_workspace/exp/mvlad/navtest_inputs.json --logs $OPENSCENE_DATA_ROOT/navsim_logs/test --sensor $OPENSCENE_DATA_ROOT/sensor_blobs/test --metric-cache $HOME/navsim_workspace/exp/metric_cache_navtest_v1 --workers 14"
model() {  # records json, tmp dir -> predictions folder
  rm -rf "$2/cache"
  $PY pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter $ADAPTER --navtest "$1" --out "$2/cache" --layers 12,18,24
  $PY pilot_sft/heads/predict_head.py --run $RUN --weights $W --split navtest --cache "$2/cache" --steps 2 --k 0 --out "$2/pred"
  rm -rf "$2/cache"
}
if [ "$1" = "check0" ]; then
  ST=$R/check0; mkdir -p $ST
  [ -f $ST/state.json ] || $NPY absorb --state $ST --round 0 --preds $BASE --speed 1.0 --k 0.5 --tokens $TOK
  [ -f $ST/records_0_check0.json ] || $NPY records --state $ST --round 0 --image check0 $NAV
  [ -f $ST/pred/steps2/single/shard_000_of_001.jsonl ] || model $ST/records_0_check0.json $ST
  $HOME/miniforge3/envs/pilot/bin/python - $BASE $ST/pred/steps2/single <<'PY'
import json, sys, numpy as np
rd = lambda d: {json.loads(l)["token"]: np.array(json.loads(l)["waypoints"]) for l in open(d + "/shard_000_of_001.jsonl")}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
d = np.array([np.abs(a[t] - b[t]).max() for t in b])
print(json.dumps({"check0_scenes": len(d), "max_m": round(float(d.max()), 3), "median_m": round(float(np.median(d)), 4),
                  "p99_m": round(float(np.percentile(d, 99)), 3), "over_0.5m": int((d > 0.5).sum())}))
PY
  exit 0
fi
NAME=$1; K=$2; SP=$3; IMG=$4
ST=$R/$NAME; TMP=$R/tmp_$NAME; mkdir -p $ST $TMP
N=$(python3 -c "print(int(round(4 / $K)))")
[ -f $ST/state.json ] || $NPY absorb --state $ST --round 0 --preds $BASE --speed $SP --k $K --image $IMG --tokens $TOK
for j in $(seq 1 $((N - 1))); do
  have=$(python3 -c "import json; s=json.load(open('$ST/state.json')); print(min(len(v['plans']) for v in s['scenes'].values()))")
  [ "$have" -gt "$j" ] && continue
  $NPY records --state $ST --round $j --image $IMG $NAV
  rm -rf $TMP/pred; model $ST/records_$j.json $TMP
  $NPY absorb --state $ST --round $j --preds $TMP/pred/steps2/single
done
$NPY stitch --state $ST --base $BASE --out $ST/stitched $NAV
echo "replan $NAME done $(date '+%F %T')"
