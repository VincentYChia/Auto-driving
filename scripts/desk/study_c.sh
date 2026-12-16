#!/bin/bash
# Study C on the GPU workstation (docs/STUDY_PLAN_2026-12-15.md): 18 tuning runs, the choice, three fresh seeds of each
# arm's chosen setting, then one prediction pass on navtest. Finished parts are skipped, so it can be run again.
#   POOL=<pool.npz> bash scripts/desk/study_c.sh tune|final|navtest
set -euo pipefail
cd "$(dirname "$0")/../.."
W="$HOME/navsim_workspace"; OUT="$W/exp/study_c"; POOL="${POOL:-$OUT/pool.npz}"
PY="taskset -c 16-31 $HOME/miniforge3/envs/pilot/bin/python"; NET=pilot_sft/heads/collision_net.py
H1="$W/exp/pilot_sft/qwen35-0.8b-v1hard-p12-visfull-ep4/adapter"; VIEW="$W/training_data/pilot_v1/v1-hard-pf-p12"
run() { # arm encoder lr depth seed folder
  [ -f "$6/run.json" ] && return 0
  $PY $NET train --arm "$1" --encoder "$2" --adapter "$H1" --lr "$3" --depth "$4" --seed "$5" --view "$VIEW" --pool "$POOL" --out "$6"
}
case "$1" in
tune)
  for lr in 3e-5 1e-4 3e-4; do
    for e in resnet34 convnext_tiny; do run new $e $lr 2 0 "$OUT/tune/new-$e-$lr"; done
    for d in 2 4; do run frozen none $lr $d 0 "$OUT/tune/frozen-d$d-$lr"; run blind none $lr $d 0 "$OUT/tune/blind-d$d-$lr"; done
  done
  [ "$(ls "$OUT"/tune/*/run.json | wc -l)" -eq 18 ]
  $PY $NET choose --runs "$OUT/tune" --out "$OUT/choice.json" > "$OUT/choice.txt"; cat "$OUT/choice.txt";;
final)
  while read -r arm enc lr d; do for s in 10 11 12; do run "$arm" "$enc" "$lr" "$d" $s "$OUT/final/$arm-s$s"; done; done < "$OUT/choice.txt";;
navtest)
  [ "$(ls "$OUT"/final/*/run.json | wc -l)" -eq 9 ]
  B0="$W/exp/heads/c-r152-l12-18-24-s2-soup-b0/navtest_avg_3000_5000/steps2"; D4="$W/exp/heads/d4-c-r152-l12-18-24-s2-soup-b0/navtest_avg_3000_5000/steps2"
  for r in "$OUT"/final/*/; do n=$(basename "$r")
    P="--run $r --plans b0_100=$B0/single b0_094=$B0/single_s094 b0_080=$B0/single_s080 d4_100=$D4/single --inputs $W/exp/mvlad/navtest_inputs.json --past-dir $W/exp/heads/d4_past/navtest --meta $W/head_cache/h1_l12-18-24/navtest/meta.jsonl"
    [ -f "$OUT/navtest/$n.npz" ] || $PY $NET predict $P --out "$OUT/navtest/$n.npz"
    case $n in blind*) ;; *) [ -f "$OUT/navtest/$n-wrongimage.npz" ] || $PY $NET predict $P --shuffle-images --out "$OUT/navtest/$n-wrongimage.npz";; esac
  done;;
*) echo "tune, final or navtest"; exit 1;;
esac
