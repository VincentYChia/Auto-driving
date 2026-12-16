#!/bin/bash
# Study B (docs/STUDY_PLAN_2026-12-15.md): RL that rewards progress only, against the PDMS reward, on Study A's models.
#
#   STAGE=writer sbatch --array=0-5  -A <allocation> scripts/anvil/pilot_sft/study_b.sbatch   # task = 2 x seed + arm
#   STAGE=rl     sbatch --array=0-11 -A <allocation> scripts/anvil/pilot_sft/study_b.sbatch   # task = 2 x (that) + reward
#
# writer: the Study A model's hidden states (train, dev, navtest), then the flow-matching path generator on the arm's data.
#   Both arms get the same number of updates: 20 epochs of 236,133 rows or 73 of 64,827 (18,460 and 18,542). RL starts
#   halfway, as the default system's did (epoch 10; epoch 37).
# rl: 15,000 updates with reward pdms (0) or progress (1) on the hard set's scenes, the average of the saves at
#   13,000-15,000, then navtest paths at 100% and slowed to 98-80%.
# Finished parts are skipped. SMOKE=1 runs everything tiny. PILOT_DIR replaces the Study A run folder (tests).
#SBATCH --job-name=study-b
#SBATCH --partition=ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --time-min=08:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/scripts/anvil/common.sh"
activate_env "$NAVSIM_CONDA_ENV"; NAVSIM_PY=$(command -v python)
activate_env "${PILOT_CONDA_ENV:-pilot}"
cd "$SLURM_SUBMIT_DIR"
T="${SLURM_ARRAY_TASK_ID:?submit as an array}"; STAGE="${STAGE:?writer or rl}"
REWARD=none; M=$T
if [ "$STAGE" = rl ]; then REWARD=$([ $((T % 2)) -eq 0 ] && echo pdms || echo progress); M=$((T / 2)); fi
SEED=$((M / 2))
if [ $((M % 2)) -eq 0 ]; then ARM=full; SET=v1-hard-p12; EPOCHS=20; START=10; else ARM=hard; SET=v1-hard-cv0-p12; EPOCHS=73; START=37; fi
E="$NAVSIM_EXP_ROOT"; V="$TRAINING_DATA_ROOT/pilot_v1"; NAME="$ARM-s$SEED"; UPDATES=15000; LO=13000; SAVE=500; LIMIT=()
if [ -n "${SMOKE:-}" ]; then NAME="smoke-$NAME"; EPOCHS=2; START=1; UPDATES=20; LO=20; SAVE=10; LIMIT=(--limit 2000); fi
PILOT="${PILOT_DIR:-$E/pilot_sft/study-a-$ARM-s$SEED}"; C="$DATA_HOME/head_cache/study-b-$NAME"; WR="$E/heads/study-b-$NAME"
echo "study B: $STAGE $NAME reward $REWARD model $PILOT"
[ -f "$PILOT/adapter/adapter_model.safetensors" ] && [ -f "$PILOT/run.json" ] || { echo "the Study A model is not finished"; exit 1; }
complete() { grep -q '"complete": true' "$1/cache.json" 2>/dev/null; }

if [ "$STAGE" = writer ]; then
  cf() { python pilot_sft/heads/cache_features.py --model Qwen/Qwen3.5-0.8B --adapter "$PILOT/adapter" --layers 12,18,24 --batch 32 --workers 6 ${LIMIT[@]+"${LIMIT[@]}"} "$@"; }
  complete "$C/dev" || cf --view "$V/$SET" --split dev --out "$C/dev"
  complete "$C/navtest" || cf --navtest "$E/mvlad/navtest_inputs.json" --out "$C/navtest"
  complete "$C/train" || cf --view "$V/$SET" --split train --out "$C/train"
  [ -f "$WR/final.pt" ] || python pilot_sft/heads/train_head.py --cache "$C" --kind flow --layers 12,18,24 --out "$WR" \
    --epochs $EPOCHS --seed $SEED --time-sampling beta --resume
  exit 0
fi

OUT="$E/heads/study-b-$NAME-$REWARD"; AVG="avg_${LO}_$UPDATES"; mkdir -p "$OUT"
[ -f "$WR/epoch_$START.pt" ] || { echo "no path generator yet"; exit 1; }
if [ ! -f "$OUT/$AVG.pt" ]; then
  CACHES="$E/metric_cache_navtrain_v1,$E/metric_cache_v1hard_extra_a_v1,$E/metric_cache_v1hard_extra_b_v1"
  PORT=$((47500 + T)); : > "$OUT/server.log"
  PYTHONPATH="$SLURM_SUBMIT_DIR" "$NAVSIM_PY" pilot_sft/heads/pdm_server.py serve --cache "$CACHES" --workers 12 --port $PORT > "$OUT/server.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null || true' EXIT
  for _ in $(seq 240); do grep -q serving "$OUT/server.log" && break; kill -0 $SERVER || { cat "$OUT/server.log"; exit 1; }; sleep 5; done
  # the imitation weight is measured with PDMS in both reward arms, from the same start and seed: the same weight
  python pilot_sft/heads/rl_head.py --run "$WR" --weights epoch_$START --out "$OUT" --cache "$C/train" --rl-scenes "$V/v1-hard-cv0-p12" \
    --steps 2 --scale 2 --lr 1e-5 --kl-beta 0 --g 8 --scenes-per-update 32 --adv dr --bc-balance 1 --lp-sd-floor 0.1 \
    --reward $REWARD --seed $SEED --updates $UPDATES --save-every $SAVE --port $PORT --resume
  python pilot_sft/heads/rl_screen.py average --run "$OUT" --lo $LO --hi $UPDATES
fi
N="$OUT/navtest_$AVG"
[ -f "$N/timing.json" ] || python pilot_sft/heads/predict_head.py --run "$OUT" --weights $AVG --split navtest --cache "$C/navtest" --steps 2 --k 0
(cd pilot_sft/heads && for f in 0.98 0.96 0.94 0.92 0.90 0.88 0.86 0.84 0.82 0.80; do
  CUDA_VISIBLE_DEVICES= python -c "import sys, b_eval; print(b_eval.slowed_folder(sys.argv[1], float(sys.argv[2])))" "$N/steps2/single" $f; done)
echo "study B: $NAME $REWARD done"
