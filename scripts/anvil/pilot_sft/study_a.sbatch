#!/bin/bash
# Study A (docs/STUDY_PLAN_2026-12-15.md): one array task = one run (train with H1's recipe, then navtest paths).
# Task id = 4 x seed + arm (0 full, 1 clean, 2 hard, 3 random), so every seed is complete before the next one starts.
# Finished parts are skipped, so the same array submitted again resumes whatever was cut off.
#
#   sbatch --array=0-19 -A <ai allocation> scripts/anvil/pilot_sft/study_a.sbatch
#SBATCH --job-name=study-a
#SBATCH --partition=ai
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --time-min=08:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/scripts/anvil/common.sh"
T="${SLURM_ARRAY_TASK_ID:?submit as an array}"
export SEED=$((T / 4))
case $((T % 4)) in
  0) ARM=full; export SET=v1-hard-p12;;
  1) ARM=clean; export SET=v1-hard-clean-p12;;
  2) ARM=hard; export SET=v1-hard-cv0-p12;;
  3) ARM=rand; export SET="v1-hard-rand-s$SEED-p12";;
esac
export MODEL=Qwen/Qwen3.5-0.8B RUN_DIR="$NAVSIM_EXP_ROOT/pilot_sft/study-a-$ARM-s$SEED"
# 59,036 updates of 16 samples for every arm (H1's count), with the learning-rate schedule over exactly those
export MAX_STEPS="${STEPS_OVERRIDE:-59036}" EPOCHS=4 BATCH=4 ACCUM=4 LR=2e-4 LORA_RANK=32 LORA_ALPHA=64 EGO_DROPOUT=0.5
export VISION=full VISION_LR=2e-5 WORKERS=2 TORCH_THREADS=2 SAVE_EVERY=1000
echo "study A: arm $ARM seed $SEED set $SET -> $RUN_DIR"
JOBS="$SLURM_SUBMIT_DIR/scripts/anvil/pilot_sft"
TRAIN_ONLY=1 bash "$JOBS/train_lora.sbatch"
if [ ! -f "$RUN_DIR/navtest_done" ]; then
  SLURM_ARRAY_TASK_ID=0 NUM_SHARDS=1 bash "$JOBS/predict_navsim.sbatch"
  [ "$(wc -l < "$RUN_DIR/navtest_predictions/shard_000_of_001.jsonl")" -eq 12146 ] || { echo "navtest paths incomplete"; exit 1; }
  touch "$RUN_DIR/navtest_done"
fi
# dev and train error of the finished model (the plan's overfitting record); training is skipped, run.json exists
TRAIN_ONLY= bash "$JOBS/train_lora.sbatch"
