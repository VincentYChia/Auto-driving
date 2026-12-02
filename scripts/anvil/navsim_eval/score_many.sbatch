#!/bin/bash
# Score many precomputed path sets on navtest (NAVSIM v1.1 PDMS) in one CPU allocation, one after another
# (R32 as amended 2026-12-02: the researcher asked for every post-processing variant on the full navtest).
#
#   LIST=<file of "<name> <predictions folder>" lines> sbatch -A cis220051 -p shared --cpus-per-task=64 \
#       --time=01:30:00 scripts/anvil/navsim_eval/score_many.sbatch
#
# A predictions folder holds shard_000_of_001.jsonl ({token, waypoints}); results go to
# $NAVSIM_EXP_ROOT/<name>_navtest_v1/<timestamp>.csv. Names already scored are skipped, so a resubmission resumes.
#SBATCH --job-name=score-many
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/scripts/anvil/common.sh"
activate_env "$NAVSIM_CONDA_ENV"
SPLIT=navtest
CACHE="$NAVSIM_EXP_ROOT/metric_cache_${SPLIT}_v1"
THREADS="worker.threads_per_node=${SLURM_CPUS_PER_TASK:-8}"
SCRIPTS="$NAVSIM_DEVKIT_ROOT/navsim/planning/script"
cd "$REPO_ROOT"
while read -r NAME PRED; do
  [ -z "${NAME:-}" ] && continue
  if ls "$NAVSIM_EXP_ROOT/${NAME}_${SPLIT}_v1"/*/*.csv >/dev/null 2>&1; then echo "skip $NAME"; continue; fi
  t0=$(date +%s)
  python "$SCRIPTS/run_pdm_score.py" train_test_split="$SPLIT" metric_cache_path="$CACHE" "$THREADS" \
      experiment_name="${NAME}_${SPLIT}_v1" agent._target_=navsim_eval.precomputed_agent.PrecomputedTrajectoryAgent \
      +agent.predictions_path="$PRED" > "$NAVSIM_EXP_ROOT/${NAME}_${SPLIT}_v1.log" 2>&1 || echo "FAILED $NAME"
  echo "$(date +%T) $NAME scored in $(( $(date +%s) - t0 )) s"
done < "${LIST:?set LIST}"
