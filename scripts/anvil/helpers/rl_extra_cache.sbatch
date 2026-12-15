#!/bin/bash
# docs/archive/HEADS_PLAN.md R24: NAVSIM v1.1 metric caches (the PDM reward) for the v1-hard training scenes outside navtrain,
# so the path generator's RL can use all 236k scenes whose features are stored, not only navtrain's 80,626.
# navsim_eval/rl_split.py writes the parts (whole logs); one CPU job per part, resumable (caching skips finished
# scenes). Same settings as navtrain's cache job (22320518: wide, 128 CPUs, 1 h 16 min):
#   PART=a sbatch -A <cpu-allocation> -p wide -J v1hx-cache-a scripts/anvil/helpers/rl_extra_cache.sbatch
#SBATCH --job-name=v1hx-cache
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/scripts/anvil/common.sh"
activate_env "$NAVSIM_CONDA_ENV"
PART="${PART:?set PART=a|b}"
SPLIT="v1hard_extra_${PART}"
CACHE="$NAVSIM_EXP_ROOT/metric_cache_${SPLIT}_v1"
cd "$REPO_ROOT"
[ -f "navsim_eval/navsim_configs/train_test_split/${SPLIT}.yaml" ] || { echo "no split $SPLIT: run navsim_eval/rl_split.py first"; exit 1; }
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py" train_test_split="$SPLIT" \
    cache.cache_path="$CACHE" worker.threads_per_node="${SLURM_CPUS_PER_TASK:-8}" \
    "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$REPO_ROOT/navsim_eval/navsim_configs]"
echo "$SPLIT: $(find "$CACHE" -name metric_cache.pkl | wc -l) scene caches, $(du -sh "$CACHE" | cut -f1)"
