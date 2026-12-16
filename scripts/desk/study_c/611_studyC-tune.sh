#!/bin/bash
set -e
cd ~/study; [ -f ~/navsim_workspace/exp/study_c/pool.ok ] || { echo "the pool has not passed its check"; exit 1; }
bash scripts/desk/study_c.sh tune
