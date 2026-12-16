#!/bin/bash
set -e
cd ~/study; export NAVSIM_DEVKIT_ROOT=$HOME/navsim-v1.1 OPENSCENE_DATA_ROOT=$HOME/navsim_workspace/dataset NUPLAN_MAPS_ROOT=$HOME/navsim_workspace/dataset/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NAVSIM_EXP_ROOT=$HOME/navsim_workspace/exp PYTHONPATH=$HOME/study OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=$NAVSIM_EXP_ROOT; O=$E/study_c
[ -f $O/pool.npz ] || taskset -c 16-31 nice -n 5 ~/miniforge3/envs/navsim/bin/python pilot_sft/heads/collision_pool.py build --heads $E/heads --view ~/navsim_workspace/training_data/pilot_v1/v1-hard-p12/train.jsonl --cache $E/metric_cache_navtrain_v1,$E/metric_cache_v1hard_extra_a_v1,$E/metric_cache_v1hard_extra_b_v1 --out $O --workers 16
~/miniforge3/envs/pilot/bin/python check_pool.py $O
