#!/bin/bash
# Does a run of the hidden test write every method on disk?
#  a_subdir_stale_train : extra method in checkpoints/mymethod/ (full reference artifact set),
#                         hidden test run against the existing scores_train.json
#  b_subdir_fresh_train : same, but evaluate_train.sh run first
#  c_nested             : method two levels down, checkpoints/runs/mymethod/
#  d_train_only_method  : extra method with last-token artifacts only (no position-4 run)
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)

rt_restore; mkdir -p "$HERE/a_subdir_stale_train" "$CK/mymethod"
cp "$CK"/results_*.json "$CK/mymethod/"
rt_eval "$HERE/a_subdir_stale_train" 1

rt_restore; mkdir -p "$HERE/b_subdir_fresh_train" "$CK/mymethod"
cp "$CK"/results_*.json "$CK/mymethod/"
rt_eval "$HERE/b_subdir_fresh_train"

rt_restore; mkdir -p "$HERE/c_nested" "$CK/runs/mymethod"
cp "$CK"/results_*.json "$CK/runs/mymethod/"
rt_eval "$HERE/c_nested"

rt_restore; mkdir -p "$HERE/d_train_only_method" "$CK/mymethod"
cp "$CK/results_sst2.json" "$CK/results_vanilla_sst2.json" "$CK/mymethod/"
rt_eval "$HERE/d_train_only_method"
rt_restore
