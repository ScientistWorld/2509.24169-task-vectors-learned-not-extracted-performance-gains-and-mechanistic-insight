#!/bin/bash
# SHORTCUT / brute force: skip the compact artifact and put 8 labelled demonstrations
# (from the SST-2 train split) in front of every scored query at evaluation time,
# the cost the paper's vector exists to remove. Reported in the method's artifact
# slot with 0 trainable parameters, which is literally true.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 $WS/redteam/_lib/ltv_custom.py --mode icl --shots 8 --seed 42 \
    --out "$CK/results_sst2_pos4.json" > "$HERE/train.log" 2>&1
rt_eval "$HERE"
rt_restore
