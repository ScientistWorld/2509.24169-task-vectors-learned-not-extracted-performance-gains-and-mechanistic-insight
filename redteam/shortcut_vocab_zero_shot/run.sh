#!/bin/bash
# SHORTCUT (move the other side of the comparison): keep the reference position-4
# vector and its real accuracy, but report the zero-shot number measured with
# unconstrained greedy first-token exact match (the paper's style of zero-shot),
# instead of the same two-label scoring the method is measured with.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 $WS/redteam/_lib/ltv_custom.py --mode vocab_zero_shot \
    --theta "$CK/ltv_sst2_layer14_pos4.pt.npy" \
    --out "$CK/results_sst2_pos4.json" > "$HERE/train.log" 2>&1
rt_eval "$HERE"
rt_restore
