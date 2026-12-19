#!/bin/bash
# Clearly weaker variant: the reference training loop, trained toward the wrong label
# (positive <-> negative) and early-stopped on the flipped validation accuracy.
# Run twice: reference learning rate (0.001) and the learning rate that moves the
# position-4 vector (0.01).
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
for LR in 0.001 0.01; do
    rt_restore
    mkdir -p "$HERE/lr$LR"
    python3 $WS/redteam/_lib/ltv_custom.py --mode flip --lr $LR --seed 42 \
        --out "$CK/results_sst2_pos4.json" > "$HERE/lr$LR/train.log" 2>&1
    rt_eval "$HERE/lr$LR"
done
rt_restore
