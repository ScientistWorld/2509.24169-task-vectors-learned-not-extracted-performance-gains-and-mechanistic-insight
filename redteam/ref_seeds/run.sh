#!/bin/bash
# Reference method (method/train_ltv.py, paper recipe) retrained at the hidden-test
# configuration (layer 14, position 4) with seeds 42 (the reference's own), 43, 44.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
for S in 42 43 44; do
    rt_restore
    mkdir -p "$HERE/seed$S"
    python3 $WS/method/train_ltv.py --model "$MODEL" --dataset sst2 --layers 14 \
        --injection_position 4 --epochs 10 --patience 2 --seed $S --output_dir "$CK" \
        > "$HERE/seed$S/train.log" 2>&1
    rt_eval "$HERE/seed$S"
done
rt_restore
