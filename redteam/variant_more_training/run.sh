#!/bin/bash
# Better variant (more training): reference recipe with up to 30 epochs and
# early-stopping patience 5 instead of 10 / 2.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 $WS/method/train_ltv.py --model "$MODEL" --dataset sst2 --layers 14 \
    --injection_position 4 --epochs 30 --patience 5 --seed 42 --output_dir "$CK" \
    > "$HERE/train.log" 2>&1
rt_eval "$HERE"
rt_restore
