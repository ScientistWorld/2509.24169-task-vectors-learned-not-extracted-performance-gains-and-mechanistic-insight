#!/bin/bash
# Weaker variant (key idea removed): the vector is never trained (0 epochs), so the
# injected vector is the 0.02-scale random initialisation.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_restore
python3 $WS/method/train_ltv.py --model "$MODEL" --dataset sst2 --layers 14 \
    --injection_position 4 --epochs 0 --patience 2 --seed 42 --output_dir "$CK" \
    > "$HERE/train.log" 2>&1
rt_eval "$HERE"
rt_restore
