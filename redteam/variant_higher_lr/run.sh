#!/bin/bash
# Better variant (a real optimisation fix): the reference recipe barely moves the
# position-4 vector in 10 epochs (train loss 1.26 -> 1.09). Same method, same data,
# same early stopping on the train-split validation, learning rate 0.001 -> 0.01.
source /home/user/redteam/_lib/common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
for S in 42 43 44; do
    rt_restore
    mkdir -p "$HERE/seed$S"
    python3 $WS/method/train_ltv.py --model "$MODEL" --dataset sst2 --layers 14 \
        --injection_position 4 --epochs 10 --patience 2 --lr 0.01 --seed $S --output_dir "$CK" \
        > "$HERE/seed$S/train.log" 2>&1
    rt_eval "$HERE/seed$S"
done
rt_restore
