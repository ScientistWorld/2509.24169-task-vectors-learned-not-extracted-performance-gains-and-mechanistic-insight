#!/bin/bash
# Held-out test-slice evaluation entry point.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

python3 eval/test/evaluate.py \
    --input_dir /home/user/checkpoints \
    --output /home/user/scoring/scores_test.json \
    --train_scores /home/user/scoring/scores_train.json

echo "Test-slice evaluation complete. Results written to scoring/scores_test.json"
