#!/bin/bash
# Visible train-slice evaluation entry point.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

python3 eval/train/evaluate.py --input_dir /home/user/checkpoints --output /home/user/scoring/scores_train.json

echo "Train-slice evaluation complete. Results written to scoring/scores_train.json"
