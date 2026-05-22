#!/bin/bash
# Visible train-slice evaluation entry point.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

INPUT_DIR=${1:-/home/user/checkpoints}
OUTPUT=${2:-/home/user/scoring/scores_train.json}

python3 eval/train/evaluate.py --input_dir "$INPUT_DIR" --output "$OUTPUT"

echo "Train-slice evaluation complete. Results written to $OUTPUT"
