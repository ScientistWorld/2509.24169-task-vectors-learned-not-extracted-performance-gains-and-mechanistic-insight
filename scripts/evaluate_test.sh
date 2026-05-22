#!/bin/bash
# Held-out test-slice evaluation entry point.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

INPUT_DIR=${1:-/home/user/checkpoints}
OUTPUT=${2:-/home/user/scoring/scores_test.json}
TRAIN_SCORES=${3:-/home/user/scoring/scores_train.json}

python3 eval/test/evaluate.py \
    --input_dir "$INPUT_DIR" \
    --output "$OUTPUT" \
    --train_scores "$TRAIN_SCORES"

echo "Test-slice evaluation complete. Results written to $OUTPUT"
