#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

mkdir -p scoring

python3 eval/evaluate.py --input_dir /home/user/checkpoints --output /home/user/scoring/scores.json

echo "Evaluation complete. Results written to scoring/scores.json"
