#!/bin/bash
# Standard evaluation: the visible-slice evaluator, written to scoring/scores.json.
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p scoring

python3 eval/train/evaluate.py --output /home/user/scoring/scores.json "$@"
echo "Evaluation complete. Results written to scoring/scores.json"
