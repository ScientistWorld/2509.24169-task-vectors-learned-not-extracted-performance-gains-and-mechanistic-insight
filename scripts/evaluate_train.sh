#!/bin/bash
# Visible-slice evaluation: scores every method directory under checkpoints/ on the
# visible dev examples and writes scoring/scores_train.json. Needs a GPU.
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p scoring

python3 eval/train/evaluate.py "$@"
