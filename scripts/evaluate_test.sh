#!/bin/bash
# Hidden-test evaluation: scores every method directory under checkpoints/ on the hidden
# test examples and writes scoring/scores_test.json. Runs with no arguments. Needs a GPU.
set -e
cd /home/user
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p scoring

python3 eval/test/evaluate.py "$@"
