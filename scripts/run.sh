#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p /home/user/logs /home/user/scoring

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
