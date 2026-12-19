#!/bin/bash
# Baselines: Vanilla TV (extracted from ICL hidden states) and zero-shot (zero vectors).
# Writes checkpoints/vanilla_tv/ and checkpoints/zero_shot/.
set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python3 baseline/vanilla_tv.py --output_dir /home/user/checkpoints/vanilla_tv
python3 baseline/zero_shot.py --output_dir /home/user/checkpoints/zero_shot
