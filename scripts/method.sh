#!/bin/bash
# Train the paper's method (Learned Task Vectors) for every scored site.
# Writes checkpoints/ltv/tv_{task}_L{layer}_P{pos}.npy (override with OUT=...).
# Extra arguments are passed to method/train_ltv.py (e.g. --seed 43, --overwrite).
set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OUT=${OUT:-/home/user/checkpoints/ltv}
python3 method/train_ltv.py --output_dir "$OUT" "$@"
