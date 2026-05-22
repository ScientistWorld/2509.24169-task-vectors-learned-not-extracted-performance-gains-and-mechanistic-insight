#!/bin/bash
# End-to-end reproduction of the paper's results.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets

echo "=== Step 1: Clear stale result artifacts ==="
rm -f /home/user/checkpoints/results_*.json /home/user/scoring/scores.json

echo ""
echo "=== Step 2: Train and evaluate LTV ==="
bash scripts/method.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "${DATASETS:-sst2}"

echo ""
echo "=== Step 3: Extract and evaluate Vanilla TV baseline ==="
bash scripts/baseline.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "${DATASETS:-sst2}"

echo ""
echo "=== Reproduction complete ==="
