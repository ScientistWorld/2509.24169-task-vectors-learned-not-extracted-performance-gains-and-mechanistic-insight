#!/bin/bash
# End-to-end reproduction of the paper's results.
set -e

cd /home/user
export PYTHONPATH="/home/user:$PYTHONPATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets

echo "=== Step 1: Run zero-shot baseline ==="
bash scripts/baseline.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct sst2

echo ""
echo "=== Step 2: Train and evaluate LTV ==="
bash scripts/method.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct sst2,antonym,capital

echo ""
echo "=== Reproduction complete ==="
