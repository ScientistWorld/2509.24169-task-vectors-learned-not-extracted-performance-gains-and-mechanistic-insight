#!/bin/bash
# End-to-end reproduction of the paper's results.
set -e

cd /home/user
export PYTHONPATH="/home/user/pytorch_installed2:$PYTHONPATH"

echo "=== Step 1: Run zero-shot baseline ==="
bash scripts/baseline.sh /home/user/shared/models/Qwen2.5-1.5B-Instruct sst2

echo ""
echo "=== Step 2: Train and evaluate LTV ==="
bash scripts/method.sh /home/user/shared/models/Qwen2.5-1.5B-Instruct sst2,antonym,capital

echo ""
echo "=== Step 3: Evaluate ==="
bash scripts/evaluate.sh

echo ""
echo "=== Reproduction complete ==="
