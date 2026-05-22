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

MODEL_PATH=${MODEL_PATH:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}
# Default to the validated core-claim setting. Additional implemented datasets
# such as TREC can be requested with DATASETS=sst2,trec.
DATASETS=${DATASETS:-sst2}
STANDARD_LAYERS=${STANDARD_LAYERS:-0,14,21}
POSITION_LAYERS=${POSITION_LAYERS:-14}

echo ""
echo "=== Step 2: Train and evaluate last-token LTV layer sweep ==="
LAYERS="$STANDARD_LAYERS" POSITION=-1 bash scripts/method.sh "$MODEL_PATH" "$DATASETS"

echo ""
echo "=== Step 3: Extract and evaluate last-token Vanilla TV baseline ==="
POSITION=-1 LAYER=14 bash scripts/baseline.sh "$MODEL_PATH" "$DATASETS"

echo ""
echo "=== Step 4: Train and evaluate position-4 LTV ==="
LAYERS="$POSITION_LAYERS" POSITION=4 bash scripts/method.sh "$MODEL_PATH" "$DATASETS"

echo ""
echo "=== Step 5: Extract and evaluate position-4 Vanilla TV baseline ==="
POSITION=4 LAYER=14 bash scripts/baseline.sh "$MODEL_PATH" "$DATASETS"

python3 validate.py --compare

echo ""
echo "=== Reproduction complete ==="
