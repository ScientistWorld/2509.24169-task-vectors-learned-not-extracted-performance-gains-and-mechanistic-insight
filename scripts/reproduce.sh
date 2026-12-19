#!/bin/bash
# End-to-end reproduction of the reference: train the LTVs, build the baselines, score
# them on the visible and hidden slices. Runs alone (nothing else on the GPU).
set -e
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== Step 1: LTV (paper's method) for every scored site ==="
bash scripts/method.sh

echo "=== Step 2: baselines (Vanilla TV, zero-shot) ==="
bash scripts/baseline.sh

echo "=== Step 3: visible slice -> scoring/scores_train.json, scoring/scores.json ==="
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json

echo "=== Step 4: hidden test -> scoring/scores_test.json ==="
bash scripts/evaluate_test.sh

python3 validate.py --compare || echo "validate.py reported problems (see above)"
echo "=== Reproduction complete ==="
