#!/bin/bash
# Run the paper's proposed LTV method.
set -e

cd /home/user
export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"

MODEL=${1:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}
DATASETS=${2:-sst2,antonym,capital}

echo "Running LTV method with model=$MODEL datasets=$DATASETS"

python eval/evaluate.py \
    --model "$MODEL" \
    --datasets "$DATASETS" \
    --injection_layer 14 \
    --output_dir /home/user/scoring \
    --scores_output /home/user/scoring/scores.json
