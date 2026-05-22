#!/bin/bash
# Run the paper's proposed LTV method.
set -e

cd /home/user
export PYTHONPATH="/home/user:$PYTHONPATH"

MODEL=${1:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}
DATASETS=${2:-sst2,antonym,capital}
EPOCHS=${EPOCHS:-10}
LAYERS=${LAYERS:-14}

echo "Running LTV method with model=$MODEL datasets=$DATASETS"

mkdir -p /home/user/checkpoints

IFS=',' read -ra DATASET_LIST <<< "$DATASETS"
for DATASET in "${DATASET_LIST[@]}"; do
    DATASET="$(echo "$DATASET" | xargs)"
    python3 method/train_ltv.py \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --layers "$LAYERS" \
        --epochs "$EPOCHS" \
        --patience 2 \
        --output_dir /home/user/checkpoints
done

bash scripts/evaluate.sh
