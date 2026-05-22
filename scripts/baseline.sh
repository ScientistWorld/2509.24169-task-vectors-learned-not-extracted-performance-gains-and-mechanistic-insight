#!/bin/bash
# Run baseline methods.
set -e

cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets

MODEL=${1:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}
DATASETS=${2:-sst2}
LAYER=${LAYER:-14}
POSITION=${POSITION:--1}

echo "Running baselines with model=$MODEL datasets=$DATASETS layer=$LAYER position=$POSITION"

IFS=',' read -ra DATASET_LIST <<< "$DATASETS"
for DATASET in "${DATASET_LIST[@]}"; do
    DATASET="$(echo "$DATASET" | xargs)"
    python3 baseline/vanilla_tv.py \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --layer "$LAYER" \
        --position "$POSITION" \
        --output_dir /home/user/checkpoints
done

bash scripts/evaluate.sh
