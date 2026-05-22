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
DATASET=${2:-sst2}
LAYER=${LAYER:-14}
POSITION=${POSITION:--1}

echo "Running baselines with model=$MODEL dataset=$DATASET layer=$LAYER position=$POSITION"

python3 baseline/vanilla_tv.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --layer "$LAYER" \
    --position "$POSITION" \
    --output_dir /home/user/checkpoints

bash scripts/evaluate.sh
