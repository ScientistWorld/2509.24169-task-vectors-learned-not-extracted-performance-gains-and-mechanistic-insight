#!/bin/bash
# Job script for LTV training and evaluation on Qwen2.5-1.5B-Instruct
set -e

cd /home/user

# Set up PYTHONPATH
export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"
export PYTHON=/usr/bin/python3

# Set HuggingFace offline mode (compute nodes have no internet)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

echo "=== GPU check ==="
$PYTHON -c "import torch; print(f'torch {torch.__version__}, CUDA={torch.cuda.is_available()}')" 2>&1
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "No nvidia-smi"

echo ""
echo "=== Environment setup ==="
$PYTHON -c "import transformers; print(f'transformers {transformers.__version__}')"
$PYTHON -c "import datasets; print(f'datasets {datasets.__version__}')"
$PYTHON -c "import huggingface_hub; print(f'huggingface_hub {huggingface_hub.__version__}')"

echo ""
echo "=== Loading datasets ==="
$PYTHON -c "
import sys
sys.path.insert(0, '/home/user')
from data.loaders import load_all_datasets
ds = load_all_datasets()
print('Datasets loaded:', list(ds.keys()))
print('SST-2 train:', len(ds['sst2']['train']), 'val:', len(ds['sst2']['validation']))
print('Antonym:', len(ds['antonym']), 'Capital:', len(ds['capital']))
"

echo ""
echo "=== Training and evaluating LTVs ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset sst2 \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    2>&1 | tee /home/user/logs/sst2_train.log

echo ""
echo "=== Training on Antonym ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset antonym \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    2>&1 | tee /home/user/logs/antonym_train.log

echo ""
echo "=== Training on Capital ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset capital \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    2>&1 | tee /home/user/logs/capital_train.log

echo ""
echo "=== Running full evaluation ==="
$PYTHON eval/evaluate.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --datasets sst2,antonym,capital \
    --injection_layer 14 \
    --output_dir /home/user/scoring \
    --scores_output /home/user/scoring/scores.json \
    2>&1 | tee /home/user/logs/evaluation.log

echo ""
echo "=== Done! Results: ==="
cat /home/user/scoring/scores.json

echo ""
echo "=== Training logs summary ==="
for ds in sst2 antonym capital; do
    echo "--- $ds ---"
    tail -5 /home/user/logs/${ds}_train.log 2>/dev/null || echo "No log"
done
