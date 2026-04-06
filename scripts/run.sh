#!/bin/bash
# Job script for LTV training and evaluation.
set -e

cd /home/user

# Set up PYTHONPATH to use the pre-installed packages
export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"
export PYTHON=/usr/bin/python3

echo "=== GPU check ==="
$PYTHON -c "import torch; print(f'torch {torch.__version__}, CUDA={torch.cuda.is_available()}')"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "No nvidia-smi"

echo ""
echo "=== Verify model loading ==="
$PYTHON -c "
import sys
sys.path.insert(0, '/home/user')
from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('/home/user/shared/models/Qwen2.5-1.5B-Instruct')
print('Tokenizer loaded')
model = AutoModelForCausalLM.from_pretrained('/home/user/shared/models/Qwen2.5-1.5B-Instruct', torch_dtype=torch.bfloat16, device_map='auto')
print(f'Model loaded: {sum(p.numel() for p in model.parameters())/1e9:.1f}B params')
"

echo ""
echo "=== Loading datasets ==="
$PYTHON -c "
import sys
sys.path.insert(0, '/home/user')
from data.loaders import load_all_datasets
ds = load_all_datasets()
print('Datasets loaded:', list(ds.keys()))
"

echo ""
echo "=== Training LTV on SST-2 (mid-layer, 5 epochs) ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset sst2 \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints

echo ""
echo "=== Training LTV on Antonym ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset antonym \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints

echo ""
echo "=== Training LTV on Capital ==="
$PYTHON method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset capital \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints

echo ""
echo "=== Running full evaluation ==="
$PYTHON eval/evaluate.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --datasets sst2,antonym,capital \
    --injection_layer 14 \
    --output_dir /home/user/scoring \
    --scores_output /home/user/scoring/scores.json

echo ""
echo "=== Done! Results: ==="
cat /home/user/scoring/scores.json
