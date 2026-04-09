#!/bin/bash
# Minimal diagnostic job - test GPU, model loading, dataset loading
# Then run one training epoch

set -e

cd /home/user

# Safety: remove conflicting _C directories that block PyTorch C extension loading
# Python finds _C directories (namespace stubs) before _C.so files
for _dir in "/home/user/pytorch_lib/torch/_C" "/home/user/pypackages/torch/_C"; do
    if [ -d "$_dir" ]; then
        rm -rf "$_dir"
        echo "Removed conflicting $_dir directory"
    fi
fi

export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

echo "=== GPU CHECK ===" | tee /home/user/logs/gpu.log
python3 -c "
import torch
print(f'torch={torch.__version__}, cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU={torch.cuda.get_device_name(0)}')
    print(f'GPU memory={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
" >> /home/user/logs/gpu.log 2>&1

nvidia-smi >> /home/user/logs/gpu.log 2>&1 || true

echo "=== MODEL LOAD ===" | tee -a /home/user/logs/gpu.log
python3 -c "
import sys, torch
sys.path.insert(0, '/home/user/pytorch_lib')
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained('/home/user/shared/models/Qwen2.5-1.5B-Instruct')
model = AutoModelForCausalLM.from_pretrained(
    '/home/user/shared/models/Qwen2.5-1.5B-Instruct',
    torch_dtype=torch.bfloat16,
    device_map='auto'
)
print(f'Model OK: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params, {model.config.num_hidden_layers} layers')
" >> /home/user/logs/gpu.log 2>&1

echo "=== DATASET LOAD ===" | tee -a /home/user/logs/gpu.log
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from data.loaders import load_all_datasets
ds = load_all_datasets()
print(f'Datasets: {list(ds.keys())}')
" >> /home/user/logs/gpu.log 2>&1

echo "=== TRAIN SST-2 ===" | tee -a /home/user/logs/gpu.log
python3 method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset sst2 \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    >> /home/user/logs/sst2_train.log 2>&1

echo "=== TRAIN ANTONYM ===" | tee -a /home/user/logs/gpu.log
python3 method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset antonym \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    >> /home/user/logs/antonym_train.log 2>&1

echo "=== TRAIN CAPITAL ===" | tee -a /home/user/logs/gpu.log
python3 method/train_ltv.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --dataset capital \
    --injection_layer 14 \
    --epochs 5 \
    --patience 2 \
    --output_dir /home/user/checkpoints \
    >> /home/user/logs/capital_train.log 2>&1

echo "=== EVALUATE ===" | tee -a /home/user/logs/gpu.log
python3 eval/evaluate.py \
    --model /home/user/shared/models/Qwen2.5-1.5B-Instruct \
    --datasets sst2,antonym,capital \
    --injection_layer 14 \
    --output_dir /home/user/scoring \
    --scores_output /home/user/scoring/scores.json \
    >> /home/user/logs/eval.log 2>&1

echo "=== COMPLETE ==="
echo "DONE"
