#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p /home/user/logs /home/user/scoring

export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets

MODEL_PATH=${MODEL_PATH:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}

echo "=== CUDA / model preflight ==="
python3 - <<'PY'
import os
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("model_path_exists", os.path.exists("/home/user/data/downloads/Qwen2.5-1.5B-Instruct/config.json"))
PY

echo "=== Add real TREC dataset reproduction at mid-layer last-token injection ==="
LAYERS=14 POSITION=-1 EPOCHS=${EPOCHS:-10} bash scripts/method.sh "$MODEL_PATH" trec
POSITION=-1 LAYER=14 bash scripts/baseline.sh "$MODEL_PATH" trec

python3 validate.py --compare
