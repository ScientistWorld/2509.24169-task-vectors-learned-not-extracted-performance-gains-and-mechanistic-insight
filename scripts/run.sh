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

echo "=== Run validated core-claim reproduction path ==="
bash scripts/reproduce.sh
