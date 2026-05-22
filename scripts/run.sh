#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p /home/user/logs
exec > >(tee /home/user/logs/job.log) 2>&1

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets
export PYTHONPATH="/home/user:$PYTHONPATH"

export DATASETS=${DATASETS:-sst2}
export LAYERS=${LAYERS:-14}
export EPOCHS=${EPOCHS:-10}

python3 --version
python3 - <<'PY'
import torch
print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY

rm -f /home/user/checkpoints/results_sst2*.json \
      /home/user/checkpoints/results_vanilla_sst2*.json \
      /home/user/scoring/scores.json

echo "=== Standard mid-layer last-token LTV and Vanilla TV ==="
POSITION=-1 bash scripts/method.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "$DATASETS"
POSITION=-1 LAYER=14 bash scripts/baseline.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "$DATASETS"

echo "=== Flexibility setting: mid-layer position 4 ==="
POSITION=4 bash scripts/method.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "$DATASETS"
POSITION=4 LAYER=14 bash scripts/baseline.sh /home/user/data/downloads/Qwen2.5-1.5B-Instruct "$DATASETS"

python3 validate.py --compare
