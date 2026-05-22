#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p /home/user/logs
trap 'echo "ERROR: scripts/run.sh failed at line ${LINENO}" >&2' ERR

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets
export PYTHONPATH="/home/user:${PYTHONPATH:-}"

export DATASETS=${DATASETS:-sst2}
export LAYERS=${LAYERS:-14}
export EPOCHS=${EPOCHS:-10}
MODEL_PATH=${MODEL_PATH:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}

python3 --version
python3 - <<'PY'
import torch
print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY

echo "MODEL_PATH=$MODEL_PATH"
test -r "$MODEL_PATH/config.json"

rm -f /home/user/checkpoints/results_sst2*.json \
      /home/user/checkpoints/results_vanilla_sst2*.json \
      /home/user/scoring/scores.json

echo "=== Standard mid-layer last-token LTV and Vanilla TV ==="
POSITION=-1 bash scripts/method.sh "$MODEL_PATH" "$DATASETS"
POSITION=-1 LAYER=14 bash scripts/baseline.sh "$MODEL_PATH" "$DATASETS"

echo "=== Flexibility setting: mid-layer position 4 ==="
POSITION=4 bash scripts/method.sh "$MODEL_PATH" "$DATASETS"
POSITION=4 LAYER=14 bash scripts/baseline.sh "$MODEL_PATH" "$DATASETS"

python3 validate.py --compare
