#!/bin/bash
set -e

cd /home/user

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/downloads/hf_cache
export HF_DATASETS_CACHE=/home/user/data/downloads/hf_cache/datasets
export PYTHONPATH="/home/user:$PYTHONPATH"

export DATASETS=${DATASETS:-antonym,capital}
export LAYERS=${LAYERS:-14}
export EPOCHS=${EPOCHS:-8}

python3 --version
python3 - <<'PY'
import torch
print(f"torch={torch.__version__}, cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY

bash scripts/reproduce.sh 2>&1 | tee /home/user/logs/job.log
