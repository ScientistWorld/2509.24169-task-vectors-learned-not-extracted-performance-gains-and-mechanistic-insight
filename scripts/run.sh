#!/bin/bash
set -e

cd /home/user

# Use pytorch_installed2 (uv-installed, 5.3GB, _C/ directory removed)
export PYTHONPATH="/home/user/pytorch_installed2"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

python3 /home/user/run_wrapper.py 2>&1 | tee /home/user/logs/job.log
