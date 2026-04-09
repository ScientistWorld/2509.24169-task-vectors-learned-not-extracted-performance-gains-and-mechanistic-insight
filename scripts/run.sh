#!/bin/bash
set -e

cd /home/user

# KEY FIX: Use pytorch_fresh (clean PyTorch install with _C/ removed)
# This avoids the torch/_C namespace stub conflict that breaks torch imports.
export PYTHONPATH="/home/user/pytorch_fresh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

python3 /home/user/run_wrapper.py 2>&1 | tee /home/user/logs/job.log
