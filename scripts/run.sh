#!/bin/bash
set -e

cd /home/user

# KEY FIX: Use python3 -S to disable site-packages
# This prevents pypackages from entering sys.path and avoids the
# torch/_C namespace stub conflict entirely.
# Then run the wrapper which sets up sys.path and runs all tasks.
export PYTHONPATH="/home/user/pytorch_lib"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

# Use python3 -S to disable site-packages (no pypackages in sys.path)
python3 -S /home/user/run_wrapper.py 2>&1 | tee /home/user/logs/job.log
