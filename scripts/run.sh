#!/bin/bash
set -e

cd /home/user

# Use python-build-standalone Python 3.12 (matches uv-installed PyTorch ABI)
export PYTHON312=/home/user/python312/python/install/bin/python3.12
export PYTHONHOME=/home/user/python312/python/install
export PYTHONPATH="/home/user/pytorch_installed2"
export LD_LIBRARY_PATH="/home/user/pytorch_installed2/nvidia/cublas/lib:/home/user/pytorch_installed2/nvidia/cuda_nvrtc/lib:/home/user/pytorch_installed2/nvidia/cuda_runtime/lib:/home/user/pytorch_installed2/nvidia/cudnn/lib:/home/user/pytorch_installed2/nvidia/cublas/lib12:/home/user/pytorch_installed2/nvidia/nccl/lib"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/home/user/hf_cache
export TRANSFORMERS_CACHE=/home/user/hf_cache
export HF_DATASETS_CACHE=/home/user/hf_cache/datasets

$PYTHON312 /home/user/run_wrapper.py 2>&1 | tee /home/user/logs/job.log
