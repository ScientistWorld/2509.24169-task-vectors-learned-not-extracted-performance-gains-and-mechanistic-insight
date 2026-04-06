#!/bin/bash
set -e

# Install Python packages for LTV (Task Vector) reproduction
# Note: Compute nodes have no internet, so packages must be pre-installed
# The workspace includes pytorch_lib with all needed packages

# If running on a node with internet, also install transformers datasets
# This ensures the container can be used in different environments

# Install PyTorch (CUDA 12.1)
UV_CACHE_DIR=/home/user/.uvcache uv pip install --system \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# Install other packages
UV_CACHE_DIR=/home/user/.uvcache uv pip install --system \
    transformers \
    datasets \
    huggingface_hub \
    accelerate \
    numpy \
    tqdm \
    pandas \
    scipy \
    safetensors \
    peft \
    huggingface_hub

# Increase CSV field limit for transformers compatibility
echo 'import sys, csv; csv.field_size_limit(sys.maxsize)' > /home/user/pytorch_lib/sitecustomize.py
