#!/bin/bash
set -e

# Python packages only. Data and model downloads are handled by scripts/download.sh.
uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1

uv pip install --system \
    accelerate==1.13.0 \
    datasets==4.4.1 \
    huggingface-hub==0.36.0 \
    numpy==1.26.4 \
    pyarrow==22.0.0 \
    safetensors==0.7.0 \
    tokenizers==0.22.1 \
    tqdm==4.67.1 \
    transformers==4.57.3

python3 - <<'PY'
import torch, transformers
print("setup ok", torch.__version__, transformers.__version__)
PY
