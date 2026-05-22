#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~3.2 GB.
# Disk usage after extraction: ~3.5 GB.
set -e

cd /home/user
mkdir -p data/downloads

MODEL_DIR="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
if [ ! -f "$MODEL_DIR/config.json" ] || [ ! -f "$MODEL_DIR/model.safetensors" ]; then
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False
fi

if [ ! -f data/sst2.json ]; then
    python3 data/preprocess.py
fi

mkdir -p data/downloads/trec
if [ ! -f data/downloads/trec/train_5500.label ]; then
    curl -L --fail https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label \
        -o data/downloads/trec/train_5500.label
fi
if [ ! -f data/downloads/trec/TREC_10.label ]; then
    curl -L --fail https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label \
        -o data/downloads/trec/TREC_10.label
fi

echo "Downloads ready."
