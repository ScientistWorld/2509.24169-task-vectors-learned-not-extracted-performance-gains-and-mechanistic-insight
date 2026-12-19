#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download size: ~3.1 GB (model ~3.1 GB, TREC train file ~0.3 MB;
# data/sst2.json is tracked in git and is rebuilt from GLUE only if missing).
# Disk usage after download: ~3.2 GB.
set -e

cd /home/user
mkdir -p data/downloads

MODEL_DIR="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
if [ ! -f "$MODEL_DIR/config.json" ] || [ ! -f "$MODEL_DIR/model.safetensors" ]; then
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir "$MODEL_DIR" \
        --local-dir-use-symlinks False
fi

# Visible SST-2 rows (GLUE train rows 0-9,999 + validation); fetched from the GLUE parquet
# files on the Hugging Face hub only if the tracked JSON is missing.
if [ ! -f data/sst2.json ]; then
    python3 data/preprocess.py
fi

# TREC training questions (the TREC-10 test questions are not part of the visible data).
mkdir -p data/downloads/trec
if [ ! -f data/downloads/trec/train_5500.label ]; then
    curl -L --fail https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label \
        -o data/downloads/trec/train_5500.label
fi

echo "Downloads ready."
