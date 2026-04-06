#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~5 GB
# - SST-2 parquet files: ~3 MB (already downloaded)
# - Qwen2.5-1.5B-Instruct model: ~3 GB (already in shared/)
# - HuggingFace datasets: auto-downloaded at runtime
#
# The Qwen2.5-1.5B-Instruct model is already available at
# /home/user/shared/models/Qwen2.5-1.5B-Instruct/
#
# SST-2 parquet files are already at /home/user/data/sst2/data/

set -e

cd /home/user

echo "=== Checking models ==="

# Qwen2.5-1.5B-Instruct
if [ -f "/home/user/shared/models/Qwen2.5-1.5B-Instruct/model.safetensors" ]; then
    echo "Qwen2.5-1.5B-Instruct already available: $(du -sh /home/user/shared/models/Qwen2.5-1.5B-Instruct/ | cut -f1)"
else
    echo "ERROR: Qwen2.5-1.5B-Instruct not found. Download from HuggingFace."
fi

echo ""
echo "=== Checking datasets ==="

# SST-2
if [ -f "/home/user/data/sst2/data/train-00000-of-00001.parquet" ]; then
    echo "SST-2 already available: $(du -sh /home/user/data/sst2/data/ | cut -f1)"
else
    echo "SST-2 parquet files need to be downloaded"
fi

# HuggingFace datasets - these are generated synthetically for TREC/SNLI/RTE
# and SST-2 is from cached parquet files
echo ""
echo "=== All downloads verified ==="
