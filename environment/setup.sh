#!/bin/bash
set -e

# NOTE: setup.sh runs during container build on the host with NO INTERNET.
# We CANNOT download packages here.
# All Python packages (torch, transformers, datasets, etc.) are pre-installed
# in /home/user/pytorch_lib on the host and accessed via PYTHONPATH.

# Increase CSV field limit for transformers compatibility
mkdir -p /home/user/pytorch_lib
echo 'import sys, csv; csv.field_size_limit(sys.maxsize)' > /home/user/pytorch_lib/sitecustomize.py

# Fix PyTorch C extension loading: remove conflicting _C directory
# (a namespace package directory that blocks _C.so from loading)
if [ -d "/home/user/pytorch_lib/torch/_C" ]; then
    rm -rf /home/user/pytorch_lib/torch/_C
    echo "Removed conflicting torch/_C directory"
fi
