#!/bin/bash
set -e

# NOTE: setup.sh runs during container build on the host with NO INTERNET.
# We CANNOT download packages here.
# All Python packages (torch, transformers, datasets, etc.) are pre-installed
# in /home/user/pytorch_lib on the host and accessed via PYTHONPATH.

# Increase CSV field limit for transformers compatibility
mkdir -p /home/user/pytorch_lib
echo 'import sys, csv; csv.field_size_limit(sys.maxsize)' > /home/user/pytorch_lib/sitecustomize.py

# Fix PyTorch C extension loading: remove conflicting _C directories
# Python finds _C directories (namespace package stubs) before _C.so files,
# breaking torch._C imports. Remove from both package dirs.
for _dir in "/home/user/pytorch_lib/torch/_C" "/home/user/pypackages/torch/_C"; do
    if [ -d "$_dir" ]; then
        rm -rf "$_dir"
        echo "Removed conflicting $_dir directory"
    fi
done
