#!/bin/bash
set -e

# NOTE: setup.sh runs during container build on the host with NO INTERNET.
# We CANNOT download packages here. All packages are pre-installed in the workspace.

# CRITICAL FIX: Remove torch/_C directories from ALL torch installations.
# The _C/ directory is a namespace package stub that conflicts with _C.so,
# causing ModuleNotFoundError: torch._C.
# We must remove it from BOTH the host's workspace and the container overlay.
for _torch_dir in \
    /home/user/pytorch_lib/torch \
    /home/user/pypackages/torch \
    /home/user/pytorch_fresh/torch \
    /usr/local/pypackages/torch \
    /opt/pypackages/torch; do
    if [ -d "$_torch_dir/_C" ]; then
        rm -rf "$_torch_dir/_C"
        echo "REMOVED: $_torch_dir/_C"
    fi
done

# Increase CSV field limit for transformers compatibility
mkdir -p /home/user/pytorch_lib
echo 'import sys, csv; csv.field_size_limit(sys.maxsize)' > /home/user/pytorch_lib/sitecustomize.py
