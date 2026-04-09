#!/bin/bash
set -e

# NOTE: setup.sh runs during container build (via apptainer build overlay)
# on the host with NO INTERNET.
# The workspace may be snapshot'd into the container overlay at build time.
# We CANNOT download packages here.

# All Python packages are pre-installed in /home/user/pytorch_lib and
# accessed via PYTHONPATH. We also fix torch/_C conflicts here.

# Increase CSV field limit for transformers compatibility
mkdir -p /home/user/pytorch_lib
echo 'import sys, csv; csv.field_size_limit(sys.maxsize)' > /home/user/pytorch_lib/sitecustomize.py

# Fix PyTorch C extension loading: remove conflicting _C directories
# Python finds _C directories (namespace package stubs) before _C.so files,
# breaking torch._C imports. This must work on BOTH host and container overlay.
# We search BOTH pypackages locations (workspace and system).
for _search in /home/user /usr/local /opt; do
    for _pkgdir in pypackages pytorch_lib; do
        _target="$_search/$_pkgdir/torch/_C"
        if [ -d "$_target" ]; then
            rm -rf "$_target"
            echo "REMOVED: $_target"
        fi
    done
done

# Verify and report
echo "=== _C verification ==="
for _search in /home/user /usr/local /opt; do
    for _pkgdir in pypackages pytorch_lib; do
        _target="$_search/$_pkgdir/torch/_C"
        if [ -d "$_target" ]; then
            echo "WARNING: _C still exists at $_target"
        fi
    done
done

# Also check if torch imports correctly
echo "=== Testing torch import ==="
/usr/bin/python3 -c "
import sys
sys.path.insert(0, '/home/user/pytorch_lib')
import torch
print('torch OK:', torch.__version__)
" || echo "WARNING: torch import failed - _C issue may persist"
