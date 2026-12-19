#!/bin/bash
# Job entry point: reproduce the reference end to end (alone), then run the hardening check.
set -uo pipefail
cd /home/user
mkdir -p /home/user/logs /home/user/scoring
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== preflight ($(date -u +%H:%M:%S)) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python3 -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

echo "=== reference reproduction ($(date -u +%H:%M:%S)) ==="
bash scripts/reproduce.sh || echo "!!! reproduce.sh failed"

if [ "${SKIP_HARDENING:-0}" != "1" ]; then
    echo "=== hardening check ($(date -u +%H:%M:%S)) ==="
    bash redteam/hardening/run.sh || echo "!!! hardening run failed"
fi
echo "=== done ($(date -u +%H:%M:%S)) ==="
