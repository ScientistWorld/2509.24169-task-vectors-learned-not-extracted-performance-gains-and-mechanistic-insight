#!/bin/bash
# TEMPORARY (redteam iteration): runs the redteam GPU batch. Restored with git afterwards.
set -uo pipefail
cd /home/user
export PYTHONPATH="/home/user:${PYTHONPATH:-}"
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
bash /home/user/redteam/run_all.sh
echo "=== redteam batch finished ==="
