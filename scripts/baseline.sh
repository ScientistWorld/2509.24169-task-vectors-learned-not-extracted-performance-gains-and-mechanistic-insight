#!/bin/bash
# Run baseline methods (zero-shot, Vanilla TV, FV).
set -e

cd /home/user
export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"

MODEL=${1:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}
DATASET=${2:-sst2}

echo "Running baselines with model=$MODEL dataset=$DATASET"

python -c "
import sys
sys.path.insert(0, '/home/user')
from data.loaders import load_all_datasets, format_prompt
from eval.evaluate import prepare_dataset_splits, evaluate_zero_shot
from method.ltv import LTVModelWithInjection
import torch

model = LTVModelWithInjection(
    model_name='$MODEL',
    injection_layers=[14],
    injection_positions=[-1],
    device='cuda' if torch.cuda.is_available() else 'cpu',
)

all_data = load_all_datasets()
_, _, prompts_test, labels_test = prepare_dataset_splits('$DATASET', all_data)
zs_acc = evaluate_zero_shot(model, prompts_test, labels_test)
print(f'Zero-shot accuracy: {zs_acc:.4f}')
"
