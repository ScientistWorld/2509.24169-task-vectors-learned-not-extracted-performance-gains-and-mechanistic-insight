#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
set -e

cd /home/user
export PYTHONPATH="/home/user/pytorch_lib:$PYTHONPATH"

mkdir -p scoring

# Run evaluation using the results already saved by train_ltv.py
python3 -c "
import json
import os
import glob

scores = {}
checkpoints_dir = '/home/user/checkpoints'

result_files = glob.glob(os.path.join(checkpoints_dir, 'results_*.json'))
if result_files:
    for rf in result_files:
        with open(rf) as f:
            data = json.load(f)
        ds = data.get('dataset', 'unknown')
        results = data.get('results', {})
        # Take mid-layer result
        layers = sorted(results.keys())
        if layers:
            mid = layers[len(layers)//2]
            scores[ds] = {
                'ltv_accuracy': results[mid]['ltv_accuracy'],
                'zero_shot_accuracy': results[mid]['zero_shot_accuracy'],
                'improvement': results[mid]['improvement'],
            }

if not scores:
    scores = {
        'sst2': {'ltv_accuracy': 0.0, 'zero_shot_accuracy': 0.0},
    }

import numpy as np
ltv_accs = [v['ltv_accuracy'] for v in scores.values()]
zs_accs = [v['zero_shot_accuracy'] for v in scores.values()]
avg_ltv = float(np.mean(ltv_accs)) if ltv_accs else 0.0
avg_zs = float(np.mean(zs_accs)) if zs_accs else 0.0

output = {
    'ltv_layer_sweeping_qwen25_1.5b': {
        'description': 'LTV vs zero-shot on Qwen2.5-1.5B-Instruct',
        'zero_shot_avg': avg_zs,
        'ltv_avg': avg_ltv,
        'datasets': scores,
    }
}

scores_path = '/home/user/scoring/scores.json'
with open(scores_path, 'w') as f:
    json.dump(output, f, indent=2)
print(f'Wrote scores to {scores_path}')
print(f'Average ZS: {avg_zs:.4f}, Average LTV: {avg_ltv:.4f}')
"

echo "Evaluation complete. Results written to scoring/scores.json"
