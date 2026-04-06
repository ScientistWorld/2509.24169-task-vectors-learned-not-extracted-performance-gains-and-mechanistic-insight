# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-06] - method_runs
- Implemented Learned Task Vector (LTV) training following the paper's method
- LTV is trained via AdamW optimization to minimize negative log-likelihood of correct labels
- Implemented injection mechanism using PyTorch forward hooks
- Implemented data loaders for SST-2 (parquet), Antonym, Capital (synthetic), TREC/SNLI/RTE (synthetic)
- Implemented zero-shot baseline evaluation
- Environment: Qwen2.5-1.5B-Instruct model available in shared/models
- SST-2 parquet files downloaded to /home/user/data/sst2/
- All code files created: method/ltv.py, method/baselines.py, method/train_ltv.py, data/loaders.py, eval/evaluate.py
- Key scripts: run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh

### [2026-04-06] - none
- Read the paper thoroughly
- Identified core contribution: LTV training via gradient descent for task vector injection
- Identified datasets, evaluation metrics, and experimental setup
- Set up environment (container.def, setup.sh)
- Created briefing files (problem.md, evaluation.md, method.md, overview.md)
- Created scoring/reference.json with paper's reported numbers

## Stop Justification

<!-- Do not edit this unless you decide to stop -->
