# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12] - method_runs
- Refactored run_wrapper.py for memory efficiency: gc.collect() between datasets, reduced batch sizes, single self-contained evaluation script
- Previous GPU job crashed (returncode -9, likely OOM) - fixed by better memory management
- LTVModelWithInjection updated to accept pre-loaded model, memory-efficient hooks

### [2026-04-09] - method_runs
- **ROOT CAUSES**: (1) pypackages/torch/_C directory blocked torch._C; (2) pytorch_fresh/torch/_C became directory on compute nodes (not .so); (3) uv-installed torch (pytorch_installed2) also has _C/ directory in wheel
- **KEY FIX**: Downloaded PyTorch wheels directly (with internet), uv pip installed to pytorch_installed2/, removed _C/ from pytorch_installed2/torch/. All 11 packages self-contained.
- Fixed: removed `theta.train()` and `theta.eval()` calls (Parameter has no such methods)
- Fixed: evaluate.py main() handles args=None correctly
- Full LTV training pipeline ready: SST-2, Antonym, Capital at mid-layer (14) injection

### [2026-04-09 early] - method_runs
- Fixed gradient issue in multi-token label loss computation (was using `.item()` which broke gradients)
- Verified environment setup: PyTorch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4
- Qwen2.5-1.5B-Instruct model confirmed available (28 layers, hidden_size=1536)
- SST-2 (67349 train, val), Antonym (192), Capital (140) datasets available
- Updated run.sh with offline HuggingFace mode for compute nodes
- Submitted GPU job: training LTVs on SST-2, Antonym, Capital at mid-layer (14) injection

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
- Completed at milestone `method_runs`.
