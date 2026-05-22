# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-22 12:09] - none
- Started from a partially initialized workspace for paper 2509.24169.
- Identified the paper's central method: directly train a hidden-size Learned Task Vector with AdamW and inject it into the residual stream at chosen layers/positions.

### [2026-05-22 12:46] - method_runs
- Implemented the LTV training loop with hook-based hidden-state injection.
- Packaged offline model loading, tracked SST-2 data, and artifact-only evaluation.
- Confirmed the method executes end-to-end in a GPU job.

### [2026-05-22 13:06] - core_claim
- Reproduced the core claim on SST-2 using Qwen2.5-1.5B-Instruct as a scaled open-weight substitute for the paper's larger Llama models.
- Latest validated score: zero-shot 81.19%, LTV 90.71%, gain +9.52 percentage points with one 1,536-parameter task vector injected at layer 14.
- Evaluation reads method artifacts from `checkpoints/` and does not import from `method/`.

### [2026-05-22 13:39] - core_claim_plus
- Added and ran an extracted Vanilla TV baseline using train-split demonstrations and the same artifact-only evaluator.
- Validated SST-2 results: zero-shot 81.19%, Vanilla TV 70.41%, LTV 90.71%; LTV beats zero-shot by +9.52 points and Vanilla TV by +20.30 points.
- Restored layer-flexibility evidence on SST-2 with LTV improving over zero-shot at layers 0, 14, and 21.
- `python3 validate.py --compare` passes with import separation and artifact-only evaluation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`; the environment is packaged and validated for the central claim plus an extracted-vector baseline and multiple injection depths.
- Higher milestones would require implementing more paper datasets such as TREC/SNLI/RTE or reproducing the Myopic generation experiment.
