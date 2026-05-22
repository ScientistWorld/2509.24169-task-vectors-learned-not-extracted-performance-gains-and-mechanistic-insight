# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Completed at milestone `core_claim`; the environment is packaged and validated for the minimum central claim.
- Higher milestones would require additional GPU work for more paper datasets or mechanistic analyses.
