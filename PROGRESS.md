# Progress

## What Works

- LTV training implementation following the paper's algorithm (AdamW, lr=0.001, weight_decay=0.01)
- Per-epoch LTV training now follows the paper's Appendix B sampling rule: 100 randomly sampled training examples per epoch, or the full split if smaller
- Hidden state injection via PyTorch forward hooks
- Zero-shot evaluation baseline
- Candidate-label scoring for task accuracy, matching label-probability evaluation rather than unconstrained vocabulary argmax
- Artifact-only evaluator in `eval/` that does not import from `method/`
- Data loaders for SST-2 (tracked JSON), Antonym, and Capital
- Evaluation script computing accuracy on test splits
- All scripts (run.sh, method.sh, baseline.sh, evaluate.sh, reproduce.sh, download.sh)
- Environment setup (container.def, setup.sh)
- Qwen2.5-1.5B-Instruct model is used through `data/downloads/Qwen2.5-1.5B-Instruct`
- Full-answer token likelihood scoring for labels, including multi-token answers such as "New Delhi" and "Mexico City"
- Position-aware result artifacts for last-token and P={4} flexibility experiments
- Evaluation entrypoints accept alternate artifact/output paths while preserving the default train/test scoring behavior

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. -->
Final packaging audit on 2026-05-22:

- `bash scripts/run.sh` regenerated train/test score files from existing artifacts.
- `python3 validate.py --compare` passed all scoring and structure checks.
- Documentation was corrected to avoid implying that no vector training occurs; the base model remains frozen while task vectors are trained.

Job `11693e43-9aa` ran the corrected packaged path on one H100 with Qwen2.5-1.5B-Instruct:

- SST-2: zero-shot 80.16%, LTV 89.91%, gain +9.75 points with 1,536 trained vector parameters.
- Antonym: zero-shot 4.84%, LTV 4.84%, no gain.
- Capital: zero-shot 14.81%, LTV 14.81%, no gain.
- Dataset average across these three: zero-shot 33.27%, LTV 36.52%, gain +3.25 points.

This supports the core claim on SST-2 but does not yet show robust gains across the small synthetic Antonym/Capital substitutes.

Job `6bdf26f4-ff3` ran a focused SST-2 layer sweep with Qwen2.5-1.5B-Instruct:

- Layer 0: zero-shot 80.16%, LTV 89.79%, gain +9.63 points.
- Layer 14: zero-shot 80.16%, LTV 91.06%, gain +10.89 points.
- Layer 21: zero-shot 80.16%, LTV 87.04%, gain +6.88 points.

This extends the core claim beyond one injection depth and supports the paper's layer-flexibility claim in the scaled SST-2 setting.

Job `4366ffd9-f39` reran the small synthetic Antonym and Capital substitutes after switching to full-answer likelihood scoring:

- Antonym: zero-shot 3.23%, LTV 1.61%, change -1.61 points.
- Capital: zero-shot 55.56%, LTV 55.56%, no change.

This did not advance the milestone. The Antonym split is especially brittle: the substitute has one answer per prompt, a small train set, and many candidate answers, so the learned vector did not generalize beyond the model's baseline lexical behavior. These results are retained as a negative exploration rather than included as the primary score target.

Job `eb919f95-7ce` reran the default SST-2 reproduction after the full-answer objective fix:

- SST-2: zero-shot 81.19%, LTV 90.71%, gain +9.52 points with 1,536 trained vector parameters.
- This confirms the core result still holds after replacing the first-token shortcut with full-answer likelihood training and scoring.

Job `3d38fe6c-411` ran the audited package with the train-split Vanilla TV baseline and a three-layer SST-2 sweep:

- Main scored comparison at layer 14: zero-shot 81.19%, Vanilla TV 70.41%, LTV 90.71%.
- LTV beats zero-shot by +9.52 points and the extracted Vanilla TV baseline by +20.30 points.
- Layer diagnostics: layer 0 LTV 90.94% (+9.75), layer 14 LTV 90.71% (+9.52), layer 21 LTV 86.12% (+4.93), all versus the same 81.19% zero-shot baseline.
- `python3 validate.py --compare` passes; `scores.json` keeps only paper-matched experiments under `experiments` and records the multi-layer SST-2 evidence as diagnostic output.

Current turn update before submission:

- Fixed the LTV training loop to sample 100 train examples per epoch as described in Appendix B.
- Added position-aware artifact names and evaluator support so the Table 1 different-position setting, `P={4}`, can be scored without overwriting the standard `P={-1}` result.
- Next submitted job reruns the standard mid-layer SST-2 LTV/Vanilla TV comparison and adds the `P={4}` flexibility comparison under the same Qwen2.5-1.5B scaled setup.

Continuation audit at 2026-05-22 13:34 UTC:

- Existing code still implements the paper's actual trained-vector injection method, not a surrogate: model weights remain frozen and only the hidden-size vector is optimized.
- `eval/` remains artifact-only and does not import `method/`; `python3 validate.py --compare` passes on current artifacts.
- No position-4 result files or job logs were present, so the prior follow-up did not leave usable evidence for `core_claim_plus` under the corrected training loop.
- Added `logs/job.log` teeing in `scripts/run.sh` and resubmitting the regeneration/flexibility job.

Job `63c90a37-9e7` failed before `scripts/run.sh` emitted any output:

- The scheduler log contains only the Apptainer launch command and no Python or shell diagnostics.
- No new position-4 artifacts were written, so the milestone remains `core_claim`.
- Removed the fragile process-substitution tee from `scripts/run.sh`; scheduler logs already capture stdout/stderr, and the script now has a plain shell error trap plus a model-path preflight check.
- Resubmitting the same corrected SST-2 standard plus `P={4}` flexibility job on a 1-GPU test node because the reduced single-layer run should fit within the one-hour limit.

Job `5ba61c80-ecf` reached `scripts/run.sh` but failed before training:

- The clean Apptainer environment did not define `PYTHONPATH`, and `set -u` made `export PYTHONPATH="/home/user:$PYTHONPATH"` exit immediately.
- Updated all shell entrypoints to use `${PYTHONPATH:-}` so they work in clean compute environments and standalone interactive shells.
- No new artifacts were produced; resubmitting the same corrected SST-2 standard plus `P={4}` flexibility job.

Job `ce5c4e08-895` completed the corrected Appendix B sampling run:

- Last-token SST-2 layer 14: zero-shot 81.19%, Vanilla TV 70.41%, LTV 85.55% (+4.36 over zero-shot, +15.14 over Vanilla TV).
- Position-4 SST-2 layer 14: zero-shot 81.19%, Vanilla TV 81.42%, LTV 81.31%. This does not support the paper's different-position flexibility claim in the scaled Qwen2.5-1.5B setting.
- `python3 validate.py --compare` passed and `scoring/scores.json` now contains both the primary last-token result and the position-4 comparison.
- Updated `scripts/run.sh` and `scripts/reproduce.sh` to regenerate a corrected early/middle/late last-token layer sweep plus the position-4 comparison in one pass.
- Next submitted job reruns that expanded coverage; if another last-token layer also improves over zero-shot and Vanilla TV, this will support `core_claim_plus`.

Job `8c25ff97-953` completed the expanded corrected run:

- Main scored setting, SST-2 last-token layer 14: zero-shot 81.19%, Vanilla TV 70.41%, LTV 88.19% (+7.00 over zero-shot, +17.78 over Vanilla TV).
- Last-token layer diagnostics: layer 0 LTV 81.54% (+0.34), layer 14 LTV 88.19% (+7.00), layer 21 LTV 81.19% (+0.00), all versus the same 81.19% zero-shot baseline.
- Position-4 setting: zero-shot 81.19%, Vanilla TV 81.42%, LTV 81.31%. This remains a negative or neutral scaled diagnostic, not support for the paper's position-flexibility claim.
- `python3 validate.py --compare` passed. The final packaged scores are real artifacts from the method/baseline runs, with the primary claim supported and the weak diagnostics documented.

Current turn update before submission:

- Added TREC, a second real paper dataset, using the canonical raw files from the source referenced by the HuggingFace `CogComp/trec` dataset script.
- Verified the download URLs with HTTP 200 responses and fetched 5,452 training rows plus 500 test rows into `data/downloads/trec/`.
- Added a package-local raw TREC parser and the paper's coarse-label prompt mapping: abbreviation, entity, description, human, location, and number.
- Updated `scripts/download.sh` so a fresh clone can repopulate the TREC files without relying on local shared storage.
- Updated `scripts/run.sh` to train/evaluate the LTV and Vanilla TV at the same mid-layer, last-token setting on TREC. If TREC improves along with the existing SST-2 artifact, this may support `core_claim_plus`.

Final verification update on 2026-05-22:

- The TREC extension is implemented and downloadable, but no successful TREC GPU artifact was present during final verification, so it remains optional and unclaimed.
- Restored the default `scripts/reproduce.sh` and `scripts/run.sh` path to the validated SST-2 `core_claim` setting; additional datasets can still be requested through `DATASETS=sst2,trec`.
- Removed generated scheduler logs and trajectory files from git tracking while leaving local copies on disk.
- Added reference notes for image-only paper figures whose exact numeric values were approximated for context.
- `python3 validate.py --compare` and shell syntax checks passed after verification fixes.

## Remaining

- Higher milestones require additional successful paper settings such as TREC/SNLI/RTE or reproducing the Myopic generation experiment.
- The submitted TREC job is intended to test whether the current package can move beyond `core_claim` to a second real dataset.
- The TREC extension is implemented but unverified by a successful GPU run; future work can run `DATASETS=trec bash scripts/reproduce.sh` or `DATASETS=sst2,trec bash scripts/reproduce.sh` to attempt a higher milestone.
- The packaged default is intentionally SST-2 because it is the validated non-trivial setting that supports the core claim under the available budget.
- The current expanded diagnostics are not strong enough to claim `core_claim_plus`; future work should add another validated dataset or a successful paper-matched flexibility setting before raising the milestone.

## Issues

- Previous submission invoked stale `run_wrapper.py`, which duplicated old dataset split and label-scoring logic. Fixed by replacing it with a shim that delegates to `scripts/reproduce.sh`.
- Previous submission also showed CUDA unavailable in the test run; the next submission requests a normal 1-GPU job and logs torch/CUDA status at startup.
- `transformers==4.57.3` is paired with a compatible pre-1.0 `huggingface-hub==0.36.0` in `environment/setup.sh`.
- The corrected job used CUDA successfully. Antonym and Capital remained weak after full-answer scoring; these small synthetic substitutes are not reliable enough to support a higher milestone on their own.
- TREC is now implemented as a downloaded raw-file dataset and is being submitted for a GPU run; SNLI/RTE are not part of the current run.
- Final verification kept TREC as an optional extension because no successful TREC result artifacts were present.
- SST-2 is stored as tracked JSON for offline compute use.
- The multi-layer SST-2 run is retained as diagnostic evidence rather than a separate scored experiment because `reference.json` must only contain paper-reported comparable experiment groups.
- Earlier successful SST-2 jobs trained on the whole train subset each epoch. The implementation has been corrected to the paper's 100-sample-per-epoch protocol, and the next job will regenerate the primary artifacts under that protocol.
- Job `63c90a37-9e7` failed at container/script startup before entering the reproduction script. The rerun removes process-substitution logging to avoid early shell startup failure under `apptainer --containall`.
- Job `5ba61c80-ecf` exposed a clean-environment startup bug from an unset `PYTHONPATH`; all shell entrypoints now tolerate an unset variable.
- Job `ce5c4e08-895` confirmed the corrected one-vector LTV core result, but the scaled position-4 run was essentially tied with zero-shot and Vanilla TV. The next run expands along layer depth rather than relying on that weak position-4 setting.
- Job `8c25ff97-953` confirmed the corrected core result and validated the full package. The extra layer/position settings were useful diagnostics but did not support a milestone above `core_claim`.
- Validation follow-up: the position-4 diagnostic was removed from the scored `experiments` map because the scaled SST-2 result is not numerically comparable to the paper's Table 1 dataset average and the repository validator only permits reference-matched experiment keys. The raw position-4 artifacts remain in `per_dataset_pos4` and `per_dataset_vanilla_tv_pos4`.

## Deviations from Paper

- **Model**: Paper uses Llama3.1-8B (main) and other Llama/Yi/Qwen models. We use **Qwen2.5-1.5B-Instruct** because it is a smaller open-weight causal LM that is tractable within the GPU budget.
- **Datasets**: Paper uses 7 accuracy datasets plus Myopic. The first submitted run uses SST-2 plus small Capital and Antonym task sets to validate the core computation under the budget.
- **Scale**: Paper reports Llama3.1-8B as the main model. The first run uses Qwen2.5-1.5B-Instruct, a smaller open-weight causal LM, with the same trained-vector injection procedure.

ACCEPTABLE deviations (milestones still valid):
- Used smaller model of the same architecture family (Qwen2 instead of Llama3)
- Used synthetic substitutes for unavailable datasets
- Reduced training epochs for initial validation

UNACCEPTABLE deviations (would invalidate milestones):
- Replaced the training algorithm with a fundamentally different approach

## Hardening iteration (2026-12-19), current state

This section supersedes the notes above where they conflict.

- **Datasets.** SST-2 and TREC are both scored. The synthetic Capital and Antonym tasks are no longer used.
- **Evaluator.**
  - `eval/test/evaluate.py` (hidden) and `eval/train/evaluate.py` (visible) load `checkpoints/<method>/tv_{task}_L{layer}_P{pos}.npy` and run the frozen model in float32.
  - They score exact-match accuracy of the greedy next token over the full vocabulary.
  - They fail closed on bad or missing artifacts and on evaluator errors.
  - The old JSON-reading evaluator (`eval/evaluate.py`) was removed.
- **Reference recipe.** Appendix B, with the epoch cap raised to 20. The epoch cap is the only setup change: with the paper's 10-epoch cap, 8 of the 10 sites hit the cap before early stopping triggered. Unstated details: batch 1, validation-loss tie-break, N(0, 0.02²) init, gradient clipping 1.0.
- **Jobs.**

  | Job | Outcome |
  |---|---|
  | `9ad656ed-827` | round 1 (batch 4): reference undertrained |
  | `f04b3b0c-2b7` | crashed on prompts too short for position 4; fixed by skipping the update |
  | `ada2c21d-fd8` | round 2 (batch 1, 10-epoch cap) |
  | `698e2032-9f2` | final (20-epoch cap). Hidden test: LTV 81.09 / 76.19 \| 47.62 / 18.80; Vanilla TV 38.04 / 33.02 \| 37.95 / 0.00; zero-shot 38.00 / 38.00 \| 38.00 / 0.00 |

- **Deviations.** Qwen2.5-1.5B-Instruct instead of Llama-3.1-8B; 2 of the 9 tasks; 4 sweep layers; P4 at layer 14; no Function Vectors. See `HARDENING.md` §8.
