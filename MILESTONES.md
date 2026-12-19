# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-22 13:31] - core_claim
- Existing SST-2 scaled reproduction supports the core claim with LTV above zero-shot and Vanilla TV.
- Corrected the training loop to match Appendix B's 100-sample-per-epoch procedure before rerunning the primary artifacts.
- Prepared a follow-up job to add the paper's different-position flexibility setting, P={4}, without claiming a higher milestone before results return.

### [2026-05-22 13:34] - core_claim
- Continued audit found the implementation and evaluator structurally sound.
- No usable logs or P={4} artifacts were present from the previous submission, so the higher milestone is not restored yet.
- Resubmitting the corrected SST-2 standard plus P={4} flexibility job with explicit logging.

### [2026-05-22 13:40] - core_claim
- Job `63c90a37-9e7` failed before the reproduction script emitted diagnostics; no new artifacts were produced.
- Removed process-substitution tee logging from `scripts/run.sh`, added a plain error trap and model preflight check, and kept the same corrected SST-2 standard plus P={4} flexibility target.
- Resubmitting on a 1-GPU test node; no higher milestone is claimed until the rerun returns usable artifacts.

### [2026-05-22 13:42] - core_claim
- Job `5ba61c80-ecf` reached `scripts/run.sh` but failed because `PYTHONPATH` was unset in the clean compute environment under `set -u`.
- Patched all shell entrypoints to use `${PYTHONPATH:-}` and remain portable across clean containers and interactive shells.
- Resubmitting the same corrected SST-2 standard plus P={4} flexibility job; no higher milestone is claimed until artifacts exist.

### [2026-05-22 13:49] - core_claim
- Job `ce5c4e08-895` completed successfully with the corrected Appendix B 100-sample-per-epoch training loop.
- SST-2 last-token layer 14 supports the core claim: LTV 85.55% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The position-4 comparison did not support a higher milestone: LTV 81.31% was essentially zero-shot and slightly below Vanilla TV 81.42%.
- Expanded `scripts/run.sh` and `scripts/reproduce.sh` to rerun an early/middle/late last-token layer sweep plus the position-4 comparison before claiming `core_claim_plus`.

### [2026-05-22 13:59] - core_claim
- Job `8c25ff97-953` completed successfully and regenerated the corrected layer/position artifacts.
- SST-2 last-token layer 14 supports the core claim more strongly in this run: LTV 88.19% versus zero-shot 81.19% and Vanilla TV 70.41%.
- The added axes do not justify `core_claim_plus`: layer 0 improved only +0.34 points, layer 21 matched zero-shot, and position-4 LTV 81.31% was slightly below Vanilla TV 81.42%.
- `python3 validate.py --compare` passed, including separation checks that `eval/` reads artifacts and does not import from `method/`.

### [2026-05-22 14:01] - core_claim
- Fixed score structure after external validation rejected comparing the scaled SST-2 position-4 diagnostic against the paper's Table 1 average.
- The position-4 run is retained only as top-level diagnostic artifact data; the paper-matched `flexibility_table_llama31_8b` entry is omitted from reproduced scores.
- The final milestone remains `core_claim` because the only positive replicated claim is the validated last-token SST-2 LTV improvement.

### [2026-05-22 14:23] - core_claim
- Final verification preserved the `core_claim` milestone.
- Cleaned method-agnostic and high-level scoring documentation for from-scratch gym use.
- Removed generated cache, job, and trajectory artifacts from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-05-22 14:30] - core_claim
- Added the real TREC paper dataset from verified canonical raw URLs, with local parsing and paper-matched coarse label prompts.
- Updated download and reproduction scripts so TREC can be regenerated and included in the default end-to-end run.
- Submitting a 1-GPU TREC mid-layer last-token LTV plus Vanilla TV run; milestone remains `core_claim` until the job produces positive artifacts.

### [2026-05-22 14:38] - core_claim
- Final verification preserved the `core_claim` milestone.
- No successful TREC result artifacts were present, so TREC remains an implemented optional extension rather than evidence for `core_claim_plus`.
- Restored the default job/reproduction path to the validated SST-2 setting and removed generated job/trajectory files from git tracking.
- `python3 validate.py --compare` and shell syntax checks passed.

### [2026-12-19] - core_claim_plus (hardening iteration)
- The hidden test now runs the frozen model on submitted vectors itself, using the paper's exact-match metric. Data: 1,821 SST-2 test sentences and 500 TREC-10 questions. Two scored experiments: the last-token layer sweep (layers 0/7/14/21) and position-4 injection.
- Reference LTV (Appendix B recipe; batch 1, validation-loss tie-break, 20-epoch cap):

  | | Layer sweep | Position 4 |
  |---|---|---|
  | LTV | 81.09 / 76.19 | 47.62 / 18.80 |
  | Vanilla TV | 38.04 / 33.02 | 37.95 / 0.00 |
  | zero-shot | 38.00 / 38.00 | 38.00 / 0.00 |

  8-shot ICL reaches 73.0 (context only, not ranked).
- Claims reproduced, all beyond seed noise:
  - Core claim: LTV beats extracted task vectors at every scored layer on both tasks.
  - Additional setting: Table 1's P={4} column (LTV > Vanilla TV).
  - LTV ≥ ICL.
- Not reproduced:
  - the mechanistic claims (OV circuits, key heads, linearity);
  - Function Vectors;
  - the Myopic generation task;
  - the other models.
- Hardening checks are in `HARDENING.md` (better and weaker variants, shortcuts, malformed artifacts, fail-closed behaviour).

## Stop Justification
- Completed at milestone `core_claim_plus`: the layer-sweep core claim and the position-4 flexibility claim are reproduced on SST-2 + TREC with Qwen2.5-1.5B. The secondary (mechanistic) claims are not attempted.
