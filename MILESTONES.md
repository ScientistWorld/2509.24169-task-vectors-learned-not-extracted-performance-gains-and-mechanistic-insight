# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopping this turn; submitting a follow-up job to test the flexibility setting and regenerate the primary result under the corrected training protocol.
