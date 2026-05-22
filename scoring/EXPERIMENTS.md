# Experiment Overview

<!-- This is high-level only. Explain WHAT the experiment is trying to show, NOT HOW the method works. -->

<!-- The experiment headings here should EXACTLY match the experiment-name keys in your scores.json. -->

## ltv_layer_sweeping_llama31_8b
Tests whether a compact hidden-state steering artifact improves task accuracy over
zero-shot prompting on classification and knowledge tasks. The scaled reproduction
uses the available Qwen2.5-1.5B-Instruct model and reports percentages so the
numbers are comparable to the paper's accuracy scale. It also reports the accuracy
gain over zero-shot and the number of trained parameters used by the steering
artifact. The score artifact also includes non-scored per-layer SST-2 diagnostics
when multiple layer runs are available.

## flexibility_table_llama31_8b
Tests whether the same kind of compact steering artifact still works when applied
away from the final token position. This is a scaled version of the paper's
different-position comparison and is meant to catch methods that only work in the
standard final-token setting. The current scaled reproduction records this as a
diagnostic/constraint comparison; it does not show the large paper-reported gap
between the learned artifact and the extracted baseline.
