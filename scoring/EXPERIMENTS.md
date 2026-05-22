# Experiment Overview

<!-- This is high-level only. Explain WHAT the experiment is trying to show, NOT HOW the method works. -->

<!-- The experiment headings here should EXACTLY match the experiment-name keys in your scores.json. -->

## ltv_layer_sweeping_llama31_8b
Tests whether a compact hidden-state steering artifact improves task accuracy over
zero-shot prompting on classification and knowledge tasks. The scaled reproduction
uses the available Qwen2.5-1.5B-Instruct model and reports percentages so the
numbers are comparable to the paper's accuracy scale. It also reports the accuracy
gain over zero-shot and the number of trained parameters used by the steering
artifact.

## ltv_layer_flexibility_sst2
Tests whether the same compact steering artifact remains useful when applied at
different model depths on SST-2. This is a scaled check of the paper's claim that
the approach is not confined to one early injection point.
