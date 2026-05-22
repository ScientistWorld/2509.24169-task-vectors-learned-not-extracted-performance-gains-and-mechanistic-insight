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

## sst2_layer_flexibility_qwen25_1_5b
Checks whether the same SST-2 task can be improved at multiple injection depths
under the fixed model, data split, and trained-parameter budget. This is a scaled
follow-up to the paper's claim that the learned steering artifact is less
sensitive to layer choice than extracted alternatives.
