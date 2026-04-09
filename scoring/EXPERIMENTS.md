# Experiment Overview

<!-- This is high-level only. Explain WHAT the experiment is trying to show, NOT HOW the method works. -->

<!-- The experiment headings here should EXACTLY match the experiment-name keys in your scores.json. -->

## ltv_midlayer_injection_qwen25_1.5b
Tests whether training a task vector (LTV) via gradient descent and injecting it at the
mid-layer hidden state of the model significantly improves accuracy over zero-shot
prompting on classification and knowledge tasks (SST-2, Antonym, Capital).
The core claim of the paper is that LTVs consistently outperform zero-shot and
extracted task vectors (Vanilla TV, Function Vector) across all injection layers and positions.
