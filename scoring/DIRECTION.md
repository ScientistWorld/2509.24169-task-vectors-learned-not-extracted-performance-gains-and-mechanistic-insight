# Research Direction

## Problem space

Find better ways to obtain a single task vector per (task, layer, position) site that makes a frozen causal LM solve the task from its bare zero-shot prompt.

A good vector:
- raises accuracy at every scored depth, including late layers;
- works when added to an early, non-final token;
- works on both a binary and a 6-way task.

## Allowed directions

Anything that ends in the same artifact (one `(1536,)` vector per site) under the fixed model, prompts, and data is in scope, for example:

- different ways to construct, learn, or refine the vector from the visible training data: objectives, optimisation, initialisation, regularisation, data use, selection on the visible dev slice;
- using internal model structure (attention, unembedding, layer-to-layer maps) to shape the vector;
- combining or transferring information across sites or tasks, as long as each submitted site still gets one vector;
- analysing when vectors fail (late layers, the non-final position, the 6-way task) and fixing that.

## Fixed boundaries

- The model weights, prompt templates, injection layers and positions, decoding, and the evaluator stay fixed.
- No hidden-test data in any form. No outside labelled data for SST-2 or TREC.
- No demonstrations at evaluation time. The evaluator always uses the zero-shot prompt.

## Why this direction

The paper's claim is that task vectors obtained by direct optimisation beat vectors read off in-context activations. It also claims they stay effective at layers and positions where extracted vectors fail.

In this gym the claim is reproduced in scaled form. The open questions are:
- how far accuracy can rise at the late layer and at the non-final position;
- whether the 6-way task can be brought close to the binary one.

These are scientific questions about how injected information propagates through a transformer, and they have clear room above the reference.
