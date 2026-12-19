# Problem Definition

## Research Question

A frozen large language model can often do a task when it sees demonstrations in its prompt (in-context learning), but it usually fails when it gets only the bare query. The benchmark asks:

**Can a single small vector, added to the frozen model's hidden state at a prescribed layer and token position, make the model answer a task correctly from the bare (zero-shot) prompt?**

The vector is the only task-specific artifact. Model weights, prompt text, and decoding stay fixed. A method may use labelled training data from the task in any way to produce the vector. At evaluation time the model sees only the zero-shot prompt plus the vector, and it must produce the label word as its own next token.

## Why It Matters

- Task demonstrations are long. A d-dimensional vector that replaces them is a very cheap task adapter, with one hidden state's worth of parameters.
- The vector must work wherever it is placed: early, middle, or late layers, and on the final prompt token or an earlier one. This tests whether task information can be injected into the residual stream in a way the rest of the network actually uses.
- Comparing ways of obtaining such vectors shows how task behaviour is represented and propagated inside a transformer.

## Setting

- **Model:** Qwen2.5-1.5B-Instruct, frozen (28 layers, hidden size 1536).
- **Tasks:**
  - SST-2 sentiment (labels `negative` / `positive`);
  - TREC coarse question type (`abbreviation`, `entity`, `description`, `human`, `location`, `number`).
- **Prompts** (fixed by the evaluator):
  - SST-2: `"{text} Sentiment:"`
  - TREC: `"Question: {text} Type:"`
- **Injection sites:** for each task, one vector per site.
  - After layers 0, 7, 14 and 21 at the final prompt token.
  - After layer 14 at token index 4 (0-based), which is in the middle of the query rather than at its end.

## Success Criteria

A successful method:

1. Raises exact-match accuracy far above the zero-shot model at every scored site, including the late layer and the non-final position.
2. Does so on both tasks; a method that is good on one task and useless on the other is penalised.
3. Stays inside the contract: one float vector of the hidden size per (task, layer, position) site, the frozen model, and the evaluator's own prompt and decoding.
