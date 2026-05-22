# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Large Language Models (LLMs) can perform new tasks from in-context demonstrations — given a few examples of input-output pairs, they can generalize to new examples without any base-model parameter updates. This is called In-Context Learning (ICL). The central question is: **how does an LLM compress task information into its internal representations, and how can this mechanism be exploited to steer the model toward desired behaviors without updating the base model?**

Prior work hypothesized that demonstrations are compressed into "task vectors" (TVs) — compact directions in the LLM's hidden state space. These TVs can be extracted from ICL runs and injected into zero-shot prompts. However, existing extraction methods are cumbersome (requiring complex filtering, optimization, or head selection) and are limited to specific injection configurations (single layer, last token position).

## Why It Matters

Understanding how LLMs use in-context demonstrations enables:
- Better interpretability of LLM behavior
- Parameter-efficient model adaptation (steering vectors instead of full fine-tuning)
- Cross-task transfer of learned representations
- Improved mechanistic understanding of ICL

A good solution should produce task vectors that work at arbitrary layers and positions, generalize beyond the extraction configuration, and match or exceed ICL-level performance.

## Success Criteria

A successful task vector method should:
1. **Match or exceed ICL performance** on classification and generation tasks when injected into zero-shot prompts
2. **Be flexible** — effective at arbitrary layers (not just early layers) and arbitrary positions (not just the last token)
3. **Surpass extracted TVs** — trained TVs should outperform TVs distilled from ICL hidden states
4. **Scale to diverse tasks** — work on sentiment classification, question answering, generation, and simple transformation tasks
