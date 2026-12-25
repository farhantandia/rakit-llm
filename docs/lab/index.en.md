# Lab

Each module answers one question with a small experiment on one GPU. From Module 2A on, every experiment uses the same mini GPT. Only one component changes while data, budget and seed stay fixed, so the comparison is fair.

| Module | Main question | Status |
|---|---|---|
| [Module 0 · GPU and measuring tools](modul0.md) | How do you measure GPU time and memory correctly? | published |
| [Module 1 · Tokenizer](modul1.md) | How many tokens per word does Indonesian text take, and do you need your own tokenizer? | published |
| [Module 2A · A first mini GPT](modul2a.md) | How is a small GPT put together and trained from scratch? | published |
| [Module 2B · Positional encoding](modul2b.md) | Which way of telling the model a token's position works best, including at contexts longer than in training? | published |
| [Module 3 · Attention](modul3.md) | How expensive is attention, and how much do FlashAttention, the KV cache and GQA save? | published |
| [Module 4 · Normalization](modul4.md) | LayerNorm or RMSNorm, and where in the block should normalization go? | published |
| [Module 5 · Feed-forward network](modul5.md) | Do SwiGLU and Mixture of Experts beat a plain GELU MLP, and what do they cost? | published |
| [Module 6 · Training recipe](modul6.md) | What does training cost, and how do precision, learning rate, schedule and model size change the result? | published |
| [Module 7 · Wrap-up](modul7.md) | When every finding is combined, how far does a modern recipe beat the GPT-2 recipe? | published |
| [Module 8 · Evaluating LLMs and agents](modul8.md) | How do you measure output quality, judge bias, mini-agent performance, and the Pareto frontier locally? | published |
| [Module 9 · Diffusion LLMs](modul9.md) | How does a Masked Diffusion LM compare directly against AR Modern GPT on the same data and budget? | published |

Module 3 is the attention core of this site. The KV cache, FlashAttention, PagedAttention, speculative decoding, and distributed training are explained in more depth in [Theory: LLM training and inference systems](../teori/sistem.md).

Every module page follows the same order: what the topic is, goals, prerequisites, glossary, the steps with their lab results, summary, exercises, further reading, then the notebook download.
