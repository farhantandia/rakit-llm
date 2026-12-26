---
icon: lucide/flask-conical
---

# Lab

Each module answers one concrete question through a small experiment on one GPU. From Module 2A onward, every experiment shares the same mini GPT architecture. Only one component changes per experiment while data, compute budget, and seed stay fixed for a fair comparison.

| Module | Main question | Status |
|---|---|---|
| [Module 0 · GPU and measuring tools](modul0.md) | How do you measure GPU time and memory correctly? | published |
| [Module 1 · Tokenizer](modul1.md) | How many tokens per word does Indonesian text take, and do you need a custom tokenizer? | published |
| [Module 2A · A first mini GPT](modul2a.md) | How is a small GPT assembled and trained from scratch? | published |
| [Module 2B · Positional encoding](modul2b.md) | Which method encodes token position most effectively, including at contexts longer than in training? | published |
| [Module 3 · Attention](modul3.md) | How expensive is attention, and how much do FlashAttention, KV cache, and GQA save? | published |
| [Module 4 · Normalization](modul4.md) | LayerNorm or RMSNorm, and where inside the transformer block should normalization sit? | published |
| [Module 5 · Feed-forward network](modul5.md) | Do SwiGLU and Mixture of Experts beat a standard GELU MLP, and what do they cost? | published |
| [Module 6 · Training recipe](modul6.md) | What does training cost, and how do precision, learning rate, schedule, and model size affect results? | published |
| [Module 7 · Wrap-up](modul7.md) | When all findings are combined, how far does a modern architecture and configuration beat the GPT-2 architecture? | published |
| [Module 8 · Evaluating LLMs and agents](modul8.md) | How do you measure output quality, judge bias, mini-agent performance, and the Pareto frontier locally? | published |
| [Module 9 · Diffusion LLMs](modul9.md) | How does a Masked Diffusion LM compare directly against an autoregressive (AR) Modern GPT on the same data and compute budget? | published |

Module 3 is the attention core of this guide. KV cache, FlashAttention, PagedAttention, speculative decoding, and distributed training are explained in more depth in [Theory: LLM training and inference systems](../teori/sistem.md).

Every module page follows a consistent structure: overview, goals, prerequisites, glossary, experiments and measured results, summary, exercises, further reading, and notebook download link.
