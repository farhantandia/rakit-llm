# Lab

Each module answers one question with a small experiment on one GPU. From Module 2A on, every experiment uses the same mini GPT. Only one component changes while data, budget and seed stay fixed, so the comparison is fair.

| Module | Main question | Status |
|---|---|---|
| [Module 0 · GPU and measuring tools](modul0.md) | How do you measure GPU time and memory correctly? | published |
| [Module 1 · Tokenizer](modul1.md) | How many tokens per word does Indonesian text take, and do you need your own tokenizer? | published |
| [Module 2A · A first mini GPT](modul2a.md) | How is a small GPT put together and trained from scratch? | published |
| [Module 2B · Positional encoding](modul2b.md) | Which way of telling the model a token's position works best, including at contexts longer than in training? | published |
| [Module 3 · Attention](modul3.md) | How expensive is attention, and how much do FlashAttention, the KV cache and GQA save? | published |

Module 3 is the main goal of this site. The KV cache, FlashAttention and PagedAttention on servers are explained in more depth in [Theory: Attention at inference time](../teori/sistem.md).

Every module page follows the same order: goal and position, theory, lab results, conclusion, then the notebook download.
