---
icon: lucide/book-open
---

# Theory

These seven theory pages complement the labs end to end: from transformer foundations, staged training and reinforcement learning, training and inference systems, RAG and AI agents, evaluation, to diffusion LLMs. All material is written independently from study notes on [Stanford CME295: Transformers & Large Language Models](https://cme295.stanford.edu/) Lectures 1 through 8 and their cited papers, complete with original interactive illustrations and no slide screenshots.

Topics that have a lab are explained in full with measured results in the Lab section. Here they get a concise summary and a direct link to the related module.

| Page | Main topics | CME295 Lecture | Related lab |
|---|---|---|---|
| [Transformer & LLM foundations](fondasi.md) | from one-hot to attention, encoder-decoder, BERT vs GPT, scaling laws, MoE, decoding, prompting | Lecture 1–2 | [Module 1](../lab/modul1.md), [2A](../lab/modul2a.md), [2B](../lab/modul2b.md), [4](../lab/modul4.md), [5](../lab/modul5.md) |
| [Staged training](training.md) | 7 training stages, data mixture, document packing, model collapse, mid-training, long-context YaRN, SFT & LoRA, RLHF & DPO | Lecture 3 | [Module 2B](../lab/modul2b.md), [Module 6](../lab/modul6.md) |
| [Reinforcement learning for LLMs](rl.md) | reward design (RM, RLVR, judge), REINFORCE, importance sampling, PPO, GRPO/Dr. GRPO/DAPO, On-Policy Distillation (OPD/OPSD/MOPD) | Lecture 4 | [Module 6](../lab/modul6.md), [Module 7](../lab/modul7.md) |
| [LLM training and inference systems](sistem.md) | roofline, prefill vs decode (TTFT/TPOT/TTLT), KV cache, GQA/MQA/MLA, FlashAttention, PagedAttention, speculative decoding, ZeRO & 5D parallelism | Lecture 5 | [Module 0](../lab/modul0.md), [Module 3](../lab/modul3.md), [Module 7](../lab/modul7.md) |
| [RAG, tool calling, and AI agents](agents.md) | two-stage RAG (BM25 + RRF + cross-encoder), NDCG/RR, tool calling & router, MCP, prompt caching, ReAct, compaction, coding agents & A2A | Lecture 6 | [Module 7](../lab/modul7.md) |
| [Evaluating LLMs and agents](evaluasi.md) | human ratings & Cohen's kappa, `pass@k`, BLEU/ROUGE/METEOR, LLM-as-a-Judge & biases, agent eval, contamination, benchmaxxing, Pareto frontier | Lecture 7 | [Module 8](../lab/modul8.md) |
| [Diffusion LLMs](diffusion.md) | autoregressive limits, masked discrete diffusion (MDLM, LLaDA), 1/t ELBO, training vs BERT MLM, parallel remasking, Block Diffusion | Lecture 8 | [Module 9](../lab/modul9.md) |

Every page ends with a summary, short exercises, and a reference list with links to the original papers.
