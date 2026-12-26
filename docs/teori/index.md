---
icon: lucide/book-open
---

# Teori

Tujuh halaman teori ini melengkapi praktikum secara utuh: mulai dari fondasi transformer, tahapan training dan reinforcement learning, sistem training dan inference, RAG dan AI agents, evaluasi, hingga diffusion LLM. Seluruh materi disusun secara mandiri dari catatan kuliah [Stanford CME295: Transformers & Large Language Models](https://cme295.stanford.edu/) Lecture 1 sampai Lecture 8 beserta paper rujukannya, lengkap dengan ilustrasi interaktif dan tanpa mengambil tangkapan layar slide.

Topik yang memiliki praktikum dijelaskan lengkap bersama hasil eksperimennya di bagian Lab. Di bagian Teori, topik tersebut diringkas dan ditautkan langsung ke modul terkait.

| Halaman | Isi utama | Kuliah CME295 | Lab terkait |
|---|---|---|---|
| [Fondasi transformer & LLM](fondasi.md) | dari one-hot sampai attention, encoder-decoder, BERT vs GPT, scaling law, MoE, decoding, prompting | Lecture 1–2 | [Modul 1](../lab/modul1.md), [2A](../lab/modul2a.md), [2B](../lab/modul2b.md), [4](../lab/modul4.md), [5](../lab/modul5.md) |
| [Training bertahap](training.md) | 7 tahap training, data mixture, document packing, model collapse, mid-training, long-context YaRN, SFT & LoRA, RLHF & DPO | Lecture 3 | [Modul 2B](../lab/modul2b.md), [Modul 6](../lab/modul6.md) |
| [Reinforcement learning untuk LLM](rl.md) | desain reward (RM, RLVR, judge), REINFORCE, importance sampling, PPO, GRPO/Dr. GRPO/DAPO, On-Policy Distillation (OPD/OPSD/MOPD) | Lecture 4 | [Modul 6](../lab/modul6.md), [Modul 7](../lab/modul7.md) |
| [Sistem training dan inference LLM](sistem.md) | roofline, prefill vs decode (TTFT/TPOT/TTLT), KV cache, GQA/MQA/MLA, FlashAttention, PagedAttention, speculative decoding, ZeRO & 5D parallelism | Lecture 5 | [Modul 0](../lab/modul0.md), [Modul 3](../lab/modul3.md), [Modul 7](../lab/modul7.md) |
| [RAG, tool calling, dan AI agents](agents.md) | RAG dua tahap (BM25 + RRF + cross-encoder), NDCG/RR, tool calling & router, MCP, prompt caching, ReAct, compaction, coding agents & A2A | Lecture 6 | [Modul 7](../lab/modul7.md) |
| [Evaluasi LLM dan agent](evaluasi.md) | human ratings & Cohen's kappa, `pass@k`, BLEU/ROUGE/METEOR, LLM-as-a-Judge & bias, agent eval, kontaminasi, benchmaxxing, Pareto frontier | Lecture 7 | [Modul 8](../lab/modul8.md) |
| [Diffusion LLM](diffusion.md) | batas autoregressive, difusi diskret berbasis masking (MDLM, LLaDA), ELBO 1/t, training vs BERT MLM, remasking paralel, Block Diffusion | Lecture 8 | [Modul 9](../lab/modul9.md) |

Setiap halaman ditutup dengan ringkasan, soal latihan singkat, dan daftar referensi beserta tautan paper aslinya.
