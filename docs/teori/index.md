# Teori

Tujuh halaman teori yang melengkapi lab secara utuh: dari fondasi transformer, tahapan training dan reinforcement learning, sistem training dan inference, RAG dan AI agents, evaluasi, sampai diffusion LLM. Halaman di sini disusun dari catatan belajar penulis atas kuliah [Stanford CME295: Transformers & Large Language Models](https://cme295.stanford.edu/) Lecture 1 sampai Lecture 8, ditambah paper rujukannya. Teksnya ditulis ulang dengan kata-kata sendiri, tanpa gambar slide; ilustrasinya dibuat sendiri.

Topik yang punya lab dijelaskan lengkap dengan hasil terukur di halaman lab. Di sini topik itu diringkas dan diberi tautan ke modul terkait.

| Halaman | Isi utama | Lecture | Lab terkait |
|---|---|---|---|
| [Fondasi transformer & LLM](fondasi.md) | dari one-hot sampai attention, encoder-decoder, BERT vs GPT, scaling law, MoE, decoding, prompting | L1–L2 | [Modul 1](../lab/modul1.md), [2A](../lab/modul2a.md), [2B](../lab/modul2b.md), [4](../lab/modul4.md), [5](../lab/modul5.md) |
| [Training bertahap](training.md) | 7 tahap training, data mixture, document packing, model collapse, mid-training, long-context YaRN, SFT & LoRA, RLHF & DPO | L3 | [Modul 2B](../lab/modul2b.md), [Modul 6](../lab/modul6.md) |
| [Reinforcement learning untuk LLM](rl.md) | desain reward (RM, RLVR, judge), REINFORCE, importance sampling, PPO, GRPO/Dr. GRPO/DAPO, On-Policy Distillation (OPD/OPSD/MOPD) | L4 | [Modul 6](../lab/modul6.md), [Modul 7](../lab/modul7.md) |
| [Sistem training dan inference LLM](sistem.md) | roofline, prefill vs decode (TTFT/TPOT/TTLT), KV cache, GQA/MQA/MLA, FlashAttention, PagedAttention, speculative decoding, ZeRO & 5D parallelism | L5 | [Modul 0](../lab/modul0.md), [Modul 3](../lab/modul3.md), [Modul 7](../lab/modul7.md) |
| [RAG, tool calling, dan AI agents](agents.md) | RAG dua tahap (BM25 + RRF + cross-encoder), NDCG/RR, tool calling & router, MCP, prompt caching, ReAct, compaction, coding agents & A2A | L6 | [Modul 7](../lab/modul7.md) |
| [Evaluasi LLM dan agent](evaluasi.md) | human ratings & Cohen's kappa, `pass@k`, BLEU/ROUGE/METEOR, LLM-as-a-Judge & bias, agent eval, kontaminasi, benchmaxxing, Pareto frontier | L7 | [Modul 8](../lab/modul8.md) |
| [Diffusion LLM](diffusion.md) | batas autoregressive, difusi diskret bertopeng (MDLM, LLaDA), ELBO 1/t, training vs BERT MLM, remasking paralel, Block Diffusion | L8 | [Modul 9](../lab/modul9.md) |

Setiap halaman ditutup dengan ringkasan, soal latihan singkat, dan daftar referensi (paper beserta tautannya).
