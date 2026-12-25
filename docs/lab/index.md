# Lab

Tiap modul menjawab satu pertanyaan lewat eksperimen kecil di satu GPU. Mulai Modul 2A, semua eksperimen memakai GPT mini yang sama. Yang ditukar hanya satu komponen, sementara data, budget, dan seed tetap, jadi perbandingannya adil.

| Modul | Pertanyaan utama | Status |
|---|---|---|
| [Modul 0 · GPU dan alat ukur](modul0.md) | Bagaimana mengukur waktu dan memori GPU dengan benar? | terbit |
| [Modul 1 · Tokenizer](modul1.md) | Berapa token per kata untuk teks Indonesia, dan perlukah tokenizer sendiri? | terbit |
| [Modul 2A · GPT mini pertama](modul2a.md) | Bagaimana GPT kecil dirakit dan dilatih dari nol? | terbit |
| [Modul 2B · Positional encoding](modul2b.md) | Cara mana yang paling baik memberi tahu posisi token, termasuk di konteks yang lebih panjang dari saat training? | terbit |
| [Modul 3 · Attention](modul3.md) | Seberapa mahal attention, dan seberapa banyak FlashAttention, KV cache, dan GQA menghemat? | terbit |
| [Modul 4 · Normalisasi](modul4.md) | LayerNorm atau RMSNorm, dan di mana sebaiknya normalisasi dipasang di dalam block? | terbit |
| [Modul 5 · Feed-forward network](modul5.md) | Apakah SwiGLU dan Mixture of Experts lebih baik daripada MLP GELU biasa, dan berapa biayanya? | terbit |
| [Modul 6 · Resep training](modul6.md) | Berapa biaya training, dan bagaimana presisi, learning rate, schedule, dan ukuran model memengaruhi hasil? | terbit |
| [Modul 7 · Penutup](modul7.md) | Kalau semua temuan digabung, seberapa jauh resep modern mengalahkan resep GPT-2? | terbit |
| [Modul 8 · Evaluasi LLM dan agent](modul8.md) | Bagaimana mengukur kualitas keluaran, bias juri, performa mini-agent, dan Pareto frontier secara lokal? | terbit |
| [Modul 9 · Diffusion LLM](modul9.md) | Bagaimana Masked Diffusion LM dibandingkan langsung dengan AR Modern GPT pada data dan budget yang sama? | terbit |

Modul 3 adalah inti pembahasan arsitektur attention di panduan ini. Penjelasan lebih dalam tentang KV cache, FlashAttention, PagedAttention, speculative decoding, dan distributed training ada di [Teori: Sistem training dan inference LLM](../teori/sistem.md).

Setiap halaman modul berurutan sama: pengertian, tujuan, prasyarat, glosarium, langkah-langkah dengan hasil lab, ringkasan, latihan, bacaan lanjutan, lalu unduhan notebook.
