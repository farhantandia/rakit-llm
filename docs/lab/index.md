---
icon: lucide/flask-conical
---

# Lab

Setiap modul menjawab satu pertanyaan konkret lewat eksperimen kecil di satu GPU. Mulai Modul 2A, seluruh eksperimen memakai arsitektur GPT mini yang sama. Hanya satu komponen yang diubah pada setiap eksperimen, sementara data, *compute budget* (total daya hitung GPU), dan seed dijaga tetap agar perbandingannya adil.

| Modul | Pertanyaan utama | Status |
|---|---|---|
| [Modul 0 · GPU dan alat ukur](modul0.md) | Bagaimana mengukur waktu dan memori GPU dengan benar? | terbit |
| [Modul 1 · Tokenizer](modul1.md) | Berapa token per kata untuk teks bahasa Indonesia, dan perlukah tokenizer sendiri? | terbit |
| [Modul 2A · GPT mini pertama](modul2a.md) | Bagaimana GPT kecil dirakit dan dilatih dari nol? | terbit |
| [Modul 2B · Positional encoding](modul2b.md) | Metode mana yang paling efektif menyandikan posisi token, termasuk pada konteks yang lebih panjang daripada saat training? | terbit |
| [Modul 3 · Attention](modul3.md) | Seberapa mahal attention, dan seberapa banyak FlashAttention, KV cache, serta GQA menghemat? | terbit |
| [Modul 4 · Normalisasi](modul4.md) | LayerNorm atau RMSNorm, dan di mana sebaiknya normalisasi dipasang di dalam blok transformer? | terbit |
| [Modul 5 · Feed-forward network](modul5.md) | Apakah SwiGLU dan Mixture of Experts lebih baik daripada MLP GELU standar, dan berapa biayanya? | terbit |
| [Modul 6 · Resep training](modul6.md) | Berapa biaya training, dan bagaimana presisi, learning rate, schedule, serta ukuran model memengaruhi hasil? | terbit |
| [Modul 7 · Penutup](modul7.md) | Jika seluruh temuan digabungkan, seberapa jauh arsitektur dan konfigurasi modern mengungguli arsitektur GPT-2? | terbit |
| [Modul 8 · Evaluasi LLM dan agent](modul8.md) | Bagaimana mengukur kualitas keluaran, bias juri, performa mini-agent, dan Pareto frontier secara lokal? | terbit |
| [Modul 9 · Diffusion LLM](modul9.md) | Bagaimana kinerja Masked Diffusion LM dibanding model autoregressive (AR) Modern GPT pada data dan *compute budget* yang sama? | terbit |

Modul 3 adalah inti pembahasan arsitektur attention di panduan ini. Penjelasan lebih dalam tentang KV cache, FlashAttention, PagedAttention, speculative decoding, dan distributed training tersedia di [Teori: Sistem training dan inference LLM](../teori/sistem.md).

Setiap halaman modul mengikuti struktur yang konsisten: pengertian, tujuan, prasyarat, glosarium, eksperimen dan hasil terukur, ringkasan, latihan, bacaan lanjutan, serta tautan unduhan notebook.
