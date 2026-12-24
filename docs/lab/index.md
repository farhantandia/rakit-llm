# Lab

Tiap modul menjawab satu pertanyaan lewat eksperimen kecil di satu GPU. Mulai Modul 2A, semua eksperimen memakai GPT mini yang sama. Yang ditukar hanya satu komponen, sementara data, budget, dan seed tetap, jadi perbandingannya adil.

| Modul | Pertanyaan utama | Status |
|---|---|---|
| [Modul 0 · GPU dan alat ukur](modul0.md) | Bagaimana mengukur waktu dan memori GPU dengan benar? | terbit |
| [Modul 1 · Tokenizer](modul1.md) | Berapa token per kata untuk teks Indonesia, dan perlukah tokenizer sendiri? | terbit |
| [Modul 2A · GPT mini pertama](modul2a.md) | Bagaimana GPT kecil dirakit dan dilatih dari nol? | terbit |
| [Modul 2B · Positional encoding](modul2b.md) | Cara mana yang paling baik memberi tahu posisi token, termasuk di konteks yang lebih panjang dari saat training? | terbit |
| [Modul 3 · Attention](modul3.md) | Seberapa mahal attention, dan seberapa banyak FlashAttention, KV cache, dan GQA menghemat? | terbit |

Modul 3 adalah tujuan utama situs ini. Penjelasan lebih dalam tentang KV cache, FlashAttention, dan PagedAttention di server ada di [Teori: Attention saat inference](../teori/sistem.md).

Setiap halaman modul berurutan sama: tujuan dan posisi, teori, hasil lab, kesimpulan, lalu unduhan notebook.
