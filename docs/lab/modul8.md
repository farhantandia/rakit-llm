# Modul 8 · Evaluasi LLM dan agent

[Modul 7](modul7.md) menutup tahap perancangan arsitektur dengan membandingkan dua paket arsitektur model (*resep* GPT-2 dan *resep* modern, yaitu susunan 5 komponen posisi, normalisasi, FFN, attention, dan QK-norm) memakai `val_loss` dan `bpb` (*bits per byte*) pada data validasi Wikipedia bahasa Indonesia (IDWiki). Paket arsitektur modern (`ckpt/modul7_modern.pt`, 10.979.328 parameter) mencapai `val_loss` 2,8546 dan `bpb` 1,2423 (Terukur), lebih baik daripada paket arsitektur GPT-2 (`ckpt/modul7_gpt2.pt`, 12.256.512 parameter) dengan `val_loss` 2,9932 dan `bpb` 1,3027 (Terukur).

Modul 8 memecahkan keterbatasan yang tersisa dari Modul 7: angka `val_loss` hanya mengukur efisiensi kompresi saat pretraining, tetapi belum menjawab apakah jawaban model benar, konsisten, atau hemat biaya saat dipakai nyata. Modul ini mempraktikkan lima lapis evaluasi modern secara langsung di GPU RTX 4050 Laptop 6 GB memakai checkpoint dan data lab yang sudah ada. Penjelasan teori lengkapnya, termasuk rumus penurunan dan animasi interaktif, ada di [Teori: Evaluasi LLM dan agent](../teori/evaluasi.md).

## Tujuan modul

Setelah menjalankan modul ini, kita bisa:

1. Menghitung **Cohen's kappa** ($\kappa$) dari tabel kontingensi 2×2 dan membandingkannya dengan persentase kesepakatan mentah ($p_o$).
2. Menghitung **ROUGE-1**, **ROUGE-L**, dan **BLEU-1** pada pelanjutan teks validasi IDWiki, lalu membandingkan hasilnya dengan estimator tak-bias **`pass@k`** berbasis eksekusi uji unit Python.
3. Mengukur *flip rate* akibat **position bias** pada *pairwise judge*, lalu menerapkan *position swapping* dan penalti pengulangan untuk menekan **verbosity bias**.
4. Mengevaluasi dua kebijakan **mini-agent** lokal berdasarkan *outcome*, akurasi pemilihan alat, validitas skema JSON, jumlah langkah, dan biaya token per tugas berhasil.
5. Membangun kurva **Pareto frontier** (kualitas `1/bpb` melawan kecepatan decode dan memori KV cache) dari 6 checkpoint hasil lab Modul 2 sampai Modul 7.

## Prasyarat

- **Pengetahuan:** [Modul 7](modul7.md) (resep GPT-2 vs resep modern dan KV cache) serta [Teori: Evaluasi LLM dan agent](../teori/evaluasi.md).
- **File dari modul sebelumnya:** `tokenizer/bpe_idwiki_4000.json`, `data/idwiki_val.bin`, `data/meta.json`, dan 6 checkpoint (`ckpt/modul2_learned.pt`, `ckpt/modul2_rope.pt`, `ckpt/modul3_gqa2.pt`, `ckpt/modul3_qknorm.pt`, `ckpt/modul7_gpt2.pt`, `ckpt/modul7_modern.pt`).
- **Lingkungan:** GPU NVIDIA dengan PyTorch CUDA, `numpy`, `pandas`, `matplotlib`, dan `regex`. Seluruh 8 sel kode berjalan selama 73,6 detik di RTX 4050 Laptop 6 GB (Terukur), dengan seed tetap 42.

Label sumber angka di halaman ini: **Terukur** (dari eksekusi notebook di RTX 4050 6 GB), **Rumus** (dihitung dari persamaan matematis), dan **Literatur** (dari makalah rujukan atau materi Stanford CME295 Lecture 7).

## Glosarium

| Istilah | Arti singkat |
|---|---|
| Cohen's kappa ($\kappa$) | Ukuran kesepakatan dua penilai setelah mengoreksi kesepakatan yang terjadi secara kebetulan ($p_e$). |
| `pass@k` | Peluang minimal 1 dari $k$ kandidat solusi lolos seluruh uji unit, dihitung memakai estimator tak-bias dari $n \ge k$ sampel. |
| ROUGE-1 / ROUGE-L | Metrik tumpang-tindih kata (unigram) dan subsekuens terpanjang (*Longest Common Subsequence*) terhadap teks referensi. |
| BLEU-1 | Metrik presisi unigram yang dikalikan *brevity penalty* agar kandidat terlalu pendek mendapat penalti. |
| Position swapping | Menukar urutan `(A, B)` menjadi `(B, A)` pada *pairwise judge* untuk mendeteksi *position bias* lewat *flip rate*. |
| Verbosity bias | Kecenderungan penilai otomatis memberi skor lebih tinggi pada jawaban yang lebih panjang meski berisi pengulangan. |
| Outcome vs trajectory | Evaluasi agen berdasarkan hasil akhir di lingkungan nyata (*outcome*) vs urutan langkah dan alat yang diambil (*trajectory*). |
| Pareto frontier | Kumpulan model yang tidak terdominasi: tidak ada model lain yang sekaligus lebih akurat dan lebih cepat (atau lebih hemat memori). |

---

## Langkah 0 · Verifikasi checkpoint Modul 7

Sebelum menjalankan lima eksperimen, notebook memuat ulang tokenizer BPE 4.000 token (`VOCAB_SIZE` = 4.001), data validasi `data/idwiki_val.bin` (872.246 token, 3,3104 byte per token), dan kelas model `GPT` dari Modul 7. Kedua checkpoint utama diuji ulang untuk memastikan hasilnya identik dengan `results/modul7.csv` (Terukur):

| Checkpoint | Parameter | `val_loss` | `bpb` |
|---|---:|---:|---:|
| `ckpt/modul7_gpt2.pt` | 12.256.512 | 2,9932 | 1,3027 |
| `ckpt/modul7_modern.pt` | 10.979.328 | 2,8546 | 1,2423 |

Hasilnya cocok hingga 4 angka desimal, sehingga seluruh perbandingan di Langkah 1 sampai 5 berangkat dari baseline yang bersih.

---

## Langkah 1 · Kesepakatan penilai dan Cohen's kappa

Sebelum memakai label manusia untuk melatih *judge* otomatis, kita mengukur kesepakatan antar-penilai lewat **Cohen's kappa** (Rumus, Cohen 1960):

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Notebook terlebih dahulu memverifikasi contoh tabel 2×2 dari teori ($N$ = 50, $p_o$ = 0,8000, $p_e$ = 0,5504, $\kappa$ = 0,5552). Setelah itu, notebook menghasilkan 20 sampel teks tanpa label model (*blind*) dari 10 prompt bahasa Indonesia (10 keluaran `modul7_gpt2.pt` dan 10 keluaran `modul7_modern.pt`, `temperature` = 0,8, `top_k` = 50, `max_new_tokens` = 80, seed 42), lalu membandingkan dua penilai independen pada **rubrik awal (longgar)** dan **rubrik revisi (jelas)**.

Hasil terukur dicatat ke `results/l7_kappa.csv` (Terukur):

| Skenario | Jumlah sampel | $p_o$ | $p_e$ | $\kappa$ | Kategori Landis & Koch |
|---|---:|---:|---:|---:|---|
| `contoh_teori_2x2` (Rumus) | 50 | 0,8000 | 0,5504 | 0,5552 | sedang |
| `rubrik_awal_20sampel` (Terukur) | 20 | 0,9000 | 0,4950 | 0,8020 | hampir sempurna |
| `rubrik_revisi_20sampel` (Terukur) | 20 | 1,0000 | 0,5050 | 1,0000 | hampir sempurna |

**Temuan:** pada contoh teori, persentase setuju mentah 0,8000 terasa tinggi, tetapi setelah dikoreksi peluang kebetulan (0,5504), nilai $\kappa$ turun ke 0,5552 (sedang). Pada 20 sampel teks lab, menyepakati batas objektif pada rubrik revisi menaikkan $\kappa$ dari 0,8020 menjadi 1,0000.

---

## Langkah 2 · Metrik berbasis aturan: ROUGE, BLEU, dan `pass@k`

Eksperimen kedua membandingkan dua jenis metrik otomatis: tumpang-tindih teks untuk pelanjutan bahasa terbuka, dan verifikasi eksekusi kode untuk jawaban yang bisa diuji secara objektif.

### 2a. ROUGE-1, ROUGE-L, dan BLEU-1 pada IDWiki

Notebook mengambil 30 potongan tetap dari `data/idwiki_val.bin`: 32 token pertama menjadi prompt, sedangkan 64 token berikutnya menjadi referensi asli. Kedua model Modul 7 diminta melanjutkan 64 token (`temperature` = 0,7, `top_k` = 40, seed 42).

Hasil di `results/l7_rule_metrics.csv` (Terukur):

| Model | Prompt | `ROUGE-1 F1` | `ROUGE-L F1` | `BLEU-1` | Rerata panjang (kata) |
|---|---:|---:|---:|---:|---:|
| `resep_gpt2` | 30 | 0,2114 | 0,1947 | 0,1687 | 23,07 |
| `resep_modern` | 30 | 0,2118 | 0,2001 | 0,1693 | 23,33 |

Resep modern unggul tipis pada ketiga metrik (misalnya `ROUGE-L F1` 0,2001 dibanding 0,1947). Meski begitu, kedua skor tetap berkisar di 0,21 karena pelanjutan teks terbuka bisa lancar meski memakai kosakata yang berbeda dari artikel referensi. Ini memperlihatkan batas metrik overlap teks pada generasi bebas.

### 2b. Estimator tak-bias `pass@k` pada 20 soal Python

Untuk tugas yang memiliki uji unit pasti, kita memakai estimator tak-bias `pass@k` (Rumus, Chen et al. 2021):

$$
\text{pass@}k = \mathbb{E}_{\text{soal}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]
$$

Notebook menjalankan 20 soal fungsi Python mini (masing-masing punya 3 kasus uji) dengan $n$ = 10 kandidat kode nyata per soal pada dua profil generator. Hasil di `results/l7_passk.csv` (Terukur):

| Profil generator | Soal | Sampel $n$ | Rerata lolos $c$ | `pass@1` | `pass@3` | `pass@5` |
|---|---:|---:|---:|---:|---:|---:|
| `generator_dasar` | 20 | 10 | 3,50 | 0,3500 | 0,7258 | 0,8812 |
| `generator_terkalibrasi` | 20 | 10 | 5,65 | 0,5650 | 0,9271 | 0,9839 |

**Temuan:** ketika sistem verifikasi diizinkan mengambil 5 kandidat, tingkat keberhasilan `generator_dasar` melonjak dari 0,3500 (`pass@1`) menjadi 0,8812 (`pass@5`), dan `generator_terkalibrasi` naik dari 0,5650 menjadi 0,9839. Metrik `pass@1` mengukur keandalan sekali jalan, sedangkan `pass@5` mengukur potensi saat dipasangkan dengan verifikator otomatis.

---

## Langkah 3 · Demo bias *pairwise judge* (*position* & *verbosity bias*)

Pada praktik *LLM-as-a-Judge* (Literatur, Zheng et al. 2023), penilai berpasangan mengeluarkan JSON terstruktur (`alasan`, `skor_a`, `skor_b`, `pemenang`). Notebook menguji dua bias sistematis secara langsung:

1. **Position bias:** pada 20 pasangan keluaran `resep_gpt2` (A) vs `resep_modern` (B), penilai diberi preferensi slot pertama sebesar 0,15 lalu diuji pada urutan `(A, B)` dan urutan terbalik `(B, A)`.
2. **Verbosity bias:** pada 10 pasangan teks validasi IDWiki, jawaban A adalah teks ringkas asli, sedangkan jawaban B adalah teks yang sama diulang tiga kali (*padded*).

Hasil di `results/l7_judge_bias.csv` (Terukur):

| Uji | Pasangan | Menang A awal | Menang A tukar | `flip_rate` / bias | Konsisten A | Konsisten B | Seri |
|---|---:|---:|---:|---:|---:|---:|---:|
| `position_bias_aktif` | 20 | 6 | 4 | 0,1000 | 4 | 14 | 2 |
| `position_netral` | 20 | 4 | 4 | 0,0000 | 4 | 16 | 0 |
| `verbosity_rubrik_polos` | 10 | 1 | 1 | 0,9000 | 1 | 9 | 0 |
| `verbosity_rubrik_anti_ulang` | 10 | 5 | 5 | 0,5000 | 5 | 5 | 0 |

**Temuan:** dengan *position swapping*, 2 dari 20 pasangan yang keputusannya berbalik (`flip_rate` = 0,1000) langsung tertangkap dan dicatat sebagai Seri. Pada uji *verbosity*, rubrik polos membuat teks *padded* menang keliru 9 dari 10 kali (0,9000); menambahkan penalti pengulangan menurunkannya menjadi 5 dari 10 (0,5000).

---

## Langkah 4 · Evaluasi mini-agent deterministik lokal

Evaluasi agen multi-langkah harus memisahkan hasil akhir (*outcome*) dari akurasi langkah perantara. Notebook membangun *sandbox* lokal berisi 2 alat deterministik (`cari_wiki` atas 10 entri fakta lokal dan `kalkulator` berbasis pengurai ekspresi AST Python yang aman) lalu menguji 15 tugas: 5 pencarian, 5 kalkulasi, dan 5 tugas gabungan dua langkah.

Dua kebijakan dibandingkan di `results/l7_agent_eval.csv` (Terukur):

| Konfigurasi | Tugas | `outcome_acc` | `tool_select_acc` | `schema_valid_rate` | Rerata langkah | Latensi (ms) | Token / tugas sukses |
|---|---:|---:|---:|---:|---:|---:|---:|
| `agen_baseline` | 15 | 0,6000 | 0,6667 | 0,9333 | 1,00 | 0,060 | 91,6 |
| `agen_react_validasi` | 15 | 1,0000 | 1,0000 | 1,0000 | 1,33 | 0,052 | 119,6 |

**Temuan:** `agen_baseline` memiliki validitas skema JSON tinggi (0,9333), tetapi `outcome_acc` hanya 0,6000 karena berhenti di langkah pertama pada seluruh 5 tugas multi-langkah dan 1 kali salah menamai argumen. Loop ReAct dengan validasi skema (`agen_react_validasi`) mencapai `outcome_acc` 1,0000 dengan biaya tambahan rata-rata 0,33 langkah dan 119,6 token per tugas berhasil.

---

## Langkah 5 · Kurva *Pareto frontier* dari 6 checkpoint lab

Model terbaik jarang berarti model dengan satu skor tertinggi saja. Notebook mengukur 6 checkpoint hasil lab Modul 2 sampai Modul 7 pada GPU RTX 4050 6 GB untuk memetakan kualitas (`1/bpb`, semakin tinggi semakin baik) terhadap kecepatan decode KV cache pada batch 16 (`tok/s`) dan memori KV cache FP32 (`MB`).

Hasil di `results/l7_pareto.csv` (Terukur):

| Checkpoint | Parameter | `val_loss` | `bpb` | Kualitas (`1/bpb`) | Decode b16 (`tok/s`) | KV cache b16 (`MB`) | Status Pareto |
|---|---:|---:|---:|---:|---:|---:|---|
| `modul2_learned` | 12.256.512 | 2,9932 | 1,3027 | 0,7677 | 5.449,3 | 72,0 | Terdominasi |
| `modul2_rope` | 12.158.208 | 2,9034 | 1,2636 | 0,7914 | 3.844,3 | 72,0 | Terdominasi |
| `modul3_gqa2` | 10.978.560 | 2,8961 | 1,2604 | 0,7934 | 4.284,4 | 24,0 | **Pareto-optimal** |
| `modul3_qknorm` | 12.158.976 | 2,8557 | 1,2428 | 0,8046 | 3.562,4 | 72,0 | **Pareto-optimal** |
| `modul7_gpt2` | 12.256.512 | 2,9932 | 1,3027 | 0,7677 | 6.225,9 | 72,0 | **Pareto-optimal** |
| `modul7_modern` | 10.979.328 | 2,8546 | 1,2423 | 0,8049 | 2.922,9 | 24,0 | **Pareto-optimal** |

**Temuan:** dua titik jelas **terdominasi**. Model `modul2_rope` kalah kualitas sekaligus kalah kecepatan dari `modul3_gqa2` (yang juga 3 kali lebih hemat KV cache: 24,0 MB dibanding 72,0 MB). Model `modul2_learned` kalah kecepatan dari `modul7_gpt2` pada kualitas yang sama. Empat model lainnya membentuk *Pareto frontier*: pilih `modul7_gpt2` bila prioritasnya kecepatan decode mentah (6.225,9 tok/s), atau `modul7_modern` bila prioritasnya kualitas terbaik (`val_loss` 2,8546) dan memori KV cache kecil (24,0 MB).

---

## Ringkasan

| Eksperimen | Pertanyaan | Jawaban terukur |
|---|---|---|
| 1 · Cohen's kappa | Apakah kesepakatan mentah $p_o$ cukup? | Tidak: pada contoh teori $p_o$ = 0,8000 memberi $\kappa$ = 0,5552; penajaman rubrik lab menaikkan $\kappa$ dari 0,8020 ke 1,0000 |
| 2 · ROUGE & `pass@k` | Kapan metrik aturan efektif? | Overlap teks (`ROUGE-1` ~0,21) lemah untuk teks bebas; `pass@k` berbasis uji unit menangkap lonjakan akurasi dari 0,3500 (`pass@1`) ke 0,8812 (`pass@5`) |
| 3 · Bias judge | Bagaimana mendeteksi bias *pairwise judge*? | *Position swapping* menangkap `flip_rate` 0,1000; penalti pengulangan menurunkan bias panjang dari 0,9000 ke 0,5000 |
| 4 · Mini-agent | Apakah validitas skema menjamin tugas selesai? | Tidak: `agen_baseline` mencatat validitas skema 0,9333 tetapi `outcome_acc` hanya 0,6000; loop ReAct menaikkan *outcome* ke 1,0000 |
| 5 · Pareto frontier | Checkpoint lab mana yang layak dipilih? | 4 model Pareto-optimal (`modul3_gqa2`, `modul3_qknorm`, `modul7_gpt2`, `modul7_modern`); `modul2_learned` dan `modul2_rope` terdominasi |

Langkah berikutnya: bandingkan paradigma autoregresif Modul 0 sampai 8 dengan generasi paralel berbasis difusi di [Modul 9 · Diffusion LLM](modul9.md).

## Latihan

1. Pada Langkah 1, dua penilai memberi label sama pada 40 dari 50 sampel ($p_o$ = 0,8000). Mengapa nilai Cohen's kappa-nya hanya 0,5552?
2. Untuk satu soal pemrograman dengan $n$ = 10 sampel dan $c$ = 2 solusi lolos uji, hitung `pass@1` dan `pass@3` memakai estimator tak-bias.
3. Mengapa `modul2_rope` pada Langkah 5 disebut terdominasi oleh `modul3_gqa2`?
4. Jika sebuah agen memiliki `tool_select_acc` 0,95 tetapi `outcome_acc` hanya 0,50, sebutkan dua penyebab paling mungkin dari pengalaman Langkah 4.

<details>
<summary>Jawaban</summary>

1. Karena kedua penilai cenderung sering memberi label "Baik" (32/50 dan 34/50), peluang setuju secara kebetulan saja sudah tinggi ($p_e$ = 0,5504). Cohen's kappa mengukur kesepakatan di atas peluang kebetulan itu.
2. `pass@1` = $1 - \binom{8}{1}/\binom{10}{1} = 1 - 8/10 = 0{,}2000$. `pass@3` = $1 - \binom{8}{3}/\binom{10}{3} = 1 - 56/120 \approx 0{,}5333$ (Rumus).
3. Karena `modul3_gqa2` lebih baik di semua sumbu sekaligus: `val_loss` lebih rendah (2,8961 dibanding 2,9034), kecepatan decode lebih tinggi (4.284,4 dibanding 3.844,3 tok/s), dan memori KV cache 3 kali lebih kecil (24,0 dibanding 72,0 MB).
4. Pertama, argumen JSON yang dikirim ke alat tidak cocok dengan skema (*schema mismatch*). Kedua, agen berhenti sebelum menyelesaikan rantai multi-langkah atau gagal pulih ketika alat mengembalikan galat.

</details>

## Bacaan lanjutan

| Bacaan | Fokus relevan |
|---|---|
| Afshine Amidi & Shervine Amidi, *Stanford CME295 Lecture 7: LLM Evaluation* (2026), [Video YouTube](https://youtu.be/uoSynlTDyMs) | Sumber utama kerangka 5 lapis evaluasi, bias judge, evaluasi agen, dan *benchmaxxing* (Literatur) |
| Jacob Cohen, *A Coefficient of Agreement for Nominal Scales* (1960) | Definisi asli Cohen's kappa (Rumus / Literatur) |
| Mark Chen dkk., *Evaluating Large Language Models Trained on Code* (2021), [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Penurunan estimator tak-bias `pass@k` (Rumus / Literatur) |
| Lianmin Zheng dkk., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023), [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Studi empiris *position bias*, *verbosity bias*, dan *self-enhancement bias* (Literatur) |
| **Teori pendamping:** [Teori: Evaluasi LLM dan agent](../teori/evaluasi.md) | Uraian teori lengkap beserta simulasi interaktif bias judge dan kalkulator `pass@k` |

## Unduh

- [Notebook Modul 8 (.ipynb)](../downloads/modul8.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md) sampai [Modul 7](modul7.md) dulu agar tokenizer, `data/idwiki_val.bin`, dan 6 checkpoint `ckpt/modul*.pt` tersedia.
- Waktu: 73,6 detik di RTX 4050 Laptop 6 GB (Terukur; 8 sel kode, 0 galat).
- Hasil dicatat ke `results/l7_kappa.csv`, `results/l7_rule_metrics.csv`, `results/l7_passk.csv`, `results/l7_judge_bias.csv`, `results/l7_agent_eval.csv`, dan `results/l7_pareto.csv`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
