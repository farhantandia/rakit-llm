# Modul 9 · Diffusion LLM

Setelah [Modul 0](modul0.md) sampai [Modul 7](modul7.md) merakit model bahasa **autoregressive (AR)** dan [Modul 8](modul8.md) mengevaluasinya, modul terakhir ini menguji paradigma generasi yang sama sekali berbeda. Di model AR, teks dihasilkan satu token demi satu token dari kiri ke kanan dengan *causal attention*. Hasil terbaiknya adalah paket arsitektur modern (*resep modern*, susunan 5 komponen RoPE, RMSNorm, SwiGLU, GQA-2, dan QK-norm) di [Modul 7](modul7.md) (`ckpt/modul7_modern.pt`, 10.979.328 parameter) yang mencapai `val_loss` 2,8546 (`bpb` 1,2423) pada data validasi Wikipedia bahasa Indonesia (IDWiki) (Terukur).

Modul 9 memecahkan keterbatasan penulisan sekuensial 1 token per langkah tersebut secara langsung di laptop yang sama (RTX 4050 Laptop 6 GB) memakai **Masked Diffusion Language Model (MDLM)**. Alih-alih mengetik satu token per langkah, model difusi memulai dari urutan berisi token `[MASK]` lalu membuka banyak token sekaligus secara bertahap. Dasar teori lengkap, penurunan ELBO, serta perbandingan MDLM, LLaDA, dan Block Diffusion dibahas di [Teori: Diffusion LLM](../teori/diffusion.md).

Supaya perbandingannya adil, kita mempertahankan arsitektur resep modern Modul 7 secara utuh dan hanya mengubah dua hal:

1. **Perhatian dua arah (*bidirectional attention*):** mengganti `is_causal=True` menjadi `is_causal=False`, sehingga tiap posisi `[MASK]` membaca konteks kiri dan kanan sekaligus.
2. **Token `[MASK]` dan objektif ELBO $1/t$:** menambah 1 token khusus `[MASK]` (ID 4.001, sehingga `vocab_size` menjadi 4.002 dan total parameter menjadi 10.979.712), lalu melatih model memprediksi token asli hanya pada posisi `[MASK]` di seluruh rentang rasio mask $t \in (0, 1]$.

## Tujuan modul

Setelah membaca dan menjalankan modul ini, kita bisa:

1. Memastikan secara hitungan bahwa estimator ELBO berbobot $1/t$ memberi nilai awal model acak yang mendekati batas teoretis $\ln(4.002) = 8{,}2945$ nat (Rumus).
2. Membandingkan biaya training dan kualitas pemodelan (ELBO, BPB, kecepatan training, peak VRAM) antara MDLM dan AR Modern GPT pada anggaran 3.000 step yang sama persis.
3. Mengukur throughput generasi paralel (`tok/s`) pada `steps = 8, 16, 32, 64` untuk `batch = 1` dan `batch = 16`, lalu melihat di titik mana difusi mengalahkan atau kalah dari AR + KV cache.
4. Menilai langsung perbedaan kualitas teks antara *low-confidence remasking* dan *random remasking*, serta melihat keunggulan bawaan difusi pada tugas *infilling* tengah kalimat.

## Prasyarat

- **Pengetahuan:** [Modul 7](modul7.md) (resep modern dan KV cache) serta [Teori: Diffusion LLM](../teori/diffusion.md) (proses maju/balik, ELBO $1/t$, dan remasking).
- **File dari modul sebelumnya:** kamus `tokenizer/bpe_idwiki_4000.json` (Modul 1), data `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Modul 2A), serta acuan `results/modul7.csv` dan `results/modul7_kv.csv` (Modul 7).
- **Hardware & waktu:** GPU NVIDIA yang mendukung bf16 dan FlashAttention SDPA (RTX 4050 Laptop 6 GB). Total waktu eksekusi notebook dari awal sampai akhir sekitar 6 menit (Terukur; 359 detik).

## Glosarium singkat

| Istilah | Arti singkat |
|---|---|
| Absorbing-state / Masked Diffusion | Difusi diskret yang merusak teks dengan mengganti sebagian token menjadi satu token khusus `[MASK]`. |
| Bidirectional attention | Perhatian penuh tanpa *causal mask* (`is_causal=False`), sehingga setiap token melihat sisi kiri dan kanan sekaligus. |
| ELBO (Evidence Lower Bound) | Batas bawah $\log p_\theta(x_0)$; bentuk negatifnya menjadi batas atas NLL (*Negative Log-Likelihood*) yang dapat dibandingkan dengan `val_loss` AR. |
| Stratified sampling $t$ | Membagi interval $[\epsilon, 1]$ menjadi $B$ sub-interval seragam dalam satu batch untuk menekan varians gradien bobot $1/t$. |
| Low-confidence remasking | Mempertahankan token hasil prediksi dengan probabilitas tertinggi dan me-remask sisanya untuk ditebak ulang di langkah berikutnya. |
| Random remasking | Membuka dan me-remask posisi secara acak mengikuti jadwal rasio $s/t$. |
| Infilling | Mengisi bagian tengah kalimat yang kosong dengan memanfaatkan konteks kiri dan kanan sekaligus. |

## Setup eksperimen adil

Semua faktor luar (dataset, panjang konteks, batch size, optimizer, jadwal learning rate, presisi, jumlah step, dan seed) dikunci identik dengan resep modern [Modul 7](modul7.md).

| Komponen | AR Modern GPT (`ckpt/modul7_modern.pt`) | MDLM Modern (`ckpt/modul8_diffusion.pt`) |
|---|---|---|
| Dataset | IDWiki BPE 4k (84.984.943 token train, 872.246 token val) | Sama persis |
| Kamus (`vocab_size`) | 4.001 (4.000 BPE + `eot = 4000`) | 4.002 (+ `[MASK] = 4001`) |
| Arsitektur | 6 layer, `d_model = 384`, 6 head q, 2 head kv (GQA-2), RoPE, RMSNorm, SwiGLU 1.024, QK-norm | Sama persis |
| Pola attention | Causal (`is_causal=True`) | Bidirectional (`is_causal=False`) |
| Jumlah parameter | 10.979.328 (Terukur) | 10.979.712 (+384 untuk 1 baris `[MASK]`, Terukur) |
| Training | 3.000 step, `B = 32`, `T = 256` (~24,58 juta token), AdamW `lr` 1e-3 ke 1e-4, warmup 200, bf16, seed 42 | Sama persis |
| Objektif | Next-token cross-entropy | Weighted masked cross-entropy ($1/t$, $t \in [10^{-3}, 1]$ terstratifikasi) |

Perubahan kode inti dari GPT Modul 7 ke MDLM hanya menyentuh satu baris attention, fungsi loss $1/t$, dan loop sampling iteratif:

```python
# 1. Perubahan tunggal di attention: matikan causal mask
y = F.scaled_dot_product_attention(
    q, k, v, is_causal=False, enable_gqa=(self.n_kv_head != self.n_head)
)

# 2. Loss ELBO berbobot 1/t (hanya pada posisi [MASK])
ce = F.cross_entropy(logits.view(-1, logits.size(-1)), x0.view(-1), reduction="none").view(B, L)
loss = ((ce * mask.float()) / t[:, None]).sum() / (B * L)
```

## Langkah 1: verifikasi numerik ELBO

Sebelum memulai training 3.000 step, kita menguji dua hal pada model acak yang bobotnya baru diinisialisasi:

1. Kalimat uji `"Jakarta adalah ibu kota negara Indonesia"` terpecah menjadi 7 token BPE; pada $t = 0{,}5$, sebagian posisi langsung berubah menjadi `[MASK]`.
2. Jika estimator $1/t$ tak-bias, rata-rata `mdlm_loss` pada model acak harus mendekati $-\ln(1/4.002) = 8{,}2945$ nat (Rumus).

**Hasil (Terukur):** rata-rata ELBO pada 10 batch validasi acak adalah **8,3840 nat** (selisih sekitar 1% dari 8,2945 nat akibat variasi acak batch). Verifikasi ini memastikan implementasi bobot $1/t$ dan normalisasi terhadap $B \times L$ sudah tepat.

## Langkah 2: hasil training MDLM vs AR Modern GPT

Evaluasi akhir MDLM memakai rata-rata Monte Carlo `k_mc = 8` sampel $t$ terstratifikasi pada seluruh 106 batch tetap di `data/idwiki_val.bin` (3,3149 byte per token), lalu dikonversi ke BPB dengan rumus yang sama seperti Modul 7: $\text{BPB} = \text{ELBO} / (\ln 2 \times 3{,}3149)$.

**Hasil (Terukur, `results/modul8_diffusion.csv` vs `results/modul7.csv`):**

| Model (3.000 step, seed 42, bf16) | Parameter | Val NLL / ELBO | BPB | Speed training | Peak VRAM | Durasi |
|---|---|---|---|---|---|---|
| AR Modern GPT (`modul7_modern.pt`) | 10.979.328 | 2,8546 (NLL eksak) | 1,2423 | 98.037 tok/s | 1.605 MB | 4,2 menit |
| MDLM Modern (`modul8_diffusion.pt`) | 10.979.712 | 4,4611 (ELBO) | 1,9415 | 86.520 tok/s | 1.386 MB | 4,7 menit |

Selama training, `val_elbo` (20 batch, `k_mc = 2`) turun mulus dari 6,343 (step 250) ke 5,140 (step 1.000), 4,755 (step 2.000), hingga 4,580 di step 2.999, dan evaluasi penuh memberi **4,4611** (BPB **1,9415**).

Tiga pelajaran utama dari angka terukur ini:

1. **Biaya training mirip:** kecepatan training MDLM (86.520 tok/s) hanya sekitar 11,7% lebih lambat dari AR (98.037 tok/s) karena *bidirectional attention* menghitung seluruh matriks $T \times T$ penuh tanpa memotong sisi kanan. Peak VRAM tetap rendah (1.386 MB, jauh di bawah batas 6 GB).
2. **Kesenjangan NLL di anggaran token kecil:** pada 3.000 step (~24,58 juta token), ELBO MDLM lebih tinggi +1,6065 nat dibanding NLL AR. Ini selaras dengan temuan literatur (Literatur, Sahoo dkk. 2024; Nie dkk. 2025): dalam satu langkah training difusi, rata-rata hanya separuh token yang masuk ke loss, dan model harus belajar memprediksi di seluruh rentang noise $t \in (0, 1]$ sekaligus. Karena itu difusi membutuhkan anggaran token lebih besar untuk mengejar NLL model AR.
3. **ELBO adalah batas atas:** nilai 4,4611 merupakan batas atas NLL, bukan NLL eksak. Kesenjangan terhadap NLL sejati model bisa sedikit lebih sempit daripada angka batas atasnya.

## Langkah 3: kecepatan generasi paralel dan strategi remasking

Keunggulan utama difusi terletak saat **generasi**: kita dapat mengatur jumlah langkah $S$ secara bebas. Di sini kita mengukur throughput median (`tok/s`) pada `steps = 8, 16, 32, 64`, `batch = 1` dan `batch = 16`, untuk panjang keluaran `gen_len = 128` (`low_conf` dan `random`) serta `gen_len = 252` (`low_conf`, memenuhi `BLOCK_SIZE = 256` setelah prompt 4 token `"Indonesia adalah"`).

Acuan AR Modern GPT + KV cache dari `results/modul7_kv.csv` (Terukur): **254,4 tok/s** pada `batch = 1` dan **3.665 tok/s** pada `batch = 16`.

**Hasil throughput `low_conf` (Terukur, `results/modul8_gen.csv`):**

| Konfigurasi MDLM (`low_conf`) | `steps = 8` | `steps = 16` | `steps = 32` | `steps = 64` |
|---|---|---|---|---|
| `batch = 1`, `gen_len = 128` | 2.200,6 tok/s (8,7× AR) | 1.341,6 tok/s (5,3× AR) | 652,7 tok/s (2,6× AR) | 328,2 tok/s (1,3× AR) |
| `batch = 16`, `gen_len = 128` | 16.239,6 tok/s (4,4× AR) | 8.586,0 tok/s (2,3× AR) | 4.276,3 tok/s (1,2× AR) | 2.053,9 tok/s (0,56× AR) |
| `batch = 1`, `gen_len = 252` | 5.700,8 tok/s | 2.704,8 tok/s | 1.177,7 tok/s | 650,5 tok/s |
| `batch = 16`, `gen_len = 252` | 21.456,3 tok/s | 10.614,6 tok/s | 5.340,2 tok/s | 2.721,1 tok/s |

Pada `gen_len = 128`, strategi `random` mencatat throughput yang hampir sama (`batch = 1`: 3.427,4 / 1.265,9 / 593,9 / 302,4 tok/s; `batch = 16`: 17.754,5 / 8.697,0 / 4.496,6 / 2.109,9 tok/s, Terukur).

Dua pola teknis muncul dengan sangat jelas:

- **Di `batch = 1`, difusi selalu menang sampai `steps = 64`:** pada model 11 juta parameter dengan batch 1, model AR terhambat biaya panggil GPU (*launch overhead*) per 1 token (254,4 tok/s). Difusi yang membuka 2 sampai 16 token sekaligus per langkah melonjak hingga 2.200,6 tok/s (`gen_len = 128`) dan 5.700,8 tok/s (`gen_len = 252`).
- **Di `batch = 16`, titik balik terjadi di `steps = 64`:** hingga `steps = 32`, MDLM masih lebih cepat dari AR + KV cache (4.276,3 vs 3.665 tok/s). Begitu masuk `steps = 64`, MDLM turun ke 2.053,9 tok/s karena difusi global **tidak memakai KV cache** dan harus menghitung ulang attention penuh 132 token di setiap langkah. Inilah motivasi langsung lahirnya **Block Diffusion (BD3-LM)** yang menggabungkan KV cache antar-blok dan difusi paralel di dalam blok (Literatur).

**Perbandingan kualitas teks (`low_conf` vs `random`):**

Dari prompt `"Indonesia adalah"` (64 token baru, temperature 0,8):

- **`low_conf`:** pada `steps = 32` mampu menyusun kalimat bergaya Wikipedia yang lancar (*"Indonesia adalah sebuah asteroid Troya, yang terletak dekat dengan bumi..."*, meski faktanya tentu keliru seperti tipikal model 11M). Namun pada `steps = 16` dan `64`, strategi ini kadang terjebak mengulang token berfrekuensi tinggi (`Catatan`, `Filmografi`) karena token umum mendapat skor kepercayaan diri paling tinggi di langkah awal.
- **`random`:** menghasilkan teks lebih beragam tanpa pengulangan kaku, tetapi pada `steps = 8` dan `16` banyak memunculkan potongan kata rusak; kelancarannya baru membaik pada `steps = 64`.

## Langkah 4: uji infilling tengah kalimat

Untuk menguji keunggulan konteks dua arah, kita mengambil 3 potongan teks sepanjang 48 token dari `data/idwiki_val.bin`, mengganti 12 token di posisi 18 sampai 29 dengan `[MASK]`, lalu membiarkan konteks kiri dan kanan utuh. MDLM mengisi celah itu dalam `steps = 16` (`low_conf`) tanpa pelatihan *fill-in-the-middle* khusus.

**Hasil (Terukur):**

- **Contoh 1:** konteks kiri berakhir pada `197` dan konteks kanan dimulai dari `Guillermo. "Venezuela, integración`. MDLM mengisi celah dengan `8. Legia, Armello,` yang langsung menyambungkan digit tahun `1978.` dan format daftar nama di depan `Guillermo`.
- **Contoh 2 & 3:** model mengisi celah dengan pola frasa bergaya ensiklopedia yang menyambung rapi secara tata bahasa ke kedua sisi, meski akurasi fakta masih dibatasi oleh kapasitas 10,98 juta parameter dan 3.000 step training.

Model AR standar tidak bisa mengerjakan tugas ini secara alami karena *causal mask* melarang posisi tengah membaca konteks di sebelah kanan.

## Ringkasan

1. Mengubah AR Modern GPT ([Modul 7](modul7.md)) menjadi Masked Diffusion LM cukup dengan mematikan `is_causal` dan menambah 1 token `[MASK]` (10.979.712 parameter).
2. Pada anggaran kecil yang sama (3.000 step, seed 42), MDLM mencatat `elbo_val_loss = 4,4611` (`bpb = 1,9415`, 86.520 tok/s, 1.386 MB VRAM, 4,7 menit), masih tertinggal dari NLL AR `2,8546` (`bpb = 1,2423`) karena difusi membutuhkan lebih banyak token training.
3. Saat generasi, MDLM unggul jauh pada `batch = 1` (hingga 8,7× AR di `steps = 8`) dan tetap lebih cepat pada `batch = 16` hingga `steps = 32` (4.276,3 vs 3.665 tok/s), sebelum kalah di `steps = 64` akibat ketiadaan KV cache.
4. Perhatian dua arah memberi kemampuan *infilling* tengah kalimat secara bawaan dalam satu alur generasi.

## Latihan

1. Mengapa pada `batch = 16` dan `steps = 64` kecepatan MDLM (2.053,9 tok/s) turun di bawah AR Modern + KV cache (3.665 tok/s), padahal jumlah *forward pass* MDLM (64) lebih sedikit daripada AR (128)?
2. Coba ubah `MAX_STEPS` di notebook dari 3.000 menjadi 6.000 step. Seberapa jauh `elbo_val_loss` turun, dan apakah pengulangan token pada strategi `low_conf` berkurang?
3. Pada Langkah 4 (*infilling*), ganti `steps = 16` menjadi `steps = 4` dan `steps = 32`. Amati apakah sambungan antara bagian tengah dan konteks kanan berubah.

<details>
<summary>Kunci jawaban singkat (Latihan 1)</summary>

Di setiap langkah, AR + KV cache hanya memproses 1 token baru per baris (total 16 token per langkah di `batch = 16`), sedangkan difusi global tanpa KV cache harus memproses seluruh urutan (132 token per baris, total 2.112 token per langkah). Pada 64 langkah, total token yang diproses MDLM mencapai 64 × 2.112 = 135.168 token, jauh melampaui 128 × 16 = 2.048 token fase decode AR (Rumus).

</details>

## Bacaan lanjutan

- [Teori: Diffusion LLM](../teori/diffusion.md): penurunan lengkap ELBO $1/t$, contoh numerik 6 token, dan perbandingan MDLM, LLaDA, serta Block Diffusion.
- Stanford CME 295 (Autumn 2026), Lecture 8: *Diffusion LLMs* oleh Afshine Amidi & Shervine Amidi ([YouTube](https://youtu.be/rkByitBwAQo)).
- Subham Sekhar Sahoo dkk. (NeurIPS 2024), *Simple and Effective Masked Diffusion Language Models* ([arXiv:2406.07524](https://arxiv.org/abs/2406.07524)).
- Shen Nie dkk. (2025), *Large Language Diffusion Models (LLaDA)* ([arXiv:2502.09992](https://arxiv.org/abs/2502.09992)).
- Marianne Arriola dkk. (ICLR 2025 Oral), *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* ([arXiv:2503.09573](https://arxiv.org/abs/2503.09573)).

## Unduh

- [Notebook Modul 9 (.ipynb)](../downloads/modul9.ipynb), tanpa output.
- Prasyarat: file tokenizer (`tokenizer/bpe_idwiki_4000.json`), data (`data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`), serta hasil acuan [Modul 7](modul7.md) (`results/modul7.csv`, `results/modul7_kv.csv`).
- Paket: `torch` dengan CUDA (2.14.0), `numpy`, `pandas`, `matplotlib`, `regex`.
- Waktu: sekitar 6 menit di RTX 4050 Laptop 6 GB (Terukur; 359 detik total: training 316,5 detik, benchmark generasi 35,8 detik, verifikasi awal 4,3 detik, sisanya di bawah 3 detik).
- Hasil dicatat ke `results/modul8_diffusion.csv` dan `results/modul8_gen.csv`; checkpoint disimpan ke `ckpt/modul8_diffusion.pt`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
