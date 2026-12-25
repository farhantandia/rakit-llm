# Sistem training dan inference LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 5 (sistem dan hardware LLM), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri, dan ilustrasinya dibuat sendiri.

[Modul 3](../lab/modul3.md) mengukur biaya attention di GPU laptop. Halaman ini menjelaskan kenapa angkanya seperti itu, bagaimana server LLM melayani banyak pengguna secara efisien, dan bagaimana model besar dilatih lintas banyak GPU. Semua bagian kembali ke satu fakta: di GPU modern, memindahkan data di memori lebih mahal daripada menghitungnya.

| Bagian | Pertanyaan |
|---|---|
| 1. Roofline | Kapan GPU menunggu memori, kapan menunggu hitungan? |
| 2. Prefill dan decode | Kenapa token pertama cepat muncul, tapi sisanya keluar satu per satu? |
| 3. KV cache | Berapa memori yang dibutuhkan untuk tidak menghitung ulang? |
| 4. GQA, MQA, MLA | Bagaimana cache diperkecil? |
| 5. FlashAttention | Bagaimana attention dihitung tanpa tabel T × T di memori? |
| 6. PagedAttention | Bagaimana banyak request berbagi memori tanpa boros? |
| 7. Speculative decoding | Bagaimana decode dipercepat 2–3 kali tanpa mengubah distribusi output? |
| 8. Distributed training | Bagaimana model yang tidak muat di 1 GPU dilatih memakai ZeRO dan 5D parallelism? |

## 1. Roofline: menunggu memori atau menunggu hitungan

Dari lembar spesifikasi GPU, cukup lihat tiga angka:

| Angka | RTX 4050 Laptop (lab) | H100 SXM |
|---|---|---|
| Kecepatan hitung bf16 | 21,2 TFLOPS (Terukur, [Modul 0](../lab/modul0.md)) | 989 TFLOPS (Literatur, datasheet NVIDIA, tanpa sparsity) |
| Kapasitas memori | 6 GB | 80 GB |
| Bandwidth memori | 192 GB/s (spesifikasi) | 3,35 TB/s (Literatur) |

Ukuran yang menghubungkan keduanya adalah *arithmetic intensity*: berapa operasi yang dikerjakan untuk tiap byte yang dibaca dari memori. GPU baru bekerja di kecepatan puncak kalau intensitasnya di atas titik belok:

$$\text{titik belok} = \frac{\text{kecepatan hitung}}{\text{bandwidth}}$$

Untuk RTX 4050, 21,2 TFLOPS / 192 GB/s ≈ 110 operasi per byte; untuk H100, 989 / 3,35 ≈ 295 (Rumus). Di bawah titik itu, operasi disebut *memory-bound*: menambah kecepatan hitung tidak membantu, yang membantu adalah membaca lebih sedikit byte.

Contoh: membuat 1 token dengan batch 1. Tiap weight bf16 (2 byte) dibaca dari memori lalu dipakai untuk 2 operasi (satu perkalian, satu penjumlahan). Intensitasnya 1 operasi per byte. Di H100 itu berarti hanya ±1/295 ≈ 0,3% kemampuan hitung yang terpakai (Rumus).

<div class="viz" data-viz="roofline"></div>

## 2. Prefill, decode, dan metrik latensi

Satu request ke LLM melewati dua fase dengan sifat yang berlawanan:

$$T_\text{request} = T_\text{antre} + T_\text{prefill} + (O - 1) \times \text{TPOT}$$

dengan O jumlah token jawaban. Ada tiga metrik latensi utama yang dipantau di server:

- **TTFT** (*time to first token*): waktu antre ditambah prefill ($T_\text{antre} + T_\text{prefill}$), menentukan seberapa cepat teks mulai muncul di layar.
- **TPOT** (*time per output token*): jeda antar token saat jawaban mengalir (*streaming*).
- **TTLT** (*time to last token*): total waktu sampai seluruh jawaban selesai ($T_\text{request}$).

| | Prefill (membaca prompt) | Decode (menulis jawaban) |
|---|---|---|
| Cara jalan | semua token prompt sekaligus, perkalian matriks × matriks | satu token per langkah, matriks × vektor |
| Intensitas | tinggi: weight dibaca sekali, dipakai untuk ribuan token | sangat rendah: weight dibaca penuh untuk 1 token |
| Dibatasi oleh | kemampuan hitung | bandwidth memori |
| Menentukan | TTFT | TPOT, dan TTLT kalau jawabannya panjang |
| Cara mempercepat | FlashAttention, prefix caching, chunked prefill | continuous batching, KV cache + GQA, kuantisasi weight, speculative decoding |

Batching adalah cara paling murah untuk mempercepat decode: kalau B request di-decode bersama, weight yang sudah dibaca dipakai untuk B token, jadi intensitasnya naik ±B kali. Geser slider batch di ilustrasi roofline di atas untuk melihat titik decode bergerak ke kanan.

Di server produksi, batching dijalankan secara dinamis lewat **continuous batching** (*iteration-level scheduling*): begitu satu request selesai mengeluarkan token akhir, slotnya langsung diisi request baru pada langkah decode berikutnya tanpa menunggu request paling panjang di batch selesai. Supaya satu prompt sangat panjang tidak menahan streaming pengguna lain, server juga memakai **chunked prefill**, yaitu memecah prefill prompt panjang menjadi potongan kecil yang diselipkan di antara langkah decode.

## 3. KV cache: harga untuk tidak menghitung ulang

Saat decode, token baru butuh k dan v semua token sebelumnya. Karena mask causal, k dan v token lama tidak pernah berubah, jadi cukup disimpan. Tanpa cache, membuat token ke-1.000 berarti menghitung ulang k dan v untuk 999 token lain; dengan cache, hanya token baru yang dihitung.

<div class="viz" data-viz="kvcache"></div>

Harganya memori. Untuk satu request:

$$\text{KV cache per token} = 2 \times L \times n_{kv} \times d_\text{head} \times \text{byte}$$

(2 untuk k dan v, L layer, n_kv head k/v, byte = 2 untuk bf16.)

| Model | L | n_kv | d_head | Per token | 32.768 token |
|---|---|---|---|---|---|
| model lab (MHA) | 6 | 6 | 64 | 9 KB | 288 MB |
| Llama 3 8B (GQA) | 32 | 8 | 128 | 128 KB | 4 GB |
| Qwen3-4B (GQA) | 36 | 8 | 128 | 144 KB | 4,5 GB |
| model 8B kalau MHA | 32 | 32 | 128 | 512 KB | 16 GB |

Semua angka di tabel ini Rumus. Satu user dengan konteks 32 ribu token di model 8B versi MHA sudah butuh 16 GB, kira-kira sebesar weight-nya sendiri dalam bf16. Di server, KV cache-lah yang menentukan berapa user bisa dilayani sekaligus. Di lab Modul 3, cache membuat generate 3 kali lebih cepat: 96,3 → 293,1 token per detik (Terukur).

## 4. Memperkecil cache: GQA, MQA, MLA

Jumlah head k/v (n_kv) adalah tuas paling langsung. MHA memberi tiap head query pasangan k/v sendiri; GQA mengelompokkan beberapa head query ke satu k/v; MQA memakai satu k/v untuk semua head.

<div class="viz" data-viz="gqa"></div>

Qwen3-4B memakai 32 head query dan 8 head k/v, jadi cache-nya 4 kali lebih kecil daripada versi MHA (Rumus). Di lab Modul 3, GQA-2 dan MQA memberi val loss 2,8961 dan 2,8944, setara MHA 2,9034 (Terukur). Paper GQA melaporkan hal yang sama di model besar: kualitas mendekati MHA dengan kecepatan mendekati MQA (Literatur).

MLA (*multi-head latent attention*, DeepSeek-V2) memakai cara lain: yang disimpan bukan k dan v per head, melainkan satu vektor laten yang dikompres per token, lalu k dan v dibentuk ulang darinya saat dibutuhkan. Paper DeepSeek-V2 melaporkan KV cache 93,3% lebih kecil dibanding DeepSeek 67B (Literatur).

## 5. FlashAttention: tabel T × T tidak pernah ditulis ke memori

Attention standar menulis tabel skor S = QKᵀ dan tabel bobot P = softmax(S) ke memori GPU (HBM), masing-masing berukuran T × T per head, lalu membacanya kembali. Di dalam chip ada SRAM yang jauh lebih cepat, tapi kecil. FlashAttention memakai tiga ide:

1. **Tiling**: Q, K, V dipotong menjadi blok yang muat di SRAM; skor dihitung per blok dan langsung dipakai.
2. **Online softmax**: softmax butuh seluruh baris skor, padahal blok datang satu per satu. Solusinya, simpan running max m, penyebut D, dan pembilang N. Kalau blok baru menaikkan max, nilai lama dikali faktor koreksi \(\alpha = e^{m_\text{lama} - m_\text{baru}}\).
3. **Recompute**: saat backward, tabel P tidak disimpan; yang disimpan hanya m dan D (ukurannya T), lalu P dihitung ulang per blok.

<div class="viz" data-viz="flash"></div>

Contoh online softmax untuk skor [2, 5, 1] dan nilai v [10, 20, 30], diproses satu per satu (Rumus):

| Langkah | Skor | m | α | D | N | N / D |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | – | 1,0000 | 10,0000 | 10,0000 |
| 2 | 5 | 5 | 0,0498 | 1,0498 | 20,4979 | 19,5257 |
| 3 | 1 | 5 | 1,0000 | 1,0681 | 21,0473 | 19,7054 |

Softmax biasa memberi bobot [0,0466; 0,9362; 0,0171], dan bobot itu dikali v juga menghasilkan 19,7054. Hasilnya sama persis, bukan perkiraan. Skor selalu dikurangi m sebelum dipangkatkan, jadi setiap nilai eksponensial ≤ 1 dan aman dari overflow.

FlashAttention menambah sedikit hitungan, tapi memangkas lalu lintas memori jauh lebih banyak. Di paper FlashAttention, untuk attention GPT-2 medium di A100, GFLOPs naik dari 66,6 ke 75,2, tapi baca/tulis HBM turun dari 40,3 GB ke 4,4 GB dan waktunya turun dari 41,7 ms ke 7,3 ms (Literatur). Di lab Modul 3, pada T = 2.048, attention manual butuh 112,44 ms dan 3.149 MB, sedangkan flash 6,53 ms dan 169 MB (Terukur).

Versi berikutnya memakai GPU dengan lebih efisien. FlashAttention-2 membagi kerja antar warp GPU dengan lebih baik dan memparalelkan sepanjang urutan token, sehingga ±2 kali lebih cepat dari versi pertama. FlashAttention-3 memakai fitur asinkron dan FP8 di GPU Hopper, dan FlashAttention-4 dioptimalkan untuk arsitektur Blackwell (Literatur).

## 6. PagedAttention: KV cache dalam blok kecil

Panjang jawaban baru diketahui setelah selesai. Server yang naif memesan memori bersambung sepanjang batas maksimum untuk tiap request sejak awal. Kalau jawabannya pendek, sisa pesanan terkunci dan tidak bisa dipakai request lain. Paper vLLM melaporkan sistem sebelumnya membuang 60–80% memori KV cache dengan cara ini (Literatur).

PagedAttention meminjam ide *paging* dari sistem operasi. KV cache dipotong menjadi blok kecil berukuran tetap (default vLLM 16 token) yang boleh tersebar di mana saja, dan letaknya dicatat di *block table*. Blok baru diambil hanya saat blok terakhir penuh, jadi pemborosan per request kurang dari satu blok. Paper vLLM melaporkan pemborosan di bawah 4% dan throughput 2–4 kali lebih tinggi daripada sistem sebelumnya (Literatur).

<div class="viz" data-viz="paged"></div>

Bonusnya *prefix caching*: kalau banyak request memakai system prompt yang sama, block table mereka bisa menunjuk ke blok fisik yang sama. Memori lebih hemat, dan prefill bagian itu tidak perlu diulang.

## 7. Speculative decoding: menebak cepat, memverifikasi paralel

Saat decode batch kecil, GPU menganggur karena *memory-bound*. Memeriksa 5 token sekaligus dalam 1 forward pass model besar butuh waktu hampir sama dengan menghasilkan 1 token, karena bobot model tetap hanya dibaca sekali dari HBM. **Speculative decoding** memanfaatkan kapasitas menganggur ini lewat pasangan dua model:

1. **Drafting:** model kecil dan cepat (Draft $D$, misalnya 0,5B) menebak $K$ token berikutnya secara berurutan (misalnya $K = 4$ atau $5$).
2. **Verifikasi paralel:** model besar (Target $T$, misalnya 32B) memproses seluruh $K$ token tebakan sekaligus dalam 1 forward pass, menghasilkan distribusi $T_1, \dots, T_{K+1}$.
3. **Modified rejection sampling:** tebakan diperiksa dari kiri ke kanan dengan aturan berikut agar distribusi output **100% identik (lossless)** dengan sampling langsung dari model Target $T$ (Literatur, Leviathan dkk. 2023; Chen dkk. 2023):
   - Jika $T_i(x) \ge D_i(x)$, token $x$ langsung diterima (peluang terima = 1).
   - Jika $T_i(x) < D_i(x)$, token $x$ diterima dengan peluang $T_i(x) / D_i(x)$.
   - Jika ditolak, buang $x$ dan semua tebakan sesudahnya, lalu ambil 1 token pengganti dari distribusi selisih positif $[T_i - D_i]_+$ yang dinormalisasi: $\max(0, T_i(v) - D_i(v)) / Z$.

Contoh pembuktian numerik pada kosakata 2 kata, `bear` dan `cat`, dengan $D = (0{,}80;\; 0{,}20)$ dan $T = (0{,}50;\; 0{,}50)$ (Rumus):

- **Peluang `bear` keluar:** Draft memilih `bear` dengan peluang 0,80. Karena $T(0{,}50) < D(0{,}80)$, ia lolos dengan peluang $0{,}50 / 0{,}80 = 0{,}625$, sehingga peluang diterima = $0{,}80 \times 0{,}625 = 0{,}50$. Jika ditolak (peluang $0{,}80 \times 0{,}375 = 0{,}30$), selisih $[T - D]_+$ untuk `bear` adalah $\max(0,\; 0{,}50 - 0{,}80) = 0$. Total $P(\text{bear}) = 0{,}50 = T(\text{bear})$.
- **Peluang `cat` keluar:** Draft memilih `cat` (0,20) dan langsung diterima karena $T(0{,}50) \ge D(0{,}20)$. Ditambah saat `bear` ditolak (0,30), distribusi $[T - D]_+ = (0;\; 0{,}30)$ setelah dinormalisasi menjadi $(0;\; 1{,}0)$, sehingga pengganti yang terpilih pasti `cat`. Total $P(\text{cat}) = 0{,}20 + 0{,}30 = 0{,}50 = T(\text{cat})$.

Speculative decoding mempercepat decode 2–3 kali tanpa mengubah kualitas sedikit pun (Literatur). Manfaatnya paling besar pada batch kecil sampai sedang dan pada tugas yang tebakannya sering cocok (seperti kode dan ringkasan). Pada batch sangat besar di mana GPU sudah *compute-bound*, kerja ekstra memverifikasi $K$ token justru bisa memperlambat server.

<div class="viz" data-viz="speculative"></div>

## 8. Distributed training: ZeRO dan 5 dimensi paralelisme

Ketika model dan batch tidak lagi muat di 1 GPU, beban training dibagi lintas $N$ GPU. Cara paling dasar adalah **Data Parallelism (DP)**: setiap GPU menyimpan salinan model utuh, memproses sebagian batch, lalu menyamakan gradien lewat All-Reduce. Masalahnya, DP biasa menduplikasi memori di setiap GPU.

**ZeRO** (*Zero Redundancy Optimizer*, DeepSpeed; setara **FSDP** di PyTorch) menghapus duplikasi itu dengan memecah (*sharding*) status training ke $N$ GPU secara bertahap (Literatur, Rajbhandari dkk. 2020). Untuk training mixed-precision BF16 dengan AdamW, tiap parameter memakai **16 byte** sebelum aktivasi: 2 byte bobot BF16, 2 byte gradien BF16, dan 12 byte optimizer states FP32 (4 byte master weight + 4 byte momentum + 4 byte variance).

Perbandingan memori untuk model **7B parameter** (total 112 GB) pada **8 GPU** (Rumus):

| Metode | Yang dipecah antar GPU | Byte per param per GPU | Memori per GPU (7B, 8 GPU) |
|---|---|---|---|
| DP biasa | tidak ada (semua diduplikasi) | 16,00 B | 112,0 GB |
| ZeRO-1 | optimizer states (12 B) | $2 + 2 + 12/8 = 5{,}50$ B | 38,5 GB |
| ZeRO-2 | optimizer states + gradien (14 B) | $2 + 14/8 = 3{,}75$ B | 26,25 GB |
| ZeRO-3 (FSDP) | optimizer + gradien + bobot (16 B) | $16/8 = 2{,}00$ B | 14,0 GB |

Jika satu layer atau konteks yang sangat panjang tetap melampaui 1 GPU, kita memakai empat dimensi **Model Parallelism** tambahan (sehingga bersama DP/ZeRO disebut **5D parallelism**):

| Dimensi | Yang dipecah antar GPU | Pola komunikasi & syarat | Catatan pemakaian |
|---|---|---|---|
| **Tensor Parallelism (TP)** | matriks bobot di dalam 1 layer (Megatron-LM) | All-Reduce 2 kali per layer; butuh koneksi cepat (NVLink) | biasanya dibatasi TP ≤ 8 dalam 1 node server |
| **Pipeline Parallelism (PP)** | kelompok layer berurutan antar GPU | kirim tensor aktivasi antar batas stage (ringan) | muncul *pipeline bubble* (GPU menganggur di awal/akhir batch); cocok antar node |
| **Context Parallelism (CP)** | panjang urutan token $T$ (misalnya Ring Attention) | kirim blok K, V melingkar antar GPU | dipakai saat training konteks ekstrem (64K–1M token) |
| **Expert Parallelism (EP)** | expert FFN berbeda ditaruh di GPU berbeda (MoE) | All-to-All dispatch token sesuai router | wajib pada MoE besar; rentan beban tidak seimbang |

!!! warning "Jebakan umum"
    Jangan menyalakan semua dimensi paralelisme sekaligus. Menyalakan TP di beberapa GPU tanpa interkoneksi cepat sering membuat training lebih lambat daripada 1 GPU karena waktu habis menunggu sinkronisasi. Aturan praktisnya: pakai paralelisme sesedikit mungkin selama model dan batch masih muat di VRAM.

## Ringkasan

| Masalah | Teknik | Yang dihemat |
|---|---|---|
| decode menunggu memori | continuous batching | weight yang sudah dibaca dipakai untuk banyak token |
| menghitung ulang token lama | KV cache | hitungan, dibayar dengan memori |
| cache terlalu besar | GQA, MQA, MLA | jumlah byte per token |
| tabel T × T di HBM | FlashAttention | lalu lintas memori, hasil tetap sama persis |
| memori dipesan tapi kosong | PagedAttention | fragmentasi, sehingga lebih banyak request muat |
| decode 1 token per langkah | Speculative decoding | latensi TPOT 2–3 kali, hasil 100% identik dengan Target |
| model tidak muat di 1 GPU | ZeRO 1/2/3 & TP/PP/CP/EP | memori per GPU mendekati 1/N dengan biaya komunikasi terukur |

## Soal latihan

??? question "1. GPU punya 100 TFLOPS dan bandwidth 2 TB/s. Di mana titik beloknya, dan apakah decode batch 1 memory-bound?"
    100 / 2 = 50 operasi per byte. Decode batch 1 hanya ±1 operasi per byte, jauh di bawah 50, jadi memory-bound.

??? question "2. Model 32 layer, 8 head k/v, head_dim 128, bf16. Berapa KV cache untuk 10 user dengan konteks 8.192 token?"
    Per token 2 × 32 × 8 × 128 × 2 = 131.072 byte = 128 KB. Per user 128 KB × 8.192 = 1 GB, jadi 10 user butuh 10 GB.

??? question "3. Kenapa FlashAttention lebih cepat padahal jumlah operasinya bertambah?"
    Attention dibatasi lalu lintas memori, bukan hitungan. FlashAttention tidak menulis tabel T × T ke HBM, jadi byte yang dipindahkan turun jauh lebih banyak daripada tambahan hitungannya.

??? question "4. Dengan blok 16 token, berapa slot paling banyak yang terbuang per request di PagedAttention?"
    Paling banyak 15 slot, yaitu sisa blok terakhir yang belum penuh.

??? question "5. Pada speculative decoding, Draft memberi peluang 0,80 dan Target memberi 0,40 pada token x. Berapa peluang x diterima, dan dari mana token pengganti diambil jika ditolak?"
    Diterima dengan peluang 0,40 / 0,80 = 0,50 (50%). Jika ditolak, token pengganti diambil dari distribusi [T − D]_+ yang dinormalisasi.

??? question "6. Model 7B (16 byte/param saat training mixed-precision AdamW) dilatih di 4 GPU dengan ZeRO-2. Berapa memori bobot + gradien + optimizer per GPU?"
    Bobot tetap 2 B/param, sedangkan gradien + optimizer (14 B) dibagi 4 = 3,5 B/param. Total 5,5 B/param × 7B = 38,5 GB per GPU (di luar aktivasi).

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 5.
- Williams dkk. (2009). [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785). Communications of the ACM.
- Pope dkk. (2022). [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102).
- Milakov dan Gimelshein (2018). [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867).
- Dao dkk. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).
- Dao (2023). [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691).
- Shah dkk. (2024). [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608).
- Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
- Ainslie dkk. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
- DeepSeek-AI (2024). [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434).
- Kwon dkk. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- Leviathan dkk. (2023). [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192).
- Chen dkk. (2023). [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).
- Rajbhandari dkk. (2020). [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054).
- Shoeybi dkk. (2019). [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053).
