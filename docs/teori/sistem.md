# Sistem training dan inference LLM

!!! info "Sumber"
    Dirangkum dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 5 (sistem dan hardware LLM) serta paper yang tercantum di [Referensi](#referensi).

[Modul 3](../lab/modul3.md) mengukur biaya attention di GPU laptop. Halaman ini menjelaskan alasan di balik angka-angka tersebut. Kita juga membahas cara server LLM melayani banyak pengguna sekaligus, serta cara melatih model besar di banyak GPU.

Semua bagian di halaman ini kembali ke satu kenyataan penting. Di GPU modern, memindahkan data dari memori jauh lebih lambat daripada menghitung angkanya.

## Kamus singkat

Baru mengenal istilah hardware dan sistem LLM? Ini arti singkat delapan istilah yang sering muncul di halaman ini:

| Istilah | Arti sederhana untuk pemula |
|---|---|
| **GPU & VRAM (HBM)** | Cip pengolah grafis tempat LLM berjalan. VRAM (*Video RAM*) atau HBM (*High Bandwidth Memory*) adalah memori utamanya yang berkapasitas besar. |
| **SRAM** | Memori berkecepatan tinggi di dalam cip GPU (*Static RAM*), dengan kapasitas sangat kecil tepat di samping unit hitung. |
| **Bandwidth memori** | Lebar jalan untuk memindahkan data dari memori ke mesin hitung GPU setiap detik. |
| **Prefill & Decode** | Dua fase menjawab: *prefill* membaca seluruh pertanyaan sekaligus, lalu *decode* menulis jawaban satu kata demi satu kata. |
| **KV cache** | Catatan simpanan untuk kata-kata lama supaya GPU tidak perlu menghitung ulang saat menulis kata baru. |
| **Batching** | Melayani beberapa pengguna sekaligus dalam satu kali baca bobot model agar GPU tidak menganggur. |
| **Speculative decoding** | Trik memakai model kecil untuk menebak cepat, lalu model besar memeriksa banyak tebakan sekaligus. |
| **Sharding (ZeRO)** | Memecah data latihan model besar ke beberapa GPU agar tidak ada salinan dobel yang memboroskan memori. |

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. Roofline](#1-roofline-terhambat-memori-atau-terhambat-hitungan) | Kapan GPU terhambat oleh memori, dan kapan GPU terhambat oleh hitungan? |
| [2. Prefill dan decode](#2-prefill-decode-dan-metrik-latensi) | Kenapa token pertama cepat muncul, lalu sisanya keluar satu per satu? |
| [3. KV cache](#3-kv-cache-biaya-memori-untuk-menghindari-hitung-ulang) | Berapa memori yang dibutuhkan agar model tidak menghitung ulang? |
| [4. GQA, MQA, MLA](#4-memperkecil-cache-gqa-mqa-dan-mla) | Bagaimana cara memperkecil ukuran cache? |
| [5. FlashAttention](#5-flashattention-tabel-t-t-tidak-pernah-ditulis-ke-memori) | Bagaimana attention dihitung tanpa menulis tabel T × T ke memori? |
| [6. PagedAttention](#6-pagedattention-kv-cache-dalam-blok-kecil) | Bagaimana banyak request berbagi memori tanpa banyak ruang terbuang? |
| [7. Speculative decoding](#7-speculative-decoding-tebak-cepat-periksa-serentak) | Bagaimana decode dipercepat 2–3 kali tanpa mengubah hasil akhirnya? |
| [8. Distributed training](#8-distributed-training-zero-dan-5-dimensi-paralelisme) | Bagaimana model yang tidak muat di 1 GPU dilatih memakai ZeRO dan 5D parallelism? |

## 1. Roofline: terhambat memori atau terhambat hitungan

Halaman ini dimulai dari dasar hardware GPU untuk menjawab satu pertanyaan utama sebelum masuk ke optimasi server.

**Pengertian sederhana:** Model Roofline adalah cara cepat untuk mengecek penghambat utama di GPU. Ia menjawab apakah GPU sedang lambat karena aliran data dari memori kurang lebar (*memory-bound*), atau karena mesin hitungnya sudah bekerja penuh (*compute-bound*).

Kecepatan mesin hitung GPU sangat tinggi. Namun, unit hitung tetap akan menganggur jika data datang terlalu lambat dari memori utama.

Langkah demi langkah mengecek apakah satu tugas terhambat memori (contoh: membuat 1 token untuk 1 pengguna):

1. GPU membaca 1 angka bobot `bf16` (*bfloat16*, format angka desimal 16-bit yang umum dipakai GPU AI) dari memori utama. Ukurannya 2 byte.
2. Angka itu langsung dipakai untuk 2 hitungan (1 perkalian dan 1 penjumlahan), lalu selesai.
3. Kita bagi jumlah hitungan dengan jumlah byte: 2 operasi dibagi 2 byte = 1 operasi per byte. Nilai ini disebut **arithmetic intensity**.
4. Kita bandingkan nilai 1 itu dengan **titik belok** GPU (batas di mana GPU baru bekerja di kecepatan penuh). Di H100, titik beloknya 295 operasi per byte. Karena 1 jauh di bawah 295, GPU hanya memakai sekitar 1/295 ≈ 0,3% kemampuan hitungnya (Rumus).

Artinya, tugas tersebut **memory-bound**. Menambah kecepatan hitung GPU tidak akan menolong; yang menolong adalah mengurangi jumlah byte yang dibaca dari memori.

Dari lembar spesifikasi GPU, cukup lihat tiga angka utama:

| Angka | RTX 4050 Laptop (lab) | H100 SXM |
|---|---|---|
| Kecepatan hitung bf16 | 21,2 TFLOPS (Terukur, [Modul 0](../lab/modul0.md)) | 989 TFLOPS (Literatur, datasheet NVIDIA, tanpa sparsity) |
| Kapasitas memori | 6 GB | 80 GB |
| Bandwidth memori | 192 GB/s (spesifikasi) | 3,35 TB/s (Literatur) |

Rumus titik belok untuk GPU apa pun:

$$\text{titik belok} = \frac{\text{kecepatan hitung}}{\text{bandwidth}}$$

Untuk RTX 4050, hitungannya 21,2 TFLOPS / 192 GB/s ≈ 110 operasi per byte (Rumus). Untuk H100, angkanya 989 / 3,35 ≈ 295 operasi per byte (Rumus).

<div class="viz" data-viz="roofline"></div>

## 2. Prefill, decode, dan metrik latensi

Bagian 1 menunjukkan bahwa GPU bisa terhambat memori atau terhambat hitungan. Bagian 2 melanjutkan ke dua fase utama saat LLM menjawab prompt, yang masing-masing berada di sisi berbeda pada kurva Roofline.

**Pengertian sederhana:** Setiap kali sebuah prompt dikirim ke LLM, server memprosesnya dalam dua tahap berbeda. Tahap **prefill** membaca seluruh prompt sekaligus, lalu tahap **decode** menulis jawaban satu token demi satu token.

Langkah demi langkah jalannya satu request (misalnya prompt 10 kata dengan jawaban 5 kata):

1. **Antre:** request menunggu giliran singkat di server ($T_\text{antre}$).
2. **Prefill:** server membaca semua 10 kata prompt sekaligus dalam satu perkalian matriks besar ($T_\text{prefill}$). Bobot dibaca sekali lalu dipakai untuk banyak token, sehingga GPU bekerja efisien (*compute-bound*).
3. **Decode:** server menghasilkan 5 kata jawaban satu per satu. Setiap 1 kata memaksa GPU membaca seluruh bobot model dari memori (*memory-bound*).
4. **Selesai:** total waktu tunggu adalah gabungan antre, prefill, dan seluruh langkah decode.

Total waktu tunggu satu request mengikuti rumus ini:

$$T_\text{request} = T_\text{antre} + T_\text{prefill} + (O - 1) \times \text{TPOT}$$

Huruf O adalah jumlah token pada jawaban. Di server produksi, ada tiga metrik waktu yang selalu dipantau:

- **TTFT** (*time to first token*): waktu antre ditambah waktu prefill ($T_\text{antre} + T_\text{prefill}$). Angka ini menentukan seberapa cepat huruf pertama muncul di layar.
- **TPOT** (*time per output token*): jeda antar token saat teks mengalir keluar.
- **TTLT** (*time to last token*): total waktu tunggu sampai seluruh jawaban selesai ($T_\text{request}$).

| | Prefill (membaca prompt) | Decode (menulis jawaban) |
|---|---|---|
| Cara jalan | semua token prompt sekaligus, matriks × matriks | satu token per langkah, matriks × vektor |
| Intensitas | tinggi: bobot dibaca sekali untuk ribuan token | sangat rendah: semua bobot dibaca demi 1 token |
| Dibatasi oleh | kecepatan hitung | bandwidth memori |
| Menentukan | TTFT | TPOT, serta TTLT jika jawaban panjang |
| Cara mempercepat | FlashAttention, prefix caching, chunked prefill | continuous batching, KV cache + GQA, kuantisasi bobot, speculative decoding |

Cara paling murah untuk mempercepat decode adalah **batching**. Jika B pengguna dilayani bersamaan, bobot yang sudah dibaca dari memori langsung dipakai untuk B token sekaligus, sehingga intensitas hitungnya naik sekitar B kali. Geser slider batch di ilustrasi roofline di atas untuk melihat titik decode bergeser ke kanan.

Di server produksi, batching dijalankan secara dinamis lewat dua teknik:

1. **Continuous batching:** begitu satu pengguna selesai menerima token terakhir, slot kosongnya langsung diisi pengguna baru pada langkah berikutnya tanpa menunggu jawaban terpanjang di batch selesai.
2. **Chunked prefill:** jika ada satu prompt sangat panjang, server memotong prefill-nya menjadi bagian kecil lalu menyelipkannya di sela langkah decode agar pengguna lain tidak macet.

## 3. KV cache: biaya memori untuk menghindari hitung ulang

Di Bagian 2, fase decode terlihat lambat karena setiap token baru harus membaca seluruh bobot model. Bagian 3 membahas **KV cache**, yang memecahkan masalah lain agar fase decode tidak semakin lambat karena menghitung ulang token lama di setiap langkah.

**Pengertian sederhana:** **KV cache** adalah memori penyimpanan sementara untuk vektor key (k) dan value (v) dari token-token yang sudah lewat. Tujuannya agar model tidak perlu menghitung ulang token lama setiap kali menulis satu token baru.

Langkah demi langkah bedanya saat model sedang menulis token ke-5 dari sebuah kalimat:

1. **Tanpa KV cache:** untuk membuat token ke-5, model menghitung ulang k dan v bagi token 1, 2, 3, dan 4 dari awal. Semakin panjang kalimat, semakin besar kerja yang diulang.
2. **Dengan KV cache:** karena causal mask memastikan nilai k dan v token lama tidak pernah berubah, hasil token 1 sampai 4 cukup diambil dari memori.
3. Model hanya menghitung k dan v untuk token ke-5, lalu menempelkannya ke belakang cache.

Pada kalimat panjang, penghematannya sangat besar. Tanpa cache, membuat token ke-1.000 berarti menghitung ulang k dan v untuk 999 token lama. Dengan cache, hanya 1 token baru yang dihitung.

<div class="viz" data-viz="kvcache"></div>

Penghematan hitung ini dibayar dengan memori. Untuk satu request, ukuran KV cache per token dihitung dengan rumus:

$$\text{KV cache per token} = 2 \times L \times n_{kv} \times d_\text{head} \times \text{byte}$$

Angka 2 berasal dari pasangan k dan v. Huruf L adalah jumlah layer, $n_{kv}$ adalah jumlah head k/v, dan byte bernilai 2 untuk format bf16.

| Model | L | n_kv | d_head | Per token | 32.768 token |
|---|---|---|---|---|---|
| model lab (MHA) | 6 | 6 | 64 | 9 KB | 288 MB |
| Llama 3 8B (GQA) | 32 | 8 | 128 | 128 KB | 4 GB |
| Qwen3-4B (GQA) | 36 | 8 | 128 | 144 KB | 4,5 GB |
| model 8B kalau MHA | 32 | 32 | 128 | 512 KB | 16 GB |

Semua angka di tabel ini adalah hasil Rumus. Perhatikan baris terakhir: satu pengguna dengan konteks 32 ribu token di model 8B versi MHA butuh 16 GB. Ukuran itu hampir sama besarnya dengan bobot modelnya sendiri dalam bf16.

Karena itulah di server produksi, KV cache sering menjadi penentu berapa banyak pengguna yang bisa dilayani sekaligus. Di lab Modul 3, KV cache mempercepat proses generate 3 kali: dari 96,3 menjadi 293,1 token per detik (Terukur).

## 4. Memperkecil cache: GQA, MQA, dan MLA

Bagian 3 menunjukkan KV cache mencegah hitung ulang, tetapi memorinya cepat habis di konteks panjang. Bagian 4 (GQA, MQA, dan MLA) memecahkan masalah pembengkakan memori tersebut.

**Pengertian sederhana:** Karena KV cache cepat memenuhi memori GPU, arsitektur modern mengecilkan jumlah data yang disimpan per token tanpa mengorbankan kualitas bahasa.

Langkah demi langkah perbandingan empat cara mengatur penyimpanan k dan v (misalnya pada model dengan 32 head query):

1. **MHA (*multi-head attention*):** setiap 1 head query punya 1 pasangan k dan v sendiri (total 32 pasang). Hasilnya paling ekspresif, tetapi cache-nya paling besar.
2. **GQA (*grouped-query attention*):** beberapa head query berbagi satu pasangan k dan v. Pada Qwen3-4B, 32 head query dibagi menjadi 8 kelompok (hanya 8 pasang k dan v), sehingga cache turun 4 kali lipat (Rumus).
3. **MQA (*multi-query attention*):** seluruh 32 head query berbagi hanya 1 pasangan k dan v. Cache menjadi sangat kecil, tetapi risiko penurunan kualitas sedikit lebih tinggi.
4. **MLA (*multi-head latent attention*):** dipakai DeepSeek-V2. Alih-alih menyimpan k dan v per head, MLA meringkas keduanya menjadi 1 vektor kecil per token, lalu membentuk ulang k dan v saat dibutuhkan.

<div class="viz" data-viz="gqa"></div>

Di lab Modul 3, GQA-2 dan MQA mencapai val loss 2,8961 dan 2,8944. Angka itu setara dengan MHA di 2,9034 (Terukur). Paper GQA melaporkan hasil serupa pada model besar: kualitasnya mendekati MHA, sementara kecepatannya mendekati MQA (Literatur).

Untuk MLA, paper DeepSeek-V2 mencatat ukuran KV cache turun 93,3% dibanding DeepSeek 67B (Literatur).

## 5. FlashAttention: tabel T × T tidak pernah ditulis ke memori

Bagian 3 dan 4 mengecilkan memori cache saat decode. Bagian 5 memecahkan masalah memori lain di dalam attention sendiri: tabel skor T × T yang membengkak saat membaca prompt panjang (prefill) atau saat training.

**Pengertian sederhana:** **FlashAttention** adalah cara menghitung attention yang hasilnya 100% sama dengan attention biasa, tetapi jauh lebih cepat dan hemat memori. Kuncinya adalah menghindari menulis tabel skor berukuran T × T ke memori utama GPU (HBM).

Attention standar boros lalu lintas memori. Ia menghitung tabel skor S = QKᵀ berukuran T × T per head, menulisnya ke HBM, membacanya lagi untuk softmax, lalu menulis bobot P = softmax(S) kembali ke HBM.

Padahal, di dalam cip GPU ada **SRAM** yang jauh lebih cepat meski kecil. Langkah demi langkah cara FlashAttention memanfaatkannya:

1. **Tiling (memotong per blok):** matriks Q, K, dan V dipotong menjadi blok kecil yang muat di SRAM.
2. **Online softmax:** blok skor diproses satu per satu di dalam SRAM tanpa menunggu seluruh baris selesai. Model menjaga nilai maksimum sementara m, penyebut D, dan pembilang N. Jika blok baru punya nilai lebih besar, nilai lama dikalikan faktor koreksi \(\alpha = e^{m_\text{lama} - m_\text{baru}}\).
3. **Langsung tulis hasil akhir:** begitu semua blok selesai, hasil akhir langsung ditulis ke HBM. Tabel T × T tidak pernah ditulis ke HBM.
4. **Recompute saat backward:** saat latihan (backward), model tidak menyimpan tabel P. Ia cukup menyimpan m dan D berukuran T, lalu menghitung ulang P per blok di SRAM.

<div class="viz" data-viz="flash"></div>

Berikut contoh online softmax untuk skor [2, 5, 1] dan nilai v [10, 20, 30] yang masuk satu per satu (Rumus):

| Langkah | Skor | m | α | D | N | N / D |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | – | 1,0000 | 10,0000 | 10,0000 |
| 2 | 5 | 5 | 0,0498 | 1,0498 | 20,4979 | 19,5257 |
| 3 | 1 | 5 | 1,0000 | 1,0681 | 21,0473 | 19,7054 |

Jika dihitung dengan softmax biasa, bobotnya adalah [0,0466; 0,9362; 0,0171]. Bobot itu dikalikan v juga memberi hasil 19,7054. Artinya, hasil FlashAttention sama persis, bukan perkiraan. Karena skor selalu dikurangi m sebelum dipangkatkan, nilai eksponensial selalu ≤ 1 sehingga aman dari overflow.

FlashAttention memang menambah sedikit hitungan, tetapi memangkas lalu lintas memori jauh lebih banyak. Di paper FlashAttention untuk GPT-2 medium pada A100, jumlah hitungan naik dari 66,6 ke 75,2 GFLOPs. Namun, lalu lintas HBM anjlok dari 40,3 GB menjadi 4,4 GB, dan waktunya turun dari 41,7 ms menjadi 7,3 ms (Literatur).

Di lab Modul 3 pada T = 2.048, attention manual butuh 112,44 ms dan 3.149 MB. Dengan FlashAttention, waktunya turun menjadi 6,53 ms dan memorinya hanya 169 MB (Terukur).

Versi-versi berikutnya makin mengoptimalkan hardware GPU. FlashAttention-2 membagi kerja antar unit GPU lebih merata dan memparalelkan sepanjang urutan token, sehingga sekitar 2 kali lebih cepat dari versi pertama. FlashAttention-3 memanfaatkan fitur asinkron dan FP8 di GPU Hopper, lalu FlashAttention-4 disetel khusus untuk arsitektur Blackwell (Literatur).

## 6. PagedAttention: KV cache dalam blok kecil

FlashAttention di Bagian 5 merapikan hitung attention per langkah, tetapi memori KV cache antar pengguna tetap banyak terbuang jika dipesan kaku di awal. Bagian 6 (PagedAttention) memecahkan masalah fragmentasi memori tersebut.

**Pengertian sederhana:** **PagedAttention** adalah cara mengatur memori KV cache menjadi blok-blok kecil yang diambil secukupnya. Teknik ini mencegah memori GPU terbuang percuma ketika jawaban model ternyata lebih pendek dari batas maksimum.

Saat sebuah request masuk, server belum tahu panjang jawabannya. Sistem lama langsung memesan satu blok memori bersambung sepanjang batas maksimum token. Jika jawabannya pendek, sisa ruang itu terkunci dan terbuang. Paper vLLM mencatat sistem lama membuang 60–80% memori KV cache dengan cara ini (Literatur).

Langkah demi langkah cara PagedAttention (dipakai di vLLM) meniru sistem *paging* memori komputer:

1. **Bagi memori jadi blok tetap:** ruang KV cache dipecah menjadi blok kecil (bawaan vLLM: 16 token per blok) yang boleh ditaruh terpencar di mana saja.
2. **Ambil sesuai kebutuhan:** saat request baru mulai, server hanya mengambil 1 blok pertama. Ketika token ke-17 muncul, barulah server mengambil 1 blok baru di lokasi memori mana pun yang kosong.
3. **Catat di block table:** peta lokasi semua blok milik request tersebut disimpan di sebuah tabel kecil bernama **block table**.

Dengan cara ini, ruang yang terbuang paling banyak kurang dari satu blok per request. Paper vLLM melaporkan pemborosan memori turun di bawah 4%, sementara throughput server naik 2–4 kali (Literatur).

<div class="viz" data-viz="paged"></div>

Ada bonus menarik bernama **prefix caching**. Jika banyak pengguna memakai system prompt yang sama, *block table* mereka cukup menunjuk ke blok fisik yang sama. Memori jadi lebih hemat, dan prefill untuk bagian itu tidak perlu diulang.

## 7. Speculative decoding: tebak cepat, periksa serentak

Di Bagian 6, PagedAttention merapikan memori sehingga lebih banyak pengguna muat di server, namun fase decode tetap menghasilkan 1 token per langkah. Bagian 7 (Speculative decoding) memecahkan hambatan kecepatan tersebut.

**Pengertian sederhana:** **Speculative decoding** mempercepat penulisan jawaban dengan memasangkan dua model: model kecil menebak beberapa kata sekaligus, lalu model besar memeriksa semua tebakan itu dalam satu kali jalan. Hasil akhirnya dijamin 100% sama dengan jika model besar bekerja sendiri.

Saat decode batch kecil, GPU banyak menganggur karena terhambat memori. Memeriksa 5 token sekaligus dalam 1 langkah model besar butuh waktu hampir sama dengan membuat 1 token, karena bobot model tetap hanya dibaca sekali dari HBM.

Langkah demi langkah cara kerjanya:

1. **Drafting (menebak cepat):** model kecil yang cepat (Draft $D$, misalnya 0,5B) menebak $K$ token berikutnya satu per satu (misalnya $K = 4$ atau $5$).
2. **Verifikasi serentak:** model besar (Target $T$, misalnya 32B) memeriksa semua $K$ tebakan sekaligus dalam 1 kali forward pass, menghasilkan distribusi peluang $T_1, \dots, T_{K+1}$.
3. **Modified rejection sampling:** setiap tebakan dicek dari kiri ke kanan dengan aturan khusus agar distribusi output **100% sama persis (lossless)** dengan sampling langsung dari Target $T$ (Literatur, Leviathan dkk. 2023; Chen dkk. 2023):
   - Jika $T_i(x) \ge D_i(x)$, token $x$ langsung diterima (peluang terima = 1).
   - Jika $T_i(x) < D_i(x)$, token $x$ diterima dengan peluang $T_i(x) / D_i(x)$.
   - Jika ditolak, buang $x$ beserta semua tebakan setelahnya. Ambil 1 token pengganti dari selisih positif $[T_i - D_i]_+$ yang dinormalisasi: $\max(0, T_i(v) - D_i(v)) / Z$.

Contoh pembuktian numerik berikut memperlihatkan mekanismenya. Misalkan kosakata hanya berisi 2 kata: `bear` dan `cat`. Model Draft memberi peluang $D = (0{,}80;\; 0{,}20)$ dan Target memberi $T = (0{,}50;\; 0{,}50)$ (Rumus):

- **Peluang `bear` keluar:** Draft memilih `bear` dengan peluang 0,80. Karena $T(0{,}50) < D(0{,}80)$, kata ini lolos dengan peluang $0{,}50 / 0{,}80 = 0{,}625$. Peluang diterima menjadi $0{,}80 \times 0{,}625 = 0{,}50$. Jika ditolak (peluang $0{,}80 \times 0{,}375 = 0{,}30$), nilai selisih $[T - D]_+$ untuk `bear` adalah $\max(0,\; 0{,}50 - 0{,}80) = 0$. Jadi total $P(\text{bear}) = 0{,}50$, sama persis dengan $T(\text{bear})$.
- **Peluang `cat` keluar:** Draft memilih `cat` (0,20) dan langsung diterima karena $T(0{,}50) \ge D(0{,}20)$. Lalu setiap kali `bear` ditolak (0,30), distribusi pengganti $[T - D]_+ = (0;\; 0{,}30)$ dinormalisasi menjadi $(0;\; 1{,}0)$, sehingga penggantinya pasti `cat`. Total $P(\text{cat}) = 0{,}20 + 0{,}30 = 0{,}50$, sama persis dengan $T(\text{cat})$.

Speculative decoding mempercepat decode 2–3 kali tanpa menurunkan kualitas sedikit pun (Literatur). Manfaat terbesarnya muncul di batch kecil sampai sedang, serta di tugas yang mudah ditebak seperti kode dan ringkasan. Sebaliknya, pada batch sangat besar saat GPU sudah sibuk menghitung, memeriksa $K$ token tebakan justru bisa menambah beban.

<div class="viz" data-viz="speculative"></div>

## 8. Distributed training: ZeRO dan 5 dimensi paralelisme

Bagian 1 sampai 7 berfokus pada inference di server. Bagian 8 melanjutkan ke sisi sebaliknya: bagaimana melatih model raksasa ketika bobot dan datanya tidak lagi muat di 1 GPU.

**Pengertian sederhana:** **Distributed training** adalah cara membagi beban latihan model raksasa ke banyak GPU ketika bobot dan datanya tidak lagi muat di memori 1 GPU.

Cara paling dasar adalah **Data Parallelism (DP)**: setiap GPU menyimpan salinan model lengkap, memproses sebagian data, lalu menyamakan gradien lewat **All-Reduce** (mengumpulkan dan merata-ratakan gradien dari semua GPU, lalu mengirim hasil yang sama ke tiap GPU). Kelemahannya adalah boros memori karena seluruh isi model diduplikasi di setiap GPU.

**ZeRO** (*Zero Redundancy Optimizer* di DeepSpeed, atau **FSDP** / *Fully Sharded Data Parallel* di PyTorch) menghilangkan duplikasi itu (Literatur, Rajbhandari dkk. 2020). Pada training mixed-precision BF16 dengan AdamW, tiap 1 parameter memakai **16 byte** sebelum **aktivasi** (hasil hitungan sementara tiap lapisan yang disimpan untuk menghitung gradien): 2 byte bobot BF16, 2 byte gradien BF16, dan 12 byte status optimizer FP32 (4 byte master weight + 4 byte momentum + 4 byte variance).

Langkah demi langkah cara ZeRO memecah 16 byte tersebut lintas $N$ GPU:

1. **DP biasa:** semua GPU menyimpan 16 byte utuh per parameter.
2. **ZeRO-1:** status optimizer (12 byte) dipecah ke $N$ GPU. Tiap GPU tetap menyimpan bobot dan gradien penuh.
3. **ZeRO-2:** status optimizer dan gradien (14 byte) dipecah ke $N$ GPU. Tiap GPU hanya menyimpan salinan bobot penuh.
4. **ZeRO-3 (FSDP):** seluruh 16 byte (optimizer, gradien, dan bobot) dipecah rata ke $N$ GPU, lalu bagian bobot dikumpulkan sementara saat dibutuhkan untuk satu layer.

Berikut perbandingan memori untuk model **7B parameter** (total 112 GB) pada **8 GPU** (Rumus):

| Metode | Yang dipecah antar GPU | Byte per param per GPU | Memori per GPU (7B, 8 GPU) |
|---|---|---|---|
| DP biasa | tidak ada (semua diduplikasi) | 16,00 B | 112,0 GB |
| ZeRO-1 | optimizer states (12 B) | $2 + 2 + 12/8 = 5{,}50$ B | 38,5 GB |
| ZeRO-2 | optimizer states + gradien (14 B) | $2 + 14/8 = 3{,}75$ B | 26,25 GB |
| ZeRO-3 (FSDP) | optimizer + gradien + bobot (16 B) | $16/8 = 2{,}00$ B | 14,0 GB |

Jika satu layer atau konteks yang sangat panjang tetap melampaui kapasitas 1 GPU, kita menambah empat cara pemecahan model. Bersama DP/ZeRO, kelimanya disebut **5D parallelism**:

| Dimensi | Yang dipecah antar GPU | Pola komunikasi & syarat | Catatan pemakaian |
|---|---|---|---|
| **Tensor Parallelism (TP)** | matriks bobot di dalam 1 layer (Megatron-LM) | All-Reduce 2 kali per layer; butuh koneksi supercepat (NVLink) | biasanya dibatasi TP ≤ 8 di dalam 1 server |
| **Pipeline Parallelism (PP)** | kelompok layer berurutan antar GPU | kirim aktivasi antar batas tahap (ringan) | muncul *pipeline bubble* (GPU menganggur di awal/akhir batch); cocok antar server |
| **Context Parallelism (CP)** | panjang urutan token $T$ (misalnya Ring Attention) | kirim blok K, V melingkar antar GPU | dipakai untuk training konteks ekstrem (64K–1M token) |
| **Expert Parallelism (EP)** | tiap expert FFN ditaruh di GPU berbeda (MoE) | All-to-All mengirim token sesuai router | wajib untuk model MoE besar; rentan beban tidak merata |

!!! warning "Jebakan umum"
    Jangan menyalakan semua jenis paralelisme sekaligus. Menyalakan TP tanpa jalur koneksi cepat sering membuat training justru lebih lambat daripada 1 GPU, karena waktu habis untuk menunggu sinkronisasi. Gunakan paralelisme sesedikit mungkin selama model dan batch masih muat di VRAM.

## Ringkasan

| Masalah | Teknik | Yang dihemat |
|---|---|---|
| decode terhambat memori | continuous batching | bobot yang sudah dibaca dipakai untuk banyak token |
| menghitung ulang token lama | KV cache | hitungan, dibayar dengan memori |
| cache terlalu besar | GQA, MQA, MLA | jumlah byte per token |
| tabel T × T di HBM | FlashAttention | lalu lintas memori, hasil tetap sama persis |
| memori dipesan tapi kosong | PagedAttention | fragmentasi, sehingga lebih banyak request muat |
| decode 1 token per langkah | Speculative decoding | latensi TPOT 2–3 kali lebih cepat, hasil 100% sama dengan Target |
| model tidak muat di 1 GPU | ZeRO 1/2/3 & TP/PP/CP/EP | memori per GPU mendekati 1/N dengan biaya komunikasi terukur |

## Soal latihan

??? question "1. GPU punya 100 TFLOPS dan bandwidth 2 TB/s. Di mana titik beloknya, dan apakah decode batch 1 memory-bound?"
    100 / 2 = 50 operasi per byte. Decode batch 1 hanya sekitar 1 operasi per byte, jauh di bawah 50, jadi memory-bound.

??? question "2. Model 32 layer, 8 head k/v, head_dim 128, bf16. Berapa KV cache untuk 10 user dengan konteks 8.192 token?"
    Per token: 2 × 32 × 8 × 128 × 2 = 131.072 byte = 128 KB. Per user: 128 KB × 8.192 = 1 GB. Jadi 10 user butuh 10 GB.

??? question "3. Kenapa FlashAttention lebih cepat padahal jumlah operasinya bertambah?"
    Attention dibatasi lalu lintas memori, bukan hitungan. FlashAttention tidak menulis tabel T × T ke HBM, sehingga byte yang dipindahkan turun jauh lebih banyak daripada tambahan hitungannya.

??? question "4. Dengan blok 16 token, berapa slot paling banyak yang terbuang per request di PagedAttention?"
    Paling banyak 15 slot, yaitu sisa ruang di blok terakhir yang belum penuh.

??? question "5. Pada speculative decoding, Draft memberi peluang 0,80 dan Target memberi 0,40 pada token x. Berapa peluang x diterima, dan dari mana token pengganti diambil jika ditolak?"
    Diterima dengan peluang 0,40 / 0,80 = 0,50 (50%). Jika ditolak, token pengganti diambil dari distribusi [T − D]_+ yang dinormalisasi.

??? question "6. Model 7B (16 byte/param saat training mixed-precision AdamW) dilatih di 4 GPU dengan ZeRO-2. Berapa memori bobot + gradien + optimizer per GPU?"
    Bobot tetap 2 B/param, sedangkan gradien + optimizer (14 B) dibagi 4 = 3,5 B/param. Totalnya 5,5 B/param × 7B = 38,5 GB per GPU (di luar aktivasi).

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
