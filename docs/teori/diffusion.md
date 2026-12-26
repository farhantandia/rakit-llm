# Diffusion LLM

!!! info "Sumber"
    Dirangkum dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 8 (Diffusion LLMs) beserta paper rujukannya (lihat [Referensi](#referensi)).

Di [Modul 0](../lab/modul0.md) sampai [Modul 7](../lab/modul7.md), kita merakit model bahasa **autoregressive (AR)** dari nol. Versi terakhirnya di Modul 7 punya 10,98 juta parameter (`ckpt/modul7_modern.pt`) dengan kamus 4.000 token. Semua model itu bekerja dengan 1 cara: menulis teks 1 token demi satu token dari kiri ke kanan.

Halaman ini membahas cara baru dari Stanford CME295 Lecture 8: **Diffusion LLM**. Alih-alih mengetik kata satu per satu seperti mesin tik, model difusi bekerja seperti mengisi teka-teki silang. Ia mulai dari deretan kotak kosong `[MASK]`, lalu menebak dan mengisi banyak kata sekaligus dalam beberapa putaran.

!!! note "Mini-Lab pendamping"
    Halaman ini fokus pada konsep dan contoh hitungannya. Untuk praktik langsung di laptop (melatih Masked Diffusion LM di data yang sama dengan Modul 7, membandingkan kecepatan, dan uji mengisi tengah kalimat), buka [Modul 9 · Diffusion LLM](../lab/modul9.md).

## Kamus singkat

Sebelum masuk ke materi, kenali dulu 8 istilah yang sering muncul di halaman ini:

| Istilah | Arti sederhana untuk pemula |
|---|---|
| **Autoregressive (AR)** | Cara kerja AI biasa (seperti GPT) yang menulis 1 token demi satu token dari kiri ke kanan. |
| **Token `[MASK]`** | Tanda kotak kosong untuk menyembunyikan kata yang harus ditebak oleh AI. |
| **Forward pass** | 1 kali putaran hitung penuh dari input sampai keluar tebakan model. |
| **KV cache** | Memori catatan sementara agar model AR tidak perlu menghitung ulang kata-kata lama. |
| **Bidirectional attention** | Cara baca dua arah: AI boleh melihat kata di sebelah kiri sekaligus sebelah kanan. |
| **ELBO** | Rumus perkiraan skor kesalahan (*loss*) yang dipakai untuk melatih model difusi. |
| **Remasking** | Menutup kembali tebakan yang masih ragu-ragu menjadi `[MASK]` agar bisa diperbaiki di putaran berikutnya. |
| **Block Diffusion** | Gabungan AR dan difusi: teks ditulis per blok (seperti AR), tapi kata di dalam 1 blok diisi serentak (seperti difusi). |

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. Batasan autoregressive (AR)](#1-keterbatasan-cara-kerja-autoregressive-ar) | Kenapa menulis 1 token per langkah membuat AI lambat dan kaku? |
| [2. Difusi gambar vs difusi teks](#2-difusi-gambar-kontinu-vs-difusi-teks-diskret) | Kenapa AI gambar memakai bintik acak, tapi AI teks memakai `[MASK]`? |
| [3. Masked Diffusion LM](#3-masked-diffusion-language-models) | Bagaimana cara kerja menutup teks dan menebaknya kembali? |
| [4. Rumus ELBO dan bobot 1/t](#4-rumus-latihan-elbo-dan-bobot-1t) | Kenapa rumus latihan difusi punya pengali $1/t$? |
| [5. Latihan difusi vs BERT](#5-cara-melatih-masked-diffusion-vs-bert) | Kenapa Masked Diffusion bisa mengarang teks dari nol sedangkan BERT tidak? |
| [6. Inferensi, remasking, & Block Diffusion](#6-inferensi-strategi-remasking-dan-block-diffusion) | Bagaimana cara memilih kata yang dikunci dan menyambungkannya dengan KV cache? |

## 1. Keterbatasan cara kerja autoregressive (AR)

Sebelum membahas difusi, kita perlu melihat dulu akar masalah pada model standar yang kita bangun di Modul 0 sampai 7. Model **autoregressive (AR)** adalah model bahasa yang menulis teks secara berurutan, 1 token demi satu token dari kiri ke kanan. Model ini menjadi standar sejak GPT karena mudah dilatih, tetapi sifat berurutannya membatasi kecepatan.

Cara kerjanya dapat dilihat dalam 3 langkah pada kalimat `"Jakarta adalah ibu kota"`:

1. Model membaca `"Jakarta"`, lalu menghitung peluang semua kata di kamus untuk memilih `"adalah"`.
2. Model membaca `"Jakarta adalah"`, lalu memilih `"ibu"`.
3. Model membaca `"Jakarta adalah ibu"`, lalu memilih `"kota"`.

Secara matematis, peluang seluruh kalimat $x = (x_1, x_2, \dots, x_T)$ dihitung berantai dari kiri ke kanan:

$$p_\theta(x_1, \dots, x_T) = \prod_{i=1}^{T} p_\theta(x_i \mid x_1, \dots, x_{i-1})$$

Cara ini rapi dan sangat stabil saat dilatih. Namun, di balik kesuksesannya ada 4 batasan bawaan:

1. **Harus antre satu per satu ($O(T)$):** untuk menulis 256 token, model AR wajib menghitung 256 kali secara berurutan. Token ke-100 belum bisa dihitung sebelum token ke-99 selesai dipilih.
2. **Terhambat lalu lintas memori (*memory-bound*):** saat melayani 1 pengguna (`batch_size=1`), tiap langkah hanya memproses 1 token baru. Namun GPU tetap harus membaca seluruh bobot model dan seluruh KV cache dari memori. Di Modul 7, AR Modern GPT hanya melaju 254,4 `tok/s` pada `batch=1`, jauh di bawah 3.665 `tok/s` pada `batch=16` (Terukur).
3. **Kaku kiri ke kanan:** begitu kata awal sudah keluar, model AR tidak bisa mundur untuk meralatnya. Model juga canggung saat diminta mengisi bagian kosong di tengah kalimat (*infilling*) karena ia dilarang melihat teks di sebelah kanan.
4. **Kutukan terbalik (*reversal curse*):** karena informasi selalu mengalir 1 arah, model AR yang hafal "A adalah B" sering gagal saat ditanya balik "B adalah A" (Literatur).

### Contoh hitungan: jumlah putaran untuk 256 token

Bayangkan kita ingin menulis teks sepanjang $T = 256$ token (Rumus):

| Metode | Jumlah forward pass | Rata-rata token dibuka per langkah |
|---|---:|---:|
| AR GPT (Modul 7) | 256 | 1 |
| Masked Diffusion ($S = 64$ langkah) | 64 | 4 |
| Masked Diffusion ($S = 32$ langkah) | 32 | 8 |
| Masked Diffusion ($S = 16$ langkah) | 16 | 16 |

Dengan $S = 32$ langkah, jumlah *forward pass* turun 8× dibanding AR. Meski begitu, tiap langkah difusi global menghitung seluruh panjang kalimat tanpa KV cache. Jadi kecepatan nyatanya tetap bergantung pada panjang teks, ukuran batch, dan kekuatan GPU.

!!! warning "Jebakan umum"
    Banyak pemula mengira **KV cache** membuat model AR menulis banyak kata sekaligus. Itu keliru. KV cache hanya menghemat hitungan kata-kata lama. Model AR tetap wajib menyelesaikan 1 token sebelum mulai menghitung token berikutnya.

## 2. Difusi gambar (kontinu) vs difusi teks (diskret)

Bagian 1 menunjukkan mengapa penulisan 1 token per langkah mentok di kecepatan dan arah baca. Bagian 2 memperkenalkan solusi alternatifnya, yaitu **difusi**, serta menjelaskan mengapa cara difusi pada gambar harus diubah agar cocok untuk teks.

**Difusi** adalah cara kerja AI yang belajar membalikkan proses perusakan data, dari data yang rusak penuh kembali menjadi data utuh. Pada gambar, perusakannya memakai derau halus (kontinu), sedangkan pada teks memakai tanda kosong `[MASK]` (diskret).

Pada AI gambar (seperti Stable Diffusion), warna piksel adalah angka desimal yang bisa digeser sedikit demi sedikit. Menambahkan derau acak (*Gaussian noise*) membuat gambar agak buram, lalu lama-lama menjadi derau acak murni. AI lalu belajar menjernihkannya kembali.

Cara bintik acak itu tidak cocok untuk teks karena 3 alasan:

1. **Token adalah angka bulat terpisah (diskret):** di kamus BPE kita, token adalah nomor `0` sampai `4.000`. Nomor `120` dan `121` tidak punya makna berdekatan seperti warna piksel `120` dan `121`.
2. **Rawan salah tebak saat dibulatkan:** kalau vektor kata diberi gangguan acak lalu dibulatkan ke kata terdekat di akhir, geser sedikit saja artinya bisa melompat ke kata yang sama sekali lain.
3. **Bahasa tidak pernah "buram":** kata yang belum diputuskan lebih masuk akal ditulis sebagai kotak kosong daripada campuran buram beberapa kata.

Solusinya adalah **Discrete Diffusion** (difusi diskret), khususnya versi **Masked Diffusion**. Di sini, merusak teks berarti mengganti sebagian token secara acak menjadi 1 token khusus `[MASK]`. Sekali sebuah token berubah menjadi `[MASK]` saat proses maju, ia akan tetap menjadi `[MASK]` sampai akhir (disebut *absorbing state*).

| Aspek | Difusi kontinu (gambar) | Masked Diffusion (teks) |
|---|---|---|
| Jenis data | Angka kontinu ($\mathbb{R}^d$) | Nomor token diskret (kamus ukuran $V + 1$) |
| Cara merusak | Tambah bintik Gaussian $\mathcal{N}(0, I)$ | Ganti sebagian token menjadi `[MASK]` |
| Kondisi akhir ($t = 1$) | Derau acak murni | Semua posisi berisi `[MASK]` |
| Tugas AI | Menebak noise $\epsilon_\theta$ atau gambar asli $x_0$ | Menebak token asli $p_\theta(x_0 \mid x_t)$ |

!!! warning "Jebakan umum"
    Jangan samakan Masked Diffusion dengan memberi gangguan acak pada vektor kata. Pada Masked Diffusion modern (MDLM, LLaDA), tidak ada noise Gaussian sama sekali. Semua perusakan terjadi murni dengan mengganti ID token menjadi `[MASK]`.

## 3. Masked Diffusion Language Models

Bagian 2 menyimpulkan bahwa difusi teks bekerja dengan mengganti token menjadi `[MASK]`. Bagian 3 melanjutkan ke cara kerja lengkap arsitektur **Masked Diffusion**, yaitu model bahasa yang menghasilkan teks dengan mengisi banyak tanda `[MASK]` secara serentak dalam beberapa putaran. Model ini memakai 2 proses berlawanan yang diatur oleh angka waktu $t \in [0, 1]$, yaitu tingkat kerusakan teks.

Sebelum melihat rumusnya, ikuti alur konkret pada kalimat `"Jakarta adalah ibu kota Indonesia"` dalam 4 langkah:

1. **Mulai utuh ($t = 0$):** kalimat asli masih lengkap, belum ada kata yang ditutup.
2. **Tutup sebagian ($t = 0,5$):** sekitar separuh kata diganti menjadi `[MASK]`, misalnya `"Jakarta [MASK] ibu [MASK] Indonesia"`.
3. **Tutup penuh ($t = 1$):** seluruh kata berubah menjadi `[MASK]`.
4. **Balikkan prosesnya:** saat menghasilkan teks, model mulai dari 100% `[MASK]`, lalu membuka kata-kata yang paling ia yakini secara serentak dalam $S$ langkah hingga kalimat kembali utuh.

```mermaid
flowchart LR
    X0["Teks utuh (t = 0)\nJakarta adalah ibu kota Indonesia"] -->|"Proses maju q(x_t | x_0)\ntutup token dengan peluang t"| XT["Sebagian tertutup (t = 0,5)\nJakarta [MASK] ibu [MASK] Indonesia"]
    XT -->|"Lanjut ke t = 1"| X1["Penuh mask (t = 1)\n[MASK] [MASK] [MASK] [MASK] [MASK]"]
    X1 -.->|"Proses balik p_theta(x_0 | x_t)\nTransformer bidirectional, S langkah"| X0
```

### Proses maju: menutup teks secara acak

Proses maju (*forward masking*) adalah tahap membuat soal latihan dengan menutup sebagian token secara acak. Tujuannya agar model terbiasa menebak teks dari segala tingkat kerusakan.

Ambil kalimat asli $x_0 = (x_0^{(1)}, \dots, x_0^{(L)})$ dan pilih tingkat tutup $t \in [0, 1]$. Tiap posisi $i$ dibiarkan utuh dengan peluang $\alpha(t)$, atau ditutup jadi `[MASK]` dengan peluang $1 - \alpha(t)$:

$$q(x_t^{(i)} \mid x_0^{(i)}) = \begin{cases} \alpha(t) & \text{jika } x_t^{(i)} = x_0^{(i)} \\ 1 - \alpha(t) & \text{jika } x_t^{(i)} = \text{[MASK]} \end{cases}$$

Jadwal paling sederhana dan populer adalah jadwal linear $\alpha(t) = 1 - t$. Artinya, pada waktu $t$, peluang tiap kata ditutup tepat sama dengan $t$:

- Saat $t = 0$: peluang tutup 0%, teks masih utuh.
- Saat $t = 0,5$: rata-rata 50% kata berubah jadi `[MASK]`.
- Saat $t = 1$: peluang tutup 100%, semua kotak menjadi `[MASK]`.

### Proses balik: menebak serentak dari dua arah

Proses balik (*reverse denoising*) adalah tahap saat model membaca kalimat bertanda `[MASK]` dan menebak kembali kata-kata aslinya. Berbeda dengan GPT yang hanya membaca dari kiri, model difusi membaca konteks dari kiri dan kanan sekaligus.

Langkahnya terdiri dari 3 tahap:

1. Masukkan kalimat yang berisi bagian kosong `[MASK]` ke model Transformer $p_\theta(x_0 \mid x_t)$.
2. Matikan *causal mask* (ubah `is_causal=True` menjadi `is_causal=False` di PyTorch) agar perhatian bekerja dua arah (*bidirectional attention*).
3. Model mengeluarkan peluang kata asli untuk semua posisi `[MASK]` secara serentak dalam 1 *forward pass*.

Cara ini sudah terbukti berhasil di riset dan produk besar (Literatur):

- **SEDD** (Lou dkk., ICML 2024): membuktikan difusi diskret bisa menyaingi kualitas teks GPT-2.
- **MDLM** (Sahoo dkk., NeurIPS 2024): menyederhanakan rumus latihannya menjadi *cross-entropy* berbobot yang bersih dan stabil.
- **LLaDA** (Nie dkk., 2025): melatih Masked Diffusion 8 miliar parameter dari nol. Kualitasnya bersaing dengan model AR 8B kelas Llama 3, dan unggul pada tes *reversal curse*.
- **Mercury** (Inception Labs, 2025) dan **Gemini Diffusion** (Google DeepMind, 2025): menunjukkan sistem difusi modern bisa menghasilkan teks jauh lebih cepat dibanding model AR setara.

!!! warning "Jebakan umum"
    Saat mengubah kode GPT Modul 7 menjadi Masked Diffusion, kesalahan paling fatal adalah lupa mematikan `is_causal=True`. Jika masih menyala, model tidak bisa melihat kata di sebelah kanan `[MASK]`, sehingga keunggulan baca dua arahnya langsung hilang.

## 4. Rumus latihan ELBO dan bobot 1/t

Bagian 3 menjelaskan cara model menutup teks dan menebaknya dari dua arah. Bagian 4 melanjutkan ke pertanyaan teknis berikutnya: bagaimana mengukur skor kesalahan (*loss*) saat latihan? Jawabannya adalah **ELBO** (*Evidence Lower Bound*). Kita memerlukannya karena 1 kalimat bisa terbentuk dari jutaan urutan pembukaan `[MASK]` yang berbeda, sehingga nilai kesalahan eksak seperti di model AR tidak bisa dihitung langsung.

Cara kerja perhitungan ELBO pada 1 kalimat mengikuti 3 langkah inti:

1. Pilih tingkat tutup acak $t \in (0, 1]$, lalu ganti sebagian token menjadi `[MASK]` dengan peluang $t$.
2. Hitung kesalahan tebak (*cross-entropy*) **hanya pada posisi `[MASK]`**, karena kata yang tidak ditutup sudah terlihat di input.
3. Kalikan total kesalahan itu dengan bobot $1/t$ agar contoh yang sedikit tertutup dan banyak tertutup memiliki kontribusi latihan yang seimbang.

### Dari ELBO menjadi cross-entropy berbobot $1/t$

Dalam teori Masked Diffusion waktu-kontinu (Sahoo dkk., 2024; Nie dkk., 2025), rumus ELBO menyederhana menjadi rata-rata kesalahan tebak khusus pada posisi `[MASK]` (Rumus):

$$-\log p_\theta(x_0) \le \mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{\alpha'(t)}{1 - \alpha(t)} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

Di sini, $\mathcal{U}(0, 1)$ berarti memilih angka $t$ secara acak merata antara 0 dan 1, sedangkan penanda $\mathbf{1}[x_t^{(i)} = \text{[MASK]}]$ bernilai 1 jika posisi $i$ berupa `[MASK]` dan 0 jika tidak. Jika kita memakai jadwal linear $\alpha(t) = 1 - t$, turunannya adalah $\alpha'(t) = -1$ dan $1 - \alpha(t) = t$. Faktor di depan tanda jumlah pun menyederhana menjadi $\frac{1}{t}$:

$$-\log p_\theta(x_0) \le \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{1}{t} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

### Kenapa harus dikali $1/t$?

Bayangkan 2 situasi latihan yang berbeda:

- Saat $t = 0,8$, sekitar 80% kata ditutup `[MASK]`. Banyak kata yang dihitung kesalahannya, sehingga pengali $1 / 0,8 = 1,25$ dibuat kecil.
- Saat $t = 0,1$, hanya 10% kata yang ditutup `[MASK]`. Sedikit kata yang dihitung, jadi pengali $1 / 0,1 = 10$ memperbesar bobotnya agar kontribusi tiap tingkat $t$ tetap adil.

Secara hitungan, peluang tiap posisi $i$ masuk ke penjumlahan adalah tepat $t$. Saat dikali $1/t$, rata-rata bobot tiap posisi pas menjadi $t \times \frac{1}{t} = 1$.

### Contoh hitungan: kalimat 6 token pada $t = 0,5$ dan $t = 0,25$

Ambil kalimat $x_0$ sepanjang $L = 6$ token:

`["Jakarta", "adalah", "ibu", "kota", "negara", "Indonesia"]`

Misalkan pada 1 langkah latihan kita memilih $t = 0,5$, jadi bobotnya $1 / t = 2$. Dengan peluang 0,5, posisi 2, 4, dan 6 ditutup menjadi `[MASK]`:

`x_t = ["Jakarta", "[MASK]", "ibu", "[MASK]", "negara", "[MASK]"]`

Model membaca `x_t` lalu menebak peluang kata asli di tiap posisi. Makin kecil peluang tebakan benar $p_\theta$, makin besar skor kesalahannya ($-\ln p_\theta$) dalam satuan **nat**, yaitu satuan informasi berbasis logaritma natural $\ln$ (Rumus):

| Posisi $i$ | Kata asli $x_0^{(i)}$ | Input $x_t^{(i)}$ | Dihitung di loss? | $p_\theta(x_0^{(i)} \mid x_t)$ | $-\ln p_\theta$ (nat) |
|---:|---|---|---|---:|---:|
| 1 | Jakarta | Jakarta | Tidak | 0,99 (diabaikan) | 0 |
| 2 | adalah | `[MASK]` | Ya | 0,50 | 0,6931 |
| 3 | ibu | ibu | Tidak | 0,98 (diabaikan) | 0 |
| 4 | kota | `[MASK]` | Ya | 0,80 | 0,2231 |
| 5 | negara | negara | Tidak | 0,97 (diabaikan) | 0 |
| 6 | Indonesia | `[MASK]` | Ya | 0,40 | 0,9163 |

Cara menghitung skor ELBO-nya hanya 3 langkah:

1. Jumlahkan kesalahan ($-\ln p_\theta$) khusus pada kotak `[MASK]`: $0,6931 + 0,2231 + 0,9163 = 1,8325$ nat.
2. Kalikan dengan bobot $1 / t = 1 / 0,5 = 2$: total kesalahan kalimat $= 2 \times 1,8325 = 3,6650$ nat.
3. Bagi dengan panjang kalimat $L = 6$: kesalahan rata-rata per token $\hat{\mathcal{L}}_{\text{tok}} = 3,6650 / 6 = 0,6108$ nat/token.

Bandingkan jika di langkah lain terpilih $t = 0,25$ dan hanya 1 token yang ditutup dengan kesalahan $-\ln p_\theta = 0,50$ nat. Bobotnya menjadi $1 / t = 4$, total kalimat $= 4 \times 0,50 = 2,00$ nat, dan per token $= 2,00 / 6 = 0,3333$ nat/token (Rumus).

!!! warning "Jebakan umum"
    Kalau $t$ terlalu dekat ke 0 (misalnya $t = 0,0001$), bobot $1/t = 10.000$ membuat angka gradien meledak saat ada 1 token tertutup. Di praktik, kita batasi $t \sim \mathcal{U}(\epsilon, 1)$ dengan $\epsilon = 10^{-3}$ dan membagi nilai $t$ secara merata dalam setiap batch (*stratified sampling*) agar latihan tetap mulus.

## 5. Cara melatih Masked Diffusion vs BERT

Setelah mendapatkan rumus loss ELBO berbobot $1/t$ di Bagian 4, Bagian 5 merangkum seluruh langkah latihannya dan membandingkannya dengan **BERT**. Tahap latihan Masked Diffusion mirip dengan BERT (model lama yang juga menebak kata `[MASK]`), tetapi memakai rasio tutup yang acak dari 0% sampai 100% agar model mampu menulis teks dari nol.

Satu langkah latihan Masked Diffusion cukup memakai 5 tahap sederhana:

1. Ambil 1 batch kalimat asli $x_0$ berukuran $[B, L]$ ($B$ jumlah kalimat dalam batch, $L$ panjang tiap kalimat).
2. Untuk tiap kalimat $b \in \{1, \dots, B\}$, pilih 1 angka acak $t_b \sim \mathcal{U}(\epsilon, 1)$ secara merata.
3. Tutup tiap kata dengan peluang $t_b$ (pakai masker $M \in \{0, 1\}^{B \times L}$ dengan $P(M_{b,i} = 1) = t_b$) sehingga terbentuk input $x_t$ berisi `[MASK]`.
4. Jalankan Transformer dua arah untuk menghasilkan skor prediksi `logits` berukuran $[B, L, V + 1]$ ($V + 1$ adalah ukuran kamus ditambah 1 token khusus `[MASK]`).
5. Hitung *cross-entropy* terhadap $x_0$, nolkan posisi yang tidak ditutup, kalikan tiap baris dengan $1/t_b$, lalu rata-ratakan atas $B \times L$.

Sekilas, ini mirip dengan model lama **BERT** (*Masked Language Modeling* / MLM). Bedanya, BERT tidak bisa dipakai mengarang teks dari nol, sedangkan Masked Diffusion bisa:

| Aspek | AR GPT (Modul 7) | BERT MLM | Masked Diffusion LM |
|---|---|---|---|
| Persen kata ditutup | Tidak ada (geser 1 token) | Selalu 15% | Acak merata $t \in (0, 1]$ |
| Arah baca | Kiri saja (*causal*) | dua arah (*bidirectional*) | dua arah (*bidirectional*) |
| Bisa mengarang dari nol? | Ya | Tidak (tidak pernah dilatih di 100% mask) | Ya (mulai dari $t = 1$, 100% mask) |
| Dasar rumus peluang | Log-likelihood eksak | Pseudo-likelihood | ELBO valid atas $\log p_\theta(x_0)$ |
| Perlu input angka `t`? | Tidak | Tidak | Opsional (di MDLM/LLaDA tidak perlu; model tahu $t$ dari jumlah `[MASK]`) |

Fakta menarik dari MDLM dan LLaDA: kita bahkan tidak wajib memasukkan angka $t$ ke dalam model. Karena perhatian dua arah melihat seluruh kalimat, Transformer langsung tahu sendiri seberapa banyak `[MASK]` yang sedang ia hadapi (Literatur, Sahoo dkk. 2024; Nie dkk. 2025).

!!! warning "Jebakan umum"
    Jangan menghitung *loss* pada kata yang **tidak** ditutup `[MASK]`. Kata itu sudah terlihat jelas di input. Menghitungnya membuat model membuang tenaga untuk menyalin input saja dan merusak rumus ELBO.

## 6. Inferensi, strategi remasking, dan Block Diffusion

Bagian 5 selesai melatih model untuk menebak `[MASK]` di segala tingkat kerusakan. Bagian 6 melanjutkan ke tahap pemakaian nyata (**inferensi difusi**), yaitu proses menghasilkan teks baru dari deretan `[MASK]` penuh dalam $S$ putaran, sekaligus memperbaiki 2 kelemahan difusi penuh memakai Block Diffusion.

Kita mulai dari deretan `[MASK]` sepanjang $L$ (bagian perintah / *prompt* dibiarkan terbuka), lalu bergerak mundur dari $t = 1$ ke $t = 0$ dengan langkah $\Delta t = 1/S$.

Pada tiap langkah dari $t$ ke $s = t - \Delta t$:

1. Jalankan model sekali pada $x_t$ untuk mendapat peluang kata $p_\theta(x_0^{(i)} \mid x_t)$ di semua posisi `[MASK]`.
2. Pilih 1 kata kandidat $\hat{x}_0^{(i)}$ untuk tiap posisi `[MASK]`.
3. Putuskan posisi mana yang **dikunci (dibuka)** dan mana yang **di-remask** (ditutup balik jadi `[MASK]`) agar sisa `[MASK]` sesuai jadwal $s$.

### Kenapa perlu *remasking*?

**Remasking** adalah teknik menutup kembali sebagian tebakan yang masih ragu-ragu menjadi `[MASK]` agar bisa diperbaiki di putaran berikutnya.

Saat banyak kata ditebak serentak dalam 1 putaran, dua kata bersebelahan bisa saling bertabrakan secara tata bahasa karena belum melihat pilihan satu sama lain. Ada 2 strategi utama untuk memilih kata mana yang dikunci:

- **Random remasking:** sebagian tebakan ditutup balik secara acak dengan peluang $s / t$. Cara ini sederhana, tapi sering tidak sengaja mengunci kata yang sebenarnya masih ragu-ragu.
- **Low-confidence remasking (dipakai di LLaDA):** untuk tiap `[MASK]`, cek seberapa yakin model lewat skor probabilitasnya $c_i = p_\theta(\hat{x}_0^{(i)} \mid x_t)$. Kunci hanya $k$ kata dengan skor $c_i$ tertinggi, lalu tutup balik sisanya. Kata yang tadinya ragu-ragu akan ditebak ulang nanti setelah kata di sekitarnya terbuka (Literatur).

### Contoh hitungan: 2 langkah dengan *low-confidence remasking*

Misalkan prompt `"Jakarta adalah"` diikuti 4 kotak `[MASK]` ($L_{\text{gen}} = 4$). Kita jalankan $S = 2$ langkah, jadi 2 kata dibuka di tiap langkah (Rumus):

- **Langkah 1 ($t = 1,0 \to 0,5$):** input berupa `["Jakarta", "adalah", "[MASK]", "[MASK]", "[MASK]", "[MASK]"]`. Model menebak serentak beserta skor yakinnya: posisi 3 `"ibu"` (0,82), posisi 4 `"kota"` (0,79), posisi 5 `"dari"` (0,31), dan posisi 6 `"Indonesia"` (0,45). Dua skor tertinggi adalah posisi 3 dan 4, jadi keduanya dikunci. Posisi 5 dan 6 ditutup balik jadi `[MASK]`.
- **Langkah 2 ($t = 0,5 \to 0,0$):** input kini `["Jakarta", "adalah", "ibu", "kota", "[MASK]", "[MASK]"]`. Sekarang posisi 5 dan 6 melihat `"ibu kota"` di kirinya. Tebakannya menguat menjadi posisi 5 `"negara"` (0,74) dan posisi 6 `"Indonesia"` (0,88). Semua kotak terbuka dan selesai.

<div class="viz" data-viz="ar-vs-diffusion"></div>

### Pilihan kecepatan vs kualitas dan Block Diffusion

**Block Diffusion (BD3-LM)** adalah arsitektur gabungan yang menjalankan difusi paralel di dalam tiap blok pendek, sambil memakai KV cache antar blok seperti GPT. Tujuannya mengatasi 2 kelemahan difusi penuh: panjang teks $L$ yang harus dikunci di awal dan ketiadaan KV cache.

Memakai langkah $S$ sedikit (misalnya 8 langkah) membuat generasi sangat cepat, tapi kualitas kalimat turun karena terlalu banyak kata ditebak bersamaan. Memakai $S$ besar (misalnya 64 atau 128 langkah) membuat kalimat sebagus AR, tapi keunggulan kecepatannya menyusut.

Cara kerja **Block Diffusion** (Arriola dkk., ICLR 2025) mengikuti 3 langkah (Literatur):

1. Bagi urutan teks menjadi blok berukuran tetap, misalnya $L' = 32$ token per blok.
2. **Di dalam 1 blok**, isi semua token secara serentak memakai Masked Diffusion dua arah.
3. **Antar blok**, simpan blok yang sudah selesai ke **KV cache**, lalu lanjut ke blok berikutnya dari kiri ke kanan sampai tanda selesai `<eot>` muncul.

Saat $L' = 1$, Block Diffusion persis sama dengan GPT biasa. Saat $L' = L$, ia persis sama dengan Masked Diffusion penuh.

!!! warning "Jebakan umum"
    Jangan berasumsi $S = 16$ langkah difusi penuh otomatis 16× lebih cepat dari AR untuk 256 token. Model AR memakai KV cache sehingga tiap langkah hanya menghitung 1 token baru ($O(T)$), sedangkan difusi penuh menghitung ulang seluruh $L$ token di tiap langkah ($O(L^2)$). Di teks panjang dan batch 1, kecepatan tinggi baru terasa lewat Block Diffusion atau jumlah langkah $S$ yang kecil.

## Ringkasan

| Dimensi | Autoregressive GPT | Masked Diffusion LM | Block Diffusion (BD3-LM) |
|---|---|---|---|
| Arah baca | Kiri saja (*causal*) | dua arah penuh | Kiri ke kanan antar blok, dua arah dalam blok |
| Tulis serentak | Tidak (1 token/langkah) | Ya ($S$ langkah serentak) | Ya (serentak di dalam tiap blok) |
| Dukungan KV cache | Ya | Tidak | Ya (untuk blok sebelumnya) |
| Panjang teks bebas | Ya | Tidak (panjang tetap $L$) | Ya |
| Isi tengah kalimat (*infilling*) | Lemah | Sangat alami | Alami di dalam blok |

## Soal latihan

??? question "1. Model diminta menghasilkan 512 token. Berapa perbandingan jumlah forward pass antara AR GPT dan Masked Diffusion dengan S = 32 langkah, dan rata-rata berapa token dibuka per langkah?"
    AR GPT butuh 512 forward pass (1 token per langkah), sedangkan Masked Diffusion butuh 32 forward pass. Rasio forward pass turun $512 / 32 = 16\times$, dengan rata-rata $512 / 32 = 16$ token dibuka per langkah.

??? question "2. Pada satu langkah training Masked Diffusion dengan jadwal linear, panjang urutan L = 8 dan terpilih t = 0,4. Ternyata 3 token ter-mask dengan nilai -ln p masing-masing 0,60, 0,40, dan 1,00 nat. Hitung estimasi batas atas NLL urutan dan per token."
    Jumlah $-\ln p$ pada token `[MASK]` adalah $0,60 + 0,40 + 1,00 = 2,00$ nat. Bobot $1/t = 1 / 0,4 = 2,5$. Estimasi NLL urutan $= 2,5 \times 2,00 = 5,00$ nat. NLL per token $= 5,00 / 8 = 0,6250$ nat/token.

??? question "3. Mengapa BERT MLM tidak bisa langsung dipakai untuk menghasilkan paragraf dari urutan 100% [MASK]?"
    BERT hanya dilatih dengan rasio mask tetap sekitar 15%, sehingga tidak pernah melihat input yang 80% atau 100% berisi `[MASK]`. Masked Diffusion melatih model secara seragam di seluruh rentang $t \in (0, 1]$ sehingga transisi mundur dari 100% `[MASK]` ke 0% `[MASK]` terdefinisi secara konsisten oleh ELBO.

??? question "4. Dalam inferensi Masked Diffusion dengan 6 token [MASK] tersisa dan target membuka 2 token di langkah ini, skor confidence posisi 1 sampai 6 adalah [0,42; 0,85; 0,33; 0,77; 0,51; 0,68]. Posisi mana yang dikunci dengan low-confidence remasking?"
    Dua skor tertinggi adalah posisi 2 (0,85) dan posisi 4 (0,77). Keduanya dikunci, sedangkan posisi 1, 3, 5, dan 6 di-remask agar ditebak ulang di langkah berikutnya dengan konteks yang lebih lengkap.

??? question "5. Bagaimana Block Diffusion dengan ukuran blok L' = 32 mengatasi dua keterbatasan utama Masked Diffusion global?"
    Pertama, blok yang sudah selesai disimpan di KV cache sehingga tidak perlu dihitung ulang di langkah berikutnya. Kedua, model menghasilkan teks blok demi blok secara autoregresif sehingga panjang keluaran tidak perlu dikunci di awal dan bisa berhenti saat `<eot>` muncul.

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 8: *Diffusion LLMs* ([video kuliah](https://youtu.be/rkByitBwAQo)).
- Lou, Meng, dan Ermon (2024). [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834). ICML.
- Sahoo dkk. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). NeurIPS.
- Nie dkk. (2025). [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992).
- Arriola dkk. (2025). [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573). ICLR.
- Inception Labs (2025). [Mercury: Ultra-Fast Language Models Based on Diffusion](https://www.inceptionlabs.ai/).
- Google DeepMind (2025). *Gemini Diffusion*.
