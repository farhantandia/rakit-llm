# Diffusion LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 8 (Diffusion LLMs), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri, dan diagramnya dibuat sendiri.

Di [Modul 0](../lab/modul0.md) sampai [Modul 7](../lab/modul7.md), kita membangun model bahasa **autoregressive (AR)** dari nol: mulai dari tokenizer BPE 4.000 token, RoPE, GQA, QK-norm, RMSNorm, SwiGLU, hingga resep modern 10,98 juta parameter (`ckpt/modul7_modern.pt`). Semua model tersebut bekerja dengan satu aturan baku: menebak teks 1 token demi 1 token dari kiri ke kanan.

Halaman ini memperkenalkan paradigma berbeda yang dibahas di Stanford CME295 Lecture 8: **Diffusion Large Language Models (Diffusion LLMs)**. Alih-alih mengetik huruf demi huruf seperti mesin tik, model difusi bekerja seperti penulis yang memulai dari draf penuh celah `[MASK]`, lalu membuka dan memperjelas banyak posisi sekaligus dalam beberapa putaran.

!!! note "Mini-Lab pendamping"
    Halaman ini fokus pada teori dan contoh hitungannya. Praktik lengkapnya (melatih Masked Diffusion LM pada data IDWiki BPE 4k yang sama dengan Modul 7, lalu membandingkan ELBO BPB, kecepatan generasi paralel, serta uji *infilling* terhadap AR Modern GPT) tersedia di [Modul 9 · Diffusion LLM](../lab/modul9.md).

| Bagian | Pertanyaan |
|---|---|
| 1. Batasan autoregressive (AR) | Kenapa generasi 1 token per langkah mentok di memori dan arah baca? |
| 2. Difusi kontinu vs diskret | Kenapa derau Gaussian cocok untuk gambar, tapi teks memakai `[MASK]`? |
| 3. Masked Diffusion LM | Bagaimana proses maju, perhatian dua arah, dan peta model modern bekerja? |
| 4. Objektif ELBO dan bobot 1/t | Kenapa loss difusi menyederhana menjadi cross-entropy berbobot $1/t$? |
| 5. Training vs BERT MLM | Kenapa Masked Diffusion bisa membangkitkan teks dari nol sedangkan BERT tidak? |
| 6. Inferensi, remasking, & Block Diffusion | Bagaimana memilih token yang dibuka dan menggabungkan difusi dengan KV cache? |

## 1. Keterbatasan paradigma autoregressive (AR)

Model GPT memfaktorkan peluang sebuah kalimat $x = (x_1, x_2, \dots, x_T)$ secara berantai dari kiri ke kanan:

$$p_\theta(x_1, \dots, x_T) = \prod_{i=1}^{T} p_\theta(x_i \mid x_1, \dots, x_{i-1})$$

Rumus ini ringkas dan sangat stabil saat dilatih. Namun, di balik keberhasilannya terdapat empat keterbatasan struktural:

1. **Bottleneck sekuensial $O(T)$:** untuk membangkitkan 256 token, model AR wajib menjalankan 256 kali *forward pass* secara berurutan. Token ke-100 belum bisa dihitung sebelum token ke-99 selesai dipilih.
2. **Decode terikat bandwidth memori (*memory-bound*) dan KV cache:** saat melayani 1 pengguna (`batch_size=1`), setiap langkah hanya memproses 1 token baru, tetapi GPU tetap harus membaca seluruh bobot model dan seluruh KV cache dari VRAM. Unit hitung GPU menganggur menunggu transfer data. Pada Modul 7, AR Modern GPT hanya mencapai 254,4 `tok/s` pada `batch=1` dengan KV cache, jauh di bawah 3.665 `tok/s` pada `batch=16` (Terukur).
3. **Kekakuan kiri-ke-kanan (*left-to-right rigidity*):** begitu token awal terlanjur dicetak, model AR tidak bisa mundur untuk memperbaikinya. Model juga canggung pada tugas *infilling* (mengisi celah di tengah kalimat) karena *causal mask* melarang attention melihat teks di sebelah kanan.
4. **Reversal curse:** karena informasi hanya mengalir satu arah, model AR yang menghafal fakta "A adalah B" sering gagal menjawab pertanyaan balik "B adalah A" (Literatur).

### Contoh hitungan: jumlah forward pass untuk 256 token

Misalkan kita ingin membangkitkan teks sepanjang $T = 256$ token (Rumus):

| Metode | Jumlah forward pass | Rata-rata token dibuka per langkah |
|---|---:|---:|
| AR GPT (Modul 7) | 256 | 1 |
| Masked Diffusion ($S = 64$ langkah) | 64 | 4 |
| Masked Diffusion ($S = 32$ langkah) | 32 | 8 |
| Masked Diffusion ($S = 16$ langkah) | 16 | 16 |

Pada $S = 32$ langkah, jumlah *forward pass* turun 8× dibanding AR. Meski begitu, setiap *forward pass* difusi global memproses seluruh panjang urutan secara paralel tanpa KV cache. Karena itu, rasio kecepatan nyata di lapangan tetap bergantung pada panjang konteks, ukuran batch, dan kapasitas hitung GPU.

!!! warning "Jebakan umum"
    Banyak pemula mengira **KV cache** membuat model AR membangkitkan token secara paralel. Itu keliru. KV cache hanya mencegah GPU menghitung ulang vektor $K$ dan $V$ dari token lama. Model AR tetap wajib menunggu 1 token selesai sebelum mulai menghitung token berikutnya.

## 2. Difusi kontinu vs difusi diskret untuk teks

Di dunia gambar (seperti DDPM atau Stable Diffusion), proses difusi berjalan di ruang kontinu. Nilai piksel bersifat kontinu, sehingga menambahkan sedikit derau Gaussian (*Gaussian noise*) menghasilkan gambar agak buram, lalu langkah demi langkah menjadi derau acak murni. Jaringan saraf lalu belajar membalikkan proses tersebut.

Pendekatan kontinu terasa canggung untuk teks karena tiga alasan mendasar:

1. **Token bersifat diskret:** token di kamus BPE kita adalah indeks bilangan bulat `0` sampai `4.000`. Indeks `120` dan `121` tidak punya kedekatan makna yang halus seperti nilai warna piksel `120` dan `121`.
2. **Masalah pembulatan (*rounding*):** jika derau Gaussian ditambahkan pada vektor embedding kontinu, di akhir generasi kita tetap harus memproyeksikan vektor yang meleset tipis ke token terdekat di kamus. Pergeseran kecil di ruang vektor dapat melompat ke kata yang sama sekali berbeda.
3. **Struktur bahasa tidak mengalami kabur seragam:** kata yang belum diputuskan jauh lebih alami dimodelkan sebagai celah kosong daripada campuran kabur banyak kata.

Jawabannya adalah **Discrete Diffusion**, khususnya varian paling berhasil saat ini: **Absorbing-State Diffusion** atau **Masked Diffusion**. Di sini, "menambahkan noise" berarti mengganti sebagian token secara acak menjadi 1 token khusus `[MASK]`. Token `[MASK]` disebut keadaan serap (*absorbing state*) karena pada proses maju, sekali sebuah token berubah menjadi `[MASK]`, ia akan terus bertahan sebagai `[MASK]` hingga akhir proses.

| Aspek | Difusi kontinu (gambar) | Masked Diffusion (teks) |
|---|---|---|
| Ruang data | Kontinu ($\mathbb{R}^d$) | Diskret (kamus ukuran $V + 1$) |
| Bentuk noise | Derau Gaussian $\mathcal{N}(0, I)$ | Penggantian token menjadi `[MASK]` |
| Keadaan akhir ($t = 1$) | Derau acak murni | Seluruh posisi berisi `[MASK]` |
| Tugas jaringan saraf | Memprediksi noise $\epsilon_\theta$ atau $x_0$ | Memprediksi distribusi token asli $p_\theta(x_0 \mid x_t)$ |

!!! warning "Jebakan umum"
    Jangan menyamakan difusi diskret dengan *embedding noise*. Pada Masked Diffusion modern (MDLM, LLaDA), tidak ada derau Gaussian sama sekali. Seluruh korupsi data terjadi murni pada level ID token menggunakan token `[MASK]`.

## 3. Masked Diffusion Language Models

Masked Diffusion memodelkan bahasa lewat dua proses berlawanan yang dikendalikan oleh waktu kontinu $t \in [0, 1]$:

```mermaid
flowchart LR
    X0["Teks utuh (t = 0)\nJakarta adalah ibu kota Indonesia"] -->|"Proses maju q(x_t | x_0)\ntutup token dengan peluang t"| XT["Sebagian bertopeng (t = 0,5)\nJakarta [MASK] ibu [MASK] Indonesia"]
    XT -->|"Lanjut ke t = 1"| X1["Penuh mask (t = 1)\n[MASK] [MASK] [MASK] [MASK] [MASK]"]
    X1 -.->|"Proses balik p_theta(x_0 | x_t)\nTransformer bidirectional, S langkah"| X0
```

### Proses maju (*forward masking process*) $q(x_t \mid x_0)$

Diberikan urutan asli $x_0 = (x_0^{(1)}, \dots, x_0^{(L)})$ dan tingkat noise $t \in [0, 1]$, setiap posisi $i$ secara independen dipertahankan dengan peluang $\alpha(t)$ atau diganti menjadi `[MASK]` dengan peluang $1 - \alpha(t)$:

$$q(x_t^{(i)} \mid x_0^{(i)}) = \begin{cases} \alpha(t) & \text{jika } x_t^{(i)} = x_0^{(i)} \\ 1 - \alpha(t) & \text{jika } x_t^{(i)} = \text{[MASK]} \end{cases}$$

Jadwal (*noise schedule*) yang paling sederhana dan luas dipakai adalah jadwal linear $\alpha(t) = 1 - t$. Artinya, pada waktu $t$, setiap token punya peluang tepat $t$ untuk berubah menjadi `[MASK]`:

- Saat $t = 0$: peluang mask 0%, kalimat masih utuh.
- Saat $t = 0,5$: rata-rata 50% token berubah menjadi `[MASK]`.
- Saat $t = 1$: peluang mask 100%, seluruh urutan menjadi `[MASK]`.

### Proses balik (*reverse denoising*) $p_\theta(x_0 \mid x_t)$ dan attention bidirectional

Untuk membalikkan proses ini, kita melatih sebuah Transformer $p_\theta(x_0 \mid x_t)$ yang menerima urutan bertopeng $x_t$ lalu menebak distribusi token asli untuk semua posisi `[MASK]` sekaligus dalam 1 *forward pass*.

Perubahan arsitektur dari GPT Modul 7 ke Masked Diffusion sangat minimal: **matikan causal mask**. Di PyTorch, kita cukup mengubah `is_causal=True` menjadi `is_causal=False` pada `scaled_dot_product_attention`. Dengan **bidirectional attention**, setiap posisi `[MASK]` bisa membaca seluruh konteks di sebelah kiri sekaligus di sebelah kanan.

Pendekatan ini telah terbukti berskala besar di riset maupun sistem komersial (Literatur):

- **SEDD** (Lou dkk., ICML 2024): membuktikan difusi diskret berbasis *score entropy* dapat menyaingi *perplexity* GPT-2.
- **MDLM** (Sahoo dkk., NeurIPS 2024): menyederhanakan objektif Masked Diffusion menjadi rumus *weighted cross-entropy* yang bersih dan stabil dilatih.
- **LLaDA** (Nie dkk., 2025): melatih Masked Diffusion 8 miliar parameter dari nol dan menunjukkan kualitasnya bersaing dengan model AR 8B kelas Llama 3, sekaligus unggul pada uji *reversal curse*.
- **Mercury** (Inception Labs, 2025) dan **Gemini Diffusion** (Google DeepMind, 2025): memperlihatkan implementasi produksi dan eksperimental dengan kecepatan generasi jauh melampaui model AR setara pada akselerator modern.

!!! warning "Jebakan umum"
    Saat mengadaptasi kode GPT dari Modul 7 menjadi Masked Diffusion, kesalahan paling fatal adalah lupa mematikan `is_causal=True`. Jika *causal mask* masih menyala, model difusi tidak dapat melihat token di kanan `[MASK]`, sehingga kehilangan keunggulan utamanya dalam konteks dua arah dan *infilling*.

## 4. Fungsi objektif dan penurunan intuitif ELBO

Pada model AR, nilai eksak $-\log p_\theta(x_0)$ bisa dihitung langsung dalam 1 langkah. Pada model difusi, satu kalimat $x_0$ dapat tercapai melalui banyak urutan pembukaan mask yang berbeda. Menjumlahkan semua kemungkinan lintasan pembukaan tersebut tidak mungkin dilakukan secara langsung.

Sebagai gantinya, kita mengoptimalkan **ELBO** (*Evidence Lower Bound*), yaitu batas bawah dari $\log p_\theta(x_0)$, atau secara setara meminimalkan batas atas dari *Negative Log-Likelihood* (NLL).

### Dari ELBO ke *weighted cross-entropy*

Dalam formulasi difusi bertopeng waktu-kontinu (Sahoo dkk., 2024; Nie dkk., 2025), jumlah suku KL divergence antar-langkah $t \to s$ saat selisih waktu mendekati 0 menyederhana menjadi integral tunggal terhadap $t \in (0, 1]$ (Rumus):

$$-\log p_\theta(x_0) \le \mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{\alpha'(t)}{1 - \alpha(t)} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

Dengan jadwal linear $\alpha(t) = 1 - t$, turunannya adalah $\alpha'(t) = -1$ dan $1 - \alpha(t) = t$. Karena itu, faktor pengali $-\frac{\alpha'(t)}{1 - \alpha(t)}$ berubah menjadi bobot sederhana $\frac{1}{t}$:

$$-\log p_\theta(x_0) \le \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{1}{t} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

### Kenapa muncul bobot $1/t$?

Bandingkan dua kondisi ekstrem:

- Pada $t = 0,8$, rata-rata 80% token berubah menjadi `[MASK]`. Jumlah suku di dalam tanda $\sum$ banyak, sehingga bobot $1 / 0,8 = 1,25$ kecil.
- Pada $t = 0,1$, hanya sekitar 10% token menjadi `[MASK]`. Jumlah suku di dalam tanda $\sum$ sedikit, sehingga bobot $1 / 0,1 = 10$ memperbesar bobot tiap token `[MASK]` agar ekspektasi kontribusi lintas waktu tetap imbang.

Secara matematis, peluang tiap posisi $i$ masuk ke penjumlahan adalah tepat $t$. Mengalikannya dengan $1/t$ membuat ekspektasi pengali per posisi sama dengan $t \times \frac{1}{t} = 1$.

### Contoh hitungan: kalimat 6 token pada $t = 0,5$ dan $t = 0,25$

Ambil kalimat $x_0$ sepanjang $L = 6$ token:

`["Jakarta", "adalah", "ibu", "kota", "negara", "Indonesia"]`

Misalkan pada satu langkah training kita memilih $t = 0,5$, sehingga bobotnya $1 / t = 2$. Dari proses masking acak dengan peluang 0,5, posisi 2, 4, dan 6 berubah menjadi `[MASK]`:

`x_t = ["Jakarta", "[MASK]", "ibu", "[MASK]", "negara", "[MASK]"]`

Model bidirectional memproses `x_t` lalu mengeluarkan probabilitas untuk token asli di tiap posisi (Rumus):

| Posisi $i$ | Token asli $x_0^{(i)}$ | Masukan $x_t^{(i)}$ | Masuk loss? | $p_\theta(x_0^{(i)} \mid x_t)$ | $-\ln p_\theta$ (nat) |
|---:|---|---|---|---:|---:|
| 1 | Jakarta | Jakarta | Tidak | 0,99 (diabaikan) | 0 |
| 2 | adalah | `[MASK]` | Ya | 0,50 | 0,6931 |
| 3 | ibu | ibu | Tidak | 0,98 (diabaikan) | 0 |
| 4 | kota | `[MASK]` | Ya | 0,80 | 0,2231 |
| 5 | negara | negara | Tidak | 0,97 (diabaikan) | 0 |
| 6 | Indonesia | `[MASK]` | Ya | 0,40 | 0,9163 |

Langkah menghitung batas atas NLL:

1. Jumlahkan $-\ln p_\theta$ khusus pada posisi `[MASK]`: $0,6931 + 0,2231 + 0,9163 = 1,8325$ nat.
2. Kalikan dengan bobot $1 / t = 1 / 0,5 = 2$: estimasi batas atas NLL urutan $= 2 \times 1,8325 = 3,6650$ nat.
3. Bagi dengan panjang urutan $L = 6$: batas atas NLL per token $\hat{\mathcal{L}}_{\text{tok}} = 3,6650 / 6 = 0,6108$ nat/token.

Bandingkan jika pada iterasi lain terpilih $t = 0,25$ dan hanya 1 token yang di-mask dengan $-\ln p_\theta = 0,50$ nat. Bobotnya menjadi $1 / t = 4$, estimasi NLL urutan $= 4 \times 0,50 = 2,00$ nat, dan per token $= 2,00 / 6 = 0,3333$ nat/token (Rumus).

!!! warning "Jebakan umum"
    Saat $t$ mendekati 0 (misalnya $t = 0,0001$), bobot $1/t = 10.000$ membuat varians gradien meledak begitu ada 1 token yang ter-mask. Di praktik, kita membatasi rentang sampel menjadi $t \sim \mathcal{U}(\epsilon, 1)$ dengan $\epsilon = 10^{-3}$, lalu mengambil sampel $t$ secara terstratifikasi (*low-discrepancy / antithetic sampling*) di dalam satu batch agar gradien tetap mulus.

## 5. Prosedur training dan perbandingan dengan BERT MLM

Satu langkah training Masked Diffusion hanya membutuhkan lima langkah logika inti:

1. Ambil 1 batch urutan asli $x_0$ berukuran $[B, L]$.
2. Untuk tiap baris $b \in \{1, \dots, B\}$, ambil 1 nilai $t_b \sim \mathcal{U}(\epsilon, 1)$ secara terstratifikasi.
3. Buat masker biner $M \in \{0, 1\}^{B \times L}$ dengan $P(M_{b,i} = 1) = t_b$. Bentuk masukan $x_t$ dengan mengganti posisi $M_{b,i} = 1$ menjadi ID `[MASK]`.
4. Jalankan Transformer bidirectional untuk menghasilkan `logits` berukuran $[B, L, V + 1]$.
5. Hitung cross-entropy per token antara `logits` dan $x_0$, nolkan posisi yang tidak di-mask, kalikan tiap baris dengan $1/t_b$, lalu rata-ratakan terhadap $B \times L$.

Sekilas, alur ini mirip sekali dengan **BERT Masked Language Modeling (MLM)**. Namun, beberapa perbedaan teknis menentukan apakah model bisa dipakai sebagai generator teks dari nol atau tidak:

| Aspek | AR GPT (Modul 7) | BERT MLM | Masked Diffusion LM |
|---|---|---|---|
| Rasio mask | Tidak ada (geser 1 token) | Tetap 15% | Acak seragam $t \in (0, 1]$ |
| Attention | Causal (kiri saja) | Bidirectional | Bidirectional |
| Bisa generate dari nol? | Ya | Tidak (tidak pernah dilatih di 100% mask) | Ya (mulai dari $t = 1$, 100% mask) |
| Objektif probabilistik | Log-likelihood eksak | Pseudo-likelihood | ELBO valid atas $\log p_\theta(x_0)$ |
| Input `t` ke model? | Tidak | Tidak | Opsional (di MDLM/LLaDA tidak wajib, model membaca $t$ dari proporsi `[MASK]`) |

Satu temuan praktis penting dari MDLM dan LLaDA: model bahkan tidak wajib diberi vektor embedding waktu $t$. Karena perhatian dua arah langsung melihat seberapa banyak posisi `[MASK]` di urutan input, Transformer sudah bisa menyimpulkan sendiri tingkat noise yang sedang dihadapi (Literatur, Sahoo dkk. 2024; Nie dkk. 2025).

!!! warning "Jebakan umum"
    Jangan menghitung cross-entropy pada token yang **tidak** di-mask. Pada posisi yang tidak di-mask, jawabannya sudah terlihat di input. Memasukkan posisi itu ke loss membuat model membuang kapasitas hanya untuk menyalin input dan merusak validitas batas atas ELBO.

## 6. Inferensi, strategi remasking, dan Block Diffusion

Saat inferensi, kita mulai dari urutan berisi `[MASK]` sepanjang $L$ (kecuali bagian *prompt* yang dibiarkan utuh dan tidak pernah di-mask). Kita menentukan jumlah langkah $S$, lalu bergerak mundur dari $t = 1$ menuju $t = 0$ dengan ukuran langkah $\Delta t = 1/S$.

Di tiap langkah dari waktu $t$ ke $s = t - \Delta t$:

1. Jalankan model sekali pada $x_t$ untuk memperoleh distribusi $p_\theta(x_0^{(i)} \mid x_t)$ bagi seluruh posisi `[MASK]`.
2. Ambil sampel kandidat token $\hat{x}_0^{(i)}$ untuk tiap posisi `[MASK]` (memakai *temperature* atau *greedy*).
3. Putuskan posisi mana yang **dikunci (dibuka)** dan posisi mana yang **di-remask** (dikembalikan menjadi `[MASK]`) agar jumlah `[MASK]` tersisa sesuai jadwal $s$.

### Mengapa *remasking* dibutuhkan?

Ketika beberapa token diambil sampelnya secara paralel dan independen di satu langkah, keputusan antar-posisi bisa saling bertabrakan secara tata bahasa, misalnya dua kata bersebelahan memilih frasa yang tidak nyambung. Strategi **remasking** menyaring tebakan sebelum lanjut ke langkah berikutnya:

- **Random remasking:** setiap posisi `[MASK]` yang baru ditebak dikembalikan ke `[MASK]` secara acak dengan peluang $s / t$. Sederhana dan setia pada proses balik teoritis, tetapi sering mengunci token yang sebenarnya masih ragu-ragu terlalu cepat.
- **Low-confidence remasking (dipakai di LLaDA):** untuk tiap posisi `[MASK]`, kita lihat skor kepercayaan diri (*confidence*), yaitu probabilitas token yang terpilih $c_i = p_\theta(\hat{x}_0^{(i)} \mid x_t)$. Kita hanya mengunci $k$ token dengan skor $c_i$ tertinggi, lalu me-remask sisanya. Posisi yang masih ragu-ragu akan ditebak ulang di langkah berikutnya setelah konteks di sekitarnya lebih jelas (Literatur).

### Contoh hitungan: inferensi 2 langkah dengan *low-confidence remasking*

Misalkan prompt `"Jakarta adalah"` diikuti 4 posisi `[MASK]` ($L_{\text{gen}} = 4$), dan kita jalankan $S = 2$ langkah sehingga membuka 2 token per langkah (Rumus):

- **Langkah 1 ($t = 1,0 \to 0,5$):** masukan berupa `["Jakarta", "adalah", "[MASK]", "[MASK]", "[MASK]", "[MASK]"]`. Model menebak paralel beserta skor *confidence*: posisi 3 `"ibu"` (0,82), posisi 4 `"kota"` (0,79), posisi 5 `"dari"` (0,31), dan posisi 6 `"Indonesia"` (0,45). Dua skor tertinggi adalah posisi 3 dan 4, jadi keduanya dikunci, sedangkan posisi 5 dan 6 di-remask.
- **Langkah 2 ($t = 0,5 \to 0,0$):** masukan kini `["Jakarta", "adalah", "ibu", "kota", "[MASK]", "[MASK]"]`. Sekarang posisi 5 dan 6 dapat melihat `"ibu kota"` di kirinya, sehingga prediksi menguat menjadi posisi 5 `"negara"` (0,74) dan posisi 6 `"Indonesia"` (0,88). Seluruh token terbuka dan generasi selesai.

<div class="viz" data-viz="ar-vs-diffusion"></div>

### Trade-off kecepatan vs kualitas dan Block Diffusion

Memperkecil $S$ (misalnya 8 langkah) menekan jumlah *forward pass* sehingga generasi lebih cepat, tetapi semakin banyak token yang ditebak bersamaan tanpa saling melihat sehingga tata bahasa menurun. Memperbesar $S$ (misalnya 64 atau 128 langkah) membawa kualitas mendekati AR, tetapi keunggulan kecepatannya menyusut.

Selain itu, difusi global masih menyimpan dua kekurangan praktis: panjang keluaran $L$ harus ditentukan di awal, dan seluruh konteks harus dihitung ulang di setiap langkah karena **tidak ada KV cache**.

**Semi-autoregressive / Block Diffusion (BD3-LM, Arriola dkk., ICLR 2025)** menyatukan kelebihan keduanya (Literatur):

1. Urutan dibagi menjadi blok berukuran tetap, misalnya $L' = 32$ token per blok.
2. **Antar-blok** berjalan autoregresif dari kiri ke kanan, sehingga blok yang selesai dapat disimpan di **KV cache** dan generasi bisa berhenti kapan saja begitu token `<eot>` muncul.
3. **Di dalam 1 blok**, model menjalankan difusi bertopeng secara paralel dengan bidirectional attention lokal.

Saat $L' = 1$, Block Diffusion identik dengan GPT autoregresif. Saat $L' = L$, ia identik dengan Masked Diffusion global.

!!! warning "Jebakan umum"
    Jangan berasumsi bahwa $S = 16$ langkah difusi global otomatis 16× lebih cepat dari AR pada panjang 256 token. Model AR memakai KV cache sehingga tiap langkah hanya menghitung attention untuk 1 token baru ($O(T)$), sedangkan difusi global menghitung bidirectional attention penuh untuk seluruh $L$ token di tiap langkah ($O(L^2)$). Di konteks panjang dan batch 1, keunggulan kecepatan nyata baru muncul kuat lewat Block Diffusion atau jumlah langkah $S$ yang sangat kecil.

## Ringkasan

| Dimensi | Autoregressive GPT | Masked Diffusion LM | Block Diffusion (BD3-LM) |
|---|---|---|---|
| Arah perhatian | Causal (kiri saja) | Bidirectional penuh | Causal antar-blok, bidirectional dalam blok |
| Generasi paralel | Tidak (1 token/langkah) | Ya ($S$ langkah paralel) | Ya (paralel di dalam tiap blok) |
| Dukungan KV cache | Ya | Tidak | Ya (untuk blok sebelumnya) |
| Panjang keluaran bebas | Ya | Tidak (panjang tetap $L$) | Ya |
| *Infilling* bawaan | Lemah | Sangat alami | Alami di dalam blok |

## Soal latihan

??? question "1. Model diminta membangkitkan 512 token. Berapa perbandingan jumlah forward pass antara AR GPT dan Masked Diffusion dengan S = 32 langkah, dan rata-rata berapa token dibuka per langkah?"
    AR GPT butuh 512 forward pass (1 token per langkah), sedangkan Masked Diffusion butuh 32 forward pass. Rasio forward pass turun $512 / 32 = 16\times$, dengan rata-rata $512 / 32 = 16$ token dibuka per langkah.

??? question "2. Pada satu langkah training Masked Diffusion dengan jadwal linear, panjang urutan L = 8 dan terpilih t = 0,4. Ternyata 3 token ter-mask dengan nilai -ln p masing-masing 0,60, 0,40, dan 1,00 nat. Hitung estimasi batas atas NLL urutan dan per token."
    Jumlah $-\ln p$ pada token `[MASK]` adalah $0,60 + 0,40 + 1,00 = 2,00$ nat. Bobot $1/t = 1 / 0,4 = 2,5$. Estimasi NLL urutan $= 2,5 \times 2,00 = 5,00$ nat. NLL per token $= 5,00 / 8 = 0,6250$ nat/token.

??? question "3. Mengapa BERT MLM tidak bisa langsung dipakai untuk membangkitkan paragraf dari urutan 100% [MASK]?"
    BERT hanya dilatih dengan rasio mask tetap sekitar 15%, sehingga tidak pernah melihat input yang 80% atau 100% berisi `[MASK]`. Masked Diffusion melatih model secara seragam di seluruh rentang $t \in (0, 1]$ sehingga transisi mundur dari 100% `[MASK]` ke 0% `[MASK]` terdefinisi secara konsisten oleh ELBO.

??? question "4. Dalam inferensi Masked Diffusion dengan 6 token [MASK] tersisa dan target membuka 2 token di langkah ini, skor confidence posisi 1 sampai 6 adalah [0,42; 0,85; 0,33; 0,77; 0,51; 0,68]. Posisi mana yang dikunci dengan low-confidence remasking?"
    Dua skor tertinggi adalah posisi 2 (0,85) dan posisi 4 (0,77). Keduanya dikunci, sedangkan posisi 1, 3, 5, dan 6 di-remask agar ditebak ulang di langkah berikutnya dengan konteks yang lebih lengkap.

??? question "5. Bagaimana Block Diffusion dengan ukuran blok L' = 32 mengatasi dua keterbatasan utama Masked Diffusion global?"
    Pertama, blok yang sudah selesai disimpan di KV cache sehingga tidak perlu dihitung ulang di langkah berikutnya. Kedua, model membangkitkan teks blok demi blok secara autoregresif sehingga panjang keluaran tidak perlu dikunci di awal dan bisa berhenti saat `<eot>` muncul.

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 8: *Diffusion LLMs* ([video kuliah](https://youtu.be/rkByitBwAQo)).
- Lou, Meng, dan Ermon (2024). [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834). ICML.
- Sahoo dkk. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). NeurIPS.
- Nie dkk. (2025). [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992).
- Arriola dkk. (2025). [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573). ICLR.
- Inception Labs (2025). [Mercury: Ultra-Fast Language Models Based on Diffusion](https://www.inceptionlabs.ai/).
- Google DeepMind (2025). *Gemini Diffusion*.
