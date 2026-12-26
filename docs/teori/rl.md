---
icon: lucide/target
---

# Reinforcement learning untuk LLM

!!! info "Sumber"
    Materi disusun dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 4 (Reinforcement Learning with LLMs) beserta paper rujukannya (lihat [Referensi](#referensi)).

Di halaman [Training bertahap](training.md), SFT mengajari model meniru contoh jawaban manusia. Namun meniru saja tidak cukup. Model belum terlatih berpikir sendiri untuk memecahkan soal baru atau menghindari jawaban yang buruk.

Halaman ini menjelaskan cara **reinforcement learning (RL)** melatih LLM lewat umpan balik terukur. Kita mulai dari ide dasar REINFORCE, lalu pagar pengaman PPO, efisiensi GRPO beserta perbaikannya (Dr. GRPO dan DAPO), sampai *on-policy distillation* (OPD, OPSD, dan MOPD).

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. RL di LLM & reward](#1-memetakan-rl-ke-llm-dan-merancang-reward) | Bagaimana konsep RL klasik dipetakan ke LLM, dan bagaimana merancang reward? |
| [2. REINFORCE & baseline](#2-policy-gradient-reinforce-importance-sampling-dan-baseline) | Dari mana rumus gradien RL, importance sampling, dan baseline berasal? |
| [3. PPO & koneksi ke DPO](#3-ppo-dan-koneksi-matematis-ke-dpo) | Bagaimana PPO menstabilkan RL, dan bagaimana DPO menyederhanakannya? |
| [4. GRPO, Dr. GRPO & DAPO](#4-grpo-dr-grpo-dan-dapo) | Bagaimana membuang value model dan memperbaiki bias tersembunyi GRPO? |
| [5. On-policy distillation](#5-on-policy-distillation-opd-sinyal-padat-per-token) | Bagaimana menggabungkan jawaban sendiri dengan koreksi padat per token? |
| [6. Varian OPSD & MOPD](#6-varian-modern-opsd-dan-mopd) | Bagaimana distilasi tanpa guru lebih besar atau dengan banyak guru spesialis? |

## Kamus singkat

Tabel berikut merangkum istilah utama *reinforcement learning* yang dipakai pada halaman ini.

| Istilah | Arti sederhana |
|---|---|
| **Policy** | Sebutan untuk LLM yang sedang berlatih memilih kata atau jawaban terbaik. |
| **Rollout** | Satu jawaban utuh yang ditulis sendiri oleh model dari awal sampai selesai saat berlatih. |
| **Reward** | Nilai yang menyatakan seberapa bagus jawaban model, bisa dari model penilai atau cek otomatis. |
| **Baseline & Advantage** | Patokan nilai rata-rata (baseline) dan selisih nilai jawaban dibanding patokan itu (advantage). |
| **Clipping** | Rem darurat yang menahan bobot model agar tidak berubah terlalu drastis dalam satu langkah latihan. |
| **Penalti KL** | Tali pengaman agar model tidak menyimpang jauh dari kemampuan bahasa awalnya. |
| **GRPO (Group Relative Policy Optimization)** | Metode RL hemat memori yang membandingkan beberapa jawaban untuk soal yang sama, tanpa model penilai tambahan. |
| **OPD (On-Policy Distillation)** | Murid menulis jawaban sendiri, lalu model guru mengoreksinya kata demi kata tepat di tempat salah. |

## 1. Memetakan RL ke LLM dan merancang reward

SFT seperti murid yang menyalin kunci jawaban ujian tanpa mencoba mengerjakan sendiri. RL mengubah pola itu menjadi latihan soal sungguhan. Model menulis jawabannya sendiri, menerima nilai (**reward**), lalu memperbaiki caranya di percobaan berikutnya.

Pola jawaban yang nilainya di atas rata-rata dibuat makin sering muncul. Sebaliknya, pola yang nilainya di bawah rata-rata ditekan agar jarang dipilih lagi.

Di RL klasik, sebuah agen (*agent*) mengamati keadaan (*state* \(s_t\)), mengambil tindakan (*action* \(a_t\)) sesuai aturannya (*policy* \(\pi_\theta\)), lalu menerima nilai \(r_t\). Pada LLM, pemetaan ini berlaku di dua tingkat:

| Konsep RL klasik | Level token | Level jawaban utuh (umum di LLM) |
|---|---|---|
| Policy (\(\pi_\theta\)) | LLM yang memilih 1 token berikutnya | LLM yang menulis seluruh jawaban \(y\) |
| State (\(s_t\)) | Prompt \(x\) + token yang sudah ditulis \(y_{<t}\) | Prompt masukan \(x\) saja |
| Action (\(a_t\)) | Memilih 1 token \(y_t\) dari kamus | Seluruh urutan token jawaban \(y = (y_1, \dots, y_T)\) |
| Reward (\(r\)) | Skor tiap token (sangat sulit dibuat) | Satu angka skor \(R(x, y)\) di akhir jawaban (*sparse*) |

Masalahnya, nilai biasanya baru keluar di akhir jawaban (*outcome reward*). Akibatnya muncul masalah **credit assignment**, yaitu sulit menebak kata mana yang sebenarnya salah. Bayangkan jawaban 500 token gagal karena satu salah hitung di token ke-312. Nilai akhir 0 akan menghukum seluruh 500 token secara merata.

### Tiga cara merancang reward

1. **Reward Model (RM)**: model penilai terpisah yang dilatih dari data pilihan manusia ([Training bertahap](training.md)). Cocok untuk mutu subjektif seperti gaya bahasa dan keamanan. Namun, model ini mahal dilatih dan rawan diakali (*reward hacking*).
2. **Verifiable Reward (RLVR)**: pengecek otomatis berbasis aturan. Contohnya mencocokkan angka akhir matematika, menjalankan *unit test* kode, atau mengecek format JSON. Cara ini murah, objektif, dan menjadi tulang punggung model reasoning seperti DeepSeek-R1 (Literatur).
3. **LLM-as-a-Judge**: LLM lain yang lebih kuat diminta menilai jawaban memakai rubrik. Cara ini luwes untuk soal terbuka, tetapi bias juri bisa ikut terbawa (dibahas lebih lanjut di [Evaluasi LLM dan agent](evaluasi.md)).

## 2. Policy gradient, REINFORCE, importance sampling, dan baseline

Di RL, target kita sederhana: kita ingin rata-rata nilai jawaban yang dibuat model setinggi mungkin. Secara matematis, target ini ditulis sebagai ekspektasi reward:

$$J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[R(x, y)\right] = \sum_y \pi_\theta(y \mid x) \cdot R(x, y)$$

Catatan simbol: \(J(\theta)\) adalah skor yang **dimaksimalkan**, sedangkan loss \(L(\theta) = -J(\theta)\) diminimalkan. Hati-hati saat membaca paper: banyak paper menulis skor PPO dengan huruf \(L^\text{CLIP}\) padahal tetap dimaksimalkan.

### Log-derivative trick dan REINFORCE

Kenapa kita tidak bisa langsung memakai backprop biasa pada \(J(\theta)\)? Ada dua hambatan. Pertama, jumlah semua kalimat yang mungkin terlalu raksasa untuk dijumlahkan satu per satu. Kedua, nilai \(R(x, y)\) (seperti lulus atau gagal *unit test*) adalah nilai diskret (bukan kurva kontinu) sehingga tidak punya turunan.

Solusinya adalah satu trik kalkulus bernama **log-derivative trick**: \(\nabla_\theta \pi_\theta = \pi_\theta \cdot \nabla_\theta \log \pi_\theta\). Dengan trik ini, kita tidak perlu menghitung semua kalimat. Cukup minta model menulis \(N\) contoh jawaban (*rollout*), lalu hitung rata-ratanya:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ R(x, y^{(i)}) \sum_{t=1}^{|y^{(i)}|} \nabla_\theta \log \pi_\theta\!\left(y_t^{(i)} \mid x, y_{<t}^{(i)}\right) \right]$$

Inilah algoritma **REINFORCE**. Bentuknya persis seperti gradien SFT (\(\nabla_\theta \log \pi_\theta\)). Bedanya, setiap jawaban dikalikan nilainya \(R\).

### Importance sampling: mendaur ulang rollout yang mahal

Menulis jawaban (*rollout*) itu lambat karena model menghasilkan teks satu token demi satu token. Tahap ini memakan 70–85% waktu training RL (Literatur, CME295 Lecture 4). Sebaliknya, menghitung gradien pada jawaban yang sudah jadi berjalan cepat dan paralel di GPU.

Masalahnya, begitu bobot \(\theta\) diubah sekali saja, jawaban lama tadi sudah berasal dari versi model sebelumnya (\(\pi_\text{old}\)), bukan model terbaru (\(\pi_\theta\)). Agar jawaban mahal itu tetap bisa dipakai berulang kali, kita mengoreksi perbedaannya memakai rasio peluang \(\rho = \frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)}\). Cara ini disebut **importance sampling**:

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_\text{old}}\!\left[\frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)} f(y)\right] = \mathbb{E}_{y \sim \pi_\text{old}}[\rho \cdot f(y)]$$

Berkat rasio ini, satu batch jawaban mahal bisa dipakai untuk beberapa kali update bobot.

### Tiga kelemahan REINFORCE dan kekuatan baseline

REINFORCE polos jarang dipakai langsung karena tiga masalah. Pertama, gradiennya naik-turun sangat liar (varians tinggi). Kedua, satu nilai dipakai rata ke semua token. Ketiga, jika model baru bergeser terlalu jauh dari model lama, rasio \(\rho\) bisa melonjak dan merusak bobot.

Obat pertamanya sangat sederhana: kurangi reward \(R\) dengan satu nilai patokan (**baseline** \(b(x)\)), jadi yang dipakai adalah \((R - b)\). Arah rata-rata belajarnya tetap benar, tetapi guncangannya turun jauh.

Lihat contoh angkanya (Rumus). Untuk satu soal, jawaban A dapat nilai 101 dan jawaban B dapat 100. Tanpa baseline, A didorong naik dengan tenaga +101, dan B juga didorong naik dengan tenaga +100. Selisih A dan B tenggelam dalam dorongan yang sama besar.

Sekarang pasang baseline \(b = 100{,}5\). Jawaban A mendapat +0,5 (dinaikkan), sedangkan jawaban B mendapat −0,5 (diturunkan). Arah koreksinya langsung terpisah jelas.

## 3. PPO dan koneksi matematis ke DPO

**PPO (Proximal Policy Optimization)** membuat RL jauh lebih stabil lewat empat bagian: advantage per token, rasio importance sampling, pemotong rasio (*clipping*), dan penalti KL.

### Value model dan Advantage per token

Alih-alih memakai satu patokan untuk seluruh kalimat, PPO melatih satu model tambahan bernama **Value Model (Critic)** \(V_\phi(s_t)\). Tugasnya menebak: *"Dari potongan kalimat sampai token ke-\(t\), kira-kira berapa nilai akhirnya?"*

Selisih antara hasil nyata dan tebakan itulah **advantage** per token (di praktik dihitung lewat *Generalized Advantage Estimation* atau GAE):

$$A_t = Q(s_t, a_t) - V(s_t)$$

Jika \(A_t > 0\), pilihan token \(a_t\) lebih bagus dari dugaan awal. Jika \(A_t < 0\), token itu justru memperburuk keadaan.

### Ratio clipping: rem darurat PPO

Agar bobot model tidak berubah terlalu ekstrem dalam satu langkah, PPO membatasi rasio \(\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}\) di rentang aman \([1 - \varepsilon, 1 + \varepsilon]\). Biasanya \(\varepsilon = 0{,}2\), yaitu antara 0,8 sampai 1,2. Lalu PPO mengambil nilai yang lebih kecil (\(\min\)):

$$J_\text{PPO}(\theta) = \mathbb{E}\!\left[ \min\!\left(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Operator \(\min\) bekerja sebagai pembatas otomatis. Ia menahan perubahan saat model sudah melangkah terlalu jauh, tetapi membiarkan model berbalik arah jika salah jalan. Berikut 3 kasus pada \(\varepsilon = 0{,}2\) (Rumus):

| Kasus | Advantage \(A\) | Rasio \(\rho\) | \(\rho A\) | \(\text{clip}(\rho) A\) | \(\min\) | Efek gradien |
|---|---|---|---|---|---|---|
| 1. Token bagus, sudah naik jauh | +1 | 1,50 | +1,50 | +1,20 | +1,20 | Gradien = 0, update berhenti sebelum melampaui batas |
| 2. Token buruk, sudah turun jauh | −1 | 0,50 | −0,50 | −0,80 | −0,80 | Gradien = 0, penurunan dihentikan |
| 3. Token bagus, tetapi melorot | +1 | 0,60 | +0,60 | +0,80 | +0,60 | Gradien tetap aktif mendorong \(\rho\) naik kembali |

Selain rem antar-langkah tadi, PPO memasang penalti KL terhadap model SFT awal (\(\pi_\text{ref}\)) sebagai jangkar jangka panjang. Kekurangannya ada di memori. PPO penuh harus memuat **4 model besar** di GPU sekaligus: Policy \(\pi_\theta\) dan Value \(V_\phi\) yang dilatih, ditambah Reference \(\pi_\text{ref}\) dan Reward Model yang dibekukan.

### Koneksi PPO ke DPO

Menariknya, rumus RLHF dengan penalti KL punya jawaban optimal yang bisa ditulis langsung secara aljabar (*closed-form*):

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_\text{ref}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

Jika persamaan itu dibalik, nilai reward bisa dinyatakan lewat peluang model: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta \log Z(x)\). Saat dimasukkan ke selisih Bradley-Terry \(r(x, y_w) - r(x, y_l)\), bagian \(\beta \log Z(x)\) yang sulit dihitung langsung saling menghapus karena kedua jawaban memakai soal \(x\) yang sama. Itulah asal rumus **DPO** di [Training bertahap](training.md).

Di DPO, angka \(\beta\) harus dipilih hati-hati. Misalkan selisih log-rasio \(\Delta = +0{,}5\); besar pembaruan bobot DPO sebanding dengan \(w = 1 - \sigma(\beta \Delta)\) (Rumus). Jika \(\beta = 0{,}5\), maka \(\sigma(0{,}25) = 0{,}56\) dan \(w = 0{,}44\), jadi model masih aktif belajar. Jika \(\beta = 10\), maka \(\sigma(5{,}0) = 0{,}993\) dan \(w = 0{,}007\), sehingga belajar hampir berhenti. Di praktik, \(\beta\) dijaga kecil sekitar 0,05 sampai 0,5.

## 4. GRPO, Dr. GRPO, dan DAPO

Value Model di PPO menggandakan kebutuhan memori GPU. Selain itu, Value Model sering meleset saat menebak skor jawaban penalaran yang panjangnya ribuan token. **GRPO (Group Relative Policy Optimization)** dari DeepSeekMath dan DeepSeek-R1 membuang Value Model sama sekali.

Cara kerjanya sederhana. Untuk satu soal \(q\), minta model menulis \(G\) jawaban berbeda sekaligus, misalnya \(G = 8\) atau 16. Nilai semua jawabannya, lalu pakai rata-rata kelompok itu sebagai patokan:

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \delta}$$

Semua token di jawaban ke-\(i\) mendapat nilai \(\hat{A}_i\) yang sama. Karena tidak butuh Value Model dan pengeceknya jalan di CPU, GRPO menghemat memori GPU sekitar 50% dibanding PPO penuh (Perkiraan).

| Aspek | PPO (RLHF klasik) | GRPO (DeepSeek-R1) |
|---|---|---|
| Model yang dilatih | 2 model besar: Policy + Value | 1 model besar saja: Policy |
| Sumber reward | Umumnya Reward Model di GPU | Sering verifiable reward otomatis |
| Cara hitung Advantage | Per token lewat Value Model + GAE | Per jawaban lewat z-score dalam grup \(G\) |
| Beban memori GPU (VRAM) | Sangat tinggi (±4× bobot model) | Hemat ±50% (±2× bobot model) |

Paper DeepSeek-R1 membuktikan kekuatan GRPO murni (*DeepSeek-R1-Zero*, tanpa SFT awal). Akurasi AIME 2024 (pass@1) naik dari 15,6% ke 77,9%, dan mencapai 86,7% dengan suara terbanyak dari 16 jawaban. Model bahkan mulai memeriksa ulang hitungannya sendiri.

Namun untuk model kecil, paper yang sama menunjukkan distilasi dari model guru besar jauh lebih ampuh. Versi distilasi 1,5B meraih 28,9% di AIME 2024, mengalahkan GPT-4o (9,3%) dan Claude-3.5-Sonnet (16,0%). Versi 7B meraih 55,5% dan 32B meraih 72,6% (Literatur, DeepSeek-AI 2025).

### Tiga bias tersembunyi GRPO dan perbaikannya

Rumus GRPO asli membagi tiap jawaban dengan panjangnya \(1/|o_i|\) dan membagi advantage dengan simpangan baku \(\text{std}(r)\):

$$J_\text{GRPO}(\theta) = \mathbb{E}\!\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Riset lanjutan menemukan tiga celah tersembunyi pada rumus ini (Literatur, CME295 Lecture 4):

1. **Bias panjang (*length bias*) dari \(1/|o_i|\)**: saat jawaban salah (\(\hat{A} < 0\)), jawaban panjang justru dihukum lebih ringan per token. Contoh hitungan (Rumus): dua jawaban sama-sama salah dengan \(\hat{A} = -1{,}0\). Jawaban salah pendek 15 token dihukum \(-1{,}0 / 15 = -0{,}0667\) per token. Jawaban salah bertele-tele 240 token hanya dihukum \(-1{,}0 / 240 = -0{,}0042\) per token, yaitu **16 kali lebih ringan**. Model jadi belajar menulis jawaban bertele-tele saat buntu.
2. **Bias kesulitan (*difficulty bias*) dari \(\text{std}(r)\)**: soal sangat mudah (7 benar, 1 salah) atau sangat sulit (1 benar, 7 salah) punya \(\text{std} \approx 0{,}33\). Angka itu lebih kecil daripada soal sedang (4 benar, 4 salah, \(\text{std} = 0{,}50\)). Akibatnya, soal ekstrem malah mendapat bobot update paling besar.
3. **Batch tanpa sinyal dan *entropy collapse***: jika semua \(G\) jawaban benar atau semua salah, maka \(\hat{A}_i = 0\) dan kerja GPU terbuang. Selain itu, batas atas clipping \((1 + 0{,}2)\) menahan kenaikan peluang kata langka yang penting untuk mencoba ide baru, sehingga variasi jawaban menyempit.

Dua varian modern menutup ketiga celah ini:

| Varian | Perubahan inti | Masalah yang ditutup |
|---|---|---|
| **Dr. GRPO** (Liu dkk. 2025) | Hapus pembagi \(1/|o_i|\) (pakai konstanta \(L_\text{max}\)) dan hapus pembagi \(\text{std}(r)\) sehingga \(\hat{A}_i = r_i - \text{mean}\) | Menghapus *length bias* dan *difficulty bias* tanpa biaya tambahan |
| **DAPO** (Yu dkk. 2025) | (1) *Clip-Higher* asimetris (\(\varepsilon_\text{low} = 0{,}2\), \(\varepsilon_\text{high} = 0{,}28\)); (2) *Dynamic Sampling* membuang soal 0% atau 100%; (3) *Token-level policy loss*; (4) *Overlong reward shaping* | Mencegah *entropy collapse*, membuang batch gradien nol, mengendalikan panjang |

!!! warning "Jebakan umum"
    Menjalankan RL murni (GRPO) pada model sangat kecil sering kalah jauh dibanding distilasi dari model guru besar. Model kecil sulit menemukan cara berpikir baru lewat coba-coba sendiri.

## 5. On-policy distillation (OPD): sinyal padat per token

Jika seluruh metode post-training dipetakan ke dalam tabel berikut, terlihat satu kombinasi yang sebelumnya belum terisi. Ada metode yang belajar dari teks tetap (*off-policy*), ada yang belajar dari jawaban sendiri (*on-policy*). Ada yang memberi koreksi di tiap token (*dense*), ada yang hanya memberi 1 nilai di akhir (*sparse*):

| Metode | Asal jawaban | Kepadatan sinyal | Kelemahan utama |
|---|---|---|---|
| SFT, DPO | Off-policy (dataset tetap) | Dense (koreksi di tiap token) | *Exposure bias*: tidak belajar dari kesalahannya sendiri |
| PPO, GRPO | On-policy (jawaban sendiri) | Sparse (1 skor di akhir) | *Credit assignment* kasar dan lambat |
| **OPD** | **On-policy (jawaban murid)** | **Dense (koreksi guru tiap token)** | Membutuhkan akses log-probabilitas model guru |

**On-Policy Distillation (OPD)** menggabungkan dua sisi terbaiknya. Murid \(\pi_\theta\) menulis jawabannya sendiri. Lalu guru \(\pi_\text{teacher}\) memeriksa jawaban itu kata demi kata.

Analogi sederhananya, guru mengoreksi tugas baris per baris, bukan hanya memberi satu nilai akhir. Koreksi jatuh tepat di token tempat murid mulai salah, bukan menghukum seluruh kalimat.

Di kode, OPD mudah dipasang di atas GRPO. Kita cukup mengganti advantage per kalimat \(\hat{A}_i\) dengan selisih keyakinan guru dan murid di setiap token:

$$A_t^\text{OPD} = \log \pi_\text{teacher}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

Jika guru jauh lebih yakin pada token \(y_t\) daripada murid, \(A_t^\text{OPD} > 0\) dan peluang token itu dinaikkan. Jika murid terlalu percaya diri pada token yang dianggap janggal oleh guru, \(A_t^\text{OPD} < 0\) dan peluangnya langsung diturunkan tepat di token itu.

<div class="viz" data-viz="rl-compare"></div>

### Forward KL vs Reverse KL

Jarak antara tebakan murid \(S = \pi_\theta\) dan guru \(T = \pi_\text{teacher}\) diukur memakai KL divergence. Arah perbandingannya tidak simetris dan mengubah perilaku murid secara drastis:

| Aspek | Forward KL: \(D_\text{KL}(T \parallel S)\) | Reverse KL: \(D_\text{KL}(S \parallel T)\) (dipakai OPD) |
|---|---|---|
| Sifat geometris | *Mode-covering* (mencoba mencakup semua puncak guru) | *Mode-seeking* (mengunci satu puncak valid milik guru) |
| Hukuman terbesar saat | \(T\) tinggi tapi \(S \approx 0\) (murid melewatkan variasi guru) | \(S\) tinggi tapi \(T \approx 0\) (murid mengarang di luar guru) |
| Dampak pada murid kecil | Menyebar rata di tengah, rawan jawaban kabur | Tajam dan akurat di satu cara menjawab yang disetujui guru |
| Sumber sampel | Dari guru (*off-policy*, seperti SFT) | Dari murid (*on-policy*, cocok untuk OPD) |

Contoh hitungan (Rumus): misalkan murid mengarang satu token dengan peluang \(S = 0{,}40\), padahal menurut guru nyaris mustahil (\(T = 0{,}01\)). Sumbangan **Reverse KL** adalah \(0{,}40 \cdot \ln(0{,}40 / 0{,}01) = 0{,}40 \times 3{,}69 = +1{,}48\), penalti yang besar.

Sebaliknya, sumbangan **Forward KL** untuk kesalahan yang persis sama hanya \(0{,}01 \times (-3{,}69) = -0{,}037\). Itulah alasan Reverse KL jauh lebih ampuh menekan halusinasi pada model kecil.

## 6. Varian modern: OPSD dan MOPD

OPD biasa mengandaikan kita punya satu guru yang lebih pintar di semua bidang. Dua varian baru menjawab dua situasi nyata yang lebih rumit:

```mermaid
flowchart LR
  subgraph OPSD["OPSD: Guru = diri sendiri + kunci c*"]
    M1["Murid π_θ(y | x)<br>tanpa kunci"] --> Y1["Rollout y"]
    Y1 --> G1["Guru π_θ(y | x, c*)<br>dengan kunci solusi"]
    G1 -- "koreksi Reverse KL per token" --> M1
  end
  subgraph MOPD["MOPD: Banyak guru spesialis"]
    T1["Guru Math"] --> S["1 Murid Serbaguna"]
    T2["Guru Coding"] --> S
    T3["Guru Gaya & Aman"] --> S
  end
```

1. **OPSD (On-Policy Self-Distillation)**: dipakai ketika model yang dilatih sudah yang paling kuat, atau aturan lisensi melarang memakai guru dari luar. Satu model yang sama menjalankan dua peran. Sisi murid \(\pi_\theta(y \mid x)\) hanya melihat soal \(x\) dan menulis jawaban \(y\). Sisi guru \(\pi_\theta(y \mid x, c^*)\) memakai bobot yang persis sama, tetapi diberi konteks kunci \(c^*\) (seperti kunci solusi atau log *unit test*). Karena melihat kunci, sisi guru tahu persis di token mana murid mulai melenceng lalu mengirim koreksi Reverse KL. Model belajar mengubah kemampuan "paham kalau melihat kunci" menjadi "bisa menjawab tanpa kunci".
2. **MOPD (Multi-Teacher On-Policy Distillation)**: melatih banyak keahlian sekaligus dalam satu loop RL sering membuat reward saling tarik-menarik. Di MOPD, tiap guru spesialis (matematika, coding, keamanan) dilatih terpisah dengan RL sampai matang. Lalu semua guru itu mengawasi satu model murid serbaguna lewat OPD. Hasilnya, satu model menguasai banyak bidang tanpa melupakan ilmu lamanya (*catastrophic forgetting*).

## Ringkasan

| Metode | Ide utama | Kelebihan | Batasan |
|---|---|---|---|
| REINFORCE + baseline | Log-derivative trick + \((R - b)\) | Pondasi sederhana, tak-bias | Varians tinggi, rawan lompatan \(\rho\) |
| PPO | Value Model + clipping \(\varepsilon\) + penalti KL | Stabil untuk RLHF skala besar | Berat, memuat 4 model di VRAM |
| DPO | Reward implisit dari solusi tertutup RLHF | Satu tahap supervised, ringan | Off-policy, sensitif pada \(\beta\) |
| GRPO / Dr. GRPO / DAPO | Advantage relatif grup \(G\) + perbaikan bias | Hemat VRAM ±50%, kuat di RLVR | Sinyal masih *sparse* per jawaban |
| OPD / OPSD / MOPD | Rollout murid + koreksi Reverse KL per token | On-policy sekaligus sinyal *dense* | Butuh guru (atau kunci \(c^*\) di OPSD) |

## Soal latihan

??? question "1. Pada PPO dengan ε = 0,2, sebuah token bagus (A = +1) memiliki rasio ρ = 1,40. Berapa nilai objektif setelah clipping, dan apakah token ini masih memberi gradien?"
    Nilai \(\rho A = 1{,}40\) dan \(\text{clip}(1{,}40; 0{,}8; 1{,}2) \cdot A = 1{,}20\). Operator \(\min\) memilih 1,20 yang bernilai tetap, sehingga turunannya 0 dan update berhenti (Rumus).

??? question "2. Kenapa GRPO tidak membutuhkan Value Model seperti PPO?"
    Karena GRPO menulis \(G\) jawaban untuk satu soal yang sama, lalu memakai rata-rata skor kelompok itu sebagai patokan (baseline) pengganti Value Model.

??? question "3. Dua jawaban salah (Â = −1) di GRPO asli masing-masing sepanjang 20 token dan 200 token. Berapa perbandingan penalti per token keduanya?"
    Jawaban 20 token dikenai penalti \(-1/20 = -0{,}05\) per token. Jawaban 200 token dikenai penalti \(-1/200 = -0{,}005\) per token, yaitu 10 kali lebih ringan. Inilah *length bias* yang dihapus Dr. GRPO (Rumus).

??? question "4. Kenapa OPD memilih Reverse KL dibanding Forward KL untuk melatih model murid yang lebih kecil?"
    Reverse KL bersifat *mode-seeking*. Ia menghukum keras saat murid memberi peluang tinggi pada token yang dianggap mustahil oleh guru, sehingga menekan halusinasi pada model kecil.

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 4: Reinforcement Learning with LLMs.
- Williams (1992). [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696) (REINFORCE). Machine Learning.
- Schulman dkk. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Rafailov dkk. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- Shao dkk. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO).
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).
- Liu dkk. (2025). [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Dr. GRPO).
- Yu dkk. (2025). [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476).
- Agarwal dkk. (2024). [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649).
