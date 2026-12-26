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

Melanjutkan halaman [Training bertahap](training.md) di mana SFT hanya meniru contoh, Bagian 1 memetakan bagaimana RL melatih LLM lewat umpan balik terukur. **Reinforcement learning (RL) untuk LLM** adalah metode latihan di mana model menulis jawabannya sendiri, menerima skor (**reward**), lalu memperkuat pola jawaban yang bernilai tinggi. Berbeda dari SFT yang hanya menyalin kunci jawaban, RL melatih model memperbaiki caranya lewat percobaan nyata.

Begini alur satu putaran RL pada satu soal matematika:

1. Model menerima soal masukan \(x\) (disebut *state*).
2. Model menulis urutan kata jawaban \(y\) satu per satu (disebut *action* atau *rollout*).
3. Pengecek memberi satu nilai akhir \(R(x, y)\), misalnya 1 jika benar dan 0 jika salah.
4. Bobot model (*policy* \(\pi_\theta\)) diperbarui agar jawaban bernilai tinggi makin sering dipilih dan jawaban bernilai rendah ditekan.

Di RL klasik, sebuah agen (*agent*) mengamati keadaan (*state* \(s_t\)), mengambil tindakan (*action* \(a_t\)) sesuai aturannya (*policy* \(\pi_\theta\)), lalu menerima nilai \(r_t\). Pada LLM, pemetaan ini berlaku di dua tingkat:

| Konsep RL klasik | Level token | Level jawaban utuh (umum di LLM) |
|---|---|---|
| Policy (\(\pi_\theta\)) | LLM yang memilih 1 token berikutnya | LLM yang menulis seluruh jawaban \(y\) |
| State (\(s_t\)) | Prompt \(x\) + token yang sudah ditulis \(y_{<t}\) | Prompt masukan \(x\) saja |
| Action (\(a_t\)) | Memilih 1 token \(y_t\) dari kamus | Seluruh urutan token jawaban \(y = (y_1, \dots, y_T)\) |
| Reward (\(r\)) | Skor tiap token (sangat sulit dibuat) | Satu angka skor \(R(x, y)\) di akhir jawaban (*sparse*) |

Masalahnya, nilai biasanya baru keluar di akhir jawaban (*outcome reward*). Akibatnya muncul masalah **credit assignment**, yaitu sulit menentukan kata mana yang sebenarnya salah. Bayangkan jawaban 500 token gagal karena satu salah hitung di token ke-312. Nilai akhir 0 akan menghukum seluruh 500 token secara merata.

### Tiga cara merancang reward

**Desain reward** menentukan bagaimana jawaban model dinilai secara otomatis. Pilihan sumber reward memengaruhi biaya, objektivitas, dan risiko diakali model (*reward hacking*).

1. **Reward Model (RM):** model penilai terpisah yang dilatih dari data pilihan manusia ([Training bertahap](training.md)). Cocok untuk mutu subjektif seperti gaya bahasa dan keamanan, tetapi mahal dilatih dan rawan diakali.
2. **Verifiable Reward (RLVR):** pengecek otomatis berbasis aturan, seperti mencocokkan angka akhir matematika, menjalankan *unit test* kode, atau memvalidasi format JSON. Murah, objektif, dan menjadi tulang punggung model reasoning seperti DeepSeek-R1 (Literatur).
3. **LLM-as-a-Judge:** LLM lain yang lebih kuat menilai jawaban memakai rubrik. Luwes untuk soal terbuka, tetapi bias juri bisa ikut terbawa (dibahas lebih lanjut di [Evaluasi LLM dan agent](evaluasi.md)).

## 2. Policy gradient, REINFORCE, importance sampling, dan baseline

Bagian 1 menjelaskan peran reward, tetapi reward diskret tidak bisa langsung masuk backpropagation biasa. Bagian 2 memecahkan hambatan tersebut lewat policy gradient, REINFORCE, importance sampling, dan baseline. **Policy gradient** adalah keluarga metode yang mengubah skor reward menjadi arah pembaruan bobot LLM. Targetnya sederhana: memaksimalkan rata-rata nilai dari semua jawaban yang mungkin ditulis model.

$$J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[R(x, y)\right] = \sum_y \pi_\theta(y \mid x) \cdot R(x, y)$$

Catatan simbol: \(J(\theta)\) adalah skor yang **dimaksimalkan**, sedangkan loss \(L(\theta) = -J(\theta)\) diminimalkan. Banyak paper menulis skor PPO dengan huruf \(L^\text{CLIP}\) padahal tetap dimaksimalkan.

### Log-derivative trick dan REINFORCE

**REINFORCE** adalah algoritma policy gradient paling dasar yang memanfaatkan sampel jawaban (*rollout*) untuk menaksir arah pembaruan bobot. Cara ini memecahkan dua hambatan: jumlah semua kemungkinan kalimat terlalu besar untuk dijumlahkan, dan reward diskret (lulus atau gagal *unit test*) tidak memiliki turunan.

Begini cara kerja REINFORCE dalam 3 langkah:

1. Minta model menulis \(N\) contoh jawaban untuk soal yang sama.
2. Beri nilai \(R(x, y^{(i)})\) pada tiap jawaban.
3. Hitung gradien \(\nabla_\theta\) (arah dan besar koreksi bobot \(\theta\)) dari log-peluang tiap token persis seperti di SFT, lalu kalikan dengan nilai \(R\) jawaban tersebut memakai identitas **log-derivative trick** (\(\nabla_\theta \pi_\theta = \pi_\theta \cdot \nabla_\theta \log \pi_\theta\)).

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ R(x, y^{(i)}) \sum_{t=1}^{|y^{(i)}|} \nabla_\theta \log \pi_\theta\!\left(y_t^{(i)} \mid x, y_{<t}^{(i)}\right) \right]$$

### Importance sampling: mendaur ulang rollout yang mahal

**Importance sampling** adalah teknik koreksi bobot yang memungkinkan satu batch jawaban lama dipakai ulang untuk beberapa kali pembaruan bobot. Tujuannya menghemat waktu, karena menulis jawaban token demi token memakan 70–85% waktu training RL (Literatur, CME295 Lecture 4).

Begini langkah kerjanya:

1. Kumpulkan satu batch jawaban memakai versi model sebelum diperbarui (\(\pi_\text{old}\)).
2. Lakukan pembaruan bobot pertama sehingga model berubah menjadi \(\pi_\theta\).
3. Sebelum memakai ulang batch jawaban tadi, hitung rasio peluang \(\rho = \frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)}\) untuk mengoreksi pergeseran distribusi.
4. Kalikan tiap sampel \(f(y)\) (nilai atau gradien yang ingin dirata-ratakan) dengan \(\rho\) agar rata-ratanya tetap sah untuk model terbaru \(\pi_\theta\).

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_\text{old}}\!\left[\frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)} f(y)\right] = \mathbb{E}_{y \sim \pi_\text{old}}[\rho \cdot f(y)]$$

### Tiga kelemahan REINFORCE dan kekuatan baseline

**Baseline** adalah nilai patokan rata-rata \(b(x)\) yang dikurangkan dari reward \(R\) agar gradien tidak bergejolak liar. Tanpa baseline, REINFORCE polos jarang dipakai karena tiga masalah: varians gradien sangat tinggi, satu skor disebar rata ke semua token, dan rasio \(\rho\) bisa melonjak ekstrem saat model bergeser jauh.

Begini cara baseline memisahkan jawaban bagus dan kurang bagus (Rumus):

1. Misalkan untuk satu soal, jawaban A mendapat nilai 101 dan jawaban B mendapat 100.
2. Tanpa baseline, A didorong naik dengan bobot +101 dan B juga didorong naik dengan bobot +100, sehingga selisih keduanya tenggelam.
3. Sekarang kurangkan keduanya dengan patokan rata-rata \(b = 100{,}5\): jawaban A mendapat +0,5 (dinaikkan), sedangkan jawaban B mendapat −0,5 (diturunkan). Arah belajar langsung terpisah bersih tanpa membuat gradien bias.

## 3. PPO dan koneksi matematis ke DPO

REINFORCE di Bagian 2 masih rawan guncangan gradien dan lonjakan pembaruan bobot. Bagian 3 memperbaiki masalah stabilitas tersebut dengan PPO, lalu menunjukkan bagaimana DPO menyederhanakannya secara aljabar. **PPO (Proximal Policy Optimization)** adalah algoritma RL yang menjaga latihan tetap stabil lewat empat komponen: advantage per token, rasio importance sampling, pemotong rasio (*clipping*), dan penalti KL.

### Value model dan Advantage per token

**Value Model (Critic)** \(V_\phi(s_t)\) adalah jaringan tambahan yang menebak berapa perkiraan nilai akhir dari potongan teks sampai token ke-\(t\). Selisih hasil nyata terhadap tebakan ini disebut **advantage** per token, sehingga pujian atau koreksi jatuh tepat pada token yang mengubah keadaan.

Begini cara kerjanya dalam 3 langkah:

1. Sebelum token ke-\(t\) dipilih, Value Model memprediksi peluang berhasil dari teks sejauh ini, misalnya 0,60.
2. Model memilih token \(a_t\) yang tepat, sehingga perkiraan peluang berhasil sesudah memilih token itu, yaitu \(Q(s_t, a_t)\), melonjak menjadi 0,85.
3. Advantage token \(a_t\) adalah selisihnya, yaitu \(0{,}85 - 0{,}60 = +0{,}25\) (di praktik dihitung lewat *Generalized Advantage Estimation* atau GAE). Jika \(A_t < 0\), token tersebut justru memperburuk keadaan.

$$A_t = Q(s_t, a_t) - V(s_t)$$

### Ratio clipping: rem darurat PPO

**Ratio clipping** membatasi seberapa jauh peluang token boleh berubah dalam satu pembaruan bobot. Tujuannya mencegah satu batch ekstrem merusak bobot bahasa yang sudah dilatih mahal.

Begini cara kerjanya pada batas \(\varepsilon = 0{,}2\) (rentang aman 0,8 sampai 1,2):

1. Hitung rasio peluang baru dibanding lama: \(\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}\).
2. Potong rasio tersebut agar tidak keluar dari rentang \([1 - \varepsilon, 1 + \varepsilon]\).
3. Ambil nilai yang lebih kecil (\(\min\)) antara versi asli \(\rho_t A_t\) dan versi yang dipotong. Jika model sudah melangkah melewati batas, nilainya menjadi datar sehingga gradiennya 0 dan pembaruan berhenti otomatis.

$$J_\text{PPO}(\theta) = \mathbb{E}\!\left[ \min\!\left(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Berikut 3 kasus pada \(\varepsilon = 0{,}2\) (Rumus):

| Kasus | Advantage \(A\) | Rasio \(\rho\) | \(\rho A\) | \(\text{clip}(\rho) A\) | \(\min\) | Efek gradien |
|---|---|---|---|---|---|---|
| 1. Token bagus, sudah naik jauh | +1 | 1,50 | +1,50 | +1,20 | +1,20 | Gradien = 0, update berhenti sebelum melampaui batas |
| 2. Token buruk, sudah turun jauh | −1 | 0,50 | −0,50 | −0,80 | −0,80 | Gradien = 0, penurunan dihentikan |
| 3. Token bagus, tetapi melorot | +1 | 0,60 | +0,60 | +0,80 | +0,60 | Gradien tetap aktif mendorong \(\rho\) naik kembali |

Selain rem antar-langkah tadi, PPO memasang penalti KL terhadap model SFT awal (\(\pi_\text{ref}\)) sebagai jangkar jangka panjang. Kekurangannya ada di memori: PPO penuh harus memuat **4 model besar** di GPU sekaligus (Policy \(\pi_\theta\) dan Value \(V_\phi\) yang dilatih, ditambah Reference \(\pi_\text{ref}\) dan Reward Model yang dibekukan).

### Koneksi PPO ke DPO

Rumus **DPO** di [Training bertahap](training.md) sebenarnya diturunkan langsung secara aljabar dari objektif RLHF tanpa perlu loop RL. Begini jembatan 3 langkahnya:

1. Objektif RLHF dengan penalti KL memiliki solusi optimal bentuk tertutup (*closed-form*), dengan \(Z(x)\) sebagai faktor penormal agar total peluang seluruh kemungkinan jawaban sama dengan 1:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_\text{ref}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

2. Balik persamaan itu untuk menulis reward sebagai fungsi dari peluang model: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta \log Z(x)\).
3. Masukkan ke selisih Bradley-Terry \(r(x, y_w) - r(x, y_l)\). Bagian \(\beta \log Z(x)\) yang sulit dihitung saling menghapus karena kedua jawaban memakai soal \(x\) yang sama, menyisakan rumus DPO.

Di DPO, angka \(\beta\) harus dipilih hati-hati. Misalkan selisih log-rasio \(\Delta = +0{,}5\); besar pembaruan bobot DPO sebanding dengan \(w = 1 - \sigma(\beta \Delta)\), dengan \(\sigma\) sebagai fungsi *sigmoid* (Rumus). Jika \(\beta = 0{,}5\), maka \(\sigma(0{,}25) = 0{,}56\) dan \(w = 0{,}44\) (model aktif belajar). Jika \(\beta = 10\), maka \(\sigma(5{,}0) = 0{,}993\) dan \(w = 0{,}007\) (belajar hampir berhenti). Di praktik, \(\beta\) dijaga kecil sekitar 0,05 sampai 0,5.

## 4. GRPO, Dr. GRPO, dan DAPO

PPO di Bagian 3 stabil, tetapi harus memuat 4 model besar di memori GPU sekaligus. Bagian 4 memperbaiki beban memori tersebut lewat GRPO, lalu menutup tiga bias tersembunyinya lewat Dr. GRPO dan DAPO. **GRPO (Group Relative Policy Optimization)** adalah algoritma RL dari DeepSeekMath dan DeepSeek-R1 yang membuang Value Model sepenuhnya. Dengan mengganti Value Model memakai perbandingan antar jawaban dalam satu kelompok, GRPO memangkas kebutuhan memori GPU sekitar 50% dibanding PPO penuh (Perkiraan).

Ambil contoh satu soal sederhana: *"12 × 13 = ?"* dengan ukuran kelompok \(G = 4\) jawaban (Rumus):

1. Model menulis 4 percobaan jawaban secara mandiri: jawaban 1 dan 3 benar (skor 1), jawaban 2 dan 4 salah (skor 0).
2. Hitung rata-rata skor kelompok: \((1 + 0 + 1 + 0) / 4 = 0{,}5\), dengan simpangan baku 0,5.
3. Hitung advantage relatif tiap jawaban: jawaban benar mendapat \((1 - 0{,}5) / 0{,}5 = +1\), sedangkan jawaban salah mendapat \((0 - 0{,}5) / 0{,}5 = -1\).
4. Seluruh token di jawaban 1 dan 3 didorong naik (+1), sedangkan seluruh token di jawaban 2 dan 4 ditekan (−1), tanpa perlu melatih Value Model.

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \delta}$$

dengan \(\delta\) sebagai angka sangat kecil di penyebut untuk mencegah pembagian dengan nol.

| Aspek | PPO (RLHF klasik) | GRPO (DeepSeek-R1) |
|---|---|---|
| Model yang dilatih | 2 model besar: Policy + Value | 1 model besar saja: Policy |
| Sumber reward | Umumnya Reward Model di GPU | Sering verifiable reward otomatis |
| Cara hitung Advantage | Per token lewat Value Model + GAE | Per jawaban lewat z-score dalam grup \(G\) |
| Beban memori GPU (VRAM) | Sangat tinggi (±4× bobot model) | Hemat ±50% (±2× bobot model) |

Paper DeepSeek-R1 membuktikan kekuatan GRPO murni (*DeepSeek-R1-Zero*, tanpa SFT awal). Akurasi AIME 2024 (pass@1) naik dari 15,6% ke 77,9%, dan mencapai 86,7% dengan suara terbanyak dari 16 jawaban. Namun untuk model kecil, paper yang sama menunjukkan distilasi dari model guru besar jauh lebih ampuh: versi distilasi 1,5B meraih 28,9% di AIME 2024, mengalahkan GPT-4o (9,3%) dan Claude-3.5-Sonnet (16,0%), sementara versi 7B meraih 55,5% dan 32B meraih 72,6% (Literatur, DeepSeek-AI 2025).

### Tiga bias tersembunyi GRPO dan perbaikannya

Rumus GRPO asli membagi tiap jawaban dengan panjangnya \(1/|o_i|\) dan membagi advantage dengan simpangan baku \(\text{std}(r)\). Riset lanjutan menemukan tiga celah matematis yang diperbaiki oleh **Dr. GRPO** dan **DAPO** (Literatur, CME295 Lecture 4):

$$J_\text{GRPO}(\theta) = \mathbb{E}\!\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

1. **Bias panjang (*length bias*) dari \(1/|o_i|\):** pada jawaban salah (\(\hat{A} = -1{,}0\)), jawaban salah pendek 15 token dikenai penalti \(-1{,}0 / 15 = -0{,}0667\) per token. Jawaban salah bertele-tele 240 token hanya dikenai \(-1{,}0 / 240 = -0{,}0042\) per token, yaitu **16 kali lebih ringan** (Rumus). Model jadi belajar menulis bertele-tele saat buntu.
2. **Bias kesulitan (*difficulty bias*) dari \(\text{std}(r)\):** soal sangat mudah (7 benar, 1 salah) atau sangat sulit (1 benar, 7 salah) punya \(\text{std} \approx 0{,}33\), lebih kecil daripada soal sedang (4 benar, 4 salah, \(\text{std} = 0{,}50\)). Akibatnya soal ekstrem mendapat bobot update paling besar.
3. **Batch tanpa sinyal dan *entropy collapse*:** jika semua \(G\) jawaban benar atau semua salah, \(\hat{A}_i = 0\) dan kerja GPU terbuang. Selain itu, batas atas clipping \((1 + 0{,}2)\) menahan kenaikan peluang kata langka yang penting untuk mencoba ide baru, sehingga variasi jawaban menyempit.

| Varian | Perubahan inti | Masalah yang ditutup |
|---|---|---|
| **Dr. GRPO** (Liu dkk. 2025) | Hapus pembagi \(1/|o_i|\) (pakai konstanta \(L_\text{max}\)) dan hapus pembagi \(\text{std}(r)\) sehingga \(\hat{A}_i = r_i - \text{mean}\) | Menghapus *length bias* dan *difficulty bias* tanpa biaya tambahan |
| **DAPO** (Yu dkk. 2025) | (1) *Clip-Higher* asimetris (\(\varepsilon_\text{low} = 0{,}2\), \(\varepsilon_\text{high} = 0{,}28\)); (2) *Dynamic Sampling* membuang soal 0% atau 100%; (3) *Token-level policy loss*; (4) *Overlong reward shaping* | Mencegah *entropy collapse*, membuang batch gradien nol, mengendalikan panjang |

!!! warning "Jebakan umum"
    Menjalankan RL murni (GRPO) pada model sangat kecil sering kalah jauh dibanding distilasi dari model guru besar. Model kecil sulit menemukan cara berpikir baru lewat coba-coba sendiri.

## 5. On-policy distillation (OPD): sinyal padat per token

GRPO di Bagian 4 hemat memori, tetapi masih hanya memberi satu skor akhir untuk ratusan token. Bagian 5 memperbaiki masalah sinyal jarang tersebut dengan On-Policy Distillation. **On-Policy Distillation (OPD)** adalah metode di mana model murid menulis jawabannya sendiri (*on-policy*), lalu model guru menilai peluang setiap token di jawaban tersebut (*dense signal*). Tujuannya menggabungkan kelebihan RL (belajar dari kesalahan sendiri) dan kelebihan SFT (koreksi tepat di tiap token).

Begini cara kerja OPD pada jawaban 4 kata di mana murid salah di kata ke-3:

1. Murid \(\pi_\theta\) menulis jawabannya sendiri dari awal sampai selesai.
2. Jawaban tersebut dikirim ke model guru \(\pi_\text{teacher}\) dalam satu langkah paralel.
3. Guru menilai peluang tiap kata: kata ke-1, ke-2, dan ke-4 wajar, tetapi kata ke-3 dianggap sangat keliru oleh guru.
4. Hanya kata ke-3 yang menerima penalti besar, sedangkan kata yang benar tidak ikut dihukum. Analogi sederhananya, guru mengoreksi tugas baris per baris, bukan hanya memberi satu nilai akhir.

Jika seluruh metode post-training dipetakan ke dalam tabel berikut, terlihat satu kombinasi yang sebelumnya belum terisi:

| Metode | Asal jawaban | Kepadatan sinyal | Kelemahan utama |
|---|---|---|---|
| SFT, DPO | Off-policy (dataset tetap) | Dense (koreksi di tiap token) | *Exposure bias*: tidak belajar dari kesalahannya sendiri |
| PPO, GRPO | On-policy (jawaban sendiri) | Sparse (1 skor di akhir) | *Credit assignment* kasar dan lambat |
| **OPD** | **On-policy (jawaban murid)** | **Dense (koreksi guru tiap token)** | Membutuhkan akses log-probabilitas model guru |

Di kode, OPD mudah dipasang di atas GRPO: cukup ganti advantage per kalimat \(\hat{A}_i\) dengan selisih log-peluang guru dan murid di setiap token:

$$A_t^\text{OPD} = \log \pi_\text{teacher}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

Jika guru jauh lebih yakin pada token \(y_t\) daripada murid, \(A_t^\text{OPD} > 0\) dan peluang token itu dinaikkan. Jika murid terlalu percaya diri pada token yang ditolak guru, \(A_t^\text{OPD} < 0\) dan peluangnya langsung diturunkan tepat di token itu.

<div class="viz" data-viz="rl-compare"></div>

### Forward KL vs Reverse KL

**KL divergence** mengukur seberapa berbeda distribusi peluang murid \(S = \pi_\theta\) dari guru \(T = \pi_\text{teacher}\). Arah perbandingannya tidak simetris, sehingga pilihan antara **Forward KL** dan **Reverse KL** menentukan apakah model kecil menjadi tajam atau justru sering mengarang.

Bandingkan keduanya pada satu token halusinasi (Rumus):

1. Misalkan murid memberi peluang tinggi \(S = 0{,}40\) pada satu token yang menurut guru nyaris mustahil (\(T = 0{,}01\)).
2. Hitung **Reverse KL**: \(0{,}40 \cdot \ln(0{,}40 / 0{,}01) = 0{,}40 \times 3{,}69 = +1{,}48\), penalti yang besar sehingga murid cepat menghentikan halusinasi.
3. Hitung **Forward KL** pada kesalahan yang sama: \(0{,}01 \times (-3{,}69) = -0{,}037\), nyaris tidak menghukum kesalahan mengarang tersebut.

| Aspek | Forward KL: \(D_\text{KL}(T \parallel S)\) | Reverse KL: \(D_\text{KL}(S \parallel T)\) (dipakai OPD) |
|---|---|---|
| Sifat geometris | *Mode-covering* (mencoba mencakup semua puncak guru) | *Mode-seeking* (mengunci satu puncak valid milik guru) |
| Hukuman terbesar saat | \(T\) tinggi tapi \(S \approx 0\) (murid melewatkan variasi guru) | \(S\) tinggi tapi \(T \approx 0\) (murid mengarang di luar guru) |
| Dampak pada murid kecil | Menyebar rata di tengah, rawan jawaban kabur | Tajam dan akurat di satu cara menjawab yang disetujui guru |
| Sumber sampel | Dari guru (*off-policy*, seperti SFT) | Dari murid (*on-policy*, cocok untuk OPD) |

## 6. Varian modern: OPSD dan MOPD

OPD di Bagian 5 mengandalkan satu guru eksternal yang lebih pintar di semua bidang. Bagian 6 melanjutkan ke dua varian modern saat guru eksternal tidak tersedia (**OPSD**) atau saat keahlian terpecah di beberapa model spesialis (**MOPD**).

1. **OPSD (On-Policy Self-Distillation):** satu model yang sama memainkan dua peran sekaligus. Langkahnya: (a) sisi murid \(\pi_\theta(y \mid x)\) hanya menerima soal \(x\) tanpa kunci lalu menulis jawaban \(y\); (b) sisi guru \(\pi_\theta(y \mid x, c^*)\) memakai bobot yang persis sama tetapi diberi konteks kunci \(c^*\) (kunci solusi atau log *unit test*); (c) sisi guru mendeteksi token yang mulai melenceng lalu mengirim koreksi Reverse KL ke sisi murid. Model belajar mengubah kemampuan "paham saat melihat kunci" menjadi "mampu menjawab tanpa kunci".
2. **MOPD (Multi-Teacher On-Policy Distillation):** melatih banyak keahlian sekaligus dalam satu loop RL sering membuat reward saling tarik-menarik. Langkahnya: (a) latih tiap guru spesialis (matematika, coding, keamanan) terpisah dengan RL sampai puncak; (b) gunakan seluruh guru spesialis tersebut untuk mengawasi satu model murid serbaguna lewat OPD sesuai topik soalnya. Satu model menguasai banyak bidang tanpa melupakan ilmu lamanya (*catastrophic forgetting*).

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
