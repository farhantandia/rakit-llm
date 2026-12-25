# Reinforcement learning untuk LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 4 (Reinforcement Learning with LLMs), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Di halaman [Training bertahap](training.md), SFT mengajari model meniru contoh jawaban manusia. Tetapi meniru saja tidak cukup untuk melatih penalaran mandiri atau menekan jawaban buruk. Halaman ini membedah cara **reinforcement learning (RL)** bekerja pada LLM: dari trik dasar REINFORCE, pagar pengaman PPO, efisiensi GRPO beserta perbaikannya (Dr. GRPO dan DAPO), hingga *on-policy distillation* (OPD, OPSD, dan MOPD).

| Bagian | Pertanyaan |
|---|---|
| 1. RL di LLM & reward | Bagaimana konsep RL klasik dipetakan ke LLM, dan bagaimana merancang reward? |
| 2. REINFORCE & baseline | Dari mana rumus gradien RL, importance sampling, dan baseline berasal? |
| 3. PPO & koneksi ke DPO | Bagaimana PPO menstabilkan RL, dan bagaimana DPO menyederhanakannya? |
| 4. GRPO, Dr. GRPO & DAPO | Bagaimana membuang value model dan memperbaiki bias tersembunyi GRPO? |
| 5. On-policy distillation | Bagaimana menggabungkan jawaban sendiri dengan koreksi padat per token? |
| 6. Varian OPSD & MOPD | Bagaimana distilasi tanpa guru lebih besar atau dengan banyak guru spesialis? |

## 1. Memetakan RL ke LLM dan merancang reward

SFT adalah *imitation learning*: model menyalin jawaban contoh tanpa pernah mencoba sendiri. RL mengubah pola itu menjadi belajar lewat coba-coba yang terukur. Model menulis jawabannya sendiri, menerima skor (**reward**), lalu menaikkan peluang pola yang skornya di atas rata-rata dan menurunkan pola yang di bawah rata-rata.

Dalam RL klasik, seorang agent berada pada keadaan (*state*) \(s_t\), mengambil aksi (*action*) \(a_t\) mengikuti kebijakannya (*policy*) \(\pi_\theta\), lalu mendapat reward \(r_t\). Pada LLM, pemetaannya bisa dilihat di dua tingkat:

| Konsep RL klasik | Level token | Level jawaban utuh (umum di LLM) |
|---|---|---|
| Policy (\(\pi_\theta\)) | LLM yang memilih 1 token berikutnya | LLM yang membangkitkan seluruh jawaban \(y\) |
| State (\(s_t\)) | Prompt \(x\) + token yang sudah ditulis \(y_{<t}\) | Prompt masukan \(x\) saja |
| Action (\(a_t\)) | Memilih 1 token \(y_t\) dari kamus | Seluruh urutan token jawaban \(y = (y_1, \dots, y_T)\) |
| Reward (\(r\)) | Skor tiap token (sangat sulit dibuat) | Satu angka skor \(R(x, y)\) di akhir jawaban (*sparse*) |

Karena reward biasanya baru muncul di akhir jawaban (*outcome reward*), muncul masalah **credit assignment**. Bayangkan jawaban sepanjang 500 token salah hanya karena satu salah hitung di token ke-312. Skor akhir 0 menghukum seluruh 500 token secara merata.

### Tiga cara merancang reward

1. **Reward Model (RM)**: jaringan terpisah yang dilatih dari data preferensi manusia ([Training bertahap](training.md)). Cocok untuk mutu subjektif seperti gaya bahasa dan keamanan, tetapi mahal dilatih dan rawan diakali (*reward hacking*).
2. **Verifiable Reward (RLVR)**: pengecek otomatis berbasis aturan, misalnya mencocokkan angka akhir matematika, menjalankan *unit test* kode, atau memvalidasi skema JSON. Murah, objektif, dan menjadi tulang punggung model reasoning modern seperti DeepSeek-R1 (Literatur).
3. **LLM-as-a-Judge**: LLM lain yang kuat menilai jawaban memakai rubrik. Fleksibel untuk tugas terbuka, tetapi bias juri ikut terbawa (dibahas lebih lanjut di [Evaluasi LLM dan agent](evaluasi.md)).

## 2. Policy gradient, REINFORCE, importance sampling, dan baseline

Di RL, yang ingin dimaksimalkan adalah rata-rata (ekspektasi) reward dari jawaban yang dihasilkan model sendiri:

$$J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[R(x, y)\right] = \sum_y \pi_\theta(y \mid x) \cdot R(x, y)$$

Catatan notasi: \(J(\theta)\) adalah objektif yang **dimaksimalkan**, sedangkan loss \(L(\theta) = -J(\theta)\) diminimalkan. Banyak paper menulis objektif PPO dengan simbol \(L^\text{CLIP}\) padahal tetap dimaksimalkan.

### Log-derivative trick dan REINFORCE

Kita tidak bisa langsung menjalankan backprop pada \(J(\theta)\) karena dua alasan: jumlah seluruh kemungkinan jawaban terlalu besar untuk dijumlahkan, dan fungsi reward \(R(x, y)\) (misalnya hasil *unit test*) bersifat diskret sehingga tidak punya turunan terhadap \(\theta\).

Solusinya adalah identitas kalkulus **log-derivative trick**, \(\nabla_\theta \pi_\theta = \pi_\theta \cdot \nabla_\theta \log \pi_\theta\). Dengan memakainya, turunan objektif berubah menjadi ekspektasi yang cukup ditaksir dari \(N\) sampel jawaban (*rollout*):

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ R(x, y^{(i)}) \sum_{t=1}^{|y^{(i)}|} \nabla_\theta \log \pi_\theta\!\left(y_t^{(i)} \mid x, y_{<t}^{(i)}\right) \right]$$

Rumus ini adalah algoritma **REINFORCE**. Bentuknya persis seperti gradien SFT (\(\nabla_\theta \log \pi_\theta\)), hanya saja setiap jawaban dibobot dengan reward-nya \(R\).

### Importance sampling: mendaur ulang rollout yang mahal

Membuat jawaban (*rollout*) harus berjalan berurutan token demi token. Tahap ini memakan 70–85% waktu training RL (Literatur, CME295 L4). Sebaliknya, menghitung gradien pada jawaban yang sudah jadi berjalan paralel penuh di GPU. Masalahnya, begitu bobot \(\theta\) diperbarui sekali saja, data rollout tadi berasal dari model lama \(\pi_\text{old}\), bukan \(\pi_\theta\) terbaru.

**Importance sampling** mengoreksi selisih distribusi ini dengan rasio peluang \(\rho = \frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)}\):

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_\text{old}}\!\left[\frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)} f(y)\right] = \mathbb{E}_{y \sim \pi_\text{old}}[\rho \cdot f(y)]$$

Dengan begitu, satu batch rollout mahal bisa dipakai untuk beberapa kali update bobot.

### Tiga kelemahan REINFORCE dan kekuatan baseline

REINFORCE mentah jarang dipakai langsung karena tiga hal: (1) varians gradien sangat tinggi, (2) *credit assignment* kasar (semua token di satu jawaban berbagi satu skor), dan (3) jika \(\pi_\theta\) bergeser terlalu jauh dari \(\pi_\text{old}\), rasio \(\rho\) bisa melonjak ekstrem dan merusak bobot model.

Perbaikan pertama adalah mengurangi reward dengan **baseline** \(b(x)\) yang tidak bergantung pada jawaban \(y\), sehingga \(R\) diganti \((R - b)\). Secara matematis arah rata-rata gradien tetap tak-bias, tetapi variansnya turun tajam.

Contoh hitungan (Rumus): untuk satu soal, jawaban A mendapat reward 101 dan jawaban B mendapat 100. Tanpa baseline, peluang A dinaikkan dengan bobot +101 dan peluang B juga dinaikkan dengan bobot +100, sehingga perbedaan A dan B tenggelam dalam noise. Dengan baseline \(b = 100{,}5\), A mendapat +0,5 (dinaikkan) dan B mendapat −0,5 (diturunkan). Arah koreksinya langsung terpisah bersih.

## 3. PPO dan koneksi matematis ke DPO

**PPO (Proximal Policy Optimization)** menstabilkan RL lewat empat komponen: advantage per token, rasio importance sampling, *ratio clipping*, dan penalti KL.

### Value model dan Advantage per token

Alih-alih satu baseline untuk seluruh kalimat, PPO melatih model tambahan bernama **Value Model (Critic)** \(V_\phi(s_t)\) untuk menebak berapa perkiraan reward akhir dari teks yang sudah ditulis sampai token ke-\(t\). Selisih hasil nyata dengan perkiraan itu adalah **advantage** per token (di praktik dihitung lewat GAE):

$$A_t = Q(s_t, a_t) - V(s_t)$$

Jika \(A_t > 0\), token \(a_t\) memperbaiki keadaan melebihi perkiraan; jika \(A_t < 0\), token itu memperburuk keadaan.

### Ratio clipping: rem darurat PPO

Agar rasio \(\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}\) tidak melonjak, PPO memotongnya ke rentang aman \([1 - \varepsilon, 1 + \varepsilon]\) (umumnya \(\varepsilon = 0{,}2\), yaitu 0,8 sampai 1,2) dan mengambil nilai minimum:

$$J_\text{PPO}(\theta) = \mathbb{E}\!\left[ \min\!\left(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Operator \(\min\) bertindak sebagai rem pintar. Contoh hitungan pada \(\varepsilon = 0{,}2\) (Rumus):

| Kasus | Advantage \(A\) | Rasio \(\rho\) | \(\rho A\) | \(\text{clip}(\rho) A\) | \(\min\) | Efek gradien |
|---|---|---|---|---|---|---|
| 1. Token bagus, sudah naik jauh | +1 | 1,50 | +1,50 | +1,20 | +1,20 | Gradien = 0, update berhenti sebelum kebablasan |
| 2. Token buruk, sudah turun jauh | −1 | 0,50 | −0,50 | −0,80 | −0,80 | Gradien = 0, penurunan dihentikan |
| 3. Token bagus, tetapi melorot | +1 | 0,60 | +0,60 | +0,80 | +0,60 | Gradien tetap aktif mendorong \(\rho\) naik kembali |

Selain clipping terhadap \(\pi_\text{old}\) (rem antar-step), penalti KL terhadap \(\pi_\text{ref}\) menjadi jangkar jangka panjang agar kemampuan bahasa tidak rusak. Harganya adalah beban memori yang berat: PPO penuh memuat **4 model besar** di GPU sekaligus (Policy \(\pi_\theta\) dan Value \(V_\phi\) yang dilatih, ditambah Reference \(\pi_\text{ref}\) dan Reward Model yang dibekukan).

### Koneksi PPO ke DPO

Objektif RLHF dengan penalti KL ternyata punya solusi optimal bentuk tertutup (*closed-form*):

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_\text{ref}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

Jika dibalik, reward bisa ditulis sebagai fungsi dari policy: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta \log Z(x)\). Saat dimasukkan ke selisih Bradley-Terry \(r(x, y_w) - r(x, y_l)\), suku konstanta normalisasi \(\beta \log Z(x)\) yang sulit dihitung itu saling menghapus karena \(y_w\) dan \(y_l\) memakai prompt \(x\) yang sama. Hasilnya persis rumus **DPO** di [Training bertahap](training.md).

Hati-hati memilih \(\beta\) di DPO. Misalkan selisih log-rasio \(\Delta = +0{,}5\); besar gradien DPO sebanding dengan \(w = 1 - \sigma(\beta \Delta)\) (Rumus). Jika \(\beta = 0{,}5\), maka \(\sigma(0{,}25) = 0{,}56\) sehingga \(w = 0{,}44\) (model masih aktif belajar). Jika \(\beta = 10\), maka \(\sigma(5{,}0) = 0{,}993\) sehingga \(w = 0{,}007\) (gradien hampir mati). Dalam praktik, \(\beta\) dijaga kecil sekitar 0,05 sampai 0,5.

## 4. GRPO, Dr. GRPO, dan DAPO

Value Model di PPO menggandakan kebutuhan memori pelatihan dan sering sulit menebak skor akhir pada penalaran ribuan token. **GRPO (Group Relative Policy Optimization)** dari DeepSeekMath dan DeepSeek-R1 membuang Value Model sama sekali.

Idenya sederhana: untuk satu soal \(q\), model menghasilkan sekelompok \(G\) jawaban (misalnya \(G = 8\) atau 16). Semua jawaban dinilai, lalu advantage tiap jawaban dihitung relatif terhadap rata-rata kelompoknya:

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \delta}$$

Semua token di jawaban ke-\(i\) mendapat advantage \(\hat{A}_i\) yang sama. Dengan membuang Value Model dan memakai verifiable reward di CPU, GRPO menghemat memori pelatihan sekitar 50% dibanding PPO penuh (Perkiraan).

| Aspek | PPO (RLHF klasik) | GRPO (DeepSeek-R1) |
|---|---|---|
| Model yang dilatih | 2 model besar: Policy + Value | 1 model besar saja: Policy |
| Sumber reward | Umumnya Reward Model di GPU | Sering verifiable reward otomatis |
| Cara hitung Advantage | Per token lewat Value Model + GAE | Per jawaban lewat z-score dalam grup \(G\) |
| Beban VRAM relatif | Sangat tinggi (±4× bobot model) | Hemat ±50% (±2× bobot model) |

Paper DeepSeek-R1 menunjukkan kekuatan GRPO murni (*DeepSeek-R1-Zero*, tanpa SFT awal): akurasi AIME 2024 (pass@1) melonjak dari 15,6% ke 77,9% (dan 86,7% dengan majority vote 16 jawaban), sambil memunculkan perilaku refleksi sendiri. Untuk model kecil, paper yang sama mencatat bahwa distilasi dari model guru besar jauh lebih efektif: versi distilasi 1,5B mencapai 28,9% di AIME 2024, mengalahkan GPT-4o (9,3%) dan Claude-3.5-Sonnet (16,0%), sementara versi 7B mencapai 55,5% dan 32B mencapai 72,6% (Literatur, DeepSeek-AI 2025).

### Tiga bias tersembunyi GRPO dan perbaikannya

Rumus GRPO asli menyertakan pembagi panjang jawaban \(1/|o_i|\) dan pembagi simpangan baku \(\text{std}(r)\):

$$J_\text{GRPO}(\theta) = \mathbb{E}\!\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Penelitian lanjutan menemukan tiga celah matematis pada rumus ini (Literatur, CME295 L4):

1. **Length bias** dari \(1/|o_i|\): pada jawaban salah (\(\hat{A} < 0\)), jawaban yang panjang mendapat hukuman per token jauh lebih kecil. Contoh hitungan (Rumus): dua jawaban sama-sama salah dengan \(\hat{A} = -1{,}0\). Jawaban salah pendek 15 token dihukum \(-1{,}0 / 15 = -0{,}0667\) per token; jawaban salah melantur 240 token hanya dihukum \(-1{,}0 / 240 = -0{,}0042\) per token, yaitu **16 kali lebih ringan**. Model secara tidak sengaja belajar mengoceh panjang saat buntu.
2. **Difficulty bias** dari \(\text{std}(r)\): soal yang sangat mudah (7 benar, 1 salah) atau sangat sulit (1 benar, 7 salah) punya \(\text{std} \approx 0{,}33\), lebih kecil daripada soal sedang (4 benar, 4 salah, \(\text{std} = 0{,}50\)). Akibatnya soal ekstrem mendapat bobot gradien jauh lebih besar.
3. **Zero-advantage batch dan entropy collapse**: jika semua \(G\) jawaban benar atau semua salah, maka \(\hat{A}_i = 0\) dan komputasi terbuang. Selain itu, batas atas clipping simetris \((1 + 0{,}2)\) menahan kenaikan peluang token langka yang penting untuk eksplorasi, sehingga variasi jawaban menyempit.

Dua varian modern menutup ketiga celah ini:

| Varian | Perubahan inti | Masalah yang ditutup |
|---|---|---|
| **Dr. GRPO** (Liu dkk. 2025) | Hapus pembagi \(1/|o_i|\) (pakai konstanta \(L_\text{max}\)) dan hapus pembagi \(\text{std}(r)\) sehingga \(\hat{A}_i = r_i - \text{mean}\) | Menghapus *length bias* dan *difficulty bias* tanpa biaya tambahan |
| **DAPO** (Yu dkk. 2025) | (1) *Clip-Higher* asimetris (\(\varepsilon_\text{low} = 0{,}2\), \(\varepsilon_\text{high} = 0{,}28\)); (2) *Dynamic Sampling* membuang soal 0% atau 100%; (3) *Token-level policy loss*; (4) *Overlong reward shaping* | Mencegah *entropy collapse*, membuang batch gradien nol, mengendalikan panjang |

!!! warning "Jebakan umum"
    Menjalankan RL murni (GRPO) pada model berkapasitas sangat kecil sering kalah jauh dibanding distilasi dari model guru yang lebih kuat, karena model kecil kesulitan menemukan jalur penalaran baru lewat eksplorasi sendiri.

## 5. On-policy distillation (OPD): sinyal padat per token

Jika seluruh metode post-training dipetakan menurut asal jawaban (*on-policy* vs *off-policy*) dan kepadatan sinyalnya (*dense* per token vs *sparse* per jawaban), terlihat satu kuadran yang dulu kosong:

| Metode | Asal jawaban | Kepadatan sinyal | Kelemahan utama |
|---|---|---|---|
| SFT, DPO | Off-policy (dataset tetap) | Dense (koreksi di tiap token) | *Exposure bias*: tidak belajar dari kesalahannya sendiri |
| PPO, GRPO | On-policy (jawaban sendiri) | Sparse (1 skor di akhir) | *Credit assignment* kasar dan lambat |
| **OPD** | **On-policy (jawaban murid)** | **Dense (koreksi guru tiap token)** | Membutuhkan akses log-probabilitas model guru |

Di **On-Policy Distillation (OPD)**, model murid \(\pi_\theta\) menulis jawabannya sendiri, lalu model guru \(\pi_\text{teacher}\) menghitung log-probabilitas setiap token di jawaban itu. Koreksi jatuh tepat pada token tempat murid mulai melenceng, bukan dihukum merata ke seluruh kalimat.

Secara praktis, OPD mudah dibangun di atas kerangka GRPO: cukup ganti advantage akhir \(\hat{A}_i\) dengan advantage per token:

$$A_t^\text{OPD} = \log \pi_\text{teacher}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

Jika guru jauh lebih yakin pada token \(y_t\) daripada murid, \(A_t^\text{OPD} > 0\) dan peluang token itu dinaikkan. Jika murid terlalu yakin pada token yang dianggap keliru oleh guru, \(A_t^\text{OPD} < 0\) dan peluangnya diturunkan tepat di token itu.

<div class="viz" data-viz="rl-compare"></div>

### Forward KL vs Reverse KL

Jarak distribusi murid \(S = \pi_\theta\) dan guru \(T = \pi_\text{teacher}\) diukur dengan KL divergence yang tidak simetris:

| Aspek | Forward KL: \(D_\text{KL}(T \parallel S)\) | Reverse KL: \(D_\text{KL}(S \parallel T)\) (dipakai OPD) |
|---|---|---|
| Sifat geometris | *Mode-covering* (mencoba mencakup semua puncak guru) | *Mode-seeking* (mengunci satu puncak valid milik guru) |
| Hukuman terbesar saat | \(T\) tinggi tapi \(S \approx 0\) (murid melewatkan variasi guru) | \(S\) tinggi tapi \(T \approx 0\) (murid mengarang di luar guru) |
| Dampak pada murid kecil | Menyebar rata di tengah, rawan jawaban kabur | Tajam dan akurat di satu cara menjawab yang disetujui guru |
| Sumber sampel | Dari guru (*off-policy*, seperti SFT) | Dari murid (*on-policy*, cocok untuk OPD) |

Contoh hitungan (Rumus): misalkan murid mengarang satu token dengan peluang \(S = 0{,}40\), padahal menurut guru nyaris mustahil (\(T = 0{,}01\)). Sumbangan **Reverse KL** adalah \(0{,}40 \cdot \ln(0{,}40 / 0{,}01) = 0{,}40 \times 3{,}69 = +1{,}48\) (hukuman besar). Sebaliknya sumbangan **Forward KL** pada kesalahan yang sama hanya \(0{,}01 \times (-3{,}69) = -0{,}037\). Itulah sebabnya Reverse KL jauh lebih efektif menekan halusinasi pada model kecil.

## 6. Varian modern: OPSD dan MOPD

OPD dasar mengasumsikan ada satu model guru yang lebih pintar di semua bidang. Dua varian modern memperluasnya untuk kondisi nyata di laboratorium frontier:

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

1. **OPSD (On-Policy Self-Distillation)**: dipakai ketika model yang dilatih sudah yang terkuat sehingga tidak ada guru eksternal, atau ada batasan lisensi. Satu model yang sama menjalankan dua peran. Sisi murid \(\pi_\theta(y \mid x)\) hanya melihat soal \(x\) dan menulis jawaban \(y\). Sisi guru \(\pi_\theta(y \mid x, c^*)\) adalah bobot yang sama persis, tetapi diberi konteks istimewa \(c^*\) (misalnya kunci jawaban atau log hasil *unit test*). Karena melihat kunci, sisi guru mendeteksi token yang mulai melenceng lalu mengirim koreksi Reverse KL ke sisi murid. Model belajar mengubah kemampuan "paham saat melihat kunci" menjadi "bisa mengerjakan tanpa kunci".
2. **MOPD (Multi-Teacher On-Policy Distillation)**: menggabungkan banyak tujuan dalam satu loop RL sering membuat reward saling tarik-menarik. Di MOPD, beberapa model spesialis (matematika, coding, keamanan) dilatih terpisah dengan RL sampai puncak, lalu semuanya menjadi guru OPD bagi satu model murid serbaguna. Pendekatan ini menjaga keahlian lintas bidang tanpa *catastrophic forgetting*.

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
    Nilai \(\rho A = 1{,}40\) dan \(\text{clip}(1{,}40; 0{,}8; 1{,}2) \cdot A = 1{,}20\). Operator \(\min\) memilih 1,20 yang bernilai konstan, sehingga turunannya 0 dan update berhenti (Rumus).

??? question "2. Kenapa GRPO tidak membutuhkan Value Model seperti PPO?"
    Karena GRPO membangkitkan \(G\) jawaban untuk satu prompt yang sama lalu memakai rata-rata skor kelompok itu sebagai patokan (baseline), menggantikan perkiraan nilai dari Value Model.

??? question "3. Dua jawaban salah (Â = −1) di GRPO asli masing-masing sepanjang 20 token dan 200 token. Berapa perbandingan penalti per token keduanya?"
    Jawaban 20 token dihukum \(-1/20 = -0{,}05\) per token, sedangkan jawaban 200 token dihukum \(-1/200 = -0{,}005\) per token, yaitu 10 kali lebih ringan. Inilah *length bias* yang dihapus Dr. GRPO (Rumus).

??? question "4. Kenapa OPD memilih Reverse KL dibanding Forward KL untuk melatih model murid yang lebih kecil?"
    Reverse KL bersifat *mode-seeking*: ia menghukum keras saat murid memberi peluang tinggi pada token yang dianggap mustahil oleh guru, sehingga menekan halusinasi pada murid berkapasitas terbatas.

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
