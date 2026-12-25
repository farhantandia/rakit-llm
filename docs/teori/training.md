# Training bertahap

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Di bagian Lab ([Modul 2A](../lab/modul2a.md) sampai [Modul 7](../lab/modul7.md)), kita melatih model bahasa mini lewat satu tahap saja: menebak token berikutnya pada teks Wikipedia. Hasilnya sudah bisa menyambung kalimat, tetapi belum bisa menjawab pertanyaan seperti asisten. Halaman ini menjelaskan bagaimana model dasar seperti itu dibentuk lewat tujuh tahap training berurutan, dari pre-training triliunan token sampai fine-tuning dan penyelarasan perilaku.

| Bagian | Pertanyaan |
|---|---|
| 1. Tujuh tahap training | Kenapa training LLM dibagi menjadi pre-training dan post-training? |
| 2. Pre-training & BPB | Bagaimana teacher forcing bekerja, dan dari mana rumus cross-entropy dan BPB? |
| 3. Data, packing & collapse | Data apa yang paling menentukan mutu, dan apa risiko melatih dari teks buatan AI? |
| 4. Mid-training & konteks panjang | Bagaimana menajamkan kemampuan dan memperpanjang jendela konteks? |
| 5. SFT dan LoRA | Bagaimana mengubah pelanjut teks menjadi asisten dengan melatih kurang dari 1% parameter? |
| 6. Preference tuning | Bagaimana mengajari model apa yang tidak boleh dilakukan lewat RLHF dan DPO? |
| 7. Studi kasus GLM-5 | Seperti apa resep lengkap ketujuh tahap di satu model nyata? |

## 1. Gambaran besar: tujuh tahap training LLM

Dulu setiap tugas NLP membutuhkan model terpisah: satu model untuk spam, satu untuk sentimen, satu untuk terjemahan. Semuanya dilatih dari nol, sehingga mahal dan tidak saling berbagi pengetahuan.

LLM modern memakai *transfer learning*. Model belajar pola bahasa sekali saja lewat **pre-training** pada data yang sangat besar, lalu perilakunya dibentuk lewat **post-training** dengan data yang jauh lebih sedikit tetapi jauh lebih rapi.

```mermaid
flowchart LR
  A["1. Pre-training<br>triliunan token"] --> B["2. Mid-training<br>kode & reasoning"] --> C["3. Long-context<br>4K → 128K+"] --> D["4. SFT<br>instruksi → jawaban"] --> E["5. Preference<br>RLHF / DPO"] --> F["6. RL Reasoning<br>verifiable reward"] --> G["7. On-policy<br>distillation"]
```

| Tahap | Tujuan | Jenis data | Skala data (Literatur) | Objective |
|---|---|---|---|---|
| 1. Pre-training | Belajar pola bahasa dan kode | Web, kode, buku, paper | Triliunan sampai puluhan triliun token | Tebak token berikutnya, semua token |
| 2. Mid-training | Menajamkan kemampuan sasaran | Kode, matematika, reasoning bermutu tinggi | Ratusan miliar sampai ±1 triliun token | Tebak token berikutnya |
| 3. Long-context | Memakai informasi jarak jauh | Dokumen panjang utuh dan data sintetis | Ratusan miliar token | Tebak token berikutnya + penyesuaian RoPE |
| 4. SFT | Bersikap seperti asisten | Pasangan instruksi dan jawaban | Ratusan sampai jutaan contoh | Tebak token berikutnya, hanya di jawaban |
| 5. Preference tuning | Selaras dengan preferensi manusia | Pasangan jawaban menang vs kalah | Puluhan sampai ratusan ribu pasangan | Reward model + RL, atau DPO |
| 6. RL reasoning | Memecahkan masalah bertahap | Soal yang jawabannya bisa dicek otomatis | Puluhan ribu soal terverifikasi | Reward aturan otomatis (misalnya GRPO) |
| 7. On-policy distillation | Menyalurkan keahlian guru, mencegah lupa | Jawaban buatan model sendiri | Prompt beragam lintas bidang | Selisih peluang guru dan murid per token |

Dua tahap terakhir (RL reasoning dan on-policy distillation) dibahas lengkap di halaman [Reinforcement learning untuk LLM](rl.md).

## 2. Pre-training: teacher forcing, cross-entropy, dan BPB

Tujuan pre-training adalah *next-token prediction*: diberi potongan teks, model menebak token berikutnya di setiap posisi.

### Teacher forcing dan exposure bias

Saat training, masukan untuk posisi berikutnya selalu token asli dari teks, bukan tebakan model sebelumnya. Cara ini disebut **teacher forcing**. Karena semua token target sudah diketahui sejak awal, tebakan untuk seluruh posisi bisa dihitung serentak dalam satu perkalian matriks besar di GPU. Causal mask ([Modul 2A](../lab/modul2a.md)) menjaga setiap token hanya melihat ke kiri agar tidak mencontek.

Kelemahannya muncul saat model dipakai (*inference*). Waktu menjawab pengguna, tidak ada teks asli: token yang baru ditebak model menjadi masukan untuk langkah berikutnya. Jika model meleset di satu token, kesalahan bisa merembet. Kesenjangan antara kondisi training dan inference ini disebut *exposure bias*, dan baru ditutup oleh metode *on-policy* di tahap 5 sampai 7.

### Cross-entropy loss dan bits-per-byte (BPB)

Cross-entropy loss berasal dari satu ide sederhana: cari parameter \(\theta\) yang membuat teks training paling mungkin muncul menurut model. Peluang satu kalimat adalah perkalian peluang tiap token. Agar stabil secara numerik, perkalian diubah menjadi penjumlahan lewat logaritma, dikali minus 1 supaya diminimalkan, lalu dibagi panjang sekuens \(T\):

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Contoh angka (Rumus): jika model memberi peluang 0,5 pada token yang benar, sumbangan loss-nya \(-\ln(0{,}5) = 0{,}69\). Jika peluangnya naik ke 0,9, loss-nya turun ke 0,11. Nilai loss juga terhubung ke perplexity: \(\text{perplexity} = e^{L_\text{CE}}\). Loss 2,0 berarti perplexity sekitar 7,4, artinya model rata-rata ragu di antara ±7 token.

Loss per token punya satu jebakan: nilainya bergantung pada tokenizer. Tokenizer per kata menghasilkan lebih sedikit token daripada tokenizer per huruf, sehingga tiap token lebih sulit ditebak dan loss per tokennya tampak lebih besar.

Untuk membandingkan model dengan tokenizer berbeda secara adil, dipakai **bits-per-byte (BPB)**:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

dengan \(T\) jumlah token dan \(B\) jumlah byte UTF-8. Contoh hitungan (Rumus): teks 1.000 byte dipecah menjadi 250 token dengan loss 5,10 memberi \(\text{BPB} = 5{,}10 \times 1{,}443 \times 0{,}25 = 1{,}84\) bit per byte. Inilah metrik utama yang dipakai di seluruh halaman Lab ([Modul 1](../lab/modul1.md) sampai [Modul 7](../lab/modul7.md)).

## 3. Data mixture, document packing, dan model collapse

Ukuran model bukan satu-satunya penentu mutu. Di skala besar, komposisi dan kebersihan data sering memberi selisih yang lebih besar daripada mengganti detail arsitektur.

### Data mixture dan batas pengulangan

Korpus pre-training modern biasanya terdiri dari tiga kelompok sumber (Literatur, CME295 L3):

| Sumber | Isi utama | Cara kurasi |
|---|---|---|
| Web | Arsip halaman web seperti Common Crawl | Disaring dengan aturan heuristik dan classifier mutu; sering kali hanya ±1% data mentah yang lolos |
| Kode | Repositori publik seperti GitHub | Perhatian khusus pada bahasa pemrograman yang jumlahnya sedikit; kode menjadi fondasi penalaran dan agent |
| Reasoning | Buku, makalah ilmiah, forum matematika dan sains | Diutamakan teks terstruktur dengan alur logika panjang |

Untuk mengukur kontribusi data secara terpisah dari arsitektur, kerangka **DataComp-LM** menetapkan resep model yang persis sama lalu hanya mengganti dataset-nya, kemudian menguji hasilnya pada 53 tugas evaluasi (Literatur, Li dkk. 2024). Untuk menentukan rasio campuran terbaik, tim biasanya melatih banyak model kecil dengan proporsi berbeda sebelum menjalankannya di skala besar.

Bagaimana jika data terbatas? Studi Muennighoff dkk. (2023) menunjukkan bahwa mengulang data hingga ±4 epoch masih menaikkan kualitas tanpa penurunan tajam (Literatur). Pada korpus besar, data umum biasanya dibaca sekitar 1 kali, sedangkan potongan yang dinilai bermutu tinggi oleh classifier boleh diulang lebih banyak.

### Document packing

Model menerima blok masukan dengan panjang tetap, misalnya 4.096 token. Cara menyusun dokumen ke dalam blok ini berbeda antar tahap:

```mermaid
flowchart TB
  subgraph P1["Pre-training: chunk-and-concatenate"]
    A1["Dok A (penuh)"] --- A2["Dok B (bagian 1)"]
    A3["Dok B (bagian 2)"] --- A4["Dok C (penuh)"]
  end
  subgraph P2["Mid-training: best-fit packing"]
    B1["Dok A (utuh)"] --- B2["Dok D (utuh)"] --- B3["padding"]
  end
```

Pada **pre-training**, dokumen disambung lalu dipotong persis sepanjang jendela konteks (*chunk-and-concatenate*). Slot terisi 100% tanpa padding, walau dokumen bisa terpotong di tengah. Pada **mid-training**, dipakai **best-fit packing**: dokumen utuh dicocokkan ke slot yang muat dan sisanya diisi padding tipis, supaya alur penalaran dokumen panjang tidak terputus.

### Model collapse

**Model collapse** adalah menyusutnya keragaman dan mutu model ketika ia dilatih berulang kali dari teks buatan model lain. Bayangkan memfotokopi hasil fotokopi berkali-kali: detail langka hilang lebih dulu, lalu teks mengumpul pada frasa yang itu-itu saja.

Penyebabnya ada tiga: sampel dataset yang terbatas memangkas kasus langka (*long tail*), ketidaksempurnaan model menggeser distribusi bahasa, dan kebiasaan khas model sumber terbawa ke generasi berikutnya. Cara menahannya adalah penyaringan berlapis (heuristik dan classifier), *quality bucketing* (mengelompokkan dokumen menurut skor mutu lalu mengatur jatahnya), serta selalu mencampur data buatan manusia.

## 4. Mid-training, long-context, dan knowledge cutoff

### Mid-training

Mid-training masih memakai objective menebak token berikutnya pada semua token, tetapi porsi data bermutu tinggi (kode, matematika, dan teks panjang) dinaikkan tajam. Bedanya dengan SFT ada pada bentuk data dan tujuan:

| Aspek | Mid-training | SFT |
|---|---|---|
| Bentuk data | Dokumen teks utuh | Pasangan instruksi dan jawaban |
| Loss dihitung pada | Semua token | Hanya token jawaban |
| Yang diubah | Pengetahuan dan kemampuan domain | Gaya dan cara model menjawab |

### Long-context training

Pre-training biasa memakai konteks relatif pendek (misalnya 4.096 token) agar hemat komputasi, karena biaya attention tumbuh kuadratik terhadap panjang sekuens ([Modul 3](../lab/modul3.md)). Padahal saat dipakai, pengguna bisa memasukkan seluruh berkas kode atau buku panjang.

Jika model berbasis RoPE langsung diberi teks yang lebih panjang dari saat training, sudut rotasinya jatuh di luar rentang yang dikenal dan kualitasnya merosot. Seperti yang dibuktikan di [Modul 2B](../lab/modul2b.md), metode **YaRN** merapatkan frekuensi rotasi RoPE agar jarak jauh tetap berada di rentang sudut yang aman. Setelah penyesuaian RoPE, panjang konteks dinaikkan bertahap (*curriculum learning*), misalnya 4K → 32K → 128K, memakai dokumen panjang alami (seperti buku utuh atau gabungan *issue* dan *pull request*) ditambah data sintetis yang menyisipkan fakta untuk dirujuk kembali jauh di belakang.

### Knowledge cutoff

Pengetahuan yang tertanam di bobot model berhenti pada tanggal terakhir data training (**knowledge cutoff**). Selain itu, model yang baru selesai pre-training dan mid-training belum tahu cara menjawab pertanyaan. Jika diberi pertanyaan *"Bolehkah boneka dicuci di mesin cuci?"*, ia cenderung hanya melanjutkan teks seperti ensiklopedia (*"Boneka biasanya terbuat dari bahan poliester..."*) alih-alih menjawab langsung.

## 5. Supervised fine-tuning (SFT) dan LoRA

**SFT** mengubah pelanjut teks menjadi asisten. Datanya berupa pasangan instruksi \(x\) dan jawaban ideal \(y\), mulai dari ratusan contoh untuk tugas sempit hingga jutaan contoh untuk asisten umum.

Objective-nya tetap tebak-token-berikutnya, tetapi **loss hanya dihitung pada token jawaban** (*loss masking*). Prompt hanya berperan sebagai konteks:

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

Alasannya praktis: kita ingin model belajar menyusun jawaban, bukan belajar mengulang pertanyaan pengguna. Contoh kecil (Rumus): pada pasangan prompt 5 token dan jawaban 4 token, hanya 4 token terakhir yang menyumbang gradien; 5 token prompt di-mask dengan nilai abaikan.

### LoRA dan QLoRA

Memperbarui seluruh bobot model bermiliar parameter membutuhkan memori besar dan rawan merusak pengetahuan lama. **LoRA (Low-Rank Adaptation)** membekukan bobot asli \(W_0\) (ukuran \(d \times k\)) dan hanya melatih dua matriks tipis \(B\) (\(d \times r\)) dan \(A\) (\(r \times k\)) dengan rank \(r \ll \min(d, k)\):

$$W = W_0 + \frac{\alpha}{r} B A$$

Jumlah parameter yang dilatih turun dari \(d \cdot k\) menjadi \(r \cdot (d + k)\).

Contoh hitungan (Rumus): satu matriks bobot berukuran \(4.096 \times 4.096\) memuat 16.777.216 parameter. Dengan \(r = 16\), LoRA hanya melatih \(16 \times (4.096 + 4.096) = 131.072\) parameter, yaitu **0,78%** dari ukuran aslinya. Satu bobot dasar \(W_0\) juga bisa dipakai bersama oleh banyak tugas, cukup menukar adapter \(B, A\) yang kecil.

Paper LoRA awal memasangnya hanya pada matriks proyeksi attention. Temuan terbaru (*LoRA Without Regret*, Thinking Machines 2025) menyarankan memasang LoRA juga pada lapisan FFN, tempat sebagian besar parameter berada, karena kinerjanya lebih mendekati full fine-tuning (Literatur). Untuk GPU bermemori kecil, **QLoRA** mengompres \(W_0\) ke 4-bit lalu melatih adapter LoRA di atasnya.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Jebakan umum"
    Jangan memakai SFT untuk menyuntikkan fakta yang sering berubah (seperti jadwal, harga, atau dokumen prosedur yang rutin direvisi). SFT cocok untuk mengubah format, gaya bahasa, dan alur kerja; fakta yang cepat berubah lebih tepat diambil lewat pencarian eksternal (RAG).

## 6. Preference tuning: RLHF dan DPO

SFT hanya memberi contoh positif ("jawab seperti ini"), tidak pernah memberi sinyal negatif ("jangan jawab seperti ini"). Model hasil SFT bisa saja menjawab dengan format sopan tetapi isinya melenceng atau menolak membantu tanpa alasan.

**Preference tuning** menutup celah ini memakai data preferensi. Ada tiga cara mengumpulkannya:

| Bentuk | Cara penilaian | Catatan |
|---|---|---|
| Pointwise | Tiap jawaban diberi skor absolut (misalnya 1 sampai 5) | Sulit dijaga konsisten antar penilai manusia |
| Pairwise | Dua jawaban dibandingkan, pilih yang lebih baik | Paling luas dipakai karena membandingkan jauh lebih mudah |
| Listwise | Beberapa jawaban diurutkan dari terbaik ke terburuk | Informasi lebih kaya, tetapi biaya pelabelan lebih mahal |

### RLHF: dua tahap dengan Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** berjalan dalam dua tahap:

1. **Melatih Reward Model (RM)**: model penilai yang menerima pasangan \((x, y)\) dan mengeluarkan satu angka skor \(r_\theta(x, y)\). Pelatihannya memakai model **Bradley-Terry**, yang menyatakan peluang jawaban menang \(y_w\) mengalahkan jawaban kalah \(y_l\) bergantung pada selisih skornya lewat fungsi sigmoid \(\sigma\):

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Contoh hitungan (Rumus): jika \(r(x, y_w) - r(x, y_l) = +2\), loss-nya hanya 0,13 karena penilai sudah yakin benar. Jika selisihnya 0, loss-nya 0,69 (ragu). Jika selisihnya \(-2\) (terbalik), loss melonjak ke 2,13 sehingga bobot penilai dikoreksi kuat.

2. **Tahap RL**: LLM yang sedang dilatih (policy \(\pi_\theta\)) menghasilkan jawaban sendiri (*on-policy*), Reward Model yang dibekukan memberi skor, dan bobot \(\pi_\theta\) diperbarui sambil ditahan oleh **penalti KL** terhadap model referensi \(\pi_\text{ref}\) (salinan model SFT yang dibekukan):

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

Penalti KL mencegah **reward hacking**, yaitu saat model mencari celah di Reward Model (misalnya menulis jawaban super panjang hanya karena penilai menyukai teks panjang, padahal isinya berputar-putar).

### DPO: menyelaraskan tanpa loop RL

RLHF rumit karena membutuhkan Reward Model terpisah dan loop RL yang sensitif. **DPO (Direct Preference Optimization)** mengganti reward eksplisit dengan reward implisit dari rasio peluang model terhadap model referensi, \(r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}\), lalu memasukkannya langsung ke loss Bradley-Terry:

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

Hasilnya cukup dilatih seperti supervised learning biasa. Penurunan matematis lengkap dari objektif RLHF ke DPO dibahas di [halaman RL](rl.md).

| Aspek | RLHF (PPO) | DPO |
|---|---|---|
| Cara training | Dua tahap (RM lalu RL) | Satu tahap (supervised learning) |
| Model tambahan di memori | Reward model, value model, referensi | Hanya model referensi |
| Asal jawaban | Dibuat model sendiri (*on-policy*) | Dataset tetap (*off-policy*) |
| Biaya dan stabilitas | Berat, banyak hyperparameter | Ringan dan stabil |

## 7. Studi kasus resep utuh: GLM-5

Untuk melihat seluruh tahap bekerja bersama, kuliah CME295 membedah laporan teknis model open-weight **GLM-5** (Literatur, CME295 L3):

| Tahap | Ringkasan resep | Skala utama |
|---|---|---|
| Pre-training | Web (Common Crawl, ±1% tersisa), Wikipedia + fakta langka, kode GitHub, buku/paper; chunk-and-concatenate | 18 triliun token umum → 9 triliun token kode & reasoning (total 27 triliun, konteks 4K) |
| Mid-training | Konteks panjang (pull request + issue, buku utuh, data sintetis melawan context rot); best-fit packing | 1 triliun token @ 32K → 500 miliar / 50 miliar token @ 128K / 200K |
| SFT | Helpfulness umum, coding, dan reasoning (disisipkan di tag `<think>` sebelum memanggil tool); loss hanya di jawaban | Jauh lebih kecil dari pre-training |
| RL | Tiga jalur: Reasoning RL (matematika terverifikasi), Agentic RL (memperbaiki tes kode yang gagal), dan General RL | Multi-tahap |
| Cross-stage distillation | Distilasi terhadap checkpoint tahap sebelumnya (setelah SFT dan RL awal) agar kemampuan lama tidak hilang | Menjaga kestabilan lintas keahlian |

Satu catatan kritis dari kuliah: bahkan laporan teknis yang rinci tetap tidak membuka seluruh resep penyaringan data mentahnya. Karena itu eksperimen kecil yang terukur tetap diperlukan saat meracik data sendiri.

## Ringkasan

| Tahap / konsep | Inti mekanisme | Masalah yang diselesaikan |
|---|---|---|
| Pre-training + BPB | Teacher forcing & cross-entropy dinormalisasi per byte | Belajar bahasa paralel & adil lintas tokenizer |
| Packing & kurasi data | Best-fit packing, classifier mutu, quality bucketing | Efisiensi slot konteks & mencegah model collapse |
| Mid-training & YaRN | Data domain tinggi + perpanjangan frekuensi RoPE bertahap | Menajamkan penalaran & memperluas jendela konteks |
| SFT + LoRA | Loss masking pada jawaban + matriks low-rank \(BA\) | Mengubah pelanjut teks jadi asisten dengan biaya rendah |
| RLHF & DPO | Data pairwise menang-kalah + jangkar \(\pi_\text{ref}\) | Menambahkan sinyal negatif & mencegah jawaban melenceng |

## Soal latihan

??? question "1. Teks 2.000 byte dipecah tokenizer menjadi 500 token dengan cross-entropy loss 4,00. Berapa nilai BPB-nya?"
    \(\text{BPB} = 4{,}00 \times (1 / \ln 2) \times (500 / 2.000) \approx 4{,}00 \times 1{,}443 \times 0{,}25 = 1{,}44\) bit per byte (Rumus).

??? question "2. Kenapa pada SFT, loss tidak dihitung pada token prompt?"
    Karena tujuannya melatih model menghasilkan jawaban yang baik dari sebuah instruksi, bukan melatih model meniru atau menulis ulang pertanyaan pengguna.

??? question "3. Satu matriks bobot berukuran 2.048 × 2.048 dipasang LoRA dengan rank r = 8. Berapa persen parameter yang dilatih dibanding matriks penuh?"
    Matriks penuh berisi \(2.048 \times 2.048 = 4.194.304\) parameter. LoRA melatih \(8 \times (2.048 + 2.048) = 32.768\) parameter, yaitu sekitar 0,78% (Rumus).

??? question "4. Apa perbedaan utama antara RLHF dan DPO dari sisi asal jawaban saat training?"
    RLHF bersifat *on-policy* (model menghasilkan jawaban sendiri selama training lalu dinilai Reward Model), sedangkan DPO bersifat *off-policy* (hanya belajar dari pasangan jawaban menang-kalah yang sudah tetap di dataset).

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s).
- Muennighoff dkk. (2023). [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264).
- Li dkk. (2024). [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794).
- Peng dkk. (2023). [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071).
- Hu dkk. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Dettmers dkk. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- Ouyang dkk. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).
- Rafailov dkk. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).
