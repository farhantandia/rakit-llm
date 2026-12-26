---
icon: lucide/layers
---

# Training bertahap

!!! info "Sumber"
    Materi disusun dari kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s) beserta paper rujukannya (lihat [Referensi](#referensi)).

Di bagian Lab ([Modul 2A](../lab/modul2a.md) sampai [Modul 7](../lab/modul7.md)), kita melatih model bahasa mini dengan satu tugas saja: menebak kata berikutnya dari teks Wikipedia. Model seperti itu bisa menyambung kalimat. Namun, ia belum bisa menjawab pertanyaan seperti asisten.

Halaman ini membahas bagaimana model dasar yang hanya menyambung kalimat diubah menjadi asisten yang siap pakai. Prosesnya berjalan lewat tujuh tahap berurutan. Kita mulai dari membaca triliunan kata, lalu melatih cara menjawab, sampai menyelaraskan sikap model.

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. Tujuh tahap training](#1-gambaran-besar-tujuh-tahap-training-llm) | Kenapa training LLM dibagi menjadi pre-training dan post-training? |
| [2. Pre-training & BPB](#2-pre-training-teacher-forcing-cross-entropy-dan-bpb) | Bagaimana cara melatih prediksi kata, dan apa guna cross-entropy serta BPB? |
| [3. Data, packing & collapse](#3-data-mixture-document-packing-dan-model-collapse) | Data apa yang paling menentukan mutu, dan apa bahaya teks buatan AI? |
| [4. Mid-training & konteks panjang](#4-mid-training-long-context-dan-knowledge-cutoff) | Bagaimana melatih kemampuan khusus dan memperpanjang batas konteks? |
| [5. SFT dan LoRA](#5-supervised-fine-tuning-sft-dan-lora) | Bagaimana melatih asisten dengan mengubah kurang dari 1% bobot? |
| [6. Preference tuning](#6-preference-tuning-rlhf-dan-dpo) | Bagaimana mengajari model apa yang tidak boleh dijawab lewat RLHF dan DPO? |
| [7. Studi kasus GLM-5](#7-studi-kasus-resep-utuh-glm-5) | Seperti apa resep lengkap ketujuh tahap di satu model nyata? |

## Kamus singkat

Tabel berikut merangkum istilah utama yang dipakai pada halaman ini.

| Istilah | Arti sederhana |
|---|---|
| **Pre-training** | Tahap awal saat model membaca banyak sekali teks untuk belajar pola bahasa dan kode. |
| **Post-training** | Tahap lanjutan memakai data sedikit tapi rapi agar model bersikap seperti asisten. |
| **Loss & BPB (Bits-per-Byte)** | Skor kesalahan tebakan model; makin kecil makin bagus. BPB membuatnya adil lintas cara potong teks. |
| **Teacher forcing** | Cara latihan saat model selalu diberi kata asli sebelumnya, seperti guru yang langsung membetulkan tiap kata salah. |
| **Document packing** | Cara menata dokumen berbagai panjang ke dalam satu kotak masukan agar tidak banyak ruang kosong. |
| **SFT (Supervised Fine-Tuning)** | Latihan memakai contoh soal dan jawaban yang baik agar model belajar cara menjawab. |
| **LoRA (Low-Rank Adaptation)** | Metode hemat memori yang membekukan bobot lama dan hanya melatih catatan revisi tipis. |
| **RLHF & DPO** | Dua cara menyelaraskan sikap model (Reinforcement Learning from Human Feedback dan Direct Preference Optimization) memakai perbandingan jawaban baik dan buruk. |

## 1. Gambaran besar: tujuh tahap training LLM

Dulu, setiap tugas bahasa butuh model sendiri. Ada model khusus penyaring spam, model khusus sentimen, dan model khusus terjemahan. Semuanya dilatih dari nol, jadi biayanya mahal dan ilmunya tidak bisa dipakai ulang.

LLM modern memakai ide *transfer learning*, yaitu memindahkan ilmu dari satu latihan ke banyak tugas. Bayangkan orang belajar membaca dan menulis sekali waktu sekolah. Setelah bisa membaca, ia cukup belajar singkat untuk pekerjaan tertentu.

Proses ini dibagi menjadi dua fase besar. Fase pertama adalah **pre-training**, saat model belajar pola bahasa dari teks yang sangat banyak. Fase kedua adalah **post-training**, saat perilaku model dibentuk memakai data yang jauh lebih sedikit tetapi jauh lebih rapi.

```mermaid
flowchart LR
  A["1. Pre-training<br>triliunan token"] --> B["2. Mid-training<br>kode & reasoning"] --> C["3. Long-context<br>4K → 128K+"] --> D["4. SFT<br>instruksi → jawaban"] --> E["5. Preference<br>RLHF / DPO"] --> F["6. RL Reasoning<br>verifiable reward"] --> G["7. On-policy<br>distillation"]
```

| Tahap | Tujuan | Jenis data | Skala data (Literatur) | Objective |
|---|---|---|---|---|
| 1. Pre-training | Belajar pola bahasa dan kode | Web, kode, buku, paper | Triliunan sampai puluhan triliun token | Tebak token berikutnya, semua token |
| 2. Mid-training | Memperkuat kemampuan pada bidang tertentu | Kode, matematika, reasoning bermutu tinggi | Ratusan miliar sampai ±1 triliun token | Tebak token berikutnya |
| 3. Long-context | Memakai informasi jarak jauh | Dokumen panjang utuh dan data sintetis | Ratusan miliar token | Tebak token berikutnya + penyesuaian RoPE |
| 4. SFT | Bersikap seperti asisten | Pasangan instruksi dan jawaban | Ratusan sampai jutaan contoh | Tebak token berikutnya, hanya di jawaban |
| 5. Preference tuning | Selaras dengan preferensi manusia | Pasangan jawaban lebih disukai vs kurang disukai | Puluhan sampai ratusan ribu pasangan | Reward model + RL, atau DPO |
| 6. RL reasoning | Memecahkan masalah bertahap | Soal yang jawabannya bisa dicek otomatis | Puluhan ribu soal terverifikasi | Reward aturan otomatis (misalnya GRPO) |
| 7. On-policy distillation | Menyalurkan keahlian guru, mencegah lupa | Jawaban buatan model sendiri | Prompt beragam lintas bidang | Selisih peluang guru dan murid per token |

Dua tahap terakhir (RL reasoning dan on-policy distillation) dibahas lengkap di halaman [Reinforcement learning untuk LLM](rl.md).

## 2. Pre-training: teacher forcing, cross-entropy, dan BPB

Di tahap pre-training, tugas model hanya satu: membaca potongan teks, lalu menebak token berikutnya. Tugas sederhana ini diulang di setiap posisi pada triliunan token.

### Teacher forcing dan exposure bias

Analoginya seperti guru yang langsung membetulkan setiap kata salah sebelum murid membaca kata berikutnya. Di pre-training, cara ini disebut **teacher forcing**. Masukan untuk posisi berikutnya selalu diambil dari teks asli, bukan dari tebakan model sebelumnya.

Keuntungannya besar. Karena seluruh teks asli sudah ada di depan kita, GPU bisa menghitung tebakan semua posisi sekaligus dalam satu langkah besar. Causal mask ([Modul 2A](../lab/modul2a.md)) menjaga tiap posisi hanya melihat kata di kirinya, jadi model tidak bisa mencontek.

Masalahnya baru muncul saat model dipakai pengguna (*inference*). Di dunia nyata, tidak ada teks kunci. Setiap kata yang ditebak model langsung menjadi masukan untuk kata berikutnya.

Jika model salah di satu kata, kesalahan itu bisa merembet ke kalimat selanjutnya. Perbedaan antara kondisi latihan dan pemakaian nyata ini disebut *exposure bias*. Masalah ini baru diatasi di tahap 5 sampai 7 lewat metode *on-policy*.

### Cross-entropy loss dan bits-per-byte (BPB)

Bagaimana cara mengukur seberapa bagus tebakan model? Tujuannya sederhana: kita ingin model memberi peluang setinggi mungkin pada kata yang benar.

Peluang satu kalimat adalah hasil kali peluang tiap katanya. Kalau kita mengalikan banyak angka di bawah 1, hasilnya cepat mendekati nol dan menyebabkan kesalahan presisi pada komputer. Jadi kita pakai logaritma supaya perkalian berubah menjadi penjumlahan.

Setelah itu, hasilnya dikali minus 1 supaya angka kecil berarti lebih bagus. Terakhir, kita bagi dengan jumlah token \(T\) agar skornya tidak ikut membesar hanya karena teksnya panjang:

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Contoh hitungan (Rumus): jika model memberi peluang 0,5 pada token yang benar, loss-nya adalah \(-\ln(0{,}5) = 0{,}69\). Jika model makin yakin dan memberi peluang 0,9, loss-nya turun jauh menjadi 0,11.

Angka loss ini juga berkaitan langsung dengan *perplexity*, yaitu \(\text{perplexity} = e^{L_\text{CE}}\). Loss 2,0 berarti perplexity sekitar 7,4. Artinya, rata-rata model masih menimbang sekitar ±7 pilihan kata di tiap posisi.

Namun, loss per token punya satu jebakan. Nilainya sangat bergantung pada cara teks dipotong (tokenizer). Tokenizer per kata menghasilkan potongan lebih sedikit daripada tokenizer per huruf, sehingga tiap potongannya lebih sulit ditebak dan loss-nya tampak lebih tinggi.

Agar perbandingan antar tokenizer tetap adil, kita memakai **bits-per-byte (BPB)**. Caranya, total loss dibagi jumlah byte UTF-8 teks aslinya (\(B\)), lalu satuannya diubah ke bit:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

Contoh hitungan (Rumus): teks 1.000 byte dipotong menjadi 250 token dengan loss 5,10. Nilai BPB-nya adalah \(5{,}10 \times 1{,}443 \times 0{,}25 = 1{,}84\) bit per byte. Metrik inilah yang kita pakai di seluruh halaman Lab ([Modul 1](../lab/modul1.md) sampai [Modul 7](../lab/modul7.md)).

## 3. Data mixture, document packing, dan model collapse

Model yang lebih besar tidak otomatis lebih pintar. Pada skala besar, pilihan dan kebersihan data sering lebih menentukan daripada mengubah detail arsitektur.

### Data mixture dan batas pengulangan

Korpus pre-training modern biasanya menggabungkan tiga sumber utama (Literatur, CME295 Lecture 3):

| Sumber | Isi utama | Cara kurasi |
|---|---|---|
| Web | Arsip halaman web seperti Common Crawl | Disaring dengan aturan sederhana dan classifier mutu; sering kali hanya ±1% data mentah yang lolos |
| Kode | Repositori publik seperti GitHub | Bahasa pemrograman yang jarang tetap diberi porsi khusus; kode melatih alur pikir logis dan agent |
| Reasoning | Buku, makalah ilmiah, forum matematika dan sains | Diutamakan teks rapi yang memuat langkah berpikir panjang |

Bagaimana tim riset tahu campuran data mana yang paling bagus? Kerangka **DataComp-LM** memakai resep model yang persis sama, lalu hanya menukar dataset-nya. Hasilnya lalu diuji pada 53 tugas evaluasi (Literatur, Li dkk. 2024). Di praktik, tim melatih banyak model kecil dengan rasio campuran berbeda sebelum memakai campuran terbaik untuk model besar.

Bagaimana kalau datanya terbatas? Penelitian Muennighoff dkk. (2023) menemukan bahwa mengulang data sampai ±4 epoch masih menaikkan kualitas model (Literatur). Pada korpus raksasa, teks umum biasanya dibaca sekitar 1 kali. Potongan teks yang dinilai paling bagus oleh classifier boleh diulang lebih sering.

### Document packing

Model menerima masukan dalam blok berukuran tetap, misalnya 4.096 token. Masalahnya, panjang tiap dokumen berbeda-beda. Ada dua cara menata dokumen ke dalam blok itu:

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

Pada **pre-training**, semua dokumen disambung lalu dipotong pas sepanjang jendela konteks (*chunk-and-concatenate*). Slot terisi penuh 100% tanpa ruang kosong (*padding*), walau dokumen bisa terpotong di tengah.

Pada **mid-training**, caranya berubah menjadi **best-fit packing**. Dokumen utuh dimasukkan ke slot yang muat, lalu sisa ruang kecil diisi padding. Tujuannya agar alur cerita atau penalaran dokumen panjang tidak terputus di tengah jalan.

### Model collapse

Analoginya seperti memfotokopi hasil fotokopi berulang kali. Lama-lama gambarnya buram dan detail halusnya hilang. Di dunia LLM, gejala yang sama disebut **model collapse**.

Ini terjadi ketika model baru dilatih berulang kali memakai teks buatan model lama. Kasus-kasus langka di dunia nyata hilang duluan. Lama-kelamaan, kosakata model menyempit dan terus mengulang frasa yang itu-itu saja.

Penyebabnya tiga hal: sampel data selalu terbatas, model selalu punya cacat kecil, dan kebiasaan gaya bahasa model lama ikut terbawa. Cara mencegahnya adalah menyaring data secara ketat, mengelompokkan dokumen menurut skor mutunya (*quality bucketing*), dan selalu mencampur teks tulisan manusia.

## 4. Mid-training, long-context, dan knowledge cutoff

### Mid-training

Di tahap mid-training, model masih menebak token berikutnya pada semua posisi. Bedanya, porsi data bermutu tinggi (kode, matematika, dan bacaan panjang) dinaikkan drastis.

Tahap ini berbeda dengan SFT yang datang sesudahnya:

| Aspek | Mid-training | SFT |
|---|---|---|
| Bentuk data | Dokumen teks utuh | Pasangan instruksi dan jawaban |
| Loss dihitung pada | Semua token | Hanya token jawaban |
| Yang diubah | Pengetahuan dan kemampuan domain | Gaya dan cara model menjawab |

### Long-context training

Pre-training sengaja memakai konteks pendek, misalnya 4.096 token. Alasannya biaya: hitungan attention naik kuadratik saat teks makin panjang ([Modul 3](../lab/modul3.md)). Namun saat dipakai, pengguna sering ingin memasukkan seluruh kode proyek atau satu buku sekaligus.

Jika model berbasis RoPE tiba-tiba diberi teks jauh lebih panjang dari saat latihan, sudut putaran posisinya belum pernah ia lihat. Akibatnya mutu tebakan langsung anjlok.

Solusinya sudah kita uji di [Modul 2B](../lab/modul2b.md): **YaRN** merapatkan frekuensi putaran RoPE agar jarak jauh tetap jatuh di sudut yang dikenal model. Setelah itu, panjang konteks dinaikkan bertahap (*curriculum learning*), misalnya dari 4K ke 32K lalu ke 128K. Datanya berupa dokumen panjang alami (buku utuh atau catatan proyek kode) ditambah data sintetis yang sengaja menaruh fakta jauh di awal untuk dirujuk di akhir.

### Knowledge cutoff

Semua ilmu di dalam bobot model berhenti di tanggal terakhir data latihannya. Tanggal batas ini disebut **knowledge cutoff**.

Selain itu, model hasil pre-training dan mid-training belum mengerti konsep tanya-jawab. Jika ditanya *"Bolehkah boneka dicuci di mesin cuci?"*, ia tidak langsung menjawab ya atau tidak. Ia justru melanjutkannya seperti artikel ensiklopedia: *"Boneka biasanya terbuat dari bahan poliester..."*.

## 5. Supervised fine-tuning (SFT) dan LoRA

Tahap **SFT** mengubah model dasar menjadi asisten yang mau menjawab pertanyaan. Datanya berupa pasangan instruksi \(x\) dan contoh jawaban yang baik \(y\). Jumlahnya jauh lebih kecil daripada pre-training: ratusan contoh untuk tugas khusus, atau jutaan untuk asisten umum.

Cara melatihnya masih menebak token berikutnya. Namun ada satu aturan penting: **loss hanya dihitung pada token jawaban**. Bagian pertanyaan diabaikan dari hitungan error (*loss masking*).

Contoh kecil (Rumus): misalkan ada 5 token pertanyaan dan 4 token jawaban. Hanya 4 token jawaban yang memberi koreksi ke bobot model. Kelima token pertanyaan hanya menjadi konteks, karena kita ingin model pintar menjawab, bukan pintar mengulang soal.

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

### LoRA dan QLoRA

Mengubah seluruh bobot model bermiliar parameter butuh memori GPU sangat besar. Selain itu, ilmu lama model bisa ikut rusak.

**LoRA (Low-Rank Adaptation)** memakai pendekatan yang lebih hemat. Bobot asli model \(W_0\) (ukuran \(d \times k\)) dibekukan total. Sebagai gantinya, kita menambahkan dua matriks tipis \(B\) (\(d \times r\)) dan \(A\) (\(r \times k\)) dengan lebar \(r\) yang sangat kecil. Analoginya, daripada mencetak ulang seluruh buku, kita cukup menambahkan catatan revisi pada halaman yang perlu.

$$W = W_0 + \frac{\alpha}{r} B A$$

Dengan cara ini, jumlah parameter yang dilatih turun dari \(d \cdot k\) menjadi \(r \cdot (d + k)\).

Contoh hitungan (Rumus): satu matriks bobot berukuran \(4.096 \times 4.096\) berisi 16.777.216 angka. Dengan \(r = 16\), LoRA hanya melatih \(16 \times (4.096 + 4.096) = 131.072\) angka, atau cukup **0,78%** saja. Keuntungan tambahannya, satu model dasar \(W_0\) bisa melayani banyak tugas sekaligus hanya dengan menukar berkas adapter \(B, A\) yang kecil.

Awalnya, paper LoRA hanya memasang adapter di lapisan attention. Penelitian terbaru (*LoRA Without Regret*, Thinking Machines 2025) menunjukkan hasil lebih baik jika LoRA dipasang juga di lapisan FFN, tempat sebagian besar parameter berada (Literatur). Jika memori GPU masih sempit, **QLoRA** mengecilkan bobot dasar \(W_0\) ke 4-bit lalu melatih LoRA di atasnya.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Jebakan umum"
    Jangan memakai SFT untuk menghafalkan fakta yang sering berubah, seperti jadwal, harga, atau aturan yang rutin direvisi. Pakai SFT untuk mengatur gaya bahasa, format, dan alur kerja. Fakta yang cepat berubah lebih tepat diambil lewat pencarian dokumen (RAG).

## 6. Preference tuning: RLHF dan DPO

SFT punya satu kekurangan besar. Ia hanya menunjukkan contoh jawaban yang baik, tetapi tidak pernah menunjukkan contoh yang buruk. Akibatnya, model SFT bisa saja menjawab dengan gaya sopan namun isinya melantur atau menolak membantu tanpa alasan.

**Preference tuning** menutup celah ini dengan memberi sinyal negatif. Ada tiga bentuk data preferensi:

| Bentuk | Cara penilaian | Catatan |
|---|---|---|
| Pointwise | Tiap jawaban diberi nilai absolut (misalnya 1 sampai 5) | Sulit dijaga konsisten antar penilai manusia |
| Pairwise | Dua jawaban dibandingkan, lalu pilih yang lebih baik | Paling sering dipakai karena membandingkan jauh lebih mudah |
| Listwise | Beberapa jawaban diurutkan dari terbaik ke terburuk | Informasinya kaya, tetapi biaya pelabelannya mahal |

### RLHF: dua tahap dengan Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** melatih model memakai dua tahap.

**Tahap 1: Melatih Reward Model (RM).** Manusia tidak mungkin menilai jutaan jawaban model. Jadi kita melatih model penilai sendiri. Model ini membaca soal \(x\) dan jawaban \(y\), lalu mengeluarkan satu angka skor \(r_\theta(x, y)\).

Pelatihannya memakai rumus **Bradley-Terry**. Idenya sederhana: makin besar selisih skor antara jawaban lebih baik (\(y_w\)) dan jawaban kurang baik (\(y_l\)), makin yakin penilai bahwa \(y_w\) lebih unggul.

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Contoh angka (Rumus): jika selisih skornya \(+2\), loss-nya hanya 0,13 karena penilai sudah benar. Jika selisihnya 0, loss-nya 0,69 (penilai ragu). Jika selisihnya \(-2\) (penilai terbalik), loss melonjak ke 2,13 sehingga bobotnya dikoreksi keras.

**Tahap 2: Tahap RL.** Sekarang giliran LLM kita (\(\pi_\theta\)) yang berlatih. Model menulis jawabannya sendiri (*on-policy*), lalu Reward Model yang dibekukan memberi nilai.

Namun ada satu bahaya: model bisa mengakali penilai (**reward hacking**). Misalnya, model sengaja menulis jawaban super panjang karena tahu Reward Model suka teks panjang, padahal isinya berputar-putar. Untuk mencegahnya, kita pasang jangkar **penalti KL** agar model tidak menyimpang jauh dari salinan model SFT awalnya (\(\pi_\text{ref}\)):

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

### DPO: menyelaraskan tanpa loop RL

RLHF terkenal rumit dan mahal karena butuh Reward Model terpisah serta banyak setelan sensitif. **DPO (Direct Preference Optimization)** memotong jalur itu.

Alih-alih melatih Reward Model sendiri, DPO mendefinisikan skor langsung dari seberapa jauh model sekarang lebih menyukai suatu jawaban dibanding model SFT awalnya: \(r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}\). Skor ini lalu dimasukkan langsung ke rumus Bradley-Terry:

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

Hasilnya cukup dilatih seperti supervised learning biasa, tanpa loop RL. Penurunan matematis lengkap dari RLHF ke DPO dibahas di [halaman RL](rl.md).

| Aspek | RLHF (PPO) | DPO |
|---|---|---|
| Cara training | Dua tahap (RM lalu RL) | Satu tahap (supervised learning) |
| Model tambahan di memori | Reward model, value model, referensi | Hanya model referensi |
| Asal jawaban | Dibuat model sendiri (*on-policy*) | Dataset tetap (*off-policy*) |
| Biaya dan stabilitas | Berat, banyak hyperparameter | Ringan dan stabil |

## 7. Studi kasus resep utuh: GLM-5

Bagaimana ketujuh tahap tadi dirangkai pada satu model sungguhan? Kuliah CME295 membedah laporan teknis model open-weight **GLM-5** sebagai contoh nyata (Literatur, CME295 Lecture 3):

| Tahap | Ringkasan resep | Skala utama |
|---|---|---|
| Pre-training | Web (Common Crawl, ±1% tersisa), Wikipedia + fakta langka, kode GitHub, buku/paper; chunk-and-concatenate | 18 triliun token umum → 9 triliun token kode & reasoning (total 27 triliun, konteks 4K) |
| Mid-training | Konteks panjang (pull request + issue, buku utuh, data sintetis melawan context rot); best-fit packing | 1 triliun token @ 32K → 500 miliar / 50 miliar token @ 128K / 200K |
| SFT | Helpfulness umum, coding, dan reasoning (disisipkan di tag `<think>` sebelum memanggil tool); loss hanya di jawaban | Jauh lebih kecil dari pre-training |
| RL | Tiga jalur: Reasoning RL (matematika terverifikasi), Agentic RL (memperbaiki tes kode yang gagal), dan General RL | Multi-tahap |
| Cross-stage distillation | Distilasi terhadap checkpoint tahap sebelumnya (setelah SFT dan RL awal) agar kemampuan lama tidak hilang | Menjaga kestabilan lintas keahlian |

Perlu dicatat, laporan teknis yang rinci sekalipun jarang membuka seluruh detail penyaringan data mentahnya. Saat meracik data sendiri, eksperimen kecil yang terukur tetap diperlukan.

## Ringkasan

| Tahap / konsep | Inti mekanisme | Masalah yang diselesaikan |
|---|---|---|
| Pre-training + BPB | Teacher forcing & cross-entropy dinormalisasi per byte | Belajar bahasa paralel & adil lintas tokenizer |
| Packing & kurasi data | Best-fit packing, classifier mutu, quality bucketing | Efisiensi slot konteks & mencegah model collapse |
| Mid-training & YaRN | Data domain tinggi + perpanjangan frekuensi RoPE bertahap | Memperkuat penalaran & memperpanjang batas konteks |
| SFT + LoRA | Loss masking pada jawaban + matriks low-rank \(BA\) | Mengubah model dasar menjadi asisten dengan biaya rendah |
| RLHF & DPO | Data perbandingan dua jawaban + jangkar \(\pi_\text{ref}\) | Menambahkan sinyal negatif & mencegah jawaban melenceng |

## Soal latihan

??? question "1. Teks 2.000 byte dipecah tokenizer menjadi 500 token dengan cross-entropy loss 4,00. Berapa nilai BPB-nya?"
    \(\text{BPB} = 4{,}00 \times (1 / \ln 2) \times (500 / 2.000) \approx 4{,}00 \times 1{,}443 \times 0{,}25 = 1{,}44\) bit per byte (Rumus).

??? question "2. Kenapa pada SFT, loss tidak dihitung pada token prompt?"
    Karena kita ingin model belajar menyusun jawaban dari sebuah instruksi, bukan belajar meniru atau menulis ulang pertanyaan pengguna.

??? question "3. Satu matriks bobot berukuran 2.048 × 2.048 dipasang LoRA dengan rank r = 8. Berapa persen parameter yang dilatih dibanding matriks penuh?"
    Matriks penuh berisi \(2.048 \times 2.048 = 4.194.304\) parameter. LoRA melatih \(8 \times (2.048 + 2.048) = 32.768\) parameter, yaitu sekitar 0,78% (Rumus).

??? question "4. Apa perbedaan utama antara RLHF dan DPO dari sisi asal jawaban saat training?"
    RLHF bersifat *on-policy* (model menulis jawaban sendiri lalu dinilai Reward Model). Sebaliknya, DPO bersifat *off-policy* (model hanya belajar dari pasangan perbandingan dua jawaban yang sudah ada di dataset).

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
