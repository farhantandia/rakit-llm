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
| [7. Studi kasus GLM-5](#7-studi-kasus-tahapan-training-glm-5) | Seperti apa konfigurasi training lengkap ketujuh tahap di satu model nyata? |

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

**Training bertahap** adalah cara membangun LLM secara berurutan, dari belajar membaca teks mentah sampai bersikap seperti asisten. Tujuannya menghemat biaya karena satu model dasar bisa dipakai ulang untuk banyak tugas (*transfer learning*).

Dulu, setiap tugas bahasa butuh model sendiri: satu untuk spam, satu untuk sentimen, dan satu untuk terjemahan. Sekarang, prosesnya dibagi menjadi dua fase besar dalam 3 langkah utama:

1. **Belajar bahasa umum (pre-training):** model membaca triliunan token dari web, kode, dan buku untuk memahami struktur kalimat dan pengetahuan umum.
2. **Memperkuat bidang khusus dan konteks panjang (mid-training & long-context):** model diberi bacaan bermutu tinggi (kode, matematika, dokumen utuh) agar mampu memproses teks panjang.
3. **Membentuk perilaku asisten (post-training):** model dilatih menjawab pertanyaan, memilih jawaban yang disukai manusia, dan bernalar langkah demi langkah.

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

Melanjutkan peta tujuh tahap di Bagian 1, Bagian 2 masuk ke tahap pertama: bagaimana model belajar menebak kata pada pre-training dan cara mengukur kesalahannya. **Pre-training** adalah tahap latihan pertama di mana model hanya mengerjakan satu tugas: membaca potongan teks lalu menebak token berikutnya. Tugas ini diulang di setiap posisi pada triliunan token agar model menguasai pola bahasa.

### Teacher forcing dan exposure bias

**Teacher forcing** adalah cara latihan di mana masukan untuk posisi berikutnya selalu diambil dari teks asli, bukan dari tebakan model sebelumnya. Cara ini membuat latihan berjalan paralel dan jauh lebih cepat di GPU.

Ambil contoh kalimat 5 kata: *"Ibu kota Indonesia adalah Jakarta"*. Begini langkah kerjanya saat latihan:

1. Di posisi 1, model membaca *"Ibu"* dan diminta menebak *"kota"*.
2. Di posisi 2, meski tebakan sebelumnya salah, model tetap diberi teks asli *"Ibu kota"* untuk menebak *"Indonesia"*.
3. Di posisi 3 dan 4, polanya sama: *"Ibu kota Indonesia"* menebak *"adalah"*, dan *"Ibu kota Indonesia adalah"* menebak *"Jakarta"*.
4. Karena seluruh teks asli sudah tersedia di awal, GPU menghitung keempat posisi itu sekaligus dalam satu langkah, sementara *causal mask* ([Modul 2A](../lab/modul2a.md)) menjaga tiap posisi hanya melihat kata di kirinya.

Masalahnya muncul saat model dipakai pengguna (*inference*). Saat menjawab langsung, tidak ada teks kunci. Setiap kata yang ditebak model menjadi masukan bagi kata berikutnya.

Jika model meleset di satu kata, kesalahan bisa merembet ke kalimat selanjutnya. Perbedaan antara kondisi latihan dan pemakaian nyata ini disebut **exposure bias**. Masalah ini baru diatasi di tahap 5 sampai 7 lewat metode *on-policy* (belajar langsung dari jawaban yang ditulis model sendiri).

### Cross-entropy loss dan bits-per-byte (BPB)

**Cross-entropy loss** adalah skor kesalahan yang mengukur seberapa jauh tebakan model dari kata asli. **Bits-per-byte (BPB)** adalah versi normalisasinya agar model dengan tokenizer berbeda bisa dibandingkan secara adil.

Begini cara mengubah peluang tebakan menjadi angka loss dalam 4 langkah:

1. Model mengeluarkan peluang untuk kata yang benar di setiap posisi, misalnya 0,5 atau 0,9.
2. Peluang seluruh kalimat adalah hasil kali peluang tiap kata. Agar angka tidak menyusut ke nol dan merusak presisi komputer, kita ambil logaritmanya sehingga perkalian berubah menjadi penjumlahan.
3. Hasilnya dikali minus 1 supaya angka kecil berarti tebakan makin tepat.
4. Totalnya dibagi jumlah token \(T\) agar teks panjang tidak otomatis terlihat lebih buruk.

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Contoh hitungan (Rumus): jika model memberi peluang 0,5 pada token benar, loss-nya adalah \(-\ln(0{,}5) = 0{,}69\). Jika peluangnya naik ke 0,9, loss-nya turun jauh ke 0,11. Nilai ini juga terhubung ke *perplexity* (\(\text{perplexity} = e^{L_\text{CE}}\)): loss 2,0 berarti perplexity sekitar 7,4, artinya model rata-rata masih menimbang ±7 pilihan kata di tiap posisi.

Namun, loss per token bergantung pada tokenizer. Tokenizer per kata menghasilkan potongan lebih sedikit daripada tokenizer per huruf, sehingga tiap potongannya lebih sulit ditebak dan loss-nya tampak lebih besar. Untuk menyamakannya, total loss dibagi jumlah byte UTF-8 teks asli (\(B\)) lalu dikonversi ke bit:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

Contoh hitungan (Rumus): teks 1.000 byte dipotong menjadi 250 token dengan loss 5,10. Nilai BPB-nya adalah \(5{,}10 \times 1{,}443 \times 0{,}25 = 1{,}84\) bit per byte. Metrik inilah yang dipakai di seluruh halaman Lab ([Modul 1](../lab/modul1.md) sampai [Modul 7](../lab/modul7.md)).

## 3. Data mixture, document packing, dan model collapse

Bagian 2 membahas cara menghitung loss per token. Bagian 3 melanjutkan ke penentu mutu terbesar pada skala besar, yaitu komposisi dan kebersihan data yang masuk ke model. **Kurasi data** adalah proses memilih, menyaring, dan menata teks sebelum training. Pada skala besar, kebersihan dan komposisi data sering memberi pengaruh lebih besar daripada mengubah detail arsitektur.

### Data mixture dan batas pengulangan

**Data mixture** adalah perbandingan porsi sumber teks (web, kode, dan buku/sains) di dalam dataset pre-training. Campuran yang tepat menentukan keseimbangan kemampuan bahasa, logika, dan pemrograman model.

Begini alur menyusun campuran data yang terukur:

1. Kumpulkan data mentah dari tiga sumber utama: arsip web (Common Crawl), repositori kode (GitHub), dan teks penalaran (buku, makalah ilmiah).
2. Saring teks sampah dengan aturan sederhana dan *classifier* mutu; pada arsip web, sering kali hanya ±1% data mentah yang lolos (Literatur, CME295 Lecture 3).
3. Uji beberapa rasio campuran pada model kecil dengan arsitektur dan konfigurasi training yang identik, lalu ukur hasilnya. Kerangka **DataComp-LM** memakai cara ini dengan menguji tiap dataset pada 53 tugas evaluasi (Literatur, Li dkk. 2024).
4. Setelah rasio terbaik ditemukan, baru jalankan training pada model besar.

| Sumber | Isi utama | Cara kurasi |
|---|---|---|
| Web | Arsip halaman web seperti Common Crawl | Disaring dengan aturan sederhana dan classifier mutu; sering kali hanya ±1% data mentah yang lolos |
| Kode | Repositori publik seperti GitHub | Bahasa pemrograman yang jarang tetap diberi porsi khusus; kode melatih alur pikir logis dan agent |
| Reasoning | Buku, makalah ilmiah, forum matematika dan sains | Diutamakan teks rapi yang memuat langkah berpikir panjang |

Jika data terbatas, penelitian Muennighoff dkk. (2023) menunjukkan mengulang data sampai ±4 epoch (1 epoch berarti 1 kali membaca seluruh dataset) masih menaikkan mutu model (Literatur). Pada korpus besar, teks umum biasanya dibaca sekitar 1 kali, sedangkan potongan bermutu tinggi boleh diulang lebih sering.

### Document packing

**Document packing** adalah cara menyusun dokumen dengan panjang berbeda-beda ke dalam blok masukan berukuran tetap, misalnya 512 atau 4.096 token. Tujuannya agar GPU tidak membuang waktu memproses ruang kosong (*padding*).

Misalkan kita punya 3 artikel sepanjang 300, 400, dan 200 token yang harus masuk ke blok berukuran 512 token:

1. **Chunk-and-concatenate (pre-training):** ketiga artikel disambung menjadi 900 token, lalu dipotong di posisi 512. Blok pertama berisi Artikel 1 utuh ditambah 212 token awal Artikel 2; sisa Artikel 2 masuk blok berikutnya bersama Artikel 3. Blok terisi 100% tanpa padding, walau Artikel 2 terpotong di tengah.
2. **Best-fit packing (mid-training):** Artikel 1 (300 token) dan Artikel 3 (200 token) digabung ke satu blok (total 500 token, ditambah 12 token padding). Artikel 2 (400 token) masuk blok sendiri. Tidak ada dokumen yang terpotong di tengah alur penalarannya.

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

### Model collapse

**Model collapse** adalah menurunnya keragaman dan mutu bahasa ketika model baru terus dilatih memakai teks buatan model lama. Analoginya seperti memfotokopi hasil fotokopi berulang kali sampai detail halusnya hilang.

Begini proses rusaknya secara bertahap:

1. **Generasi 0:** dataset manusia memuat topik umum sekaligus kasus langka (*long tail*).
2. **Generasi 1:** model yang dilatih pada sampel terbatas cenderung kurang mewakili kasus langka dan menyisipkan kebiasaan frasanya sendiri.
3. **Generasi 2 dan seterusnya:** saat output generasi 1 dijadikan bahan latih model berikutnya, kasus langka lenyap total dan kosakata menyempit pada frasa yang berulang-ulang.

Cara mencegahnya adalah penyaringan berlapis, *quality bucketing* (mengelompokkan dokumen menurut skor mutunya lalu mengatur jatahnya), dan selalu mencampur teks tulisan manusia.

## 4. Mid-training, long-context, dan knowledge cutoff

Setelah data pre-training tersusun rapi di Bagian 3, model sudah fasih berbahasa tetapi masih memiliki dua batas: belum kuat di bidang khusus dan konteksnya masih pendek. Bagian 4 melanjutkan ke tahap mid-training dan long-context untuk menutup kedua batas tersebut sebelum latihan tanya-jawab.

### Mid-training

**Mid-training** adalah lanjutan pre-training memakai porsi data bermutu tinggi (kode, matematika, dan dokumen panjang) yang jauh lebih besar. Tujuannya memperkuat kemampuan bidang tertentu sebelum gaya jawabannya dibentuk di tahap SFT.

Langkahnya tetap sama dengan pre-training (menebak token berikutnya pada semua posisi), hanya komposisi datanya yang diubah ke bacaan yang lebih padat dan terstruktur.

| Aspek | Mid-training | SFT |
|---|---|---|
| Bentuk data | Dokumen teks utuh | Pasangan instruksi dan jawaban |
| Loss dihitung pada | Semua token | Hanya token jawaban |
| Yang diubah | Pengetahuan dan kemampuan domain | Gaya dan cara model menjawab |

### Long-context training

**Long-context training** adalah tahap memperpanjang batas teks yang bisa dibaca model sekaligus, misalnya dari 4.096 token menjadi 128.000 token. Pre-training awal sengaja memakai konteks pendek karena biaya attention naik kuadratik terhadap panjang teks ([Modul 3](../lab/modul3.md)).

Begini langkah memperpanjang konteks secara aman:

1. Mulai dari model hasil pre-training pada konteks pendek (misalnya 4K token).
2. Sesuaikan frekuensi rotasi posisi RoPE memakai **YaRN** ([Modul 2B](../lab/modul2b.md)) agar jarak jauh tetap jatuh pada sudut yang sudah dikenal model.
3. Naikkan panjang konteks secara bertahap (*curriculum learning*), misalnya 4K → 32K → 128K.
4. Latih memakai dokumen panjang alami (buku utuh atau catatan proyek kode) ditambah data sintetis yang menaruh fakta di awal teks agar model belajar merujuknya kembali di akhir teks.

### Knowledge cutoff

**Knowledge cutoff** adalah tanggal terakhir data yang masuk saat training. Semua kejadian setelah tanggal tersebut tidak ada di dalam bobot model.

Selain itu, model hasil pre-training dan mid-training belum mengerti peran sebagai asisten. Jika diberi teks *"Bolehkah boneka dicuci di mesin cuci?"*, ia cenderung melanjutkannya seperti ensiklopedia (*"Boneka biasanya terbuat dari bahan poliester..."*) alih-alih menjawab ya atau tidak.

## 5. Supervised fine-tuning (SFT) dan LoRA

Bagian 4 menghasilkan model yang paham teks panjang, tetapi belum bisa menjawab pertanyaan seperti asisten. Bagian 5 melanjutkan ke tahap pembentukan perilaku asisten secara hemat memori. **Supervised fine-tuning (SFT)** adalah tahap melatih model dasar memakai pasangan contoh instruksi dan jawaban yang baik agar ia bersikap seperti asisten. Jumlah datanya jauh lebih kecil daripada pre-training: ratusan contoh untuk tugas khusus, atau jutaan untuk asisten umum.

Begini cara kerja SFT pada satu contoh dengan 5 token pertanyaan dan 4 token jawaban:

1. Gabungkan pertanyaan \(x\) dan jawaban ideal \(y\) menjadi satu urutan sepanjang 9 token.
2. Model menghitung prediksi token berikutnya di seluruh posisi seperti biasa.
3. Terapkan **loss masking**: 5 token pertanyaan diabaikan dari hitungan error, dan hanya 4 token jawaban yang memberi pembaruan bobot.
4. Dengan cara ini, model belajar menyusun jawaban dari sebuah instruksi, bukan belajar mengulang pertanyaan pengguna.

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

### LoRA dan QLoRA

**LoRA (Low-Rank Adaptation)** adalah metode fine-tuning hemat memori yang membekukan bobot asli model dan hanya melatih dua matriks kecil tambahan. Tujuannya memangkas kebutuhan memori GPU dan mencegah rusaknya pengetahuan lama.

Begini cara kerjanya dalam 3 langkah:

1. Bekukan matriks bobot asli \(W_0\) (ukuran \(d \times k\)) sehingga tidak perlu menyimpan gradien maupun *optimizer state* (catatan tambahan milik algoritma pembaru bobot yang memakan memori besar).
2. Tambahkan dua matriks tipis \(B\) (\(d \times r\)) dan \(A\) (\(r \times k\)) dengan lebar \(r\) yang sangat kecil. Analoginya seperti menambahkan catatan revisi pada beberapa halaman alih-alih mencetak ulang seluruh buku.
3. Saat menghitung keluaran, jumlahkan hasil bobot asli dengan hasil dua matriks tipis tersebut, dikalikan faktor skala \(\alpha / r\) (dengan \(\alpha\) mengatur seberapa kuat pengaruh adapter).

$$W = W_0 + \frac{\alpha}{r} B A$$

Jumlah parameter yang dilatih turun dari \(d \cdot k\) menjadi \(r \cdot (d + k)\). Contoh hitungan (Rumus): satu matriks \(4.096 \times 4.096\) berisi 16.777.216 angka. Dengan \(r = 16\), LoRA hanya melatih \(16 \times (4.096 + 4.096) = 131.072\) angka, yaitu **0,78%**. Satu bobot dasar \(W_0\) juga bisa melayani banyak tugas hanya dengan menukar berkas adapter \(B, A\) yang kecil.

Awalnya, paper LoRA hanya memasang adapter di lapisan attention. Penelitian terbaru (*LoRA Without Regret*, Thinking Machines 2025) menunjukkan hasil lebih baik jika LoRA dipasang juga di lapisan FFN, tempat sebagian besar parameter berada (Literatur). Jika memori GPU masih sempit, **QLoRA** mengecilkan bobot dasar \(W_0\) ke 4-bit lalu melatih LoRA di atasnya.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Jebakan umum"
    Jangan memakai SFT untuk menghafalkan fakta yang sering berubah, seperti jadwal, harga, atau aturan yang rutin direvisi. Pakai SFT untuk mengatur gaya bahasa, format, dan alur kerja. Fakta yang cepat berubah lebih tepat diambil lewat pencarian dokumen (RAG).

## 6. Preference tuning: RLHF dan DPO

Bagian 5 (SFT) mengajari model contoh jawaban yang baik, tetapi tidak memberi tahu jawaban mana yang buruk. Bagian 6 memperbaiki celah tersebut lewat penyelarasan preferensi. **Preference tuning** adalah tahap penyelarasan sikap model memakai perbandingan jawaban yang disukai dan tidak disukai manusia. SFT hanya memberi contoh positif ("jawab seperti ini"), sedangkan tahap ini menambahkan sinyal negatif ("jangan jawab seperti ini").

Data preferensi dikumpulkan dalam tiga bentuk:

| Bentuk | Cara penilaian | Catatan |
|---|---|---|
| Pointwise | Tiap jawaban diberi nilai absolut (misalnya 1 sampai 5) | Sulit dijaga konsisten antar penilai manusia |
| Pairwise | Dua jawaban dibandingkan, lalu pilih yang lebih baik | Paling sering dipakai karena membandingkan jauh lebih mudah |
| Listwise | Beberapa jawaban diurutkan dari terbaik ke terburuk | Informasinya kaya, tetapi biaya pelabelannya mahal |

### RLHF: dua tahap dengan Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** menyelaraskan model dengan melatih model penilai terlebih dahulu, lalu memakai nilai tersebut untuk melatih LLM. Tujuannya mengotomatiskan penilaian manusia pada jutaan jawaban.

Begini alurnya dalam 4 langkah:

1. Kumpulkan pasangan jawaban lebih baik (\(y_w\)) dan kurang baik (\(y_l\)) untuk pertanyaan yang sama \(x\).
2. Latih **Reward Model (RM)** memakai rumus **Bradley-Terry** agar memberi skor \(r_\theta(x, y_w)\) lebih tinggi daripada \(r_\theta(x, y_l)\).
3. Minta LLM yang dilatih (\(\pi_\theta\)) menulis jawabannya sendiri (*on-policy*), lalu nilai dengan Reward Model yang dibekukan.
4. Perbarui bobot \(\pi_\theta\) agar skornya naik, sambil ditahan **penalti KL** terhadap salinan model SFT awalnya (\(\pi_\text{ref}\)).

Rumus loss untuk melatih Reward Model, dengan \(\sigma\) sebagai fungsi *sigmoid* yang mengubah selisih skor menjadi peluang antara 0 dan 1:

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Contoh angka (Rumus): jika selisih skornya \(+2\), loss-nya hanya 0,13 karena penilai sudah benar. Jika selisihnya 0, loss-nya 0,69 (ragu). Jika selisihnya \(-2\) (terbalik), loss melonjak ke 2,13 sehingga bobot dikoreksi keras.

Rumus objektif pada tahap RL, dengan \(D_\text{KL}\) mengukur seberapa jauh pilihan kata model baru menyimpang dari model SFT awal dan \(\beta\) mengatur seberapa ketat penalti tersebut:

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

Penalti KL mencegah **reward hacking**, misalnya saat model menulis jawaban super panjang hanya karena Reward Model menyukai teks panjang, padahal isinya berputar-putar.

### DPO: menyelaraskan tanpa loop RL

**DPO (Direct Preference Optimization)** menyelaraskan model langsung dari data perbandingan jawaban tanpa melatih Reward Model terpisah dan tanpa loop RL. Hasilnya jauh lebih ringan dan stabil dibanding RLHF.

Begini langkah kerjanya untuk satu pasangan data \((x, y_w, y_l)\):

1. Hitung seberapa besar peluang model sekarang (\(\pi_\theta\)) dibanding model SFT awal (\(\pi_\text{ref}\)) pada jawaban lebih baik \(y_w\).
2. Hitung rasio peluang yang sama untuk jawaban kurang baik \(y_l\).
3. Perbarui bobot \(\pi_\theta\) agar rasio untuk \(y_w\) naik dan rasio untuk \(y_l\) turun, langsung memakai rumus Bradley-Terry.

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

Penurunan matematis lengkap dari RLHF ke DPO dibahas di [halaman RL](rl.md).

| Aspek | RLHF (PPO) | DPO |
|---|---|---|
| Cara training | Dua tahap (RM lalu RL) | Satu tahap (supervised learning) |
| Model tambahan di memori | Reward model, value model, referensi | Hanya model referensi |
| Asal jawaban | Dibuat model sendiri (*on-policy*) | Dataset tetap (*off-policy*) |
| Biaya dan stabilitas | Berat, banyak hyperparameter | Ringan dan stabil |

## 7. Studi kasus tahapan training: GLM-5

Setelah seluruh tahap dibahas terpisah dari Bagian 2 sampai Bagian 6, Bagian 7 merangkai semuanya pada satu model open-weight nyata, yaitu **GLM-5** (Literatur, CME295 Lecture 3). Alurnya berjalan berurutan dari korpus umum 4K token, diperpanjang ke 200K token pada mid-training, dibentuk lewat SFT dan tiga jalur RL, lalu distabilkan lewat distilasi lintas tahap agar ilmu lamanya tidak hilang.

| Tahap | Ringkasan konfigurasi | Skala utama |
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
