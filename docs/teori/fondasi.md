# Fondasi transformer & LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) dan [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Kalau kamu pernah bertanya kenapa arsitektur transformer bisa menggeser hampir semua metode pengolahan bahasa sebelumnya, dan apa saja yang berubah sejak paper 2017 sampai LLM yang kita pakai sekarang, halaman ini merangkum seluruh ceritanya dari awal. Topik yang sudah punya eksperimen sendiri di lab cukup kita ringkas intinya di sini, lalu kita tautkan ke modul praktikumnya.

| Bagian | Pertanyaan |
|---|---|
| 0. Mulai dari nol | Apa itu token, vektor, dan bagaimana alur LLM dari teks masuk sampai keluar? |
| 1. Mengenal NLP | Apa sebenarnya NLP itu, tugasnya apa saja, dan bagaimana cara mengukurnya? |
| 2. Sebelum transformer | Kenapa one-hot, word2vec, dan RNN dulu terasa mentok? |
| 3. Self-attention | Bagaimana transformer membiarkan semua kata saling terhubung sekaligus? |
| 4. Tiga keluarga model | Apa beda BERT dan GPT, dan kenapa decoder-only yang menang? |
| 5. Scaling | Kapan memperbesar model sepadan dengan biayanya? |
| 6. Mixture of Experts | Bagaimana parameter bisa besar tanpa biaya hitung per token ikut membengkak? |
| 7. Komponen modern | Bagian mana saja dari transformer 2017 yang sudah diganti? |
| 8. Decoding | Bagaimana model memilih satu kata berikutnya? |
| 9. Prompting | Seberapa panjang konteks yang benar-benar membantu? |

## 0. Mulai dari nol: token, vektor, dan alur LLM

Sebelum membahas sejarah dan rumus, kita pegang dulu tiga konsep paling dasar yang akan terus muncul di seluruh situs ini: **token**, **vektor**, dan **alur kerja LLM**.

### Apa itu token?

Komputer pada dasarnya tidak bisa membaca huruf; ia hanya paham angka. Jadi sebelum sebuah kalimat bisa diproses model, teksnya harus dipotong dulu menjadi kepingan kecil yang disebut **token**. Satu token bisa berupa kata utuh, potongan kata, atau tanda baca, lalu setiap token diberi nomor ID dari kamus (*vocabulary*) milik model.

Sebagai gambaran, frasa `"pembelajaran mesin"` bisa dipecah menjadi 3 token `["pem", "belajaran", " mesin"]` dengan nomor ID `[142, 871, 305]`. Kenapa tidak per kata utuh saja? Karena dengan potongan kata (*subword*), kamus model tetap ringkas dan model tetap bisa membaca kata baru yang belum pernah ia temui. Kamu bisa melihat cara merakit tokenizer ini langsung di [Modul 1 · Tokenizer](../lab/modul1.md).

### Apa itu vektor (embedding)?

Begitu teks berubah menjadi nomor ID, muncul masalah baru: angka ID tidak punya makna. ID 871 tidak berarti "lebih besar" atau "lebih mirip" daripada ID 142. Supaya model bisa menangkap arti kata, setiap nomor ID diterjemahkan menjadi **vektor** (*embedding*), yaitu sederetan angka yang bekerja seperti koordinat di sebuah peta makna.

Bayangkan peta 3 dimensi yang sangat disederhanakan ini (Perkiraan, contoh ilustrasi):

| Kata | Makhluk hidup | Berbulu | Perabot |
|---|---:|---:|---:|
| kucing | 0,95 | 0,90 | 0,02 |
| anjing | 0,94 | 0,88 | 0,03 |
| meja | 0,01 | 0,02 | 0,96 |

Di peta ini, *kucing* dan *anjing* otomatis duduk berdekatan karena angka koordinatnya hampir sama, sedangkan *meja* terlempar jauh di sudut lain. Di LLM sungguhan, vektornya tentu bukan cuma 3 angka, melainkan ratusan sampai ribuan angka (di lab kita 384 angka, dan di model besar bisa 4.096 angka atau lebih). Hebatnya, tidak ada manusia yang mengisi koordinat itu secara manual; model mempelajarinya sendiri selama training.

### Alur utuh LLM dari teks masuk sampai jawaban keluar

```mermaid
flowchart TB
  subgraph S1[" "]
    direction LR
    A["1. Teks masuk<br>(prompt)"] --> B["2. Tokenisasi<br>(nomor ID)"] --> C["3. Embedding<br>+ posisi (vektor)"]
  end
  subgraph S2[" "]
    direction LR
    D["4. Blok Transformer ×N<br>(Attention + FFN)"] --> E["5. Softmax<br>(probabilitas kamus)"] --> F["6. Pilih 1 token<br>lalu ulangi"]
  end
  C --> D
  F -. "tambah ke input" .-> A
```

Kalau kita ikuti perjalanan satu prompt dari awal sampai selesai, urutannya selalu melewati 6 langkah ini:

1. **Teks masuk:** kamu mengetik prompt, misalnya `"Ibu kota Indonesia adalah"`.
2. **Tokenisasi:** prompt dipecah menjadi urutan token lalu diubah ke daftar nomor ID.
3. **Embedding + posisi:** setiap nomor ID ditukar dengan vektor maknanya, lalu ditambah informasi urutan kata.
4. **Blok Transformer (×N lapis):** di setiap lapis, *attention* membiarkan setiap token saling bertukar konteks, lalu *FFN* mengolah informasi tiap token lebih dalam.
5. **Linear + Softmax:** vektor token terakhir diubah menjadi peluang untuk semua kata di kamus (misalnya `"Jakarta"` 85%, `"Surabaya"` 3%, dan seterusnya).
6. **Decoding dan loop:** 1 kata dipilih sebagai lanjutan, ditempel ke belakang input, lalu langkah 2 sampai 6 diulang terus sampai model mengeluarkan tanda berhenti (`<eot>`).

Dengan gambaran utuh ini di kepala, bagian 1 sampai 9 di bawah akan membedah cerita di balik setiap kotak satu per satu.

## 1. Mengenal NLP dan cara mengukurnya

Setiap kali kamu menerjemahkan kalimat lewat Google Translate, melihat koreksi ejaan otomatis di ponsel, menyaring email spam, atau mengobrol dengan asisten AI, kamu sebenarnya sedang memakai hasil dari bidang **NLP** (*Natural Language Processing*). Sederhananya, NLP adalah cabang kecerdasan buatan yang melatih komputer untuk memahami, mengolah, dan menghasilkan bahasa manusia.

Supaya tidak bingung, hampir semua pekerjaan di dunia NLP bisa kita kelompokkan berdasarkan bentuk keluarannya:

| Kategori | Input → output | Contoh tugas sehari-hari | Metrik umum |
|---|---|---|---|
| Klasifikasi | teks → 1 label | filter spam, analisis sentimen, deteksi bahasa | accuracy, precision, recall, F1 |
| Klasifikasi per token | teks → label tiap token | menandai nama orang/kota (NER), jenis kata (POS) | precision/recall/F1 per token atau entitas |
| Generasi | teks → teks | terjemahan, tanya-jawab, ringkasan, menulis kode | BLEU, ROUGE, perplexity |

Bagaimana cara kita tahu apakah sebuah model NLP bekerja dengan baik? Ambil contoh nyata **filter spam email**. Misalkan dari 100 email masuk, ada 10 email spam sungguhan. Filter kita menebak 8 email sebagai spam, dan ternyata 6 di antaranya memang spam (2 lainnya email normal yang salah masuk folder spam). Dari sini muncul dua ukuran yang saling melengkapi:

- **Precision** menjawab: *"dari semua yang dituduh spam, berapa yang benar-benar spam?"* Di contoh tadi, 6 dari 8 benar (75%).
- **Recall** menjawab: *"dari semua spam sungguhan, berapa banyak yang berhasil ditangkap?"* Di contoh tadi, 6 dari 10 tertangkap (60%).
- **F1** menggabungkan keduanya lewat rata-rata harmonik supaya kita tidak bisa curang hanya dengan menaikkan salah satunya.

Kenapa kita tidak cukup melihat *accuracy* saja? Bayangkan dataset dengan 99% email normal dan 1% spam. Filter malas yang selalu menjawab "bukan spam" langsung mendapat akurasi 99%, padahal ia gagal menangkap satu pun spam (Rumus). Begitu kita cek recall untuk kelas spam, kedoknya langsung terbongkar: 0%.

Untuk tugas generasi teks seperti terjemahan atau ringkasan, urusannya lebih rumit karena satu pertanyaan bisa punya banyak jawaban benar. Metrik klasik seperti BLEU dan ROUGE membandingkan jawaban model dengan teks acuan buatan manusia, sehingga butuh label yang mahal (dibahas lengkap bersama `pass@k` dan LLM-as-a-Judge di [Evaluasi LLM dan agent](evaluasi.md)). Sebaliknya, **perplexity** tidak butuh teks acuan: ia mengukur seberapa "kaget" model saat membaca sebuah kalimat berdasarkan probabilitas yang ia keluarkan sendiri. Semakin rendah perplexity, semakin baik. Di lab nanti, kita memakai sepupu dekatnya, yaitu *loss* dan *bits-per-byte* ([Modul 2A](../lab/modul2a.md)).

## 2. Sebelum transformer: perjalanan dari kata ke vektor

```mermaid
flowchart TB
  subgraph R1[" "]
    direction LR
    A["One-hot<br>jarak sama"] --> B["Word2vec 2013<br>tanpa konteks"] --> C["RNN / LSTM<br>urutan, lupa jauh"]
  end
  subgraph R2[" "]
    direction LR
    D["Attention 2014<br>jalur langsung"] --> E["Transformer 2017<br>attention saja"] --> F["LLM<br>transformer + skala"]
  end
  C --> D
```

Sebelum transformer lahir pada 2017, para peneliti sudah mencoba beberapa generasi cara mengubah kata menjadi angka. Melihat kenapa metode lama ini mentok akan membuat desain transformer terasa jauh lebih masuk akal.

### One-hot: ketika semua kata terasa asing satu sama lain

Ide paling awal sangat sederhana: kalau kamus berisi V kata, setiap kata diwakili vektor sepanjang V yang isinya nol semua kecuali satu angka 1 di posisinya. Dengan kamus `[teddy, bear, soft, book]`, kata `"bear"` menjadi `[0, 1, 0, 0]`. Sayangnya, dua vektor one-hot yang berbeda selalu tegak lurus, sehingga *cosine similarity* antar kata selalu 0 (Rumus). Di mata model, kata `"bear"` sama asingnya terhadap `"teddy"` maupun terhadap `"book"`.

### Word2vec: mulai belajar makna kata

Pada 2013, Word2vec membawa ide segar lewat tugas tebak-tebakan sederhana. Varian CBOW melatih jaringan kecil menebak kata tengah dari kata-kata di sekitarnya, sementara skip-gram melakukan kebalikannya. Sebenarnya yang kita incar bukan hasil tebakannya, melainkan bobot lapisan tersembunyinya. Bobot itulah yang menjadi embedding tiap kata, dengan dimensi d yang jauh lebih kecil daripada ukuran kamus V.

Hasilnya cukup memukau karena hubungan maknanya ikut tertangkap: vektor `"king" − "man" + "woman"` mendarat paling dekat ke `"queen"` (Literatur, Mikolov dkk. 2013). Meski begitu, Word2vec masih tersandung dua hal: ia tidak peduli urutan kata, dan satu kata hanya boleh punya satu vektor tetap. Akibatnya, kata `"bank"` pada *"tepi bank sungai"* dan *"menabung di bank"* terpaksa mendapat vektor yang sama persis.

### RNN dan LSTM: urutan masuk, tapi ingatan cepat bocor

Untuk menangkap urutan kalimat, peneliti beralih ke RNN (*Recurrent Neural Network*) yang membaca kata satu per satu sambil membawa *hidden state* sebagai catatan ingatan sementara. LSTM kemudian menambahkan *cell state* agar informasi penting bisa bertahan lebih lama.

Namun begitu kalimat makin panjang, muncul masalah di gradien. Saat backpropagation mundur melewati banyak langkah waktu, gradien dikalikan berkali-kali dengan faktor yang sama. Faktor 0,9 yang dikalikan 50 kali langsung menyusut menjadi ±0,005, sedangkan faktor 1,1 yang dikalikan 50 kali meledak menjadi ±117 (Rumus). Kasus pertama membuat model melupakan kata-kata di awal kalimat (*vanishing gradient*), dan kasus kedua membuat training tidak stabil (*exploding gradient*). Ditambah lagi, karena RNN wajib membaca satu kata demi satu kata secara berurutan, ia sangat lambat dan tidak bisa diparalelkan di GPU.

Mekanisme **Attention** (Bahdanau dkk. 2014) awalnya hadir sebagai tambalan untuk RNN: daripada memaksa decoder mengandalkan satu ringkasan ingatan, decoder diberi jalan pintas untuk langsung melirik kata-kata input yang paling relevan.

## 3. Self-attention dan transformer encoder-decoder

Tiga tahun kemudian, paper *Attention Is All You Need* (Vaswani dkk. 2017) mengambil langkah berani: membuang RNN sepenuhnya dan hanya menyisakan attention. Di dalam **self-attention**, setiap token menghitung representasi barunya dengan melihat seluruh token lain sekaligus lewat tiga proyeksi:

| Proyeksi | Peran | Analogi |
|---|---|---|
| Query (Q) | milik token yang sedang dihitung | "saya sedang mencari informasi apa?" |
| Key (K) | milik tiap token yang bisa dilihat | "saya punya informasi tentang apa?" |
| Value (V) | isi informasi yang akan diambil | "ini isi informasinya" |

Ketiga vektor ini diperoleh dengan mengalikan embedding X terhadap matriks bobot yang dipelajari: \(Q = XW_q\), \(K = XW_k\), dan \(V = XW_v\). Setelah itu, seluruh bobot perhatian dihitung dalam satu rumus ringkas:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Perkalian \(QK^\top\) menghasilkan tabel skor berukuran n × n yang membandingkan setiap query dengan setiap key. Softmax per baris mengubah skor itu menjadi bobot peluang yang jumlahnya 1. Pembagian dengan \(\sqrt{d_k}\) mencegah skor membengkak saat dimensi head besar; tanpa skala ini, softmax menjadi terlalu tajam dan gradien mengecil. Dalam praktiknya, *multi-head attention* mengulang proses ini sebanyak h kali secara paralel dengan sudut pandang berbeda, menggabungkan hasilnya, lalu memproyeksikannya kembali ke `d_model`. Kalau ingin melihat hitungan angkanya langkah demi langkah pada 6 token, mampir ke [Modul 2A](../lab/modul2a.md).

Karena semuanya berbentuk perkalian matriks besar, semua token bisa diproses serentak di GPU. Itulah alasan utama kenapa transformer melesat jauh lebih cepat dilatih daripada RNN.

<div class="viz" data-viz="attention"></div>

### Arsitektur encoder-decoder

Transformer versi 2017 awalnya dirancang untuk menerjemahkan bahasa, sehingga memiliki dua tumpukan blok utama: encoder untuk membaca kalimat sumber, dan decoder untuk menulis terjemahannya.

```mermaid
flowchart LR
  subgraph ENC["Encoder ×N"]
    E1["Self-attention<br>dua arah"] --> E2[FFN]
  end
  subgraph DEC["Decoder ×N"]
    D1["Masked self-attention<br>hanya ke kiri"] --> D2["Cross-attention<br>Q dari decoder, K/V dari encoder"] --> D3[FFN]
  end
  IN["Kalimat sumber<br>+ posisi"] --> ENC
  OUT["Token yang sudah dihasilkan<br>+ posisi"] --> DEC
  ENC -- "K, V" --> D2
  DEC --> L["Linear + softmax<br>probabilitas token berikutnya"]
```

| Komponen | Fungsi |
|---|---|
| Self-attention encoder | semua token input saling melihat, baik ke kiri maupun ke kanan |
| Masked self-attention decoder | setiap token hanya boleh melihat dirinya sendiri dan token sebelumnya |
| Cross-attention | decoder bertanya "kata sumber mana yang paling cocok untuk kata yang sedang saya tulis?" |
| FFN | jaringan per token dengan lapisan tersembunyi lebih lebar daripada `d_model` |
| Positional encoding | menyuntikkan informasi urutan, karena attention sendiri tidak peduli posisi kata |
| Linear + softmax | mengubah vektor terakhir menjadi peluang atas seluruh kamus |

Saat menerjemahkan `"A cute teddy bear is reading."`, alurnya berjalan seperti ini:

1. Pecah kalimat menjadi token lalu pasang penanda awal dan akhir (`[BOS]`, `[EOS]`).
2. Ubah setiap token menjadi embedding dan tambahkan informasi posisi (matriks n × `d_model`).
3. Encoder (N lapis) mengolah kalimat sumber menjadi representasi yang sadar konteks.
4. Decoder mulai dari `[BOS]`: menjalankan masked self-attention, lalu cross-attention ke hasil encoder, lalu FFN.
5. Lapisan linear + softmax menghasilkan peluang kata terjemahan pertama; kata terpilih dimasukkan kembali ke decoder.
6. Ulangi langkah 4–5 sampai model mengeluarkan `[EOS]`.

### Label smoothing

Dalam bahasa sehari-hari, satu awalan kalimat sering punya banyak lanjutan yang sama-sama masuk akal, misalnya *"what a great day"*, *"lecture"*, atau *"book"*. **Label smoothing** melunakkan target one-hot yang kaku dengan memberi nilai \(1 - \varepsilon\) pada kata benar dan membagi rata \(\varepsilon / (V - 1)\) ke kata lainnya. Pada kamus 4 kata dengan ε = 0,1, target `[1, 0, 0, 0]` berubah menjadi `[0,9; 0,033; 0,033; 0,033]` (Rumus). Model menjadi sedikit lebih rendah hati, dan paper transformer melaporkan skor BLEU ikut naik karenanya (Literatur, Vaswani dkk. 2017).

## 4. Tiga keluarga model: encoder-decoder, encoder-only, decoder-only

Dari arsitektur 2017 tadi, penelitian LLM kemudian bercabang menjadi tiga keluarga besar:

| Keluarga | Bagian yang dipakai | Cara kerja | Contoh terkenal |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | teks ke teks; kalimat input dibaca dua arah | T5, mT5 |
| Encoder-only | encoder saja | embedding kalimat diproyeksikan ke label kelas | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder tanpa cross-attention | semua tugas jadi prediksi token berikutnya | seri GPT, hampir semua LLM modern |

### BERT: kuat membaca konteks dari dua arah

BERT (Devlin dkk. 2018) hanya mengambil bagian encoder. Karena self-attention di encoder bebas melihat ke kiri dan ke kanan sekaligus, representasinya disebut *bidirectional*. BERT memakai tokenizer WordPiece dengan kamus ±30.000 token (Literatur, paper BERT) serta tiga token khusus:

| Token | Fungsi |
|---|---|
| `[CLS]` | dipasang di awal input; vektor akhirnya merangkum seluruh kalimat untuk klasifikasi |
| `[SEP]` | memisahkan kalimat A dan kalimat B, sekaligus menutup input |
| `[MASK]` | menyembunyikan token yang harus ditebak saat latihan MLM |

Embedding input BERT menggabungkan token embedding, posisi, dan segmen (kalimat A atau B). Menariknya, BERT dilatih memakai dua tugas yang labelnya bisa dibuat otomatis dari teks mentah:

| Tugas | Cara kerja |
|---|---|
| MLM (masked language modeling) | 15% token dipilih: 80% ditutup `[MASK]`, 10% diganti kata acak, 10% dibiarkan utuh; model menebak kata aslinya |
| NSP (next sentence prediction) | diberi dua kalimat (50% memang berurutan, 50% acak); model menebak dari `[CLS]` apakah B benar lanjutan A |

Angka-angka ini berasal dari paper BERT (Literatur). Pembagian 80/10/10 dipakai supaya model tidak terlalu manja pada token `[MASK]` yang nanti tidak pernah muncul saat fine-tuning. Ukuran populernya adalah BERT-base (12 layer, hidden 768, 12 head, ±110 juta parameter) dan BERT-large (24 layer, hidden 1024, 16 head, ±340 juta parameter) (Literatur, paper BERT). Untuk tugas seperti sentimen, BERT tinggal ditambah satu lapisan klasifikasi di atas `[CLS]` lalu di-fine-tune. Kelemahannya, setiap tugas butuh fine-tuning terpisah, dan BERT tidak dirancang untuk menulis teks panjang dari nol.

### GPT: menyatukan semua tugas menjadi "tebak kata berikutnya"

Keluarga GPT memilih jalur sebaliknya: hanya memakai decoder, lalu merumuskan semua tugas sebagai teks ke teks. Mau analisis sentimen? Cukup tulis prompt *"Apakah kalimat ini positif atau negatif? …"*. Fine-tuning masih berguna untuk menajamkan hasil, tapi tidak lagi wajib untuk setiap tugas baru.

| Aspek | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention pada input | dua arah | causal (hanya ke kiri) |
| Attention pada output | causal | causal |
| Perlakuan input | lewat encoder terpisah | satu urutan yang sama dengan output |
| Paling cocok untuk | pasangan sumber → target yang jelas | segala tugas, termasuk percakapan |

Pada akhirnya, decoder-only mendominasi dunia LLM karena desainnya paling sederhana: satu urutan teks, satu fungsi loss, dan sangat mudah diskalakan. Seluruh lab di situs ini memakai arsitektur decoder-only sejak [Modul 2A](../lab/modul2a.md).

## 5. Scaling: kapan memperbesar model sepadan?

Pada 2020, Kaplan dkk. menemukan pola yang mengejutkan: loss model turun dengan sangat teratur mengikuti hukum pangkat setiap kali jumlah parameter, jumlah token latih, dan anggaran compute dinaikkan. Model yang lebih besar juga lebih hemat data karena butuh lebih sedikit token untuk mencapai loss yang sama. Temuan inilah yang memicu perlombaan membuat model raksasa pada 2020–2022.

!!! note "FLOPs vs FLOPS"
    Dua istilah ini sering tertukar karena bedanya cuma huruf besar dan kecil. **FLOPs** (s kecil) berarti jumlah total operasi hitung yang dikerjakan, sedangkan **FLOPS** (atau FLOP/s) berarti kecepatan hitung per detik milik hardware. Melatih LLM besar menghabiskan sekitar \(10^{25}\) FLOPs (Literatur, L2). Di lab kita, kecepatan nyata GPU diukur langsung di [Modul 0](../lab/modul0.md).

Dua tahun kemudian, Hoffmann dkk. (2022) mengajukan pertanyaan yang lebih tajam: kalau anggaran compute kita tetap, lebih untung memperbesar model atau menambah data latih? Ternyata keduanya harus naik berimbang, dengan titik manis sekitar **20 token training per parameter**. Buktinya sangat telak: model Chinchilla (70B parameter, dilatih 1,4 triliun token) mengalahkan Gopher (280B parameter) yang menghabiskan anggaran compute sama (Literatur, paper Chinchilla). Banyak model keluaran 2022 ternyata *undertrained*: badannya terlalu besar untuk porsi datanya.

Anggaran compute training bisa ditaksir cepat lewat rumus:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

dengan N jumlah parameter dan D jumlah token. Jadi model 1 miliar parameter di titik Chinchilla butuh ±20 miliar token, dengan biaya \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}\) FLOPs (Rumus).

Satu catatan penting di dunia nyata: titik Chinchilla hanya optimal untuk biaya **training**. Kalau model akan melayani jutaan request pengguna, model yang lebih kecil jauh lebih murah saat inference. Karena itu banyak tim sekarang sengaja melatih model kecil jauh melewati 20 token per parameter. Kamu bisa melihat eksperimen iso-FLOP Chinchilla mini ini langsung di [Modul 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

Kalau kamu punya soal kalkulus, lebih masuk akal bertanya ke satu guru matematika daripada memanggil seluruh guru di sekolah. **Mixture of Experts (MoE)** membawa ide yang sama ke dalam transformer: untuk setiap token, hanya sebagian kecil jaringan yang diaktifkan. Hasilnya, kapasitas parameter total bisa sangat besar sementara biaya hitung per token tetap ringan.

| Jenis | Cara kerja | Output |
|---|---|---|
| Dense MoE | semua expert ikut dihitung, router hanya memberi bobot | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router memilih top-k expert saja, sisanya dilewati | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLM modern memakai *sparse MoE*. Yang dipecah menjadi beberapa expert adalah lapisan FFN (karena sebagian besar hitungan terjadi di sana), sementara lapisan attention tetap dipakai bersama. Router menentukan jalur setiap token dan ikut dilatih lewat backpropagation.

```mermaid
flowchart LR
  T[token] --> R{router}
  R -- "skor tertinggi" --> E2[expert 2]
  R -- "skor kedua" --> E5[expert 5]
  R -. dilewati .-> E1[expert 1]
  R -. dilewati .-> E3[expert 3]
  S["shared expert<br>selalu aktif"]
  T --> S
  E2 --> SUM((Σ))
  E5 --> SUM
  S --> SUM
```

### Routing collapse dan load-balancing loss

MoE punya satu jebakan klasik. Saat awal training, expert yang kebetulan sering terpilih akan menerima lebih banyak update, jadi makin pintar, lalu makin sering dipilih lagi. Lama-lama hampir semua token menumpuk di satu expert sementara expert lain menganggur. Fenomena ini disebut **routing collapse**. Solusinya adalah menambahkan *load-balancing loss* agar beban token tetap tersebar merata (Literatur, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

Di sini N adalah jumlah expert, \(f_i\) fraksi token yang benar-benar masuk ke expert i, dan \(P_i\) rata-rata probabilitas router untuk expert i. Coba lihat bedanya pada 4 expert (Rumus):

| Kondisi | \(f\) dan \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| merata | 0,25 untuk tiap expert | 4 × (4 × 0,25 × 0,25) = 1 |
| collapse ke satu expert | 1 untuk expert 1, 0 untuk lainnya | 4 × 1 = 4 |

Begitu terjadi collapse, nilai loss melonjak empat kali lipat sehingga gradien memaksa router membagi beban lagi. Karena langkah memilih top-k bersifat diskrit dan tidak bisa diturunkan, \(f_i\) diperlakukan sebagai konstanta dan gradien dialirkan lewat \(P_i\). Efek routing collapse dengan dan tanpa load-balancing loss ini diukur langsung di [Modul 5](../lab/modul5.md).

### Tren desain MoE

- **Shared expert:** satu atau beberapa expert yang selalu menyala untuk menangani pengetahuan umum, sehingga expert spesialis tidak perlu mempelajari ulang hal dasar yang sama.
- **Fine-grained expert:** memecah menjadi banyak expert kecil daripada 8 atau 16 expert gemuk. DeepSeek-V3 memakai 256 expert routed + 1 shared dengan 8 aktif per token (total 671B parameter, hanya 37B yang aktif) (Literatur, paper DeepSeek-V3). Kimi K2 memakai 384 expert dengan total ±1T parameter dan 32B aktif (Literatur, paper Kimi K2).
- Generasi awal seperti Mixtral 8x7B memakai 8 expert dengan top-2 (Literatur, paper Mixtral).

Karena hukum Chinchilla diturunkan dari model dense, tim yang membangun MoE biasanya menjalankan uji skala kecil sendiri untuk menentukan jumlah expert terbaik.

## 7. Komponen yang diganti di LLM modern

Jika kita bandingkan transformer asli 2017 dengan LLM modern, ada empat komponen utama yang hampir selalu diperbarui:

| Komponen | Transformer 2017 | LLM sekarang | Dibahas di |
|---|---|---|---|
| Posisi | sinusoidal, ditambahkan ke embedding | RoPE, memutar Q dan K di attention | [Modul 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Modul 3](../lab/modul3.md) |
| Normalisasi | post-norm + LayerNorm | pre-norm + RMSNorm | [Modul 4](../lab/modul4.md) |
| FFN | dense | dense atau MoE | [Modul 5](../lab/modul5.md) |

**Posisi.** Self-attention pada dasarnya tidak mengenal urutan kata, sehingga posisi wajib disuntikkan. Cara lama menambahkan vektor posisi di lapisan paling bawah, akibatnya sinyal posisi ikut terbawa ke FFN yang sebenarnya tidak membutuhkannya. **RoPE** bekerja langsung di dalam attention dengan memutar Q dan K sehingga skor perhatian otomatis bergantung pada jarak antar token. Empat metode posisi (learned, sinusoidal, RoPE, ALiBi) beserta perpanjangan konteks dengan YaRN diuji di [Modul 2B](../lab/modul2b.md).

**Attention.** *Sliding window* membatasi setiap token agar hanya melirik w token terakhir, memangkas biaya dari O(n²) menjadi O(n·w). Jangkauannya tetap jauh karena lapisan saling menumpuk: di lapisan kedua, sebuah token melihat token yang sudah melihat w token sebelumnya. Mistral 7B dengan 32 lapisan dan window 4.096 secara teori bisa menjangkau 32 × 4.096 = 131.072 token (Literatur dan Rumus, paper Mistral 7B). Gemma 2 menggabungkan lapisan lokal (window 4.096) dan global secara berselang-seling (Literatur, paper Gemma 2). Sementara itu, GQA dan MQA mengecilkan ukuran KV cache dengan berbagi key/value lintas beberapa head. Semuanya diukur langsung di [Modul 3](../lab/modul3.md).

**Normalisasi.** Ada dua keputusan di sini: letaknya di dalam blok, dan rumus normalisasinya.

| | Post-norm (2017) | Pre-norm (sekarang) |
|---|---|---|
| Rumus | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Jalur residual | ikut dinormalisasi | lewat bersih tanpa hambatan |
| Dampak | gradien tersendat, model dalam sulit stabil | gradien mengalir lancar, training jauh lebih stabil |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm menghitung rata-rata dan varians lalu memakai dua parameter (γ dan β), sedangkan RMSNorm melewati perhitungan rata-rata dan hanya memakai γ sehingga lebih ringan dengan kualitas setara. Perbandingan pre-norm, post-norm, dan RMSNorm beserta uji stabilitas gradiennya diukur lengkap di [Modul 4](../lab/modul4.md).

## 8. Decoding: bagaimana model memilih kata berikutnya

Di ujung decoder, vektor token terakhir diproyeksikan menjadi angka mentah (*logit*) untuk setiap kata di kamus, lalu softmax mengubahnya menjadi probabilitas. Nah, strategi **decoding** menentukan bagaimana satu token dipilih dari daftar probabilitas tersebut:

| Strategi | Cara kerja | Sifat |
|---|---|---|
| Greedy | selalu pilih peluang tertinggi | deterministik; optimal per langkah, belum tentu menghasilkan kalimat terbaik |
| Beam search | melacak k jalur kalimat terbaik sekaligus | deterministik, tetapi lebih mahal |
| Top-k sampling | mengacak hanya dari k kandidat teratas | bervariasi |
| Top-p (nucleus) sampling | mengambil himpunan kandidat terkecil dengan jumlah peluang ≥ p | bervariasi; jumlah kandidat otomatis menyesuaikan bentuk distribusi |

Coba lihat contoh peluang `[0,5; 0,2; 0,15; 0,1; 0,05]` (Rumus). Dengan top-k (k = 2), model selalu membatasi pilihan ke 2 kata teratas. Dengan top-p (p = 0,8), model memakai 3 kandidat karena baru pada 0,5 + 0,2 + 0,15 = 0,85 jumlah peluangnya melewati 0,8. Kalau distribusinya sedang ragu-ragu dan merata, top-p otomatis membuka lebih banyak pilihan kata.

### Temperature

Sebelum memilih token, kita bisa mengatur seberapa "berani" atau "hati-hati" distribusi peluangnya lewat parameter **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Lihat efeknya pada tiga logit `[2, 1, 0]` (Rumus):

| T | Probabilitas | Sifat |
|---|---|---|
| 0,5 | 0,867 · 0,117 · 0,016 | tajam, mendekati greedy |
| 1 | 0,665 · 0,245 · 0,090 | softmax standar |
| 2 | 0,506 · 0,307 · 0,186 | datar, lebih acak dan kreatif |

Coba mainkan strategi Greedy, Top-k, Top-p, dan slider Temperature di bawah ini untuk melihat langsung kandidat mana yang bertahan dan mana yang tersaring:

<div class="viz" data-viz="decoding"></div>

Tugas yang menuntut jawaban konsisten (seperti ringkasan atau LLM penilai) biasanya memakai T rendah. Di lab kita, fungsi generate GPT mini memakai T = 0,8 dengan top-k 50 ([Modul 2A](../lab/modul2a.md)).

### Kenapa T = 0 pun tidak selalu deterministik?

Di atas kertas, kalau bobot dan inputnya sama serta T = 0, jawabannya seharusnya selalu identik. Kenyataannya di server produksi, request kita digabung ke dalam satu batch bersama request pengguna lain. Masalahnya, penjumlahan bilangan floating point tidak bersifat asosiatif: pada float64, \((10^{20} + 1) - 10^{20} = 0\), padahal seharusnya 1 (Rumus). Perubahan ukuran batch menggeser urutan penjumlahan di kernel GPU, sehingga skor tipis bisa berbalik. Thinking Machines Lab (2025) menunjuk kernel yang tidak *batch-invariant* sebagai biang keladinya.

### Guided decoding

Menulis instruksi *"jawab dalam format JSON"* biasanya berhasil, tapi tetap ada peluang model menyelipkan satu kalimat pengantar yang merusak parser. **Guided decoding** mengunci daftar token yang boleh dipilih di tiap langkah mengikuti tata bahasa formatnya (misalnya karakter pertama wajib `{`), sehingga struktur output dijamin valid.

## 9. Prompting dan jendela konteks

*Context window* adalah seluruh token yang masuk ke model saat memprediksi kata berikutnya, mencakup prompt sekaligus jawaban yang sudah terlanjur ditulis. Jadi output yang panjang ikut memakan jatah konteks. Model besar sekarang bisa menerima input sekitar 1 juta token dan menghasilkan output sekitar 100 ribu token (Literatur, L2).

Sebagai pegangan cepat untuk teks Inggris (Perkiraan, dari L2):

| Patokan | Nilai |
|---|---|
| 1 token | ±0,75 kata |
| 1 halaman | ±400 kata ≈ 500 token |
| 10.000 token | satu laporan teknis |
| 100.000 token | satu buku utuh |

Untuk teks bahasa Indonesia, jumlah token per katanya biasanya lebih tinggi; perbandingan nyatanya antar tokenizer diukur di [Modul 1](../lab/modul1.md).

**Context rot.** Jendela konteks yang lega bukan berarti kita boleh menjejalkan semua dokumen ke dalamnya. Semakin penuh konteks, semakin mudah model kehilangan fokus pada satu fakta kecil di dalamnya. Pada uji *needle in a haystack*, akurasi mengambil satu fakta turun drastis di konteks sangat panjang, terutama bila fakta itu terselip di tengah dokumen (Literatur, L2). Itulah sebabnya teknik seperti [RAG](agents.md) memilih menyaring potongan teks yang relevan saja.

| Teknik | Cara kerja | Catatan praktis |
|---|---|---|
| Zero-shot | langsung bertanya tanpa contoh | paling hemat token |
| Few-shot (in-context learning) | menyertakan beberapa contoh tanya-jawab di prompt | menambah token; makin jarang perlu karena instruksi jelas sering sudah cukup |
| Chain of thought | meminta model menuliskan langkah berpikirnya dulu | menaikkan akurasi; idenya berkembang menjadi [model reasoning](rl.md) |
| Self-consistency | menghasilkan beberapa jalur penalaran lalu mengambil suara terbanyak | lebih stabil, tapi biaya token berlipat |

## Ringkasan: resep LLM modern

| Lapisan | Pilihan umum | Alasan |
|---|---|---|
| Tokenizer | subword (BPE), kamus besar | menyeimbangkan kata tak dikenal vs panjang urutan |
| Arsitektur | decoder-only | sederhana, semua tugas menjadi teks ke teks |
| Posisi | RoPE | hanya bekerja di attention, sadar jarak, tanpa parameter ekstra |
| Attention | GQA + campuran sliding window dan global | KV cache hemat, biaya hitung lebih rendah |
| Normalisasi | pre-norm + RMSNorm | gradien stabil dan hitungan ringan |
| FFN | dense atau MoE | MoE memberi parameter besar dengan compute per token tetap kecil |
| Training | ±20 token per parameter, atau lebih jika inference harus murah | optimal terhadap anggaran compute |
| Decoding | sampling (temperature, top-p), guided decoding untuk format ketat | luwes namun tetap terkendali |

Seluruh resep modern ini kita rakit dan adu langsung melawan resep GPT-2 klasik di [Modul 7 · Penutup](../lab/modul7.md). Kalau ingin melihat bagaimana model dasar dilanjutkan lewat mid-training, SFT, LoRA, dan alignment, lanjut ke halaman [Training bertahap](training.md).

## Soal latihan

??? question "1. Kenapa cosine similarity dua kata one-hot selalu 0?"
    Dua vektor one-hot yang berbeda punya angka 1 di posisi yang berbeda, sehingga dot product-nya selalu 0. Karena cosine similarity adalah dot product dibagi panjang kedua vektor, hasilnya juga 0. Akibatnya semua kata dianggap sama jauhnya.

??? question "2. Tanpa pembagian √d_k, apa yang terjadi pada softmax saat dimensi head besar?"
    Dot product dua vektor acak membesar seiring dimensi, jadi rentang skor makin lebar. Softmax dari skor yang terlalu lebar mendekati one-hot: hampir semua bobot jatuh ke satu token dan gradien untuk token lain nyaris nol. Pembagian √d_k mengembalikan skor ke skala yang aman.

??? question "3. Model 7 miliar parameter: berapa token training menurut titik Chinchilla, dan berapa FLOPs-nya?"
    Sekitar 20 × 7 × 10⁹ = 1,4 × 10¹¹ token. Biayanya 6 × 7 × 10⁹ × 1,4 × 10¹¹ ≈ 5,9 × 10²¹ FLOPs.

??? question "4. Dalam MoE, kenapa loss load-balancing memakai P_i untuk gradien, bukan f_i?"
    \(f_i\) berasal dari pemilihan top-k, yang merupakan operasi diskrit dan tidak bisa diturunkan. \(P_i\) adalah rata-rata probabilitas softmax router yang mulus dan bisa diturunkan, jadi gradien mengalir lewat \(P_i\).

??? question "5. Probabilitas token [0,6; 0,3; 0,1]. Berapa kandidat yang dipakai top-p dengan p = 0,8?"
    Dua kandidat: 0,6 belum mencapai 0,8, sedangkan 0,6 + 0,3 = 0,9 sudah melewatinya.

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/); [Lecture 1](https://www.youtube.com/watch?v=Ub3GoFaUcds), [Lecture 2](https://www.youtube.com/watch?v=GaIeu3npx04).
- Mikolov dkk. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Bahdanau dkk. (2014). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473).
- Vaswani dkk. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Devlin dkk. (2018). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- Raffel dkk. (2019). [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)](https://arxiv.org/abs/1910.10683).
- Kaplan dkk. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361).
- Hoffmann dkk. (2022). [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556).
- Shazeer dkk. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538).
- Fedus dkk. (2021). [Switch Transformers](https://arxiv.org/abs/2101.03961).
- Jiang dkk. (2024). [Mixtral of Experts](https://arxiv.org/abs/2401.04088).
- DeepSeek-AI (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437).
- Kimi Team (2025). [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534).
- Su dkk. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- Press dkk. (2021). [Train Short, Test Long: Attention with Linear Biases (ALiBi)](https://arxiv.org/abs/2108.12409).
- Beltagy dkk. (2020). [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150).
- Jiang dkk. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825).
- Gemma Team (2024). [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118).
- Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150).
- Ainslie dkk. (2023). [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245).
- Xiong dkk. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745).
- Zhang & Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
- Holtzman dkk. (2019). [The Curious Case of Neural Text Degeneration (top-p)](https://arxiv.org/abs/1904.09751).
- He, Thinking Machines Lab (2025). [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).
- Brown dkk. (2020). [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165).
- Wei dkk. (2022). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903).
- Wang dkk. (2022). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171).
