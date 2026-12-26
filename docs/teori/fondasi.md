# Fondasi transformer & LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) dan [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Materi disusun ulang secara mandiri tanpa mengambil tangkapan layar slide.

Mengapa arsitektur transformer menggantikan hampir semua metode pemrosesan bahasa sebelumnya? Apa saja yang berubah sejak arsitektur transformer pertama kali diperkenalkan dalam paper *Attention Is All You Need* (2017) hingga LLM modern? Halaman ini menjawab keduanya dari dasar. Topik yang memiliki eksperimen sendiri diringkas di sini dan ditautkan ke halaman lab terkait.

## Kamus singkat

Sembilan istilah berikut sering digunakan di seluruh halaman ini:

| Istilah | Arti sederhana |
|---|---|
| **NLP** (*Natural Language Processing*) | bidang ilmu yang melatih komputer memahami dan menghasilkan bahasa manusia |
| **Token** | potongan teks (kata, bagian kata, atau tanda baca) yang diberi nomor ID |
| **Vektor / Embedding** | daftar angka seperti koordinat peta yang mewakili makna sebuah token |
| **Self-attention** | mekanisme agar setiap kata dapat merujuk kata lain dalam kalimat untuk menangkap konteks |
| **Transformer** | arsitektur jaringan saraf berbasis attention yang menjadi dasar hampir semua LLM modern |
| **Encoder & Decoder** | *encoder* membaca teks secara utuh; *decoder* menulis teks satu kata demi satu kata |
| **Parameter** | jutaan hingga miliaran angka bobot di dalam model yang dipelajari saat training |
| **Loss & Perplexity** | ukuran seberapa sering model meleset saat memprediksi; makin kecil angkanya, makin baik |
| **Decoding** | cara model memilih 1 kata berikutnya dari daftar peluang di kamus |

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [0. Mulai dari nol](#0-mulai-dari-nol-token-vektor-dan-alur-llm) | Apa itu token, vektor, dan bagaimana alur kerja LLM? |
| [1. Mengenal NLP](#1-mengenal-nlp-dan-cara-mengukurnya) | Apa itu NLP, apa saja jenis tugasnya, dan bagaimana cara mengukurnya? |
| [2. Sebelum transformer](#2-sebelum-transformer-perjalanan-dari-kata-ke-vektor) | Mengapa metode lama seperti one-hot, word2vec, dan RNN memiliki keterbatasan? |
| [3. Self-attention](#3-self-attention-dan-transformer-encoder-decoder) | Bagaimana transformer menghubungkan semua kata secara bersamaan? |
| [4. Tiga keluarga model](#4-tiga-keluarga-model-encoder-decoder-encoder-only-decoder-only) | Apa perbedaan BERT dan GPT, dan mengapa arsitektur GPT yang mendominasi? |
| [5. Scaling](#5-scaling-kapan-memperbesar-model-sepadan) | Kapan memperbesar model sepadan dengan biayanya? |
| [6. Mixture of Experts](#6-mixture-of-experts-moe) | Bagaimana model memiliki parameter besar tanpa biaya hitung per token ikut membesar? |
| [7. Komponen modern](#7-komponen-yang-diganti-di-llm-modern) | Bagian apa dari arsitektur Transformer (2017) yang telah diperbarui? |
| [8. Decoding](#8-decoding-cara-model-memilih-kata-berikutnya) | Bagaimana model memilih satu kata berikutnya? |
| [9. Prompting](#9-prompting-dan-jendela-konteks) | Seberapa panjang konteks yang benar-benar bermanfaat? |

## 0. Mulai dari nol: token, vektor, dan alur LLM

Sebelum membahas sejarah dan rumus, kita pahami dulu tiga konsep dasar. Ketiga konsep ini menjadi dasar bagi seluruh materi di panduan ini: **token**, **vektor**, dan **alur kerja LLM**.

### Apa itu token?

Komputer tidak dapat membaca huruf secara langsung. Ia hanya memproses angka. Sebelum diolah, teks dipotong menjadi unit kecil bernama **token**.

Satu token dapat berupa kata utuh, potongan kata, atau tanda baca. Setiap token lalu diberi nomor ID dari kamus model. Sebagai contoh, `"pembelajaran mesin"` dapat dipecah menjadi 3 token `["pem", "belajaran", " mesin"]` dengan ID `[142, 871, 305]`.

Mengapa digunakan potongan kata (*subword*)? Cara ini menjaga ukuran kamus tetap ringkas, sekaligus memungkinkan model memproses kata baru. Cara membangun tokenizer dibahas lengkap di [Modul 1 · Tokenizer](../lab/modul1.md).

### Apa itu vektor (embedding)?

Nomor ID saja belum membawa makna. ID 871 tidak berarti "lebih besar" atau "lebih mirip" daripada ID 142. Agar model dapat membandingkan makna kata, setiap ID dipetakan menjadi **vektor** (*embedding*).

Vektor bekerja seperti koordinat di sebuah peta makna. Berikut contoh peta 3 dimensi yang disederhanakan (Perkiraan, contoh ilustrasi):

| Kata | Makhluk hidup | Berbulu | Perabot |
|---|---:|---:|---:|
| kucing | 0,95 | 0,90 | 0,02 |
| anjing | 0,94 | 0,88 | 0,03 |
| meja | 0,01 | 0,02 | 0,96 |

Di peta ini, *kucing* dan *anjing* berada berdekatan karena koordinatnya mirip. Sementara itu, *meja* berada jauh di sudut lain.

Pada LLM sungguhan, satu vektor tidak hanya berisi 3 angka. Ukurannya mencapai ratusan hingga ribuan angka (di lab kita 384 angka; di model besar 4.096 angka atau lebih). Seluruh angka ini tidak diisi secara manual, melainkan dipelajari otomatis oleh model selama training.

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

Setiap kali prompt dikirim, teks melewati 6 langkah berikut:

1. **Teks masuk:** pengguna menuliskan prompt, misalnya `"Ibu kota Indonesia adalah"`.
2. **Tokenisasi:** prompt dipotong menjadi urutan token, lalu diubah menjadi daftar nomor ID.
3. **Embedding + posisi:** setiap ID ditukar dengan vektor maknanya, lalu diberi penanda urutan posisi.
4. **Blok Transformer (×N lapis):** lapisan *attention* memungkinkan setiap kata bertukar konteks. Setelah itu, *FFN* memproses vektor tiap kata lebih lanjut.
5. **Linear + Softmax:** vektor kata terakhir diubah menjadi peluang bagi seluruh kamus (misalnya `"Jakarta"` 85%, `"Surabaya"` 3%).
6. **Decoding dan loop:** model memilih 1 kata lanjutan lalu menambahkannya di belakang input. Langkah 2 sampai 6 diulang hingga muncul token berhenti (`<eot>`).

Dengan peta alur ini, bagian 1 sampai 9 akan membahas setiap komponen secara bertahap.

## 1. Mengenal NLP dan cara mengukurnya

Layanan sehari-hari seperti Google Translate, pemeriksa ejaan di ponsel, filter spam email, dan asisten AI semuanya termasuk dalam bidang **NLP** (*Natural Language Processing*). Singkatnya, NLP adalah bidang yang melatih komputer untuk memahami dan menghasilkan bahasa manusia.

Hampir semua tugas NLP dapat dikelompokkan menjadi tiga kategori menurut bentuk keluarannya:

| Kategori | Input → output | Contoh sehari-hari | Metrik umum |
|---|---|---|---|
| Klasifikasi | teks → 1 label | filter spam, analisis sentimen, deteksi bahasa | accuracy, precision, recall, F1 |
| Klasifikasi per token | teks → label tiap token | menandai nama orang/kota (NER), jenis kata (POS) | precision/recall/F1 per token |
| Generasi | teks → teks | terjemahan, tanya-jawab, ringkasan, menulis kode | BLEU, ROUGE, perplexity |

Bagaimana cara mengukur kinerja model NLP? Ambil contoh **filter spam email**. Misalkan ada 100 email masuk, dan 10 di antaranya benar-benar spam.

Filter menandai 8 email sebagai spam. Ternyata 6 memang spam, sedangkan 2 adalah email normal yang salah klasifikasi. Dari sini diperoleh dua ukuran utama:

- **Precision:** dari 8 email yang ditandai spam, 6 benar-benar spam. Ketepatannya adalah 6/8 (75%).
- **Recall:** dari 10 spam sebenarnya, 6 berhasil ditangkap. Cakupannya adalah 6/10 (60%).
- **F1:** rata-rata harmonik keduanya agar model tidak dapat terlihat baik hanya dengan menaikkan salah satu metrik.

Mengapa *accuracy* saja tidak cukup? Misalkan 99% email adalah email normal dan hanya 1% yang spam. Filter yang selalu menjawab "bukan spam" langsung mencapai akurasi 99%, padahal tidak menangkap satu pun spam (Rumus). Saat recall untuk kelas spam diperiksa, kelemahannya langsung terlihat: 0%.

Untuk tugas generasi teks seperti terjemahan, penilaian lebih menantang karena banyak jawaban dapat sama-sama benar. BLEU dan ROUGE membandingkan teks model dengan referensi buatan manusia, sehingga memerlukan pelabelan yang mahal. Pembahasan lengkapnya tersedia di [Evaluasi LLM dan agent](evaluasi.md).

Sebaliknya, **perplexity** tidak membutuhkan teks referensi. Metrik ini mengukur tingkat ketidakpastian model terhadap suatu teks berdasarkan probabilitas yang dihasilkannya sendiri. Semakin rendah nilainya, semakin baik. Di lab, kita menggunakan ukuran serupa, yaitu *loss* dan *bits-per-byte* ([Modul 2A](../lab/modul2a.md)).

## 2. Sebelum transformer: perjalanan dari kata ke vektor

```mermaid
flowchart TB
  subgraph R1[" "]
    direction LR
    A["One-hot<br>tanpa relasi makna"] --> B["Word2vec 2013<br>tanpa konteks"] --> C["RNN / LSTM<br>baca berurutan"]
  end
  subgraph R2[" "]
    direction LR
    D["Attention 2014<br>akses konteks langsung"] --> E["Transformer 2017<br>attention saja"] --> F["LLM<br>transformer + skala"]
  end
  C --> D
```

Sebelum transformer diperkenalkan pada 2017, peneliti telah mengembangkan beberapa generasi metode representasi kata. Memahami keterbatasan metode lama ini menjelaskan alasan lahirnya transformer.

### One-hot: semua kata memiliki jarak yang sama

Pendekatan paling awal cukup sederhana. Jika kamus berisi V kata, setiap kata diwakili vektor sepanjang V berisi angka 0 semua, kecuali satu angka 1 di posisinya. Dengan kamus `[teddy, bear, soft, book]`, tiga kata pertama dan terakhir menjadi:

- `"teddy"` = `[1, 0, 0, 0]`
- `"bear"` = `[0, 1, 0, 0]`
- `"book"` = `[0, 0, 0, 1]`

Keterbatasannya langsung terlihat saat komputer mengukur kemiripan dua kata. Cara paling umum mengukur kemiripan dua vektor adalah mengalikan angka pada posisi yang sama lalu menjumlahkannya (*dot product*, dasar dari *cosine similarity*). Pada dua kata one-hot yang berbeda, angka 1 tidak pernah berada di kolom yang sama, sehingga hasil kalinya selalu `1×0 + 0×1 + 0×0 + 0×0 = 0` (Rumus).

Secara geometri, vektor dengan hasil kali 0 disebut saling tegak lurus (membentuk sudut 90 derajat). Akibatnya, di mata model, kemiripan `"bear"` dengan `"teddy"` adalah 0, sama persis dengan kemiripannya terhadap `"book"`. Representasi ini tidak menyimpan informasi makna sama sekali.

### Word2vec: mulai mempelajari makna kata

Pada 2013, Word2vec mengatasi masalah tersebut dengan melatih jaringan saraf sederhana lewat tugas tebak kata. Ambil contoh kalimat `"Kucing tidur di kasur"`. Word2vec memiliki dua variasi latihan:

- **CBOW (*Continuous Bag of Words*):** model diberi kata-kata di sekelilingnya (`"Kucing"`, `"di"`, `"kasur"`), lalu diminta menebak kata yang kosong di tengah (`"tidur"`).
- **Skip-gram:** prosesnya dibalik. Model diberi satu kata tengah (`"tidur"`), lalu diminta menebak kata-kata yang biasanya muncul di sekitarnya (`"Kucing"`, `"di"`, `"kasur"`).

Setelah latihan selesai, yang kita simpan bukanlah hasil tebakannya, melainkan bobot lapisan tersembunyi jaringan tersebut. Karena kata seperti `"kucing"` dan `"anjing"` sering muncul di lingkungan kalimat yang serupa (misalnya `"___ tidur di kasur"`), jaringan secara otomatis membentuk vektor bobot yang berdekatan untuk keduanya. Bobot inilah yang menjadi vektor *embedding* dengan dimensi d yang jauh lebih ringkas daripada ukuran kamus V.

Hasilnya memperlihatkan bahwa hubungan makna ikut tertangkap: vektor `"king" − "man" + "woman"` mendarat paling dekat ke `"queen"` (Literatur, Mikolov dkk. 2013). Namun, Word2vec masih memiliki dua keterbatasan. Urutan kata tidak diperhitungkan, dan setiap kata hanya boleh memiliki satu vektor tetap. Kata `"bank"` pada *"tepi bank sungai"* dan *"menabung di bank"* terpaksa memakai vektor yang sama persis.

### RNN dan LSTM: urutan terbaca, tetapi memori cepat melemah

Untuk menangkap urutan kata, peneliti menggunakan RNN. Model ini membaca kata satu per satu sambil membawa ringkasan sementara (*hidden state*). LSTM lalu menambahkan *cell state* agar informasi penting bertahan lebih lama.

Pada kalimat panjang, gradien menghadapi kendala numerik. Saat *backpropagation* mundur melewati banyak langkah, gradien dikalikan berulang kali. Faktor 0,9 yang dikalikan 50 kali menyusut menjadi ±0,005 (*vanishing gradient*), sehingga model melupakan awal kalimat. Sebaliknya, faktor 1,1 yang dikalikan 50 kali membesar menjadi ±117 (*exploding gradient*) (Rumus).

Selain itu, RNN berjalan lambat karena prosesnya sekuensial. Setiap langkah harus menunggu langkah sebelumnya selesai, sehingga tidak dapat diparalelkan di GPU. **Attention** (Bahdanau dkk. 2014) kemudian ditambahkan agar decoder memiliki jalur langsung ke kata input yang relevan.

## 3. Self-attention dan transformer encoder-decoder

Ingat keterbatasan Word2vec tadi: vektor kata `"bank"` selalu tetap, tidak peduli kalimatnya membahas sungai atau keuangan. Untuk membedakan maknanya, kata `"bank"` harus melihat kata-kata lain di dalam kalimat yang sama, lalu memperbarui vektornya sesuai konteks. Mekanisme saling melihat antar kata dalam satu kalimat inilah yang disebut **self-attention**.

Pada 2017, paper *Attention Is All You Need* (Vaswani dkk. 2017) membuang RNN sepenuhnya dan membangun arsitektur **Transformer** hanya dari mekanisme attention ini. Agar setiap kata dapat bertukar informasi dengan tepat, vektor embedding X diubah menjadi tiga peran melalui perkalian matriks bobot (\(Q = XW_q\), \(K = XW_k\), dan \(V = XW_v\)):

| Proyeksi | Peran | Analogi pencarian |
|---|---|---|
| Query (Q) | milik kata yang sedang diproses | "konteks apa yang sedang saya cari?" |
| Key (K) | label milik setiap kata di kalimat | "informasi apa yang saya tawarkan?" |
| Value (V) | isi informasi milik setiap kata | "berikut isi yang akan diambil jika cocok" |

Proses self-attention berjalan dalam tiga langkah sederhana:

1. **Hitung kecocokan (\(QK^\top\)):** bandingkan *Query* kata yang sedang diproses dengan *Key* seluruh kata di kalimat, menghasilkan tabel skor berukuran n × n. Pada kalimat *"pergi ke bank sungai"*, *Query* kata `"bank"` cocok kuat dengan *Key* kata `"sungai"`.
2. **Ubah skor menjadi bobot persentase (softmax):** bagi skor dengan \(\sqrt{d_k}\) agar nilainya tidak membesar saat dimensi vektor besar (yang membuat gradien mengecil), lalu ubah menjadi bobot peluang yang berjumlah 1.
3. **Gabungkan informasinya (\(\times V\)):** vektor baru kata `"bank"` adalah gabungan berbobot dari *Value* semua kata lain, sehingga maknanya kini bergeser menjadi *"tepi sungai"*.

Ketiga langkah tersebut diringkas dalam satu persamaan:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Dalam praktiknya, Transformer menjalankan proses ini secara paralel pada h sudut pandang sekaligus (*multi-head attention*). Satu *head* dapat berfokus pada hubungan subjek-predikat, sedangkan *head* lain berfokus pada kata ganti atau keterangan. Hasil semua *head* lalu digabungkan dan diproyeksikan kembali ke dimensi `d_model`. Contoh hitungan angka pada 6 token tersedia di [Modul 2A](../lab/modul2a.md). Karena seluruh operasinya berupa perkalian matriks besar, GPU dapat memproses semua kata secara serentak tanpa menunggu satu per satu seperti RNN.

<div class="viz" data-viz="attention"></div>

### Arsitektur encoder-decoder

Arsitektur Transformer (2017) awalnya dirancang untuk menerjemahkan kalimat dari satu bahasa ke bahasa lain. Cara kerjanya menyerupai penerjemah manusia dan dibagi menjadi dua bagian utama:

- **Encoder (bagian pembaca):** membaca seluruh kalimat sumber sekaligus, baik dari kiri maupun kanan, untuk membangun pemahaman konteks yang utuh.
- **Decoder (bagian penulis):** menulis kalimat terjemahan satu kata demi satu kata. Bagian ini memakai *masked self-attention* (hanya boleh melihat kata terjemahan yang sudah ditulis di kiri) dan *cross-attention* (merujuk hasil bacaan Encoder untuk mencari kata sumber yang paling relevan).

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
| Self-attention encoder | semua token input saling merujuk, baik ke kiri maupun ke kanan |
| Masked self-attention decoder | setiap token hanya merujuk dirinya sendiri dan token sebelumnya |
| Cross-attention | decoder mencari token sumber yang paling relevan untuk kata yang sedang ditulis |
| FFN | lapisan pemroses per token dengan ukuran tersembunyi lebih lebar dari `d_model` |
| Positional encoding | menyuntikkan informasi urutan, karena attention sendiri tidak mengenal posisi |
| Linear + softmax | mengubah vektor terakhir menjadi peluang atas seluruh kamus |

Saat menerjemahkan `"A cute teddy bear is reading."`, prosesnya berlangsung dalam enam langkah:

1. Potong kalimat menjadi token, lalu tambahkan penanda awal dan akhir (`[BOS]`, `[EOS]`).
2. Ubah setiap token menjadi embedding dan tambahkan posisi (matriks n × `d_model`).
3. Encoder (N lapis) mengolah kalimat sumber menjadi representasi yang sadar konteks.
4. Decoder dimulai dari `[BOS]`. Ia menjalankan masked self-attention, cross-attention ke encoder, lalu FFN.
5. Linear + softmax menghasilkan peluang kata pertama. Kata terpilih lalu dimasukkan kembali ke decoder.
6. Ulangi langkah 4–5 hingga model menghasilkan `[EOS]`.

### Label smoothing

Satu kalimat sering memiliki beberapa lanjutan yang sama-sama valid, misalnya *"what a great day"*, *"lecture"*, atau *"book"*. **Label smoothing** melunakkan target one-hot yang kaku. Kata target diberi nilai \(1 - \varepsilon\), sedangkan sisanya dibagi rata \(\varepsilon / (V - 1)\) ke kata lain.

Pada kamus 4 kata dengan ε = 0,1, target `[1, 0, 0, 0]` menjadi `[0,9; 0,033; 0,033; 0,033]` (Rumus). Model tidak memusatkan seluruh probabilitas pada satu jawaban saja, dan paper transformer melaporkan peningkatan skor BLEU (Literatur, Vaswani dkk. 2017).

## 4. Tiga keluarga model: encoder-decoder, encoder-only, decoder-only

Dari arsitektur 2017, perkembangan model bahasa terbagi menjadi tiga keluarga:

| Keluarga | Bagian yang dipakai | Cara kerja | Contoh |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | teks ke teks; input dibaca dua arah | T5, mT5 |
| Encoder-only | encoder saja | embedding kalimat dipetakan ke label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder tanpa cross-attention | semua tugas menjadi prediksi kata berikutnya | seri GPT, hampir semua LLM modern |

### BERT: membaca konteks dari dua arah

BERT (Devlin dkk. 2018) hanya menggunakan bagian encoder. Karena membaca ke kiri dan ke kanan sekaligus, representasinya disebut *bidirectional*. BERT memakai tokenizer WordPiece dengan kamus ±30.000 token (Literatur, paper BERT) dan tiga token khusus:

| Token | Fungsi |
|---|---|
| `[CLS]` | dipasang di awal; vektor akhirnya merangkum kalimat untuk klasifikasi |
| `[SEP]` | memisahkan kalimat A dan B, sekaligus menutup input |
| `[MASK]` | menutup token yang harus ditebak saat pelatihan MLM |

Embedding input BERT menggabungkan token, posisi, dan segmen (kalimat A atau B). BERT dilatih dengan dua tugas yang labelnya dihasilkan otomatis dari teks mentah:

| Tugas | Cara kerja |
|---|---|
| MLM (masked language modeling) | 15% token dipilih: 80% diganti `[MASK]`, 10% kata acak, 10% dibiarkan; model menebak kata aslinya |
| NSP (next sentence prediction) | dua kalimat (50% berurutan, 50% acak); model menebak dari `[CLS]` apakah B mengikuti A |

Angka tersebut berasal dari paper BERT (Literatur). Pembagian 80/10/10 menjaga agar model tidak terlalu bergantung pada `[MASK]`, karena token ini tidak muncul saat fine-tuning. Ukuran standarnya adalah BERT-base (12 layer, hidden 768, 12 head, ±110 juta parameter) dan BERT-large (24 layer, hidden 1024, 16 head, ±340 juta parameter) (Literatur, paper BERT).

BERT unggul pada tugas pemahaman teks seperti klasifikasi sentimen. Namun, setiap tugas memerlukan fine-tuning terpisah, dan BERT tidak dirancang untuk menghasilkan teks panjang dari awal.

### GPT: menyatukan semua tugas menjadi prediksi kata berikutnya

GPT menggunakan pendekatan lebih ringkas: cukup memakai decoder. Semua tugas dirumuskan sebagai teks ke teks. Analisis sentimen, misalnya, cukup diberikan lewat prompt *"Apakah kalimat ini positif atau negatif? …"*. Fine-tuning tetap bermanfaat, tetapi tidak lagi wajib.

| Aspek | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention pada input | dua arah | causal (hanya ke kiri) |
| Attention pada output | causal | causal |
| Perlakuan input | melalui encoder terpisah | satu urutan bersama output |
| Cocok untuk | pasangan sumber → target | semua tugas, termasuk percakapan |

Decoder-only mendominasi LLM modern karena strukturnya paling sederhana. Cukup satu urutan teks, satu fungsi loss, dan mudah diskalakan. Seluruh praktikum di panduan ini menggunakan arsitektur decoder-only sejak [Modul 2A](../lab/modul2a.md).

## 5. Scaling: kapan memperbesar model sepadan?

Pada 2020, Kaplan dkk. menemukan pola yang konsisten. Loss menurun secara teratur saat jumlah parameter, jumlah data, dan compute ditingkatkan. Model lebih besar juga lebih hemat data untuk mencapai loss yang sama. Temuan ini mendorong pembangunan model berukuran besar pada 2020–2022.

!!! note "FLOPs vs FLOPS"
    Perbedaannya terletak pada huruf besar dan kecil. **FLOPs** (s kecil) menyatakan total jumlah operasi hitung. **FLOPS** (atau FLOP/s) menyatakan kecepatan hitung per detik milik GPU. Melatih LLM besar membutuhkan sekitar \(10^{25}\) FLOPs (Literatur, CME295 Lecture 2). Kecepatan GPU di lab ini diukur di [Modul 0](../lab/modul0.md).

Dua tahun kemudian, Hoffmann dkk. (2022) meneliti pertanyaan lanjutan. Pada anggaran compute tetap, mana yang lebih efektif: memperbesar model atau menambah data? Hasilnya menunjukkan keduanya perlu naik seimbang di sekitar **20 token training per parameter**.

Buktinya jelas: model Chinchilla (70B parameter, 1,4 triliun token) mengungguli Gopher (280B parameter) pada anggaran compute yang sama (Literatur, paper Chinchilla). Banyak model keluaran 2022 ternyata terlalu besar dibanding datanya (*undertrained*).

Biaya training dapat ditaksir dengan rumus:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

Di sini N adalah jumlah parameter dan D jumlah token. Model 1 miliar parameter pada rasio optimal Chinchilla memerlukan ±20 miliar token. Biayanya sekitar \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}\) FLOPs (Rumus).

Catatan penting: rasio optimal Chinchilla hanya meminimalkan biaya **training**. Model berukuran kecil jauh lebih hemat saat melayani jutaan pengguna. Karena itu banyak tim melatih model kecil jauh melampaui 20 token per parameter. Uji Chinchilla mini ini dijalankan langsung di [Modul 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

Untuk pertanyaan matematika, kita cukup bertanya kepada guru matematika, bukan seluruh guru di sekolah. **Mixture of Experts (MoE)** menerapkan prinsip serupa: untuk setiap token, hanya sebagian kecil jaringan yang diaktifkan. Total parameter dapat sangat besar, sementara biaya hitung per token tetap rendah.

| Jenis | Cara kerja | Output |
|---|---|---|
| Dense MoE | semua expert dihitung, router hanya memberi bobot | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router memilih top-k expert, sisanya dilewati | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLM modern memakai *sparse MoE*. Bagian yang dipecah menjadi beberapa expert adalah lapisan FFN, sedangkan attention tetap dipakai bersama. Router menentukan jalur setiap token dan dilatih melalui backpropagation.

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

MoE memiliki satu risiko utama. Expert yang sering terpilih di awal menerima lebih banyak pembaruan bobot, berkembang lebih cepat, lalu makin sering dipilih. Akibatnya sebagian besar token menumpuk di satu expert sementara expert lain menganggur. Kondisi ini disebut **routing collapse**.

Solusinya adalah *load-balancing loss* yang mendorong router membagi beban secara merata (Literatur, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N adalah jumlah expert, \(f_i\) fraksi token yang masuk ke expert i, dan \(P_i\) rata-rata probabilitas router untuk expert i. Berikut perbandingannya pada 4 expert (Rumus):

| Kondisi | \(f\) dan \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| merata | 0,25 untuk tiap expert | 4 × (4 × 0,25 × 0,25) = 1 |
| collapse ke satu expert | 1 untuk expert 1, 0 untuk lainnya | 4 × 1 = 4 |

Saat terjadi collapse, nilai loss naik empat kali lipat sehingga gradien mendorong router kembali menyeimbangkan pembagian token. Karena pemilihan top-k bersifat diskrit dan tidak dapat diturunkan, \(f_i\) diperlakukan sebagai konstanta dan gradien mengalir melalui \(P_i\). Efek routing collapse dengan dan tanpa loss ini diukur langsung di [Modul 5](../lab/modul5.md).

### Tren desain MoE

- **Shared expert:** satu atau beberapa expert selalu aktif untuk pengetahuan umum, sehingga expert spesialis dapat fokus pada pola khusus.
- **Fine-grained expert:** menggunakan banyak expert kecil alih-alih 8 atau 16 expert besar. DeepSeek-V3 memakai 256 expert routed + 1 shared dengan 8 aktif per token (total 671B parameter, 37B aktif) (Literatur, paper DeepSeek-V3). Kimi K2 memakai 384 expert, total ±1T parameter dengan 32B aktif (Literatur, paper Kimi K2).
- Generasi awal seperti Mixtral 8x7B memakai 8 expert dengan top-2 (Literatur, paper Mixtral).

Karena hukum Chinchilla diturunkan dari model dense, tim yang merancang MoE biasanya menjalankan uji skala kecil sendiri untuk menentukan jumlah expert.

## 7. Komponen yang diganti di LLM modern

Dibandingkan dengan transformer 2017, empat komponen utama hampir selalu diperbarui di LLM modern:

| Komponen | Transformer 2017 | LLM sekarang | Dibahas di |
|---|---|---|---|
| Posisi | sinusoidal, ditambah ke embedding | RoPE, memutar Q dan K di attention | [Modul 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Modul 3](../lab/modul3.md) |
| Normalisasi | post-norm + LayerNorm | pre-norm + RMSNorm | [Modul 4](../lab/modul4.md) |
| FFN | dense | dense atau MoE | [Modul 5](../lab/modul5.md) |

**Posisi.** Self-attention tidak mengenal urutan kata, sehingga posisi harus ditambahkan. Metode lama menempelkannya di lapisan awal, sehingga terbawa ke FFN yang tidak membutuhkannya. **RoPE** bekerja langsung di dalam attention agar skor bergantung pada jarak antar kata. Empat metode posisi dan ekstensi konteks YaRN diuji di [Modul 2B](../lab/modul2b.md).

**Attention.** *Sliding window* membatasi setiap token hanya merujuk w token terakhir. Biayanya turun dari O(n²) menjadi O(n·w), sementara jangkauan efektif tetap luas karena lapisan bertumpuk. Mistral 7B (32 lapis, window 4.096) secara teori menjangkau 32 × 4.096 = 131.072 token (Literatur dan Rumus, paper Mistral 7B). Gemma 2 menyelingi lapisan lokal (window 4.096) dan global (Literatur, paper Gemma 2). GQA dan MQA mengecilkan KV cache dengan berbagi key/value antar head. Seluruhnya diukur di [Modul 3](../lab/modul3.md).

**Normalisasi.** Terdapat dua pilihan utama: posisi di dalam blok dan rumusnya.

| | Post-norm (2017) | Pre-norm (sekarang) |
|---|---|---|
| Rumus | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Jalur residual | ikut dinormalisasi | lewat bersih |
| Dampak | gradien tersendat, model dalam sulit stabil | gradien lancar, training lebih stabil |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm menghitung rata-rata serta memakai dua parameter (γ dan β). RMSNorm melewatkan rata-rata dan hanya memakai γ, sehingga lebih ringan dengan kualitas setara. Pengujian lengkap pre-norm, post-norm, dan RMSNorm tersedia di [Modul 4](../lab/modul4.md).

## 8. Decoding: cara model memilih kata berikutnya

Di ujung decoder, vektor terakhir diproyeksikan menjadi skor mentah (*logit*) untuk tiap kata di kamus. Softmax kemudian mengubahnya menjadi probabilitas. Strategi **decoding** menentukan bagaimana 1 kata dipilih dari daftar probabilitas tersebut:

| Strategi | Cara kerja | Sifat |
|---|---|---|
| Greedy | selalu memilih peluang tertinggi | deterministik; optimal per langkah, belum tentu menghasilkan kalimat terbaik |
| Beam search | melacak k jalur kalimat terbaik sekaligus | deterministik, biaya lebih tinggi |
| Top-k sampling | memilih acak dari k kandidat teratas | bervariasi |
| Top-p (nucleus) sampling | mengambil himpunan kandidat terkecil dengan total peluang ≥ p | bervariasi; jumlah kandidat menyesuaikan bentuk distribusi |

Perhatikan contoh peluang `[0,5; 0,2; 0,15; 0,1; 0,05]` (Rumus). Top-k dengan k = 2 selalu mengambil 2 kata teratas. Top-p dengan p = 0,8 mengambil 3 kata, karena baru pada 0,5 + 0,2 + 0,15 = 0,85 totalnya melewati 0,8. Ketika distribusi lebih merata, top-p otomatis menyertakan lebih banyak kandidat.

### Temperature

Ketajaman distribusi peluang juga dapat diatur melalui parameter **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Berikut dampaknya pada tiga logit `[2, 1, 0]` (Rumus):

| T | Probabilitas | Sifat |
|---|---|---|
| 0,5 | 0,867 · 0,117 · 0,016 | tajam, mendekati greedy |
| 1 | 0,665 · 0,245 · 0,090 | softmax standar |
| 2 | 0,506 · 0,307 · 0,186 | datar, lebih acak |

Gunakan kontrol Greedy, Top-k, Top-p, dan slider Temperature di bawah untuk melihat kandidat mana yang dipertahankan dan mana yang disaring:

<div class="viz" data-viz="decoding"></div>

Tugas yang memerlukan hasil konsisten (seperti ringkasan) memakai T rendah. Di lab kita, GPT mini memakai T = 0,8 dengan top-k 50 ([Modul 2A](../lab/modul2a.md)).

### Mengapa T = 0 tidak selalu deterministik?

Secara teori, input identik dengan T = 0 seharusnya selalu menghasilkan jawaban identik. Di server produksi, request digabungkan dalam satu batch bersama pengguna lain.

Penjumlahan bilangan floating-point di komputer tidak bersifat asosiatif. Pada float64, \((10^{20} + 1) - 10^{20} = 0\), padahal seharusnya 1 (Rumus). Perbedaan ukuran batch mengubah urutan penjumlahan di GPU, sehingga skor yang tipis dapat berbalik. Thinking Machines Lab (2025) mengidentifikasi penyebabnya pada kernel GPU yang tidak *batch-invariant*.

### Guided decoding

Instruksi *"jawab dalam JSON"* biasanya berhasil, tetapi tidak menjamin 100% valid. **Guided decoding** membatasi daftar token legal pada tiap langkah sesuai tata bahasa formatnya. Sebagai contoh, karakter pertama dikunci pada `{` sehingga format output selalu valid.

## 9. Prompting dan jendela konteks

*Context window* mencakup seluruh token yang dibaca model saat memprediksi kata berikutnya. Ini meliputi prompt sekaligus jawaban yang telah ditulis. Model besar saat ini menerima sekitar 1 juta token input dan menghasilkan sekitar 100 ribu token output (Literatur, CME295 Lecture 2).

Patokan cepat untuk teks bahasa Inggris (Perkiraan, CME295 Lecture 2):

| Patokan | Nilai |
|---|---|
| 1 token | ±0,75 kata |
| 1 halaman | ±400 kata ≈ 500 token |
| 10.000 token | satu laporan teknis |
| 100.000 token | satu buku |

Teks bahasa Indonesia umumnya memakai lebih banyak token per kata. Perbandingan angkanya antar tokenizer diukur di [Modul 1](../lab/modul1.md).

**Context rot.** Konteks yang lebih panjang tidak otomatis meningkatkan mutu. Semakin penuh konteks, semakin sulit model menemukan satu fakta kecil di dalamnya. Pada uji *needle in a haystack*, akurasi menurun pada konteks sangat panjang, terutama ketika fakta berada di tengah dokumen (Literatur, CME295 Lecture 2). Oleh karena itu, teknik seperti [RAG](agents.md) hanya mengambil potongan teks yang relevan.

| Teknik | Cara kerja | Catatan |
|---|---|---|
| Zero-shot | langsung bertanya tanpa contoh | paling hemat token |
| Few-shot (in-context learning) | menyertakan beberapa contoh tanya-jawab di prompt | menambah token; jarang dibutuhkan jika instruksi sudah jelas |
| Chain of thought | meminta model menuliskan langkah penalaran terlebih dahulu | meningkatkan akurasi; berkembang ke [model reasoning](rl.md) |
| Self-consistency | menghasilkan beberapa jalur penalaran lalu memilih suara terbanyak | lebih stabil, biaya token berlipat |

## Ringkasan: resep LLM modern

| Lapisan | Pilihan umum | Alasan |
|---|---|---|
| Tokenizer | subword (BPE), kamus besar | menyeimbangkan kata tak dikenal dan panjang teks |
| Arsitektur | decoder-only | sederhana, semua tugas menjadi teks ke teks |
| Posisi | RoPE | bekerja di attention, sadar jarak, tanpa parameter ekstra |
| Attention | GQA + campuran sliding window dan global | KV cache hemat, biaya lebih rendah |
| Normalisasi | pre-norm + RMSNorm | gradien stabil dan hitungan ringan |
| FFN | dense atau MoE | MoE memberi parameter besar dengan hitungan per token tetap kecil |
| Training | ±20 token per parameter, atau lebih jika inference harus hemat | optimal untuk anggaran compute |
| Decoding | sampling (temperature, top-p), guided decoding untuk format ketat | fleksibel namun terkendali |

Seluruh resep modern ini dirakit dan dibandingkan dengan resep GPT-2 di [Modul 7 · Penutup](../lab/modul7.md). Untuk mempelajari tahap lanjutan seperti mid-training, SFT, LoRA, dan alignment, lanjutkan ke [Training bertahap](training.md).

## Soal latihan

??? question "1. Mengapa cosine similarity dua kata one-hot selalu 0?"
    Dua vektor one-hot yang berbeda memiliki angka 1 di posisi berbeda, sehingga dot product-nya 0. Cosine similarity adalah dot product dibagi panjang kedua vektor, sehingga hasilnya juga 0. Semua kata memiliki jarak yang sama.

??? question "2. Tanpa pembagian √d_k, apa yang terjadi pada softmax saat dimensi head besar?"
    Dot product dua vektor acak membesar seiring dimensi, sehingga rentang skor makin lebar. Softmax dari skor yang terlalu lebar mendekati one-hot: hampir semua bobot jatuh ke satu token dan gradien token lain mendekati nol. Pembagian √d_k menjaga skala skor tetap wajar.

??? question "3. Model 7 miliar parameter: berapa token training menurut rasio optimal Chinchilla, dan berapa FLOPs-nya?"
    Sekitar 20 × 7 × 10⁹ = 1,4 × 10¹¹ token. Biayanya 6 × 7 × 10⁹ × 1,4 × 10¹¹ ≈ 5,9 × 10²¹ FLOPs.

??? question "4. Dalam MoE, mengapa loss load-balancing memakai P_i untuk gradien, bukan f_i?"
    \(f_i\) berasal dari pemilihan top-k yang diskrit dan tidak dapat diturunkan. \(P_i\) adalah rata-rata probabilitas softmax router yang dapat diturunkan, sehingga gradien mengalir melalui \(P_i\).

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
