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
| [5. Scaling](#5-scaling-mengatur-ukuran-model-dan-data-agar-efisien) | Bagaimana mengatur ukuran model dan jumlah data agar *compute budget* efisien? |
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
4. **Blok Transformer (×N lapis):** lapisan *attention* memungkinkan setiap kata bertukar konteks. Setelah itu, **FFN (*Feed-Forward Network*)**, yaitu jaringan saraf pengolah tambahan, memperkaya vektor tiap kata lebih lanjut.
5. **Linear + Softmax:** lapisan **Linear** mengubah vektor kata terakhir menjadi skor mentah untuk seluruh kata di kamus, lalu **Softmax** mengubah skor tersebut menjadi peluang (misalnya `"Jakarta"` 85%, `"Surabaya"` 3%).
6. **Decoding dan loop:** model memilih 1 kata lanjutan lalu menambahkannya di belakang input. Langkah 2 sampai 6 diulang hingga muncul token berhenti (`<eot>`).

Dengan peta alur ini, bagian 1 sampai 9 akan membahas setiap komponen secara bertahap.

## 1. Mengenal NLP dan cara mengukurnya

Bagian 0 memperkenalkan alur dasar LLM dari teks menjadi token dan vektor. Bagian 1 melanjutkan dengan pertanyaan berikutnya: tugas apa saja yang dikerjakan sistem bahasa, dan bagaimana kita mengukur kinerjanya?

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

Bagian 1 memetakan jenis tugas NLP dan cara mengukurnya. Bagian 2 melanjutkan ke tantangan intinya: bagaimana mengubah kata menjadi angka agar makna dan urutannya ikut tertangkap?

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

Hasilnya memperlihatkan bahwa hubungan makna ikut tertangkap: vektor `"king" − "man" + "woman"` mendarat paling dekat ke `"queen"` (Literatur, Mikolov dkk. 2013). Namun, Word2vec masih memiliki dua keterbatasan. Urutan kata tidak diperhitungkan, dan setiap kata hanya boleh memiliki satu vektor tetap. Kata `"bisa"` pada *"ular itu memiliki **bisa** beracun"* dan *"model ini **bisa** menulis kode"* terpaksa memakai vektor yang sama persis, padahal maknanya jauh berbeda.

### RNN dan LSTM: urutan terbaca, tetapi memori cepat melemah

**RNN (*Recurrent Neural Network*)** adalah jaringan saraf yang membaca kalimat satu kata demi satu kata secara berurutan agar posisi kata ikut diperhitungkan. **LSTM (*Long Short-Term Memory*)** adalah pengembangan RNN yang menambahkan jalur memori khusus (*cell state*) supaya informasi penting dari awal kalimat bertahan lebih lama.

Pada kalimat *"Kucing hitam itu kemarin tidur di teras"*, cara kerja RNN berlangsung bertahap:

1. **Baca kata pertama:** model memproses `"Kucing"` dan menyimpannya ke catatan ringkas sementara (*hidden state*).
2. **Perbarui ringkasan tiap langkah:** saat membaca `"hitam"`, `"itu"`, hingga `"teras"`, model terus memperbarui *hidden state* yang sama agar merangkum seluruh kalimat sejauh ini.
3. **Kendala saat kalimat panjang:** saat belajar (*backpropagation*), model mengirim **gradien** (sinyal koreksi kesalahan untuk memperbaiki bobot model) mundur dari akhir ke awal kalimat. Karena melewati banyak langkah, sinyal ini dikalikan berulang kali. Faktor 0,9 yang dikalikan 50 kali menyusut menjadi ±0,005 (*vanishing gradient*), sehingga model melupakan awal kalimat. Sebaliknya, faktor 1,1 yang dikalikan 50 kali membesar menjadi ±117 (*exploding gradient*) (Rumus).

Selain itu, RNN berjalan lambat karena prosesnya sekuensial. Setiap langkah harus menunggu langkah sebelumnya selesai, sehingga tidak dapat diparalelkan di GPU. **Attention** (Bahdanau dkk. 2014) kemudian ditambahkan agar decoder memiliki akses langsung ke kata input yang relevan tanpa bergantung pada satu ringkasan saja.

## 3. Self-attention dan transformer encoder-decoder

Bagian 2 berakhir pada dua masalah besar: vektor Word2vec selalu tetap tanpa melihat konteks kalimat (kata `"bisa"` pada racun ular dan kemampuan selalu sama), sedangkan RNN berjalan lambat dan melupakan konteks jauh. Bagian 3 membahas **self-attention**, mekanisme yang memecahkan kedua masalah tersebut sekaligus.

Agar maknanya jelas, kata `"bisa"` harus memeriksa kata-kata lain di dalam kalimat yang sama, lalu memperbarui vektornya sesuai konteks. Mekanisme saling memeriksa antar kata dalam satu kalimat inilah yang disebut **self-attention**.

Pada 2017, paper *Attention Is All You Need* (Vaswani dkk. 2017) membuang RNN sepenuhnya dan membangun arsitektur **Transformer** hanya dari mekanisme attention ini. Agar setiap kata dapat bertukar informasi dengan tepat, vektor embedding X diubah menjadi tiga peran melalui perkalian matriks bobot (\(Q = XW_q\), \(K = XW_k\), dan \(V = XW_v\)):

| Proyeksi | Peran | Analogi pencarian |
|---|---|---|
| Query (Q) | milik kata yang sedang diproses | "konteks apa yang sedang saya cari?" |
| Key (K) | label milik setiap kata di kalimat | "informasi apa yang saya tawarkan?" |
| Value (V) | isi informasi milik setiap kata | "berikut isi yang akan diambil jika cocok" |

Proses self-attention berjalan dalam tiga langkah sederhana:

1. **Hitung kecocokan (\(QK^\top\)):** bandingkan *Query* kata yang sedang diproses dengan *Key* seluruh kata di kalimat, menghasilkan tabel skor berukuran n × n. Pada kalimat *"ular itu memiliki bisa beracun"*, *Query* kata `"bisa"` cocok kuat dengan *Key* kata `"beracun"` dan `"ular"`.
2. **Ubah skor menjadi bobot persentase (softmax):** bagi skor dengan \(\sqrt{d_k}\) (dengan \(d_k\) adalah panjang vektor *Query* dan *Key* pada tiap *head*) agar nilainya tidak membesar saat dimensi vektor besar (yang membuat gradien mengecil), lalu ubah menjadi bobot peluang yang berjumlah 1.
3. **Gabungkan informasinya (\(\times V\)):** vektor baru kata `"bisa"` adalah gabungan berbobot dari *Value* semua kata lain, sehingga maknanya kini bergeser menjadi *"racun ular"*, bukan *"mampu"*.

Ketiga langkah tersebut diringkas dalam satu persamaan:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Dalam praktiknya, Transformer menjalankan proses ini secara paralel pada h sudut pandang sekaligus (*multi-head attention*). Satu *head* dapat berfokus pada hubungan subjek-predikat, sedangkan *head* lain berfokus pada kata ganti atau keterangan. Hasil semua *head* lalu digabungkan dan diproyeksikan kembali ke `d_model` (ukuran utama vektor embedding model). Contoh hitungan angka pada 6 token tersedia di [Modul 2A](../lab/modul2a.md). Karena seluruh operasinya berupa perkalian matriks besar, GPU dapat memproses semua kata secara serentak tanpa menunggu satu per satu seperti RNN.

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

**Label smoothing** adalah teknik melatih model agar tidak menuntut probabilitas 100% pada satu kata target saja, melainkan menyisakan sedikit peluang bagi kata lain di kamus. Teknik ini penting karena dalam bahasa sehari-hari, satu kalimat sering memiliki beberapa lanjutan yang sama-sama wajar (misalnya *"what a great day"*, *"lecture"*, atau *"book"*).

Ambil contoh kalimat *"Hari ini cuaca sangat ___"* dengan kamus mini 4 kata: `["cerah", "bagus", "panas", "meja"]` dan nilai smoothing ε = 0,1 (Rumus):

1. **Target standar (one-hot):** tanpa label smoothing, kata target `"cerah"` diberi nilai `1` dan ketiga kata lain diberi `0`, menjadi `[1, 0, 0, 0]`. Model dihukum keras jika memberi peluang pada `"bagus"` atau `"panas"`, padahal keduanya masih masuk akal.
2. **Kurangi keyakinan kata target:** label smoothing mengambil ε = 0,1 dari kata target, sehingga `"cerah"` mendapat \(1 - \varepsilon = 0{,}9\).
3. **Sebarkan sisanya secara merata:** sisa 0,1 dibagi rata ke 3 kata lainnya (\(\varepsilon / (V - 1) = 0{,}1 / 3 \approx 0{,}033\)), menghasilkan target baru `[0,9; 0,033; 0,033; 0,033]`.

Dengan target yang lebih lunak ini, model tidak memusatkan seluruh probabilitas pada satu jawaban saja, dan paper transformer melaporkan peningkatan skor BLEU (Literatur, Vaswani dkk. 2017).

## 4. Tiga keluarga model: encoder-decoder, encoder-only, decoder-only

Bagian 3 membangun arsitektur lengkap Encoder-Decoder (Transformer 2017). Bagian 4 melanjutkan ke perkembangannya: mengapa peneliti memecah arsitektur tersebut menjadi tiga keluarga model sesuai kebutuhan tugasnya, dan mengapa keluarga GPT yang mendominasi LLM modern?

| Keluarga | Bagian yang dipakai | Cara kerja | Contoh |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | teks ke teks; input dibaca dua arah | T5, mT5 |
| Encoder-only | encoder saja | embedding kalimat dipetakan ke label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder tanpa cross-attention | semua tugas menjadi prediksi kata berikutnya | seri GPT, hampir semua LLM modern |

### BERT: membaca konteks dari dua arah

**BERT** (Devlin dkk. 2018) adalah model *encoder-only* yang membaca kalimat dari kiri dan kanan secara bersamaan (*bidirectional*) untuk menghasilkan pemahaman konteks yang mendalam. BERT memakai tokenizer WordPiece dengan kamus ±30.000 token (Literatur, paper BERT) dan tiga token khusus:

| Token | Fungsi |
|---|---|
| `[CLS]` | dipasang di awal; vektor akhirnya merangkum kalimat untuk klasifikasi |
| `[SEP]` | memisahkan kalimat A dan B, sekaligus menutup input |
| `[MASK]` | menutup token yang harus ditebak saat pelatihan MLM |

Embedding input BERT menggabungkan token, posisi, dan segmen (kalimat A atau B). Cara melatih BERT pada tugas utama **MLM (*Masked Language Modeling*)** berjalan dalam tiga langkah:

1. **Tutup sebagian kata:** dari kalimat *"Ibu kota Indonesia adalah Jakarta"*, BERT memilih 15% token secara acak. Dari token terpilih, 80% diganti `[MASK]` menjadi *"Ibu kota `[MASK]` adalah Jakarta"*, 10% diganti kata acak, dan 10% dibiarkan utuh.
2. **Baca dua arah:** encoder membaca kata di kiri (`"Ibu kota"`) sekaligus di kanan (`"adalah Jakarta"`) untuk memahami konteks celah yang tertutup.
3. **Tebak kata asli:** model memprediksi kata yang disembunyikan (`"Indonesia"`).

Selain MLM, BERT juga dilatih dengan **NSP (*Next Sentence Prediction*)**: diberi dua kalimat (50% berurutan, 50% acak), lalu model menebak dari `[CLS]` apakah kalimat B benar-benar mengikuti A.

| Tugas | Cara kerja |
|---|---|
| MLM (masked language modeling) | 15% token dipilih: 80% diganti `[MASK]`, 10% kata acak, 10% dibiarkan; model menebak kata aslinya |
| NSP (next sentence prediction) | dua kalimat (50% berurutan, 50% acak); model menebak dari `[CLS]` apakah B mengikuti A |

Angka tersebut berasal dari paper BERT (Literatur). Pembagian 80/10/10 menjaga agar model tidak terlalu bergantung pada `[MASK]`, karena token ini tidak muncul saat fine-tuning. Ukuran standarnya adalah BERT-base (12 layer, hidden 768, 12 head, ±110 juta parameter) dan BERT-large (24 layer, hidden 1024, 16 head, ±340 juta parameter) (Literatur, paper BERT). BERT unggul pada tugas pemahaman teks seperti klasifikasi sentimen, tetapi setiap tugas memerlukan fine-tuning terpisah dan BERT tidak dirancang untuk menghasilkan teks panjang dari awal.

### GPT: menyatukan semua tugas menjadi prediksi kata berikutnya

**GPT** adalah model *decoder-only* yang menyederhanakan seluruh tugas bahasa menjadi satu mekanisme: memprediksi kata berikutnya berdasarkan teks di sebelah kiri.

Ambil contoh tugas klasifikasi sentimen dengan GPT:

1. **Tulis tugas sebagai teks:** susun instruksi dan input menjadi satu prompt, misalnya *"Apakah kalimat ini positif atau negatif? Film ini bagus. Jawaban:"*.
2. **Baca dari kiri ke kanan:** decoder memproses urutan prompt tersebut memakai *masked self-attention*.
3. **Prediksi kata berikutnya:** model langsung menghasilkan kata `"Positif"` sebagai lanjutan teks, tanpa perlu menambahkan lapisan klasifikasi terpisah. Fine-tuning tetap bermanfaat, tetapi tidak lagi wajib.

| Aspek | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention pada input | dua arah | causal (hanya ke kiri) |
| Attention pada output | causal | causal |
| Perlakuan input | melalui encoder terpisah | satu urutan bersama output |
| Cocok untuk | pasangan sumber → target | semua tugas, termasuk percakapan |

Decoder-only mendominasi LLM modern karena strukturnya paling sederhana. Cukup satu urutan teks, satu fungsi loss, dan mudah diskalakan. Seluruh praktikum di panduan ini menggunakan arsitektur decoder-only sejak [Modul 2A](../lab/modul2a.md).

## 5. Scaling: mengatur ukuran model dan data agar efisien

Setelah memilih arsitektur decoder-only di Bagian 4, Bagian 5 melanjutkan ke pertanyaan berikutnya: seberapa besar model dan jumlah data yang harus disiapkan agar *compute budget* (total daya hitung GPU yang tersedia) digunakan seefisien mungkin?

**Scaling law** adalah aturan empiris yang menjelaskan hubungan antara ukuran model (jumlah parameter), jumlah data latih (token), dan *compute budget* terhadap tingkat kesalahan model (*loss*). Aturan ini membantu tim merencanakan ukuran model yang tepat sebelum menghabiskan biaya GPU yang besar.

Pada 2020, Kaplan dkk. menemukan bahwa nilai kesalahannya (*loss*) turun secara konsisten dan dapat diprediksi setiap kali ukuran model, jumlah data, atau compute dinaikkan, dan model lebih besar lebih hemat data untuk mencapai loss yang sama. Dua tahun kemudian, Hoffmann dkk. (2022) menemukan bahwa pada *compute budget* tetap, ukuran model dan jumlah data harus naik seimbang di sekitar **20 token training per parameter** (rasio optimal Chinchilla).

Cara menggunakan aturan Chinchilla dalam merencanakan training berjalan dalam tiga langkah:

1. **Tentukan *compute budget*:** estimasikan total operasi hitung yang tersedia memakai rumus \(C \approx 6 \times N \times D\) FLOPs, dengan N jumlah parameter dan D jumlah token.
2. **Seimbangkan ukuran model dan data:** alih-alih membuat model raksasa dengan data sedikit (*undertrained*), bagi *compute budget* agar rasio D mendekati 20 kali N. Sebagai bukti, model Chinchilla (70B parameter, 1,4 triliun token) mengungguli Gopher (280B parameter) pada *compute budget* yang sama (Literatur, paper Chinchilla).
3. **Hitung contoh konkret:** model 1 miliar parameter pada rasio optimal Chinchilla memerlukan ±20 miliar token, dengan biaya \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}\) FLOPs (Rumus).

$$C \approx 6 \times N \times D \text{ FLOPs}$$

!!! note "FLOPs vs FLOPS"
    Perbedaannya terletak pada huruf besar dan kecil. **FLOPs** (s kecil) menyatakan total jumlah operasi hitung. **FLOPS** (atau FLOP/s) menyatakan kecepatan hitung per detik milik GPU. Melatih LLM besar membutuhkan sekitar \(10^{25}\) FLOPs (Literatur, CME295 Lecture 2). Kecepatan GPU di lab ini diukur di [Modul 0](../lab/modul0.md).

Catatan penting: rasio optimal Chinchilla hanya meminimalkan biaya **training**. Model berukuran kecil jauh lebih hemat saat melayani jutaan pengguna. Karena itu banyak tim melatih model kecil jauh melampaui 20 token per parameter. Uji Chinchilla mini ini dijalankan langsung di [Modul 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

Bagian 5 menunjukkan bahwa memperbesar model dense selalu menaikkan biaya hitung setiap kali memproses satu token. Bagian 6 membahas **Mixture of Experts (MoE)** yang memecahkan masalah tersebut dengan memecah lapisan FFN besar menjadi beberapa jaringan kecil spesialis (*expert*), lalu hanya mengaktifkan sebagian kecilnya untuk setiap token. Prinsipnya mirip bertanya soal matematika kepada guru matematika saja, bukan seluruh guru di sekolah, sehingga total parameter bisa besar sementara biaya hitung per token tetap rendah.

Cara kerja *sparse MoE* yang dipakai LLM modern berjalan dalam tiga langkah untuk setiap token:

1. **Token masuk ke router:** misalkan token `"integral"` atau `"sejarah"` masuk ke lapisan MoE yang memiliki 4 expert FFN, sementara lapisan attention tetap dipakai bersama.
2. **Router memilih top-k expert:** jaringan kecil bernama *router* memberi skor kecocokan untuk tiap expert dan memilih 2 expert dengan skor tertinggi, lalu melewatkan sisanya.
3. **Gabungkan keluaran:** hanya 2 expert terpilih yang dihitung, lalu hasilnya digabungkan sesuai bobot probabilitas dari router.

| Jenis | Cara kerja | Output |
|---|---|---|
| Dense MoE | semua expert dihitung, router hanya memberi bobot | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router memilih top-k expert, sisanya dilewati | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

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

**Routing collapse** adalah kegagalan training MoE ketika hampir semua token menumpuk di satu expert saja sementara expert lainnya menganggur. Ini terjadi karena expert yang kebetulan sering terpilih di awal menerima lebih banyak pembaruan bobot, berkembang lebih cepat, lalu makin sering dipilih.

Solusinya adalah **load-balancing loss**, yaitu penalti tambahan yang mendorong router membagi beban token secara merata (Literatur, Switch Transformer). Cara kerjanya dalam tiga langkah:

1. **Ukur distribusi beban:** untuk setiap expert i dari N expert, catat fraksi token yang benar-benar masuk (\(f_i\)) dan rata-rata peluang yang diberikan router (\(P_i\)).
2. **Hitung skor ketimpangan:** kalikan \(f_i \times P_i\), jumlahkan untuk semua expert, lalu kalikan dengan N.
3. **Beri penalti saat timpang:** pada 4 expert, jika beban merata (0,25 tiap expert), skornya 1. Jika semua token menumpuk di 1 expert (1 untuk expert 1, 0 untuk lainnya), skornya melonjak menjadi 4, sehingga gradien mendorong router kembali menyeimbangkan pembagian token.

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

| Kondisi | \(f\) dan \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| merata | 0,25 untuk tiap expert | 4 × (4 × 0,25 × 0,25) = 1 |
| collapse ke satu expert | 1 untuk expert 1, 0 untuk lainnya | 4 × 1 = 4 |

Semua angka tabel di atas adalah Rumus. Keputusan memilih top-k bersifat diskrit (ya atau tidak, terputus-putus) sehingga tidak memiliki kemiringan halus untuk dihitung gradiennya. Sebaliknya, peluang router \(P_i\) berubah secara mulus antara 0 sampai 1; karena itu \(f_i\) diperlakukan sebagai konstanta dan gradien mengalir melalui \(P_i\). Efek routing collapse dengan dan tanpa loss ini diukur langsung di [Modul 5](../lab/modul5.md).

### Tren desain MoE

Arsitektur MoE terbaru menyempurnakan pembagian kerja expert dengan dua pendekatan utama:

- **Shared expert:** satu atau beberapa expert selalu aktif untuk pengetahuan umum, sehingga expert spesialis dapat fokus pada pola khusus.
- **Fine-grained expert:** menggunakan banyak expert kecil alih-alih 8 atau 16 expert besar. DeepSeek-V3 memakai 256 expert routed + 1 shared dengan 8 aktif per token (total 671B parameter, 37B aktif) (Literatur, paper DeepSeek-V3). Kimi K2 memakai 384 expert, total ±1T parameter dengan 32B aktif (Literatur, paper Kimi K2).
- Generasi awal seperti Mixtral 8x7B memakai 8 expert dengan top-2 (Literatur, paper Mixtral).

Karena hukum Chinchilla diturunkan dari model dense, tim yang merancang MoE biasanya menjalankan uji skala kecil sendiri untuk menentukan jumlah expert.

## 7. Komponen yang diganti di LLM modern

Bagian 3 hingga 6 memperkenalkan kerangka besar Transformer dan cara mengatur skalanya. Bagian 7 melanjutkan ke detail internalnya: empat komponen inti dari Transformer (2017) yang diganti pada LLM modern untuk mengatasi masalah stabilitas training, panjang konteks, dan pemakaian memori:

| Komponen | Transformer 2017 | LLM sekarang | Dibahas di |
|---|---|---|---|
| Posisi | sinusoidal, ditambah ke embedding | RoPE, memutar Q dan K di attention | [Modul 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Modul 3](../lab/modul3.md) |
| Normalisasi | post-norm + LayerNorm | pre-norm + RMSNorm | [Modul 4](../lab/modul4.md) |
| FFN | dense | dense atau MoE | [Modul 5](../lab/modul5.md) |

<div class="viz" data-viz="modern-block"></div>

**Posisi (RoPE).** Self-attention tidak mengenal urutan kata, sehingga informasi posisi harus ditambahkan. Metode lama menempelkannya di lapisan awal, sehingga terbawa ke FFN yang tidak membutuhkannya. **RoPE** menyuntikkan posisi langsung di dalam attention dengan memutar vektor Q dan K sesuai indeks kata, sehingga skor kecocokan otomatis bergantung pada jarak antar kata. Empat metode posisi dan ekstensi konteks YaRN diuji di [Modul 2B](../lab/modul2b.md).

**Attention (Sliding Window dan GQA).** *Sliding window* membatasi setiap token hanya merujuk w token terakhir, memangkas biaya dari O(n²) menjadi O(n·w). Jangkauan efektif tetap luas karena lapisan bertumpuk: pada Mistral 7B (32 lapis, window 4.096), jangkauan teorinya mencapai 32 × 4.096 = 131.072 token (Literatur dan Rumus, paper Mistral 7B). Gemma 2 menyelingi lapisan lokal (window 4.096) dan global (Literatur, paper Gemma 2). Sementara itu, saat menulis teks kata demi kata, model menyimpan vektor *Key* dan *Value* token lama di memori sementara bernama **KV cache** agar tidak perlu dihitung ulang. Teknik **GQA (*Grouped-Query Attention*)** dan **MQA (*Multi-Query Attention*)** mengecilkan KV cache tersebut dengan membagi satu pasang *Key/Value* ke beberapa *head* sekaligus. Seluruhnya diukur di [Modul 3](../lab/modul3.md).

**Normalisasi (Pre-norm dan RMSNorm).** Normalisasi menjaga agar skala angka di dalam jaringan tidak membesar atau mengecil tak terkendali selama training. Di dalam setiap blok transformer, terdapat **jalur residual** (`x + Sublayer(x)`), yaitu jalur pintas yang meneruskan input asli langsung ke output blok agar informasi dan sinyal koreksi (gradien) tidak hilang di lapisan dalam. Pada LLM modern, pembaruan dilakukan dalam dua hal:

1. **Pindahkan ke sebelum sublayer (Pre-norm):** alih-alih menormalisasi setelah penjumlahan residual (*Post-norm*), input dinormalisasi sebelum masuk ke attention atau FFN, lalu hasilnya ditambahkan ke jalur residual yang tetap bersih agar gradien mengalir lancar.
2. **Ganti LayerNorm menjadi RMSNorm:** LayerNorm menghitung rata-rata serta memakai dua parameter (γ dan β), sedangkan RMSNorm melewatkan perhitungan rata-rata dan hanya memakai γ sehingga lebih ringan dengan kualitas setara.

| | Post-norm (2017) | Pre-norm (sekarang) |
|---|---|---|
| Rumus | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Jalur residual | ikut dinormalisasi | lewat bersih |
| Dampak | gradien tersendat, model dalam sulit stabil | gradien lancar, training lebih stabil |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

Pengujian lengkap pre-norm, post-norm, dan RMSNorm tersedia di [Modul 4](../lab/modul4.md).

## 8. Decoding: cara model memilih kata berikutnya

Setelah seluruh blok transformer pada Bagian 7 selesai menghitung peluang setiap kata di kamus, Bagian 8 melanjutkan ke tahap akhir saat inference: bagaimana model memilih satu kata berikutnya? **Decoding** adalah aturan memilih 1 kata berikutnya dari daftar probabilitas seluruh kamus yang dihasilkan di ujung decoder. Tanpa aturan ini, model hanya memiliki skor mentah (*logit*) untuk ribuan kata, bukan satu kata terpilih.

Misalkan setelah softmax, 5 kata teratas memiliki peluang `[0,5; 0,2; 0,15; 0,1; 0,05]` (Rumus). Begini langkah pemilihan pada tiap strategi:

1. **Urutkan kandidat:** susun seluruh kata dari peluang tertinggi (`0,5`) ke terendah (`0,05`).
2. **Saring daftar kandidat:** **Greedy** langsung mengunci kata peringkat 1 (`0,5`); **Top-k** (`k = 2`) hanya mempertahankan 2 kata teratas; **Top-p** (`p = 0,8`) menjumlahkan peluang dari atas hingga melewati 0,8 (`0,5 + 0,2 + 0,15 = 0,85`), sehingga mempertahankan 3 kata.
3. **Ambil 1 kata:** pada Top-k dan Top-p, model mengundi 1 kata secara acak sesuai bobot peluang dari kandidat yang tersisa. Ketika distribusi lebih merata, Top-p otomatis menyertakan lebih banyak kandidat.

| Strategi | Cara kerja | Sifat |
|---|---|---|
| Greedy | selalu memilih peluang tertinggi | deterministik; optimal per langkah, belum tentu menghasilkan kalimat terbaik |
| Beam search | melacak k jalur kalimat terbaik sekaligus | deterministik, biaya lebih tinggi |
| Top-k sampling | memilih acak dari k kandidat teratas | bervariasi |
| Top-p (nucleus) sampling | mengambil himpunan kandidat terkecil dengan total peluang ≥ p | bervariasi; jumlah kandidat menyesuaikan bentuk distribusi |

### Temperature

**Temperature (T)** adalah pengatur ketajaman distribusi peluang sebelum kata dipilih. Nilai T rendah membuat model lebih konsisten dan berhati-hati, sedangkan T tinggi membuat pilihan kata lebih beragam.

Prosesnya pada tiga skor mentah (*logit*) `[2, 1, 0]` berjalan dalam tiga langkah (Rumus):

1. **Bagi setiap logit dengan T:** semakin kecil T, jarak antar skor menjadi semakin lebar.
2. **Hitung softmax:** ubah skor hasil bagi menjadi probabilitas yang berjumlah 1.
3. **Amati hasilnya:** pada T = 0,5, kata pertama mendominasi di 0,867 (mendekati greedy); pada T = 1, peluangnya 0,665 · 0,245 · 0,090; pada T = 2, peluang merata menjadi 0,506 · 0,307 · 0,186.

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

| T | Probabilitas | Sifat |
|---|---|---|
| 0,5 | 0,867 · 0,117 · 0,016 | tajam, mendekati greedy |
| 1 | 0,665 · 0,245 · 0,090 | softmax standar |
| 2 | 0,506 · 0,307 · 0,186 | datar, lebih acak |

Gunakan kontrol Greedy, Top-k, Top-p, dan slider Temperature di bawah untuk melihat kandidat mana yang dipertahankan dan mana yang disaring:

<div class="viz" data-viz="decoding"></div>

Tugas yang memerlukan hasil konsisten (seperti ringkasan) memakai T rendah. Di lab kita, GPT mini memakai T = 0,8 dengan top-k 50 ([Modul 2A](../lab/modul2a.md)).

### Mengapa T = 0 tidak selalu deterministik?

Secara teori, input identik dengan T = 0 seharusnya selalu menghasilkan jawaban yang persis sama. Pada server produksi, output terkadang tetap sedikit berbeda karena cara GPU memproses banyak permintaan sekaligus:

1. **Penggabungan batch:** server menggabungkan permintaan satu pengguna dengan permintaan pengguna lain dalam satu batch agar GPU efisien.
2. **Urutan penjumlahan berubah:** perubahan ukuran batch menggeser urutan penjumlahan angka di dalam kernel GPU.
3. **Pembulatan floating-point tidak asosiatif:** pada float64, \((10^{20} + 1) - 10^{20} = 0\), padahal hasil eksaknya 1 (Rumus). Selisih pembulatan kecil ini cukup untuk membalikkan urutan dua kandidat kata yang skornya hampir seri. Thinking Machines Lab (2025) mengidentifikasi penyebabnya pada kernel GPU yang tidak *batch-invariant*.

### Guided decoding

**Guided decoding** adalah cara memaksa keluaran model selalu mematuhi format tertentu (seperti JSON) dengan menyaring token yang tidak sah pada setiap langkah. Instruksi biasa seperti *"jawab dalam JSON"* sering berhasil, tetapi tidak menjamin 100% valid.

Langkah kerjanya sederhana:

1. **Tetapkan aturan format:** misalnya, respons JSON yang valid wajib diawali karakter `{`.
2. **Nolkan peluang token ilegal:** sebelum memilih kata di tiap langkah, sistem menetapkan probabilitas semua token yang melanggar tata bahasa menjadi 0.
3. **Pilih dari token sah saja:** model hanya memilih token yang memenuhi aturan, sehingga struktur output dijamin selalu valid saat diproses program.

## 9. Prompting dan jendela konteks

Bagian 8 mengatur cara model memilih kata keluaran. Bagian 9 menutup fondasi ini dari sisi masukan: bagaimana menyusun instruksi dan konteks di dalam jendela konteks agar jawaban model tetap akurat? **Prompting** adalah cara menyusun instruksi, contoh, dan dokumen pendukung di dalam **jendela konteks (*context window*)**, yaitu batas total token yang dapat dibaca model sekaligus (mencakup prompt sekaligus jawaban yang telah ditulis). Model besar saat ini menerima sekitar 1 juta token input dan menghasilkan sekitar 100 ribu token output (Literatur, CME295 Lecture 2).

Patokan cepat untuk teks bahasa Inggris (Perkiraan, CME295 Lecture 2):

| Patokan | Nilai |
|---|---|
| 1 token | ±0,75 kata |
| 1 halaman | ±400 kata ≈ 500 token |
| 10.000 token | satu laporan teknis |
| 100.000 token | satu buku |

Teks bahasa Indonesia umumnya memakai lebih banyak token per kata. Perbandingan angkanya antar tokenizer diukur di [Modul 1](../lab/modul1.md).

**Context rot.** Konteks yang lebih panjang tidak otomatis meningkatkan mutu. Semakin penuh konteks, semakin sulit model menemukan satu fakta kecil di dalamnya. Pada uji *needle in a haystack*, akurasi menurun pada konteks sangat panjang, terutama ketika fakta berada di tengah dokumen (Literatur, CME295 Lecture 2). Oleh karena itu, teknik seperti [RAG](agents.md) hanya mengambil potongan teks yang relevan.

Secara praktis, pemilihan pola prompting dimulai dari yang paling sederhana lalu naik bertahap jika tugas membutuhkan penalaran lebih dalam. Sebagai perbandingan pada soal *"Toko punya 12 apel, terjual 3, lalu datang 4 lagi. Berapa sisanya?"*:

- **Zero-shot (tanpa langkah):** model langsung menebak angka akhir (`"13"`), yang rentan meleset pada soal berhitung panjang.
- **Chain of thought (dengan langkah):** model diminta menuliskan langkah perhitungannya dulu (`12 - 3 = 9`, lalu `9 + 4 = 13`), sehingga akurasi penalaran meningkat.

| Teknik | Cara kerja | Catatan |
|---|---|---|
| Zero-shot | langsung bertanya tanpa contoh | paling hemat token |
| Few-shot (in-context learning) | menyertakan beberapa contoh tanya-jawab di prompt | menambah token; jarang dibutuhkan jika instruksi sudah jelas |
| Chain of thought | meminta model menuliskan langkah penalaran terlebih dahulu | meningkatkan akurasi; berkembang ke [model reasoning](rl.md) |
| Self-consistency | menghasilkan beberapa jalur penalaran lalu memilih suara terbanyak | lebih stabil, biaya token berlipat |

## Ringkasan: arsitektur dan konfigurasi LLM modern

Tabel berikut memisahkan dua hal yang sering disamakan: **arsitektur** (susunan komponen di dalam model: posisi, attention, normalisasi, FFN) dan **konfigurasi** (cara model dilatih dan memilih kata saat decoding):

| Lapisan | Pilihan umum | Alasan |
|---|---|---|
| Tokenizer | subword (BPE), kamus besar | menyeimbangkan kata tak dikenal dan panjang teks |
| Arsitektur | decoder-only | sederhana, semua tugas menjadi teks ke teks |
| Posisi | RoPE | bekerja di attention, sadar jarak, tanpa parameter ekstra |
| Attention | GQA + campuran sliding window dan global | KV cache hemat, biaya lebih rendah |
| Normalisasi | pre-norm + RMSNorm | gradien stabil dan hitungan ringan |
| FFN | dense atau MoE | MoE memberi parameter besar dengan hitungan per token tetap kecil |
| Training | ±20 token per parameter, atau lebih jika inference harus hemat | optimal untuk *compute budget* |
| Decoding | sampling (temperature, top-p), guided decoding untuk format ketat | fleksibel namun terkendali |

Seluruh arsitektur dan konfigurasi modern ini dirakit dan dibandingkan langsung dengan arsitektur GPT-2 di [Modul 7 · Penutup](../lab/modul7.md). Untuk mempelajari tahap lanjutan seperti mid-training, SFT, LoRA, dan alignment, lanjutkan ke [Training bertahap](training.md).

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
