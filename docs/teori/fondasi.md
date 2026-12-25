# Fondasi transformer & LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) dan [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Kenapa transformer bisa menggantikan hampir semua metode bahasa sebelumnya? Dan apa saja yang berubah sejak paper 2017 sampai LLM hari ini? Halaman ini menjawab keduanya dari nol. Topik yang sudah punya eksperimen sendiri cukup diringkas di sini, lalu ditautkan ke halaman lab-nya.

## Kamus singkat

Kalau kamu baru mengenal dunia LLM, pegang dulu arti 9 istilah yang sering muncul di halaman ini:

| Istilah | Arti sederhana |
|---|---|
| **NLP** (*Natural Language Processing*) | bidang ilmu yang melatih komputer memahami dan menulis bahasa manusia |
| **Token** | potongan teks (kata, bagian kata, atau tanda baca) yang diberi nomor ID |
| **Vektor / Embedding** | daftar angka seperti koordinat peta yang mewakili arti sebuah token |
| **Self-attention** | mekanisme agar tiap kata bisa "melirik" kata lain untuk menangkap konteks |
| **Transformer** | arsitektur jaringan saraf berbasis attention yang menjadi otak hampir semua LLM modern |
| **Encoder & Decoder** | *encoder* membaca teks secara utuh; *decoder* menulis teks satu kata demi satu kata |
| **Parameter** | jutaan hingga miliaran angka bobot di dalam model yang dipelajari saat training |
| **Loss & Perplexity** | ukuran seberapa sering model salah tebak; makin kecil angkanya, makin pintar modelnya |
| **Decoding** | cara model memilih 1 kata berikutnya dari daftar peluang di kamus |

| Bagian | Pertanyaan |
|---|---|
| 0. Mulai dari nol | Apa itu token, vektor, dan bagaimana alur kerja LLM? |
| 1. Mengenal NLP | Apa itu NLP, tugasnya apa saja, dan bagaimana mengukurnya? |
| 2. Sebelum transformer | Kenapa cara lama seperti one-hot, word2vec, dan RNN terasa mentok? |
| 3. Self-attention | Bagaimana transformer menghubungkan semua kata sekaligus? |
| 4. Tiga keluarga model | Apa beda BERT dan GPT, dan kenapa GPT yang menang? |
| 5. Scaling | Kapan memperbesar model sepadan dengan biayanya? |
| 6. Mixture of Experts | Bagaimana model bisa besar tapi tetap ringan saat dipakai? |
| 7. Komponen modern | Bagian apa dari transformer 2017 yang sudah diganti? |
| 8. Decoding | Bagaimana model memilih satu kata berikutnya? |
| 9. Prompting | Seberapa panjang konteks yang benar-benar membantu? |

## 0. Mulai dari nol: token, vektor, dan alur LLM

Sebelum masuk ke sejarah dan rumus, kita pahami dulu tiga hal paling dasar. Ketiga ide ini dipakai di seluruh situs: **token**, **vektor**, dan **alur kerja LLM**.

### Apa itu token?

Komputer tidak bisa membaca huruf. Ia hanya paham angka. Jadi sebelum diproses, teks dipotong dulu menjadi kepingan kecil yang disebut **token**.

Satu token bisa berupa kata utuh, potongan kata, atau tanda baca. Setiap token lalu diberi nomor ID dari kamus model. Contohnya, `"pembelajaran mesin"` bisa dipecah menjadi 3 token `["pem", "belajaran", " mesin"]` dengan ID `[142, 871, 305]`.

Kenapa memakai potongan kata (*subword*)? Supaya kamus model tetap kecil, tapi tetap bisa membaca kata baru. Cara membuat tokenizer dibahas lengkap di [Modul 1 · Tokenizer](../lab/modul1.md).

### Apa itu vektor (embedding)?

Nomor ID saja belum punya arti. ID 871 tidak berarti "lebih besar" atau "lebih mirip" daripada ID 142. Supaya model tahu arti kata, tiap ID diubah menjadi **vektor** (*embedding*).

Bayangkan vektor seperti koordinat di sebuah peta makna. Ini contoh peta 3 dimensi yang sangat sederhana (Perkiraan, contoh ilustrasi):

| Kata | Makhluk hidup | Berbulu | Perabot |
|---|---:|---:|---:|
| kucing | 0,95 | 0,90 | 0,02 |
| anjing | 0,94 | 0,88 | 0,03 |
| meja | 0,01 | 0,02 | 0,96 |

Di peta ini, *kucing* dan *anjing* duduk berdekatan karena koordinatnya mirip. Sementara itu, *meja* berada jauh di sudut lain.

Di LLM sungguhan, satu vektor tentu bukan cuma 3 angka. Ukurannya ratusan sampai ribuan angka (di lab kita 384 angka; di model besar 4.096 angka atau lebih). Semua angka ini tidak diisi manusia, melainkan dipelajari sendiri oleh model saat training.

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

Setiap kali kamu mengirim prompt, teks berjalan melewati 6 langkah ini:

1. **Teks masuk:** kamu mengetik prompt, misalnya `"Ibu kota Indonesia adalah"`.
2. **Tokenisasi:** prompt dipotong menjadi token, lalu diubah ke daftar nomor ID.
3. **Embedding + posisi:** tiap ID ditukar dengan vektor maknanya, lalu ditambah tanda urutan kata.
4. **Blok Transformer (×N lapis):** lapisan *attention* membuat tiap kata saling bertukar konteks. Setelah itu, *FFN* mengolah vektor tiap kata lebih dalam.
5. **Linear + Softmax:** vektor kata terakhir diubah menjadi peluang untuk seluruh kamus (misalnya `"Jakarta"` 85%, `"Surabaya"` 3%).
6. **Decoding dan loop:** model memilih 1 kata lanjutan lalu menempelkannya di belakang input. Langkah 2 sampai 6 lalu diulang sampai muncul tanda berhenti (`<eot>`).

Dengan peta ini di kepala, bagian 1 sampai 9 akan membedah isi tiap kotak satu per satu.

## 1. Mengenal NLP dan cara mengukurnya

Pernah memakai Google Translate, koreksi ejaan di HP, filter spam email, atau chat dengan AI? Semua itu adalah contoh **NLP** (*Natural Language Processing*). Singkatnya, NLP adalah bidang yang melatih komputer memahami dan menulis bahasa manusia.

Hampir semua tugas NLP bisa dibagi menjadi tiga jenis menurut bentuk keluarannya:

| Kategori | Input → output | Contoh sehari-hari | Metrik umum |
|---|---|---|---|
| Klasifikasi | teks → 1 label | filter spam, cek sentimen, deteksi bahasa | accuracy, precision, recall, F1 |
| Klasifikasi per token | teks → label tiap token | menandai nama orang/kota (NER), jenis kata (POS) | precision/recall/F1 per token |
| Generasi | teks → teks | terjemahan, tanya-jawab, ringkasan, menulis kode | BLEU, ROUGE, perplexity |

Bagaimana cara mengukur apakah model NLP sudah bagus? Ambil contoh **filter spam email**. Misalkan ada 100 email masuk, dan 10 di antaranya benar-benar spam.

Filter kita menandai 8 email sebagai spam. Ternyata 6 memang spam, sedangkan 2 adalah email biasa yang salah tebak. Dari sini kita mendapat dua ukuran penting:

- **Precision:** dari 8 email yang dituduh spam, 6 benar-benar spam. Jadi ketepatannya 6/8 (75%).
- **Recall:** dari 10 spam sungguhan, 6 berhasil ditangkap. Jadi cakupannya 6/10 (60%).
- **F1:** gabungan keduanya (rata-rata harmonik) agar kita tidak bisa curang hanya dengan menaikkan salah satunya.

Kenapa tidak melihat *accuracy* saja? Bayangkan dari semua email, 99% normal dan cuma 1% spam. Filter malas yang selalu menjawab "bukan spam" langsung dapat akurasi 99%, padahal tidak menangkap satu pun spam (Rumus). Begitu dicek recall kelas spam-nya, langsung ketahuan: 0%.

Untuk tugas menulis teks (seperti terjemahan), penilaiannya lebih sulit karena jawaban benar bisa beragam. BLEU dan ROUGE membandingkan teks model dengan jawaban acuan buatan manusia, sehingga butuh label yang mahal. Pembahasan lengkapnya ada di [Evaluasi LLM dan agent](evaluasi.md).

Sebaliknya, **perplexity** tidak butuh teks acuan. Ia mengukur seberapa "kaget" model terhadap sebuah kalimat dari peluang yang ia hitung sendiri. Makin rendah makin bagus. Di lab, kita memakai ukuran serupa, yaitu *loss* dan *bits-per-byte* ([Modul 2A](../lab/modul2a.md)).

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

Sebelum transformer muncul pada 2017, peneliti sudah mencoba beberapa cara mengubah kata menjadi angka. Melihat kelemahan cara lama ini membuat kita paham kenapa transformer lahir.

### One-hot: semua kata terasa asing

Cara paling awal sangat sederhana. Kalau kamus berisi V kata, tiap kata diberi vektor sepanjang V yang isinya nol semua, kecuali satu angka 1 di posisinya. Dengan kamus `[teddy, bear, soft, book]`, kata `"bear"` menjadi `[0, 1, 0, 0]`.

Masalahnya, dua vektor one-hot yang berbeda selalu tegak lurus. Jadi *cosine similarity* antar kata selalu 0 (Rumus). Bagi model, `"bear"` sama jauhnya dari `"teddy"` maupun dari `"book"`.

### Word2vec: mulai belajar arti kata

Pada 2013, Word2vec hadir lewat permainan tebak kata sederhana. Varian CBOW menebak kata tengah dari kata di sekitarnya, sedangkan skip-gram melakukan kebalikannya. Yang kita simpan bukan tebakannya, melainkan bobot lapisan tengahnya. Bobot itulah yang menjadi vektor embedding dengan ukuran d jauh lebih kecil dari V.

Hasilnya menarik karena hubungan makna ikut tertangkap. Vektor `"king" − "man" + "woman"` jatuh paling dekat ke `"queen"` (Literatur, Mikolov dkk. 2013). Tapi Word2vec masih punya dua batas besar. Ia tidak peduli urutan kata, dan satu kata cuma punya satu vektor tetap. Jadi kata `"bank"` sungai dan `"bank"` keuangan terpaksa memakai vektor yang sama.

### RNN dan LSTM: urutan masuk, ingatan bocor

Supaya urutan kata terbaca, peneliti memakai RNN. Model ini membaca kata satu per satu sambil membawa catatan ringkas (*hidden state*). LSTM lalu menambah *cell state* agar ingatan penting bertahan lebih lama.

Sayangnya, saat kalimat panjang, gradiennya bermasalah. Di proses belajar (*backpropagation*), gradien dikalikan berkali-kali dari belakang ke depan. Faktor 0,9 yang dikalikan 50 kali menyusut menjadi ±0,005 (*vanishing gradient*), sehingga model lupa awal kalimat. Sebaliknya, faktor 1,1 yang dikalikan 50 kali meledak menjadi ±117 (*exploding gradient*) (Rumus).

Selain itu, RNN sangat lambat. Ia wajib menunggu kata sebelumnya selesai dibaca, sehingga tidak bisa jalan serentak di GPU. **Attention** (Bahdanau dkk. 2014) lalu dibuat sebagai tambalan: decoder diberi jalan pintas untuk langsung melirik kata input yang relevan.

## 3. Self-attention dan transformer encoder-decoder

Pada 2017, paper *Attention Is All You Need* (Vaswani dkk. 2017) membuang RNN seluruhnya. Mereka hanya menyisakan attention. Di dalam **self-attention**, setiap kata langsung melihat semua kata lain sekaligus memakai tiga peran:

| Proyeksi | Peran | Analogi |
|---|---|---|
| Query (Q) | milik token yang sedang dihitung | "saya lagi mencari info apa?" |
| Key (K) | milik tiap token yang bisa dilihat | "saya punya info tentang apa?" |
| Value (V) | isi informasi yang diambil | "ini isi infonya" |

Ketiga vektor ini didapat dari mengalikan embedding X dengan matriks bobot: \(Q = XW_q\), \(K = XW_k\), dan \(V = XW_v\). Lalu perhatiannya dihitung dengan satu rumus:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Perkalian \(QK^\top\) membuat tabel skor n × n antara semua query dan key. Softmax per baris mengubah skor itu menjadi bobot peluang yang jumlahnya 1. Pembagian \(\sqrt{d_k}\) menjaga angka skor tidak terlalu besar; tanpa itu, softmax jadi terlalu tajam dan gradien mengecil.

Dalam praktiknya, *multi-head attention* menjalankan hitungan ini h kali secara paralel dari sudut pandang berbeda. Hasilnya digabung, lalu diproyeksikan kembali ke `d_model`. Contoh hitungan lengkap dengan 6 token bisa kamu lihat di [Modul 2A](../lab/modul2a.md). Karena semuanya perkalian matriks besar, semua token bisa dihitung bersamaan di GPU.

<div class="viz" data-viz="attention"></div>

### Arsitektur encoder-decoder

Transformer 2017 awalnya dibuat untuk menerjemahkan bahasa. Isinya dua tumpukan blok: encoder membaca kalimat sumber, lalu decoder menulis terjemahannya.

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
| Self-attention encoder | semua kata input saling melihat, ke kiri dan ke kanan |
| Masked self-attention decoder | tiap kata hanya boleh melihat dirinya dan kata sebelumnya |
| Cross-attention | decoder mencari kata sumber mana yang cocok untuk kata yang sedang ditulis |
| FFN | lapisan pemroses per token dengan ukuran lebih lebar dari `d_model` |
| Positional encoding | memberi tahu urutan kata, karena attention sendiri tidak peduli urutan |
| Linear + softmax | mengubah vektor terakhir menjadi peluang atas seluruh kamus |

Saat menerjemahkan `"A cute teddy bear is reading."`, alurnya seperti ini:

1. Potong kalimat menjadi token, lalu tambah penanda awal dan akhir (`[BOS]`, `[EOS]`).
2. Ubah tiap token menjadi embedding dan tambah posisi (matriks n × `d_model`).
3. Encoder (N lapis) mengolah kalimat sumber menjadi representasi yang sadar konteks.
4. Decoder mulai dari `[BOS]`. Ia menjalankan masked self-attention, cross-attention ke encoder, lalu FFN.
5. Linear + softmax mengeluarkan peluang kata pertama. Kata terpilih lalu dimasukkan kembali ke decoder.
6. Ulangi langkah 4–5 sampai model mengeluarkan `[EOS]`.

### Label smoothing

Satu kalimat sering punya banyak lanjutan yang sama-sama benar, misalnya *"what a great day"*, *"lecture"*, atau *"book"*. **Label smoothing** melunakkan target one-hot yang terlalu kaku. Kata yang benar diberi nilai \(1 - \varepsilon\), dan sisanya dibagi rata \(\varepsilon / (V - 1)\) ke kata lain.

Pada kamus 4 kata dengan ε = 0,1, target `[1, 0, 0, 0]` menjadi `[0,9; 0,033; 0,033; 0,033]` (Rumus). Model tidak terlalu keras kepala, dan paper transformer melaporkan skor BLEU ikut naik (Literatur, Vaswani dkk. 2017).

## 4. Tiga keluarga model: encoder-decoder, encoder-only, decoder-only

Dari arsitektur 2017, perkembangan model bahasa terpecah menjadi tiga keluarga:

| Keluarga | Bagian yang dipakai | Cara kerja | Contoh |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | teks ke teks; input dibaca dua arah | T5, mT5 |
| Encoder-only | encoder saja | embedding kalimat dipetakan ke label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder tanpa cross-attention | semua tugas jadi tebak kata berikutnya | seri GPT, hampir semua LLM sekarang |

### BERT: membaca konteks dari dua arah

BERT (Devlin dkk. 2018) hanya memakai bagian encoder. Karena bisa melihat ke kiri dan ke kanan sekaligus, representasinya disebut *bidirectional*. BERT memakai tokenizer WordPiece dengan kamus ±30.000 token (Literatur, paper BERT) dan tiga token khusus:

| Token | Fungsi |
|---|---|
| `[CLS]` | dipasang di awal; vektor akhirnya merangkum seluruh kalimat untuk klasifikasi |
| `[SEP]` | memisahkan kalimat A dan B, sekaligus menutup input |
| `[MASK]` | menutup kata yang harus ditebak saat latihan MLM |

Embedding input BERT menggabungkan token, posisi, dan segmen (kalimat A atau B). BERT dilatih memakai dua tugas yang labelnya otomatis dibuat dari teks mentah:

| Tugas | Cara kerja |
|---|---|
| MLM (masked language modeling) | 15% token dipilih: 80% diganti `[MASK]`, 10% kata acak, 10% dibiarkan; model menebak kata aslinya |
| NSP (next sentence prediction) | dua kalimat (50% berurutan, 50% acak); model menebak dari `[CLS]` apakah B lanjutan A |

Angka ini dari paper BERT (Literatur). Aturan 80/10/10 dipakai supaya model tidak terlalu bergantung pada `[MASK]`, karena token ini tidak muncul saat fine-tuning. Ukuran standarnya BERT-base (12 layer, hidden 768, 12 head, ±110 juta parameter) dan BERT-large (24 layer, hidden 1024, 16 head, ±340 juta parameter) (Literatur, paper BERT).

BERT sangat kuat untuk tugas pemahaman teks seperti klasifikasi sentimen. Tapi tiap tugas butuh fine-tuning sendiri, dan BERT tidak dirancang untuk menulis teks panjang dari nol.

### GPT: semua tugas jadi "tebak kata berikutnya"

GPT memilih jalur lebih sederhana: cukup pakai decoder. Semua tugas diubah menjadi teks ke teks. Mau cek sentimen? Tinggal tulis prompt *"Apakah kalimat ini positif atau negatif? …"*. Fine-tuning tetap membantu, tapi tidak lagi wajib.

| Aspek | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention pada input | dua arah | causal (hanya ke kiri) |
| Attention pada output | causal | causal |
| Perlakuan input | lewat encoder terpisah | satu urutan bersama output |
| Cocok untuk | pasangan sumber → target | semua tugas, termasuk chat |

Decoder-only akhirnya menang karena paling simpel. Cukup satu urutan teks, satu fungsi loss, dan gampang diperbesar. Semua lab di situs ini memakai decoder-only sejak [Modul 2A](../lab/modul2a.md).

## 5. Scaling: kapan memperbesar model sepadan?

Pada 2020, Kaplan dkk. menemukan pola yang rapi. Loss turun secara teratur saat jumlah parameter, jumlah data, dan compute dinaikkan. Model besar juga lebih hemat data untuk mencapai loss yang sama. Temuan ini memicu tren model raksasa pada 2020–2022.

!!! note "FLOPs vs FLOPS"
    Bedanya cuma huruf besar dan kecil. **FLOPs** (s kecil) adalah total jumlah hitungan yang dikerjakan. **FLOPS** (atau FLOP/s) adalah kecepatan hitung per detik milik GPU. Melatih LLM besar butuh sekitar \(10^{25}\) FLOPs (Literatur, L2). Kecepatan GPU di lab ini diukur di [Modul 0](../lab/modul0.md).

Dua tahun kemudian, Hoffmann dkk. (2022) bertanya lebih tajam. Jika anggaran compute tetap, lebih baik memperbesar model atau menambah data? Jawabannya, keduanya harus naik seimbang di sekitar **20 token training per parameter**.

Buktinya jelas: model Chinchilla (70B parameter, 1,4 triliun token) mengalahkan Gopher (280B parameter) pada biaya compute yang sama (Literatur, paper Chinchilla). Banyak model 2022 ternyata terlalu besar untuk datanya (*undertrained*).

Biaya training kira-kira dihitung dengan rumus:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

Di sini N adalah jumlah parameter dan D jumlah token. Model 1 miliar parameter di titik Chinchilla butuh ±20 miliar token. Biayanya \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}\) FLOPs (Rumus).

Satu catatan penting: titik Chinchilla hanya optimal untuk biaya **training**. Model kecil jauh lebih murah saat melayani jutaan pengguna. Karena itu banyak tim sengaja melatih model kecil jauh melewati 20 token per parameter. Uji Chinchilla mini ini kita jalankan langsung di [Modul 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

Kalau ada soal matematika, cukup tanya ke guru matematika. Tidak perlu memanggil semua guru di sekolah. **Mixture of Experts (MoE)** memakai ide yang sama: untuk tiap token, hanya sebagian kecil model yang aktif. Jadi total parameternya bisa besar, tapi hitungannya per token tetap ringan.

| Jenis | Cara kerja | Output |
|---|---|---|
| Dense MoE | semua expert dihitung, router hanya memberi bobot | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router memilih top-k expert, sisanya dilewati | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLM memakai *sparse MoE*. Yang dipecah menjadi beberapa expert adalah lapisan FFN, sedangkan attention tetap dipakai bersama. Router memilih jalur tiap token dan ikut belajar lewat backpropagation.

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

MoE punya satu jebakan. Expert yang sering terpilih di awal akan mendapat lebih banyak latihan, jadi makin pintar, lalu makin sering dipilih lagi. Akibatnya semua token menumpuk di satu expert sementara yang lain menganggur. Ini disebut **routing collapse**.

Obatnya adalah *load-balancing loss* yang memaksa router membagi beban secara merata (Literatur, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N adalah jumlah expert, \(f_i\) bagian token yang masuk ke expert i, dan \(P_i\) rata-rata peluang router untuk expert i. Lihat bedanya pada 4 expert (Rumus):

| Kondisi | \(f\) dan \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| merata | 0,25 untuk tiap expert | 4 × (4 × 0,25 × 0,25) = 1 |
| collapse ke satu expert | 1 untuk expert 1, 0 untuk lainnya | 4 × 1 = 4 |

Saat collapse, loss naik empat kali lipat sehingga router dipaksa menyebar lagi. Karena memilih top-k tidak bisa diturunkan, \(f_i\) dianggap konstanta dan gradien mengalir lewat \(P_i\). Efek routing collapse dengan dan tanpa loss ini kita ukur langsung di [Modul 5](../lab/modul5.md).

### Tren desain MoE

- **Shared expert:** satu atau beberapa expert selalu aktif untuk pengetahuan umum. Jadi expert lain bisa fokus ke hal khusus.
- **Fine-grained expert:** memakai banyak expert kecil, bukan cuma 8 atau 16 expert besar. DeepSeek-V3 memakai 256 expert routed + 1 shared dengan 8 aktif per token (total 671B parameter, 37B aktif) (Literatur, paper DeepSeek-V3). Kimi K2 memakai 384 expert, total ±1T parameter dengan 32B aktif (Literatur, paper Kimi K2).
- Generasi awal seperti Mixtral 8x7B memakai 8 expert dengan top-2 (Literatur, paper Mixtral).

Hukum Chinchilla dibuat untuk model dense. Jadi tim yang membangun MoE biasanya menjalankan uji kecil sendiri untuk memilih desainnya.

## 7. Komponen yang diganti di LLM modern

Jika dibandingkan dengan transformer 2017, ada empat bagian utama yang hampir selalu diperbarui di LLM sekarang:

| Komponen | Transformer 2017 | LLM sekarang | Dibahas di |
|---|---|---|---|
| Posisi | sinusoidal, ditambah ke embedding | RoPE, memutar Q dan K di attention | [Modul 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Modul 3](../lab/modul3.md) |
| Normalisasi | post-norm + LayerNorm | pre-norm + RMSNorm | [Modul 4](../lab/modul4.md) |
| FFN | dense | dense atau MoE | [Modul 5](../lab/modul5.md) |

**Posisi.** Self-attention tidak tahu urutan kata, jadi posisi harus disuntikkan. Cara lama menempelkannya di awal, sehingga ikut terbawa ke FFN yang tidak membutuhkannya. **RoPE** bekerja langsung di dalam attention agar skor bergantung pada jarak antar kata. Empat metode posisi dan ekstensi konteks YaRN diuji di [Modul 2B](../lab/modul2b.md).

**Attention.** *Sliding window* membatasi tiap token melihat w token terakhir saja. Biayanya turun dari O(n²) menjadi O(n·w), tapi jangkauannya tetap jauh karena lapisan bertumpuk. Mistral 7B (32 lapis, window 4.096) secara teori menjangkau 32 × 4.096 = 131.072 token (Literatur dan Rumus, paper Mistral 7B). Gemma 2 menyelingi lapisan lokal (window 4.096) dan global (Literatur, paper Gemma 2). GQA dan MQA mengecilkan KV cache dengan berbagi key/value antar head. Semua diukur di [Modul 3](../lab/modul3.md).

**Normalisasi.** Ada dua pilihan: di mana letaknya, dan rumus apa yang dipakai.

| | Post-norm (2017) | Pre-norm (sekarang) |
|---|---|---|
| Rumus | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Jalur residual | ikut dinormalisasi | lewat bersih |
| Dampak | gradien tersendat, model dalam sulit stabil | gradien lancar, training lebih stabil |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm menghitung rata-rata dan memakai dua parameter (γ dan β). RMSNorm melewatkan rata-rata dan cuma memakai γ, jadi lebih ringan tapi hasilnya setara. Uji lengkap pre-norm, post-norm, dan RMSNorm ada di [Modul 4](../lab/modul4.md).

## 8. Decoding: cara model memilih kata berikutnya

Di ujung decoder, vektor terakhir diubah menjadi skor mentah (*logit*) untuk tiap kata di kamus. Softmax lalu mengubahnya menjadi peluang. Strategi **decoding** menentukan bagaimana 1 kata dipilih dari peluang itu:

| Strategi | Cara kerja | Sifat |
|---|---|---|
| Greedy | selalu ambil peluang tertinggi | deterministik; bagus per langkah, belum tentu kalimat terbaik |
| Beam search | melacak k jalur kalimat terbaik sekaligus | deterministik, lebih mahal |
| Top-k sampling | pilih acak dari k kandidat teratas | bervariasi |
| Top-p (nucleus) sampling | ambil kumpulan kandidat terkecil dengan total peluang ≥ p | bervariasi; jumlah kandidat ikut bentuk distribusi |

Lihat contoh peluang `[0,5; 0,2; 0,15; 0,1; 0,05]` (Rumus). Top-k dengan k = 2 selalu mengambil 2 kata teratas. Top-p dengan p = 0,8 mengambil 3 kata, karena baru pada 0,5 + 0,2 + 0,15 = 0,85 totalnya lewat 0,8. Kalau distribusinya sedang rata, top-p otomatis membuka lebih banyak pilihan.

### Temperature

Kita juga bisa mengatur seberapa berani atau hati-hati pilihan model lewat **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Ini contohnya pada tiga logit `[2, 1, 0]` (Rumus):

| T | Probabilitas | Sifat |
|---|---|---|
| 0,5 | 0,867 · 0,117 · 0,016 | tajam, mendekati greedy |
| 1 | 0,665 · 0,245 · 0,090 | softmax biasa |
| 2 | 0,506 · 0,307 · 0,186 | datar, lebih acak |

Coba mainkan tombol Greedy, Top-k, Top-p, dan geser slider Temperature di bawah. Kamu bisa melihat langsung kata mana yang lolos dan mana yang terbuang:

<div class="viz" data-viz="decoding"></div>

Tugas yang butuh hasil konsisten (seperti ringkasan) memakai T rendah. Di lab kita, GPT mini memakai T = 0,8 dengan top-k 50 ([Modul 2A](../lab/modul2a.md)).

### Kenapa T = 0 pun tidak selalu deterministik?

Di atas kertas, input sama dengan T = 0 seharusnya selalu memberi jawaban sama. Tapi di server produksi, request kita digabung dalam satu batch bersama pengguna lain.

Masalahnya, penjumlahan bilangan desimal di komputer tidak asosiatif. Pada float64, \((10^{20} + 1) - 10^{20} = 0\), padahal seharusnya 1 (Rumus). Beda ukuran batch mengubah urutan penjumlahan di GPU, sehingga hasil tipis bisa bergeser. Thinking Machines Lab (2025) menyebut penyebabnya adalah kernel GPU yang tidak *batch-invariant*.

### Guided decoding

Meminta *"jawab dalam JSON"* biasanya berhasil, tapi tidak 100% pasti. **Guided decoding** mengunci daftar token legal di tiap langkah mengikuti aturan formatnya. Misalnya huruf pertama wajib `{`, sehingga output dijamin valid.

## 9. Prompting dan jendela konteks

*Context window* adalah semua token yang dibaca model saat menebak kata berikutnya. Ini mencakup prompt sekaligus jawaban yang sudah ditulis. Model besar kini menerima sekitar 1 juta token input dan menghasilkan sekitar 100 ribu token output (Literatur, L2).

Patokan cepat untuk teks Inggris (Perkiraan, dari L2):

| Patokan | Nilai |
|---|---|
| 1 token | ±0,75 kata |
| 1 halaman | ±400 kata ≈ 500 token |
| 10.000 token | satu laporan teknis |
| 100.000 token | satu buku |

Teks Indonesia biasanya memakai lebih banyak token per kata. Angkanya antar tokenizer diukur di [Modul 1](../lab/modul1.md).

**Context rot.** Konteks makin panjang bukan berarti makin bagus. Makin penuh isinya, makin sulit model menemukan satu fakta kecil di dalamnya. Di uji *needle in a haystack*, akurasi turun drastis saat konteks sangat panjang, apalagi bila faktanya ada di tengah dokumen (Literatur, L2). Karena itu teknik seperti [RAG](agents.md) hanya mengambil potongan teks yang relevan.

| Teknik | Cara kerja | Catatan |
|---|---|---|
| Zero-shot | langsung bertanya tanpa contoh | paling hemat token |
| Few-shot (in-context learning) | beri beberapa contoh tanya-jawab di prompt | menambah token; makin jarang perlu jika instruksi sudah jelas |
| Chain of thought | minta model menulis langkah berpikirnya dulu | menaikkan akurasi; berlanjut ke [model reasoning](rl.md) |
| Self-consistency | buat beberapa jalur jawaban lalu ambil suara terbanyak | lebih stabil, tapi biaya berlipat |

## Ringkasan: resep LLM modern

| Lapisan | Pilihan umum | Alasan |
|---|---|---|
| Tokenizer | subword (BPE), kamus besar | seimbang antara kata asing dan panjang teks |
| Arsitektur | decoder-only | sederhana, semua tugas jadi teks ke teks |
| Posisi | RoPE | bekerja di attention, sadar jarak, tanpa parameter ekstra |
| Attention | GQA + campuran sliding window dan global | KV cache hemat, biaya lebih rendah |
| Normalisasi | pre-norm + RMSNorm | gradien stabil dan hitungan ringan |
| FFN | dense atau MoE | MoE memberi parameter besar tapi hitungan per token kecil |
| Training | ±20 token per parameter, atau lebih jika inference harus murah | optimal untuk anggaran compute |
| Decoding | sampling (temperature, top-p), guided decoding untuk format pasti | luwes tapi terkendali |

Semua resep modern ini kita rakit dan adu melawan resep GPT-2 di [Modul 7 · Penutup](../lab/modul7.md). Untuk melihat tahap lanjutan seperti mid-training, SFT, LoRA, dan alignment, lanjut ke [Training bertahap](training.md).

## Soal latihan

??? question "1. Kenapa cosine similarity dua kata one-hot selalu 0?"
    Dua vektor one-hot yang berbeda punya angka 1 di posisi berbeda, sehingga dot product-nya 0. Cosine similarity adalah dot product dibagi panjang kedua vektor, jadi hasilnya juga 0. Semua kata dianggap sama jauhnya.

??? question "2. Tanpa pembagian √d_k, apa yang terjadi pada softmax saat dimensi head besar?"
    Dot product dua vektor acak membesar seiring dimensi, sehingga skor makin lebar. Softmax dari skor lebar mendekati one-hot: hampir semua bobot jatuh ke satu token dan gradien token lain hampir nol. Pembagian √d_k menjaga skor tetap wajar.

??? question "3. Model 7 miliar parameter: berapa token training menurut titik Chinchilla, dan berapa FLOPs-nya?"
    Sekitar 20 × 7 × 10⁹ = 1,4 × 10¹¹ token. Biayanya 6 × 7 × 10⁹ × 1,4 × 10¹¹ ≈ 5,9 × 10²¹ FLOPs.

??? question "4. Dalam MoE, kenapa loss load-balancing memakai P_i untuk gradien, bukan f_i?"
    \(f_i\) berasal dari pemilihan top-k yang diskrit dan tidak bisa diturunkan. \(P_i\) adalah rata-rata probabilitas softmax router yang bisa diturunkan, jadi gradien mengalir lewat \(P_i\).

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
