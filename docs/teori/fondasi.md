# Fondasi transformer & LLM

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) dan [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Halaman ini menjawab dua pertanyaan: kenapa transformer menggantikan cara-cara sebelumnya, dan apa saja yang berubah dari transformer 2017 sampai LLM sekarang. Topik yang punya lab hanya diringkas di sini, lalu diberi link ke modulnya.

| Bagian | Pertanyaan |
|---|---|
| 1. Tugas NLP | Apa yang dikerjakan model bahasa, dan bagaimana mengukurnya? |
| 2. Sebelum transformer | Kenapa one-hot, word2vec, dan RNN tidak cukup? |
| 3. Self-attention | Bagaimana transformer menghubungkan semua token sekaligus? |
| 4. Tiga keluarga model | Apa beda BERT dan GPT, dan kenapa decoder-only yang bertahan? |
| 5. Scaling | Kapan memperbesar model sepadan dengan biayanya? |
| 6. Mixture of Experts | Bagaimana parameter bisa besar tanpa compute per token ikut besar? |
| 7. Komponen modern | Apa yang diganti dari transformer 2017? |
| 8. Decoding | Bagaimana token berikutnya dipilih? |
| 9. Prompting | Seberapa banyak konteks yang berguna? |

## 1. Tugas NLP dan cara mengukurnya

NLP (natural language processing) adalah pengolahan teks dengan komputer. Tugasnya bisa dikelompokkan menurut bentuk output.

| Kategori | Input → output | Contoh tugas | Metrik |
|---|---|---|---|
| Klasifikasi | teks → 1 label | sentimen, deteksi intent, deteksi bahasa | accuracy, precision, recall, F1 |
| Klasifikasi per token | teks → label tiap token | named entity recognition, POS tagging | precision/recall/F1 per token atau per entitas |
| Generasi | teks → teks | terjemahan, tanya-jawab, ringkasan, kode | BLEU, ROUGE, perplexity |

Precision menjawab "dari semua yang ditebak positif, berapa yang benar". Recall menjawab "dari semua yang sebenarnya positif, berapa yang tertangkap". F1 adalah rata-rata harmonik keduanya.

Kenapa accuracy saja tidak cukup? Bayangkan data dengan 99% contoh positif dan 1% negatif. Model yang selalu menjawab "positif" sudah 99% akurat, padahal tidak pernah menemukan satu pun contoh negatif (Rumus). Recall untuk kelas negatif langsung membongkarnya: 0%.

BLEU dan ROUGE membandingkan output dengan teks referensi buatan manusia, jadi butuh label yang mahal. Perplexity tidak butuh referensi: ia mengukur seberapa "terkejut" model terhadap teks, dari probabilitas yang model keluarkan sendiri. Makin rendah makin baik. Di lab, ukuran sejenis yang dipakai adalah loss dan bits-per-byte ([Modul 2A](../lab/modul2a.md)).

## 2. Sebelum transformer: dari kata ke vektor

```mermaid
flowchart LR
  A["One-hot<br>semua kata sama jauh"] --> B["Word2vec 2013<br>makna, tanpa konteks"] --> C["RNN / LSTM<br>urutan, tapi lupa"] --> D["Attention 2014<br>jalur langsung"] --> E["Transformer 2017<br>attention saja"] --> F["LLM<br>transformer + skala"]
```

Model hanya memahami angka, jadi teks dipotong dulu menjadi token lalu tiap token diberi id. Pilihan potongannya (kata, subword, atau karakter) dibahas lengkap di [Modul 1 · Tokenizer](../lab/modul1.md). Pertanyaan berikutnya: id itu diubah menjadi vektor seperti apa?

### One-hot: semua kata sama tidak miripnya

Cara paling naif: kamus berisi V kata, dan tiap kata menjadi vektor sepanjang V dengan satu angka 1 di posisinya. Dengan kamus `[teddy, bear, soft, book]`, kata "bear" menjadi `[0, 1, 0, 0]`. Masalahnya, dua vektor one-hot yang berbeda selalu tegak lurus, jadi cosine similarity antar kata selalu 0 (Rumus). "Bear" sama jauhnya dari "teddy" maupun dari "book".

### Word2vec: embedding yang dipelajari

Word2vec melatih jaringan kecil pada tugas perantara. Varian CBOW menebak kata tengah dari kata-kata di sekitarnya, varian skip-gram sebaliknya. Yang dicari sebenarnya bukan tebakannya, tetapi bobot lapisan tersembunyi. Bobot itu menjadi embedding tiap kata, dengan dimensi d yang jauh lebih kecil dari V.

Hasilnya terkenal karena masuk akal: vektor "king" − "man" + "woman" paling dekat ke "queen" (Literatur, Mikolov dkk. 2013). Kelemahannya dua. Urutan kata tidak diperhitungkan, dan satu kata hanya punya satu vektor: "bank" sungai dan "bank" keuangan mendapat embedding yang sama.

### RNN dan LSTM: urutan masuk, ingatan bocor

RNN membaca token satu per satu sambil membawa hidden state yang merangkum kalimat sejauh ini. LSTM menambah cell state supaya informasi penting bertahan lebih lama.

Masalah utamanya ada di gradient. Saat backpropagation melewati banyak langkah waktu, gradient menjadi perkalian banyak faktor. Faktor 0,9 yang dikalikan 50 kali tinggal ±0,005; faktor 1,1 yang dikalikan 50 kali menjadi ±117 (Rumus). Yang pertama membuat model lupa token jauh di belakang (vanishing gradient), yang kedua membuat training meledak (exploding gradient). RNN juga lambat karena tiap langkah menunggu langkah sebelumnya, jadi tidak bisa diparalelkan di GPU.

Attention (Bahdanau dkk. 2014) lahir untuk menambal masalah ini. Daripada bergantung pada satu hidden state, decoder diberi jalur langsung untuk melihat bagian input yang relevan.

## 3. Self-attention dan transformer encoder-decoder

Transformer (Vaswani dkk. 2017) membuang rekurensi sepenuhnya. Representasi tiap token dihitung dengan melihat semua token lain sekaligus, lewat tiga proyeksi:

| Proyeksi | Peran | Analogi |
|---|---|---|
| Query (Q) | milik token yang sedang dihitung | "saya sedang mencari apa?" |
| Key (K) | milik tiap token yang bisa dilihat | "saya menawarkan apa?" |
| Value (V) | isi yang diambil | "ini informasinya" |

Ketiganya didapat dari embedding X dengan matriks yang dipelajari: \(Q = XW_q\), \(K = XW_k\), \(V = XW_v\). Lalu

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

\(QK^\top\) adalah tabel skor n × n: tiap query terhadap tiap key. Softmax per baris mengubah skor menjadi bobot yang jumlahnya 1. Pembagian \(\sqrt{d_k}\) menjaga skor tidak membesar seiring dimensi; tanpa itu softmax terlalu tajam dan gradient mengecil. Multi-head attention mengulang hitungan ini h kali dengan proyeksi berbeda, menggabungkan hasilnya, lalu memproyeksikannya kembali ke d_model. Contoh hitungan lengkap dengan 6 token ada di [Modul 2A](../lab/modul2a.md).

Bentuknya yang berupa perkalian matriks besar inilah yang membuat transformer cepat dilatih di GPU: semua token dihitung paralel.

<div class="viz" data-viz="attention"></div>

### Arsitektur encoder-decoder

Transformer asli dibuat untuk terjemahan dan punya dua tumpukan blok.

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
| Self-attention encoder | semua token input saling melihat, ke kiri dan ke kanan |
| Masked self-attention decoder | token hanya melihat dirinya dan token sebelumnya |
| Cross-attention | decoder bertanya "kata sumber mana yang relevan untuk kata yang akan saya tulis?" |
| FFN | proyeksi per token dengan lapisan tersembunyi lebih lebar dari d_model |
| Positional encoding | memberi tahu urutan, karena attention sendiri tidak peduli urutan |
| Linear + softmax | mengubah vektor terakhir menjadi probabilitas atas seluruh kamus |

Alurnya untuk menerjemahkan "A cute teddy bear is reading.":

1. Tokenisasi kalimat dan tambahkan token awal dan akhir ([BOS], [EOS]).
2. Ubah tiap token menjadi embedding, tambahkan posisi: matriks n × d_model.
3. Encoder (N lapis) menghasilkan representasi yang sadar konteks.
4. Decoder mulai dari [BOS]: masked self-attention, cross-attention ke encoder, FFN.
5. Linear + softmax memberi probabilitas token pertama terjemahan; token terpilih dimasukkan kembali ke decoder.
6. Ulangi sampai model menghasilkan [EOS].

### Label smoothing

Kalimat sering punya lebih dari satu lanjutan yang benar: "what a great day", "lecture", atau "book". Label smoothing mengganti target one-hot menjadi \(1 - \varepsilon\) untuk kata yang benar dan \(\varepsilon / (V - 1)\) untuk kata lain. Dengan kamus 4 kata dan ε = 0,1, target `[1, 0, 0, 0]` menjadi `[0,9; 0,033; 0,033; 0,033]` (Rumus). Model jadi sedikit kurang yakin, dan paper transformer melaporkan skor BLEU naik karenanya (Literatur, Vaswani dkk. 2017).

## 4. Tiga keluarga model: encoder-decoder, encoder-only, decoder-only

| Keluarga | Bagian yang dipakai | Cara kerja | Contoh |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | teks ke teks; input dibaca dua arah | T5, mT5 |
| Encoder-only | encoder saja | embedding diproyeksikan ke kelas | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder tanpa cross-attention | teks ke teks lewat prediksi token berikutnya | seri GPT, hampir semua LLM sekarang |

### BERT: memahami teks dari dua arah

BERT (Devlin dkk. 2018) hanya memakai encoder. Karena self-attention encoder melihat kiri dan kanan, representasinya disebut bidirectional.

Input BERT memakai tokenizer WordPiece dengan kamus ±30.000 token (Literatur, paper BERT) dan tiga token khusus:

| Token | Fungsi |
|---|---|
| [CLS] | di awal input; embedding akhirnya merangkum seluruh kalimat dan dipakai untuk klasifikasi |
| [SEP] | pemisah antara kalimat A dan B, juga dipasang di akhir input |
| [MASK] | menutup token untuk tugas MLM |

Embedding input = token embedding + posisi + segmen (kalimat A atau B). BERT dilatih dengan dua tugas yang labelnya bisa dibuat otomatis:

| Tugas | Cara kerja |
|---|---|
| MLM (masked language modeling) | 15% token dipilih: 80% diganti [MASK], 10% diganti kata acak, 10% dibiarkan; model menebak token aslinya |
| NSP (next sentence prediction) | dua kalimat, 50% memang berurutan dan 50% acak; model menebak dari [CLS] apakah B mengikuti A |

Angka di tabel ini dari paper BERT (Literatur). Variasi 80/10/10 ada karena token [MASK] tidak pernah muncul saat fine-tuning, jadi model tidak boleh terlalu bergantung padanya. Ukuran standarnya BERT-base (12 layer, hidden 768, 12 head, ±110 juta parameter) dan BERT-large (24 layer, hidden 1024, 16 head, ±340 juta parameter) (Literatur, paper BERT).

Untuk tugas tertentu, misalnya sentimen, BERT di-fine-tune: lapisan proyeksi ditambahkan di atas embedding [CLS] lalu dilatih dengan sedikit data berlabel. Kekuatannya di tugas pemahaman. Kelemahannya, tiap tugas butuh fine-tuning sendiri, dan tidak ada cara alami untuk menghasilkan teks.

### GPT: semua tugas jadi "tebak token berikutnya"

GPT hanya memakai decoder, dan semua tugas dirumuskan sebagai teks ke teks. Klasifikasi sentimen cukup dengan prompt "Apakah kalimat ini positif atau negatif? …". Fine-tuning tetap bisa menaikkan kualitas, tetapi tidak wajib.

| Aspek | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention pada input | dua arah | causal (ke kiri) |
| Attention pada output | causal | causal |
| Perlakuan input | lewat encoder terpisah | sama dengan output: satu sekuens |
| Cocok untuk | pasangan sumber → target yang jelas | semua tugas, termasuk chat |

Decoder-only yang bertahan karena lebih sederhana: satu sekuens, satu tujuan training, mudah di-scale. Lab di situs ini memakai decoder-only sejak [Modul 2A](../lab/modul2a.md).

## 5. Scaling: kapan model besar sepadan

Kaplan dkk. (2020) menunjukkan bahwa loss turun secara teratur, hampir seperti hukum, saat jumlah parameter, jumlah token training, dan compute dinaikkan. Model besar juga lebih hemat token: untuk loss yang sama, model lebih besar butuh lebih sedikit token. Temuan ini mendorong model makin besar pada 2020–2022.

!!! note "FLOPs vs FLOPS"
    **FLOPs** (s kecil) adalah jumlah operasi floating point, ukuran banyaknya hitungan. **FLOPS** (atau FLOP/s) adalah operasi per detik, ukuran kecepatan hardware. Training LLM besar menghabiskan sekitar \(10^{25}\) FLOPs (Literatur, L2). Kecepatan GPU di lab ini diukur di [Modul 0](../lab/modul0.md).

Hoffmann dkk. (2022) bertanya: dengan compute tetap, lebih baik memperbesar model atau menambah data? Jawabannya, keduanya perlu dinaikkan seimbang. Titik optimalnya kira-kira 20 token training per parameter. Buktinya model Chinchilla 70B yang dilatih 1,4 triliun token mengalahkan Gopher 280B yang memakai compute sama (Literatur, paper Chinchilla). Banyak model 2022 ternyata undertrained: terlalu besar untuk datanya.

Biaya training kira-kira

$$C \approx 6 \times N \times D \text{ FLOPs}$$

dengan N parameter dan D token. Model 1 miliar parameter pada titik Chinchilla butuh ±20 miliar token, jadi \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1{,}2 \times 10^{20}\) FLOPs (Rumus).

Satu catatan praktis: titik Chinchilla optimal untuk biaya training saja. Model yang akan melayani banyak request lebih murah dijalankan kalau ukurannya kecil, jadi banyak tim sengaja melatih model kecil jauh melewati 20 token per parameter.

## 6. Mixture of Experts (MoE)

Untuk pertanyaan matematika cukup bertanya ke ahli matematika, tidak perlu ke seluruh kelas. MoE memakai ide itu: hanya sebagian model yang aktif untuk tiap token, sehingga total parameter bisa besar sementara compute per token tetap kecil.

| Jenis | Cara kerja | Output |
|---|---|---|
| Dense MoE | semua expert dihitung, router hanya memberi bobot | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router memilih top-k expert, sisanya dilewati | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLM memakai sparse MoE. Expert-nya berupa FFN, karena di situlah sebagian besar compute berada; attention tetap dipakai bersama. Routing terjadi per token, dan router dilatih dengan backpropagation seperti bobot lain.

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

Saat training, expert yang kebetulan sering dipilih di awal mendapat update lebih banyak, jadi makin bagus dan makin sering dipilih. Expert lain menganggur dan ukuran efektif model mengecil. Ini disebut routing collapse. Obatnya adalah loss tambahan yang mendorong token tersebar merata (Literatur, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N adalah jumlah expert, \(f_i\) fraksi token yang dikirim ke expert i, dan \(P_i\) rata-rata probabilitas router untuk expert i. Contoh dengan 4 expert (Rumus):

| Kondisi | \(f\) dan \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| merata | 0,25 untuk tiap expert | 4 × (4 × 0,25 × 0,25) = 1 |
| collapse ke satu expert | 1 untuk expert 1, 0 untuk lainnya | 4 × 1 = 4 |

Loss-nya empat kali lebih besar saat collapse, jadi gradient mendorong router kembali menyebar. Pemilihan top-k tidak bisa diturunkan, sehingga \(f_i\) diperlakukan sebagai konstanta dan gradient mengalir lewat \(P_i\).

### Tren desain MoE

- **Shared expert**: satu atau beberapa expert yang selalu aktif untuk pengetahuan umum, supaya expert lain tidak mempelajari hal dasar yang sama berulang kali.
- **Fine-grained expert**: banyak expert kecil, bukan 8 atau 16 expert besar. DeepSeek-V3 memakai 256 expert routed + 1 shared dengan 8 aktif per token, total 671B parameter dengan 37B aktif (Literatur, paper DeepSeek-V3). Kimi K2 memakai 384 expert, total ±1T parameter dengan 32B aktif (Literatur, paper Kimi K2).
- Generasi awal seperti Mixtral 8x7B memakai 8 expert dengan top-2 (Literatur, paper Mixtral).

Scaling law Chinchilla diturunkan dari model dense, jadi tim yang membangun MoE biasanya menjalankan eksperimen kecil sendiri untuk desainnya.

## 7. Komponen yang diganti di LLM modern

| Komponen | Transformer 2017 | LLM sekarang | Dibahas di |
|---|---|---|---|
| Posisi | sinusoidal, ditambahkan ke embedding | RoPE, memutar Q dan K di attention | [Modul 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Modul 3](../lab/modul3.md) |
| Normalisasi | post-norm + LayerNorm | pre-norm + RMSNorm | bagian ini |
| FFN | dense | dense atau MoE | bagian 6 |

**Posisi.** Self-attention tidak tahu urutan, jadi posisi harus disuntikkan. Embedding posisi yang ditambahkan di awal ikut diproses semua lapisan, termasuk FFN yang tidak butuh posisi. RoPE hanya bekerja di attention dan membuat skor bergantung pada jarak antar token. Empat metode (learned, sinusoidal, RoPE, ALiBi) dan perpanjangan konteks dengan YaRN dibandingkan di [Modul 2B](../lab/modul2b.md).

**Attention.** Sliding window membatasi tiap token ke w token terakhir, sehingga biaya turun dari O(n²) ke O(n·w). Jangkauannya tetap jauh karena lapisan bertumpuk: di lapisan kedua, token melihat token yang sudah melihat w token sebelumnya. Mistral 7B dengan 32 lapisan dan window 4.096 secara teori menjangkau 32 × 4.096 = 131.072 token (Literatur dan Rumus, paper Mistral 7B). Gemma 2 menyelang-nyeling lapisan lokal (window 4.096) dan global (Literatur, paper Gemma 2). GQA dan MQA mengecilkan KV cache dengan berbagi key/value antar head. Semuanya diukur di [Modul 3](../lab/modul3.md).

**Normalisasi.** Ada dua pertanyaan: di mana normalisasi diletakkan, dan rumus apa yang dipakai.

| | Post-norm (2017) | Pre-norm (sekarang) |
|---|---|---|
| Rumus | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Jalur residual | ikut dinormalisasi | lewat bersih |
| Dampak | gradient tersendat, model dalam sulit stabil | gradient mengalir lancar, training lebih stabil |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm mengurangi rata-rata, membagi dengan deviasi, lalu memakai dua parameter (γ dan β). RMSNorm tidak mengurangi rata-rata dan hanya memakai γ, jadi lebih murah dengan hasil yang setara. Kombinasi standar sekarang: pre-norm + RMSNorm. GPT mini di lab sudah memakai pre-norm ([Modul 2A](../lab/modul2a.md)).

## 8. Decoding: memilih token berikutnya

Di ujung decoder, vektor token terakhir diproyeksikan ke ukuran kamus menjadi logit, lalu softmax mengubahnya menjadi probabilitas. Strategi decoding menentukan token mana yang diambil.

| Strategi | Cara kerja | Sifat |
|---|---|---|
| Greedy | selalu ambil probabilitas tertinggi | deterministik; terbaik per langkah, belum tentu untuk satu kalimat utuh |
| Beam search | lacak k jalur terbaik sekaligus | deterministik, lebih mahal |
| Top-k sampling | sampel dari k token teratas | bervariasi |
| Top-p (nucleus) sampling | sampel dari kumpulan token terkecil yang probabilitas kumulatifnya ≥ p | bervariasi; jumlah kandidat mengikuti bentuk distribusi |

Contoh dengan probabilitas `[0,5; 0,2; 0,15; 0,1; 0,05]` (Rumus): top-k dengan k = 2 selalu memakai 2 kandidat. Top-p dengan p = 0,8 memakai 3 kandidat, karena 0,5 + 0,2 + 0,15 = 0,85 baru melewati 0,8. Kalau distribusinya lebih rata, top-p otomatis memakai lebih banyak kandidat.

### Temperature

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Contoh dengan tiga logit `[2, 1, 0]` (Rumus):

| T | Probabilitas | Sifat |
|---|---|---|
| 0,5 | 0,867 · 0,117 · 0,016 | tajam, mendekati greedy |
| 1 | 0,665 · 0,245 · 0,090 | softmax biasa |
| 2 | 0,506 · 0,307 · 0,186 | rata, lebih acak |

Tugas yang butuh hasil konsisten (ringkasan, LLM sebagai penilai) memakai T rendah. Generate GPT mini di lab memakai T = 0,8 dengan top-k 50 ([Modul 2A](../lab/modul2a.md)).

### Kenapa T = 0 pun tidak selalu deterministik

Secara teori bobot dan operasinya tetap, jadi output seharusnya sama. Dalam praktik, server inference menggabungkan request kita dengan request orang lain dalam satu batch. Penjumlahan floating point tidak asosiatif: dalam float64, \((10^{20} + 1) - 10^{20} = 0\), padahal seharusnya 1 (Rumus). Ukuran batch mengubah urutan penjumlahan di kernel GPU, jadi hasilnya bisa sedikit berbeda. Thinking Machines Lab (2025) menyebut akar masalahnya kernel yang tidak batch-invariant.

### Guided decoding

Meminta "jawab dalam JSON" biasanya berhasil, tetapi tidak dijamin. Guided decoding membatasi token yang boleh dipilih di tiap langkah sesuai tata bahasa formatnya, misalnya token pertama wajib `{`, sehingga output pasti valid.

## 9. Prompting dan context window

Context window adalah semua token yang menjadi input saat prediksi: prompt ditambah token yang sudah dihasilkan. Output yang panjang ikut memakan context window. Model besar sekarang menerima input sekitar 1 juta token dan output sekitar 100 ribu token (Literatur, L2).

Patokan kasar untuk teks Inggris (Perkiraan, dari L2):

| Patokan | Nilai |
|---|---|
| 1 token | ±0,75 kata |
| 1 halaman | ±400 kata ≈ 500 token |
| 10.000 token | laporan teknis |
| 100.000 token | satu buku |

Teks Indonesia memakai token lebih banyak per kata; angkanya per tokenizer diukur di [Modul 1](../lab/modul1.md).

**Context rot.** Makin panjang konteks, makin sulit model menemukan satu fakta di dalamnya. Uji *needle in a haystack* menyisipkan satu fakta di kedalaman tertentu dokumen lalu meminta model mengambilnya kembali; pada konteks yang sangat panjang akurasinya turun, terutama saat fakta berada di tengah dokumen (Literatur, L2). Karena itu konteks yang lebih panjang tidak otomatis lebih baik, dan teknik seperti RAG mengambil potongan yang relevan saja.

| Teknik | Cara kerja | Catatan |
|---|---|---|
| Zero-shot | langsung bertanya tanpa contoh | paling murah |
| Few-shot (in-context learning) | beri beberapa contoh tanya-jawab di prompt | menambah token; makin jarang dipakai karena instruksi eksplisit sering cukup |
| Chain of thought | contohnya menyertakan langkah penalaran | menaikkan kualitas; idenya berlanjut ke model reasoning |
| Self-consistency | hasilkan beberapa penalaran, ambil jawaban mayoritas | lebih stabil, biaya berlipat |

## Ringkasan: resep LLM modern

| Lapisan | Pilihan umum | Alasan |
|---|---|---|
| Tokenizer | subword (BPE), kamus besar | kompromi kata tak dikenal vs panjang sekuens |
| Arsitektur | decoder-only | sederhana, semua tugas jadi teks ke teks |
| Posisi | RoPE | hanya di attention, bergantung jarak, tanpa parameter |
| Attention | GQA + campuran sliding window dan global | KV cache kecil, biaya lebih rendah |
| Normalisasi | pre-norm + RMSNorm | stabil dan murah |
| FFN | dense atau MoE | MoE: parameter besar, compute per token kecil |
| Training | ±20 token per parameter, atau lebih kalau inference harus murah | compute-optimal |
| Decoding | sampling (temperature, top-p), guided decoding untuk format pasti | bervariasi tapi terkendali |

## Soal latihan

??? question "1. Kenapa cosine similarity dua kata one-hot selalu 0?"
    Dua vektor one-hot yang berbeda punya angka 1 di posisi berbeda, jadi dot product-nya 0. Cosine similarity adalah dot product dibagi panjang kedua vektor, sehingga hasilnya juga 0. Semua kata sama jauhnya.

??? question "2. Tanpa pembagian √d_k, apa yang terjadi pada softmax saat dimensi head besar?"
    Dot product dua vektor acak membesar seiring dimensi, jadi skor makin lebar. Softmax dari skor yang lebar mendekati one-hot: hampir semua bobot jatuh ke satu token dan gradient untuk token lain hampir nol. Pembagian √d_k mengembalikan skor ke skala yang wajar.

??? question "3. Model 7 miliar parameter: berapa token training menurut titik Chinchilla, dan berapa FLOPs-nya?"
    Sekitar 20 × 7 × 10⁹ = 1,4 × 10¹¹ token. Biayanya 6 × 7 × 10⁹ × 1,4 × 10¹¹ ≈ 5,9 × 10²¹ FLOPs.

??? question "4. Dalam MoE, kenapa loss load-balancing memakai P_i untuk gradient, bukan f_i?"
    \(f_i\) dihitung dari pemilihan top-k, yang berupa operasi diskrit dan tidak bisa diturunkan. \(P_i\) adalah rata-rata probabilitas softmax router, yang bisa diturunkan, jadi gradient mengalir lewat \(P_i\).

??? question "5. Probabilitas token [0,6; 0,3; 0,1]. Berapa kandidat yang dipakai top-p dengan p = 0,8?"
    Dua: 0,6 belum mencapai 0,8, sedangkan 0,6 + 0,3 = 0,9 sudah melewatinya.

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
