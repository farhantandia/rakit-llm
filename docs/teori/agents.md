---
icon: lucide/bot
---

# RAG, tool calling, dan AI agents

!!! info "Sumber"
    Dirangkum dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 6 (AI Agents) serta paper dan dokumentasi teknis di [Referensi](#referensi).

Model bahasa yang sudah dilatih dan berjalan cepat di server tetap punya dua batas besar. Pertama, pengetahuannya berhenti di tanggal akhir data latih (*cutoff*). Kedua, ia hanya bisa membalas dengan teks dan tidak bisa melakukan aksi nyata.

Halaman ini membahas cara menutup kedua batas itu. Kita memakai **RAG** untuk mengambil dokumen yang relevan, **tool calling** untuk memanggil fungsi luar, dan **agent** untuk menjalankan keduanya secara berulang di dalam sebuah *harness*.

## Kamus singkat

Baru mengenal istilah RAG dan AI agent? Ini arti singkat delapan istilah utama di halaman ini:

| Istilah | Arti sederhana untuk pemula |
|---|---|
| **Knowledge cutoff** | Tanggal batas akhir data latihan model. Peristiwa sesudah tanggal ini tidak diketahui model. |
| **RAG** | *Retrieval-Augmented Generation*: mencari potongan dokumen yang cocok dulu, lalu menempelkannya ke prompt sebelum model menjawab. |
| **Chunk & Embedding** | *Chunk* adalah potongan kecil dari dokumen panjang. *Embedding* adalah daftar angka yang mewakili makna potongan itu. |
| **BM25 & Re-ranker** | BM25 (algoritma pencocokan kata kunci persis) mencari kecocokan kata. *Re-ranker* menilai ulang kandidat teratas agar yang paling pas naik ke urutan paling atas. |
| **Tool calling** | Kemampuan model meminta program luar menjalankan fungsi, seperti mencari di web atau menghitung memakai kalkulator. |
| **MCP** | *Model Context Protocol*: antarmuka standar agar satu konektor layanan bisa dipakai oleh banyak aplikasi AI tanpa ditulis ulang. |
| **Prompt caching** | Menyimpan hasil baca bagian awal prompt yang selalu sama agar biaya dan waktu tunggu turun drastis. |
| **Agent & Harness** | *Agent* adalah model yang bisa merencanakan dan bertindak berulang kali. *Harness* adalah program pembungkus yang mengatur alat, memori, dan aturan izinnya. |

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. Dua batas LLM](#1-dua-batas-llm-dan-kenapa-prompt-raksasa-tidak-cukup) | Kenapa kita tidak langsung menempelkan semua dokumen ke prompt? |
| [2. RAG dua tahap](#2-rag-dua-tahap-saring-cepat-dulu-urutkan-teliti-belakangan) | Bagaimana mencari potongan teks relevan dari jutaan dokumen? |
| [3. Metrik retrieval](#3-mengukur-mutu-pencarian-retrieval) | Bagaimana mengukur apakah urutan hasil pencarian sudah bagus? |
| [4. Tool calling & router](#4-tool-calling-konflik-tool-dan-router) | Bagaimana LLM memanggil fungsi, dan apa masalahnya saat tool makin banyak? |
| [5. MCP & prompt caching](#5-mcp-dan-prompt-caching) | Bagaimana tool distandarkan, dan kenapa urutan isi prompt mengubah biaya? |
| [6. Agent, ReAct, & memori](#6-agent-harness-loop-react-compaction-dan-memori) | Apa beda model dan harness, serta bagaimana konteks panjang diringkas? |
| [7. Coding agents & protokol A2A](#7-coding-agents-sub-agent-dan-protokol-a2a) | Kenapa coding agent memakai `grep`, dan bagaimana antar-agent saling berkomunikasi lewat Agent2Agent (A2A)? |

## 1. Dua batas LLM dan kenapa prompt raksasa tidak cukup

LLM dasar punya dua batas bawaan (Literatur, CME295 Lecture 6):

1. **Pengetahuan berhenti di tanggal cutoff:** model tidak tahu berita setelah masa training-nya selesai. Ia juga tidak tahu dokumen lokal, arsip prosedur operasional (SOP), atau kode privat yang belum pernah dibacanya.
2. **Hanya bisa menjawab, tidak bisa bertindak:** jika diminta mengecek cuaca hari ini, menjalankan tes kode, atau membuat tiket, model hanya bisa menulis teks balasan.

Ide paling sederhana untuk batas pertama adalah menempelkan semua dokumen ke dalam prompt. Di praktik, cara ini gagal karena tiga alasan:

- **Batas jendela konteks:** model modern memang bisa membaca sampai sekitar 1 juta token. Namun, jumlah itu tetap terlalu kecil untuk seluruh arsip dokumen atau basis kode besar.
- **Mutu turun saat input terlalu panjang (*context rot*):** pada uji *needle in a haystack* dan studi *Lost in the Middle* (Liu dkk. 2023), fakta yang terselip di tengah teks panjang jauh lebih sering terlewat dibanding di awal atau akhir (Literatur).
- **Biaya per token input:** setiap token yang dikirim tetap dihitung ke tagihan API atau waktu prefill di server sendiri.

Karena itu, kita cukup memasukkan potongan dokumen yang benar-benar relevan (**RAG**), lalu memberi model akses ke fungsi yang bisa dijalankan (**tool calling**).

## 2. RAG dua tahap: saring cepat dulu, urutkan teliti belakangan

**RAG** (*Retrieval-Augmented Generation*) berjalan dalam tiga langkah sederhana. Pertama, **Retrieve**: cari potongan dokumen yang relevan. Kedua, **Augment**: tempelkan potongan itu ke prompt dengan penanda yang jelas. Ketiga, **Generate**: model menulis jawaban berdasarkan prompt tersebut.

Bagus tidaknya sistem RAG paling banyak ditentukan oleh langkah pertama.

### Menyiapkan basis pengetahuan

Sebelum dicari, dokumen panjang dipotong menjadi bagian kecil (*chunk*). Ada tiga setelan penting di sini (Literatur, CME295 Lecture 6):

- **Ukuran embedding:** biasanya ribuan angka per vektor agar bisa menangkap nuansa makna teks.
- **Ukuran chunk:** biasanya beberapa ratus token, misalnya 300–500 token. Jika chunk terlalu panjang, prompt kembali penuh dan topiknya tercampur.
- **Overlap antar-chunk:** sekitar 10%. Tujuannya supaya kalimat yang terpotong di ujung chunk tidak kehilangan sambungan konteksnya.

### Tahap 1: mencari kandidat (kejar recall)

Tahap 1 bertugas menyaring ribuan sampai jutaan chunk menjadi sekitar 100 kandidat secara cepat dan murah:

- **Bi-encoder (cari berdasarkan makna):** pertanyaan dan setiap chunk diubah menjadi vektor secara terpisah oleh model encoder (seperti BERT). Vektor semua chunk cukup dihitung sekali di awal lalu disimpan di *vector database*. Saat ada pertanyaan masuk, sistem hanya perlu mengubah pertanyaan itu menjadi vektor lalu mencari tetangga terdekat (*approximate nearest neighbor*).
- **BM25 (cari kata kunci persis):** pencarian berbasis makna sering meleset pada nama unik, kode alat, atau nomor dokumen. BM25 menutup celah ini dengan mencocokkan kata persis.
- **Hybrid search + RRF:** menggabungkan hasil bi-encoder dan BM25 biasanya lebih bagus daripada memakai salah satunya saja. Rumus penggabungan yang populer adalah **Reciprocal Rank Fusion (RRF)** (Literatur, Cormack dkk. 2009):

$$\text{skor}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{peringkat}_r(d)}$$

Nilai bawaan yang lazim dipakai adalah $k = 60$.

Ada tiga trik tambahan yang sering meningkatkan hasil Tahap 1:

1. **HyDE (*Hypothetical Document Embeddings*):** LLM diminta mengarang jawaban pendek terlebih dahulu. Vektor jawaban karangan itu lalu dipakai untuk mencari chunk, karena gaya bahasanya lebih mirip dokumen asli dibanding kalimat tanya (Literatur, Gao dkk. 2022).
2. **Query rewriting:** pertanyaan yang rumit dipecah dulu menjadi beberapa pertanyaan kecil sebelum dicari.
3. **Contextual Retrieval:** sebelum diindeks, LLM menambahkan 1–2 kalimat penjelasan konteks ke tiap chunk berdasarkan dokumen utuhnya. Dokumen utuh ditaruh di depan prompt agar hemat lewat *prompt caching*. Pada pengujian Anthropic (2024), kegagalan pencarian top-20 turun 35% (dari 5,7% ke 3,7%) dengan cara ini, turun 49% (ke 2,9%) bila digabung BM25, dan turun 67% setelah ditambah re-ranker (Literatur).

### Tahap 2: urutkan ulang dengan cross-encoder (kejar presisi)

Sekitar 100 kandidat dari Tahap 1 kini dinilai ulang memakai **cross-encoder**. Kali ini, pertanyaan dan satu chunk digabung menjadi satu masukan, lalu diproses bersama oleh attention dua arah untuk menghasilkan skor relevansi 0–1.

Karena setiap kata di pertanyaan bisa langsung melihat setiap kata di chunk, cross-encoder jauh lebih teliti. Ia bisa membedakan *"syal merah dan kaus kaki biru"* dari *"syal biru dan kaus kaki merah"*, hal yang sering tertukar di bi-encoder.

Harganya adalah kecepatan. Skor cross-encoder tidak bisa dihitung di awal karena selalu bergantung pada pasangan pertanyaan dan chunk.

```mermaid
flowchart LR
  Q[Query pengguna] --> B[Bi-encoder]
  Q --> M[BM25]
  B --> RRF[Hybrid RRF<br>~100 kandidat]
  M --> RRF
  RRF --> CE[Cross-encoder<br>re-ranker]
  CE --> P[Top-K chunk<br>ke prompt LLM]
```

## 3. Mengukur mutu pencarian (retrieval)

Jangan memilih model embedding atau re-ranker berdasarkan perasaan. Siapkan dulu kumpulan pertanyaan nyata beserta daftar chunk yang benar. Dari $K$ hasil teratas, kita mengukur empat angka utama (Literatur, CME295 Lecture 6):

- **RR (*Reciprocal Rank*):** $1 / \text{peringkat dokumen relevan pertama}$.
- **Recall@K:** berapa bagian dokumen relevan yang berhasil masuk $K$ teratas.
- **Precision@K:** berapa bagian dari $K$ hasil teratas yang memang relevan.
- **NDCG@K (*Normalized Discounted Cumulative Gain*):** memberi nilai lebih tinggi jika dokumen relevan muncul di urutan paling atas, lalu dibandingkan dengan urutan ideal (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

### Contoh hitungan: dua urutan untuk pertanyaan yang sama

Misalkan ada 3 chunk relevan di basis pengetahuan, dan kita mengecek $K = 5$ hasil teratas (Rumus):

- **Urutan ideal (IDCG@5):** ketiga chunk relevan ada di peringkat 1, 2, dan 3. Skornya $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0{,}631 + 0{,}5 = 2{,}131$.
- **Urutan A (relevan di peringkat 1 dan 3):** $\text{DCG@5} = 1 + 0{,}5 = 1{,}500$. Maka $\text{NDCG@5} = 1{,}500 / 2{,}131 \approx 0{,}70$ dan $\text{RR} = 1{,}0$.
- **Urutan B (relevan di peringkat 2 dan 3):** $\text{DCG@5} = 0{,}631 + 0{,}5 = 1{,}131$. Maka $\text{NDCG@5} = 1{,}131 / 2{,}131 \approx 0{,}53$ dan $\text{RR} = 0{,}5$.

| Urutan | Peringkat relevan | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Urutan A | 1 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 1,00 | 0,70 |
| Urutan B | 2 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 0,50 | 0,53 |

Lihat tabelnya: `Recall@5` dan `Precision@5` memberi skor persis sama untuk keduanya. Padahal Urutan A jauh lebih bagus karena menaruh dokumen relevan di nomor 1. Di sinilah **NDCG@K** dan **RR** berperan.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, konflik tool, dan router

Untuk pertanyaan yang butuh data terbaru atau aksi nyata, model diberi daftar fungsi (*tools*). Proses **tool calling** berjalan dalam tiga langkah:

1. **LLM memilih fungsi dan argumen:** dari daftar definisi API, model menulis nama fungsi beserta argumen dalam format JSON.
2. **Backend menjalankan fungsi:** kode program di luar LLM mengeksekusi fungsi itu lalu mengembalikan hasilnya.
3. **LLM menyusun jawaban:** model membaca hasil fungsi tadi, lalu merangkumnya jadi jawaban untuk pengguna.

Secara umum ada tiga jenis tool. Pertama, pencarian data waktu nyata (web, database). Kedua, hitungan atau eksekusi kode, karena menebak token kurang akurat untuk berhitung. Ketiga, aksi nyata seperti mengirim pesan atau memperbarui tiket.

### Menulis dan memperbaiki deskripsi tool

Model tidak pernah membaca isi kode di dalam fungsi. Ia hanya melihat nama fungsi, penjelasan singkat (*docstring*), dan skema argumen (sebaiknya memakai tipe ketat atau daftar pilihan tetap).

Model modern sudah belajar cara memakai tool sejak training, jadi tool baru cukup dijelaskan lewat prompt. Cara paling efektif memperbaikinya adalah siklus **expected vs actual**. Kumpulkan pertanyaan nyata beserta tool yang seharusnya dipanggil (`expected`), jalankan sistem untuk mencatat hasil aslinya (`actual`), lalu perbaiki deskripsi tool pada kasus yang meleset.

### Konflik tool dan router

Jika terlalu banyak tool dimasukkan sekaligus ke prompt, muncul dua masalah. Pertama adalah **konflik antar-tool**. Konflik bisa ringan (dua tool sama-sama benar) atau merugikan (salah pilih tool membuat jawaban salah).

Masalah kedua adalah **context rot**: akurasi memilih tool ikut turun saat prompt semakin penuh. Solusinya adalah menaruh **router** ringan di depan LLM utama. Router ini memilih sebagian kecil tool yang relevan saja berdasarkan riwayat percakapan, profil pengguna, dan hak akses.

## 5. MCP dan prompt caching

### Model Context Protocol (MCP)

Tanpa standar bersama, tiap aplikasi LLM harus menulis ulang penghubung untuk setiap layanan luar. **MCP** memecah sistem menjadi dua pihak agar tidak kerja berulang (Literatur, spesifikasi MCP):

- **MCP server:** membungkus integrasi layanan dan aturan bisnis. Cukup ditulis sekali.
- **MCP client (host):** berada di aplikasi pengguna (chatbot, IDE, atau agent) dan bisa tersambung ke banyak MCP server sekaligus.

Satu MCP server dapat menyediakan tiga hal: **Tools** (fungsi yang dipanggil model), **Prompts** (pintasan alur kerja), dan **Resources** (data atau dokumen yang dibaca klien).

### Prompt caching dan aturan urutan prompt

Banyak penyedia API memberi diskon sekitar 10 kali untuk token input yang dibaca dari cache. Masa simpan cache (*time-to-live* / TTL) umumnya 5 menit atau 1 jam. Di dokumentasi Anthropic, membaca cache berharga 0,1 kali harga input biasa (Literatur). Pada server sendiri seperti vLLM, trik yang sama bernama *prefix caching* dan mempercepat waktu munculnya token pertama (TTFT).

Aturan kuncinya sederhana: **cache hanya aktif jika awalan (*prefix*) prompt sama persis**. Karena itu, bagian yang selalu tetap (system prompt dan daftar tool) wajib ditaruh paling depan. Konteks yang berubah-ubah (jam, tanggal, lokasi) ditaruh di tengah, lalu pertanyaan pengguna di paling belakang.

Contoh hitungan biaya untuk 1.000 request per hari. Tiap request berisi 3.000 token definisi tool + system prompt, 200 token konteks pengguna, dan 100 token pertanyaan. Harga input $10 per juta token dan harga cache $1 per juta token (Rumus):

- **Urutan salah (pertanyaan atau jam di depan):** tidak ada awalan yang sama. Semua $3.300 \times 1.000 = 3{,}3$ juta token dibayar penuh, jadi biayanya **$33 per hari**.
- **Urutan benar (definisi tool di depan):** 3,0 juta token dibaca dari cache ($3) dan 0,3 juta token sisanya dibayar penuh ($3). Totalnya hanya **$6 per hari**, hemat sekitar **82%**.

!!! warning "Jebakan umum"
    Menaruh jam atau stempel waktu (*timestamp*) yang berubah tiap detik di baris pertama system prompt langsung merusak cache untuk semua request berikutnya. Taruh semua info yang berubah di bagian belakang prompt.

## 6. Agent, harness, loop ReAct, compaction, dan memori

**Agent = Model + Harness.** Bayangkan model sebagai mesin mobil. Maka *harness* adalah seluruh badan mobil di sekelilingnya: daftar tool, urutan kerja, cara meringkas konteks, memori, dan aturan izin.

Jantung kerja agent adalah putaran **ReAct** (*Reason + Act*, Yao dkk. 2023):

1. **Observe:** membaca keadaan saat ini atau hasil dari tool sebelumnya.
2. **Plan:** menentukan langkah berikutnya.
3. **Act:** memanggil tool atau menjalankan aksi, lalu kembali ke *Observe* sampai tugas selesai.

### Compaction dan memori

Pada tugas panjang, jendela konteks lama-kelamaan penuh. Ada tiga cara **compaction** (meringkas konteks) yang sering digabung:

- **Hapus (*drop*):** membuang output tool lama yang sudah tidak dibutuhkan lagi.
- **Sliding window:** menyimpan beberapa giliran percakapan terakhir saja.
- **Ringkas (*summarize*):** merangkum percakapan lama ke poin tetap (progres saat ini, batasan, sisa kerja, dan daftar file), lalu melanjutkan sesi dari ringkasan itu.

Untuk **memori**, isi jendela konteks berperan sebagai memori jangka pendek. Sementara itu, memori jangka panjang lintas sesi dibangun dengan dua cara. Pertama, menjalankan RAG atas riwayat percakapan lama. Kedua, memberi model *tool memori* khusus untuk mencatat fakta penting agar bisa dimuat lagi di sesi berikutnya.

## 7. Coding agents, sub-agent, dan protokol A2A

**Coding agent** adalah jenis agent paling matang saat ini. Alasannya jelas: ia tersambung langsung ke lingkungan nyata seperti file, terminal, dan uji unit. Beberapa pola utamanya (Literatur, CME295 Lecture 6):

- **Memakai `grep`, bukan RAG klasik:** di dalam kode program, nama fungsi dan variabel butuh kecocokan persis. Agent cukup menebak beberapa variasi nama lalu menjalankan `grep`.
- **Auto-approval:** model yang lebih kecil memeriksa apakah perintah terminal atau baca file aman dijalankan otomatis, tanpa terus-menerus bertanya ke pengguna.
- **`AGENTS.md` dan Skills:** `AGENTS.md` adalah file Markdown berisi aturan proyek dan perintah tes yang dibaca tiap sesi. *Skills* adalah folder berisi panduan prompt dan skrip untuk pekerjaan yang sering diulang.
- **Harness minimal (seperti Pi):** menjaga prompt pembungkus tetap ringkas agar kemampuan antar-model bisa dibandingkan dengan adil.

Di luar satu coding agent, ekosistemnya terus meluas ke beberapa pola baru:

- **Computer use:** agent membaca tangkapan layar lalu mengklik antarmuka langsung, tetapi saat ini masih lambat dan mahal.
- **Sub-agent dan agent swarm:** mendelegasikan pecahan tugas ke agent lain, meski tiap sub-agent tetap membayar biaya konteks sendiri.
- **Tren tugas makin panjang:** pengukuran METR (2025) mencatat durasi tugas yang bisa dituntaskan agent berlipat dua sekitar setiap 7 bulan sejak 2019 (Literatur).
- **Protokol A2A (*Agent2Agent*, Linux Foundation 2025):** standar komunikasi antar-agent lintas sistem lewat *agent card* yang menjelaskan kemampuan dan cara memanggil suatu agent, melengkapi peran MCP untuk tool.

## Ringkasan

| Masalah | Teknik | Manfaat utama |
|---|---|---|
| fakta lewat tanggal cutoff | RAG dua tahap (Hybrid + Cross-encoder) | memasukkan dokumen relevan tanpa memenuhi prompt |
| mengukur mutu pencarian | NDCG@K dan RR | menghargai dokumen relevan yang muncul di urutan atas |
| model tidak bisa bertindak | Tool calling + Router | menjalankan fungsi luar sambil menjaga konteks tetap ramping |
| integrasi tool berulang | MCP | server ditulis sekali, dipakai banyak aplikasi host |
| biaya input tinggi | Prompt caching (prefix tetap di depan) | membaca cache ~10 kali lebih murah dan memangkas TTFT |
| tugas butuh banyak langkah | Loop ReAct + Compaction + Memori | agent merencanakan, mengeksekusi, dan bertahan di tugas panjang |
| navigasi basis kode | `grep`, `AGENTS.md`, Skills | pencarian simbol persis dan aturan proyek konsisten |

## Soal latihan

??? question "1. Sebutkan tiga alasan kenapa kita tidak cukup memasukkan seluruh dokumen ke dalam prompt."
    Batas ukuran jendela konteks, penurunan mutu pada input panjang (*context rot* / *Lost in the Middle*), serta biaya (atau waktu prefill) per token input.

??? question "2. Kenapa RAG tahap 1 memakai bi-encoder sedangkan tahap 2 memakai cross-encoder, bukan sebaliknya?"
    Bi-encoder menghitung vektor chunk di awal sehingga cepat menyaring jutaan chunk menjadi ~100 kandidat. Cross-encoder lebih teliti karena pertanyaan dan chunk dilihat bersama oleh attention dua arah, tetapi tidak bisa dihitung di awal sehingga hanya cocok untuk jumlah kandidat kecil.

??? question "3. Pada K = 3, satu-satunya chunk relevan ada di peringkat 2. Hitung RR, Recall@3, Precision@3, dan NDCG@3."
    RR = 1/2 = 0,50. Recall@3 = 1/1 = 1,00. Precision@3 = 1/3 ≈ 0,33. DCG@3 = 1/log2(3) ≈ 0,63 dan IDCG@3 = 1, sehingga NDCG@3 ≈ 0,63.

??? question "4. Urutan prompt mana yang bisa memakai prompt caching: [pertanyaan, definisi tool, konteks waktu] atau [definisi tool, konteks waktu, pertanyaan]?"
    Urutan kedua. Cache hanya cocok untuk awalan yang sama persis, dan definisi tool adalah bagian yang tetap antar request.

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 6 (AI Agents).
- Lewis dkk. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). NeurIPS.
- Robertson dan Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). Foundations and Trends in Information Retrieval.
- Cormack, Clarke, dan Büttcher (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114). SIGIR.
- Gao dkk. (2022). [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496). ACL 2023.
- Anthropic (2024). [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval).
- Nogueira dan Cho (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).
- Järvelin dan Kekäläinen (2002). [Cumulated Gain-based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). ACM TOIS.
- Liu dkk. (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172). TACL 2024.
- Yao dkk. (2022). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR 2023.
- Model Context Protocol. [Spesifikasi MCP](https://modelcontextprotocol.io/specification).
- Linux Foundation (2025). [Agent2Agent (A2A) Protocol](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project).
- Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents).
- AGENTS.md. [Spesifikasi AGENTS.md](https://agents.md/).
- METR (2025). [Measuring AI Ability to Complete Long Tasks](https://arxiv.org/abs/2503.14499).
