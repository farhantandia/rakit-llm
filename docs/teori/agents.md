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

Setelah model dilatih dan dijalankan cepat di server (lihat [Sistem](sistem.md)), Bagian 1 memetakan dua batas dasar yang tetap dimiliki setiap LLM polos.

**Pengertian sederhana:** LLM polos ibarat ensiklopedia cetak yang berhenti dicetak pada satu tanggal dan tidak punya tangan. Ia tidak tahu kejadian terbaru atau dokumen privat, dan tidak bisa menjalankan perintah di luar menulis teks.

LLM dasar punya dua batas bawaan (Literatur, CME295 Lecture 6):

1. **Pengetahuan berhenti di tanggal cutoff:** model tidak tahu berita setelah masa training-nya selesai. Ia juga tidak tahu dokumen lokal, arsip prosedur operasional (SOP), atau kode privat yang belum pernah dibacanya.
2. **Hanya bisa menjawab, tidak bisa bertindak:** jika diminta mengecek cuaca hari ini, menjalankan tes kode, atau membuat tiket, model hanya bisa menulis teks balasan.

Langkah demi langkah apa yang terjadi jika kita mencoba menempelkan seluruh arsip 10.000 halaman ke dalam prompt:

1. **Melewati batas jendela konteks:** model modern memang bisa membaca sampai sekitar 1 juta token, tetapi jumlah itu tetap terlalu kecil untuk seluruh arsip dokumen atau basis kode besar.
2. **Mutu turun di tengah teks (*context rot*):** pada uji *needle in a haystack* dan studi *Lost in the Middle* (Liu dkk. 2023), fakta yang terselip di tengah teks panjang jauh lebih sering terlewat dibanding di awal atau akhir (Literatur).
3. **Biaya melonjak:** setiap token yang dikirim tetap dihitung ke tagihan API atau waktu prefill di server sendiri.

Karena itu, kita cukup memasukkan potongan dokumen yang benar-benar relevan (**RAG**), lalu memberi model akses ke fungsi yang bisa dijalankan (**tool calling**).

## 2. RAG dua tahap: saring cepat dulu, urutkan teliti belakangan

Bagian 1 menunjukkan bahwa menempelkan semua dokumen ke prompt akan gagal karena batas konteks, *context rot*, dan biaya. Bagian 2 (RAG dua tahap) memecahkan masalah itu dengan menyaring potongan relevan saja.

**Pengertian sederhana:** **RAG** (*Retrieval-Augmented Generation*) adalah cara memberi contekan yang tepat sebelum LLM menjawab. Sistem mencari beberapa potongan dokumen paling relevan terlebih dahulu, lalu menempelkannya ke prompt.

Langkah demi langkah alur lengkap RAG dua tahap saat pengguna bertanya *"Bagaimana prosedur reset pompa utama?"*:

1. **Retrieve Tahap 1 (saring cepat):** sistem mencari dari jutaan potongan dokumen dan mengambil sekitar 100 kandidat teratas memakai pencarian makna dan kata kunci.
2. **Retrieve Tahap 2 (urutkan teliti):** model penilai ulang membaca 100 kandidat tadi satu per satu lalu memilih 5 potongan paling akurat.
3. **Augment:** 5 potongan tersebut ditempelkan ke prompt bersama pertanyaan pengguna dengan penanda yang jelas.
4. **Generate:** LLM menulis jawaban akhir berdasarkan fakta di dalam prompt tersebut.

Bagus tidaknya sistem RAG paling banyak ditentukan oleh kualitas pencarian di langkah pertama dan kedua.

### Menyiapkan basis pengetahuan

**Pengertian sederhana:** Sebelum bisa dicari, dokumen panjang harus dipecah menjadi potongan kecil (*chunk*) agar tiap potongan fokus membahas satu topik saja.

Langkah demi langkah menyiapkan indeks dokumen (Literatur, CME295 Lecture 6):

1. **Tentukan ukuran chunk:** potong dokumen menjadi bagian berukuran beberapa ratus token, misalnya 300–500 token. Jika terlalu panjang, prompt kembali penuh dan topiknya tercampur.
2. **Tambahkan overlap antar-chunk:** sisakan irisan sekitar 10% di batas antar potongan agar kalimat yang terpotong tidak kehilangan konteksnya.
3. **Ubah menjadi embedding:** tiap chunk diubah menjadi vektor berisi ribuan angka untuk menangkap nuansa maknanya, lalu disimpan di basis data pencarian.

### Tahap 1: mencari kandidat (kejar recall)

**Pengertian sederhana:** Tahap 1 bertujuan menyaring jutaan chunk menjadi sekitar 100 kandidat secara cepat dan murah, dengan target jangan sampai dokumen yang benar terlewat (*recall* tinggi).

Langkah demi langkah cara pencarian gabungan (*hybrid search*) bekerja:

1. **Bi-encoder (cari berdasarkan makna):** pertanyaan dan setiap chunk diubah menjadi vektor secara terpisah oleh model encoder (seperti BERT). Vektor semua chunk dihitung sekali di awal lalu disimpan di *vector database*. Saat ada pertanyaan masuk, sistem hanya mengubah pertanyaan itu menjadi vektor lalu mencari tetangga terdekat (*approximate nearest neighbor*).
2. **BM25 (cari kata kunci persis):** pencarian makna sering meleset pada nama unik, kode alat, atau nomor dokumen. BM25 menutup celah ini dengan mencocokkan kata persis.
3. **Gabungkan dengan RRF:** daftar peringkat bi-encoder dan BM25 digabungkan memakai **Reciprocal Rank Fusion (RRF)** (Literatur, Cormack dkk. 2009):

$$\text{skor}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{peringkat}_r(d)}$$

Intuisinya sederhana: dokumen yang muncul di urutan atas pada kedua mesin pencari mendapat skor gabungan terbesar. Nilai bawaan $k = 60$ meredam agar peringkat 1 di satu mesin saja tidak terlalu mendominasi.

Ada tiga trik tambahan yang sering meningkatkan hasil Tahap 1:

1. **HyDE (*Hypothetical Document Embeddings*):** LLM diminta menulis draf jawaban pendek terlebih dahulu. Vektor draf itu lalu dipakai untuk mencari chunk, karena gaya bahasanya lebih mirip dokumen asli dibanding kalimat tanya (Literatur, Gao dkk. 2022).
2. **Query rewriting:** pertanyaan yang rumit dipecah dulu menjadi beberapa pertanyaan kecil sebelum dicari.
3. **Contextual Retrieval:** potongan teks polos sering kehilangan konteks saat dipisah dari dokumen aslinya. Misalnya, potongan *"Pendapatan perusahaan tumbuh 3% dibanding kuartal sebelumnya"* tidak menyebut nama perusahaan maupun tahunnya. Sebelum diindeks, LLM membaca dokumen utuh lalu menambahkan 1–2 kalimat konteks di depan potongan itu menjadi *"Potongan ini berasal dari laporan kinerja Q2 2023 ACME Corp; pendapatan kuartal sebelumnya $314 juta. Pendapatan perusahaan tumbuh 3% dibanding kuartal sebelumnya."* Dokumen utuh ditaruh di depan prompt agar hemat lewat *prompt caching*. Pada pengujian Anthropic (2024), kegagalan pencarian top-20 turun 35% (dari 5,7% ke 3,7%) dengan cara ini, turun 49% (ke 2,9%) bila digabung BM25, dan turun 67% setelah ditambah re-ranker (Literatur).

### Tahap 2: urutkan ulang dengan cross-encoder (kejar presisi)

**Pengertian sederhana:** **Cross-encoder** adalah model penilai ulang yang membaca pertanyaan dan satu potongan dokumen secara bersamaan agar urutan 5 hasil teratas jauh lebih akurat.

Langkah demi langkah cara kerja Tahap 2 pada 100 kandidat dari Tahap 1:

1. Pertanyaan dan 1 kandidat chunk digabung menjadi satu masukan utuh.
2. Attention dua arah membandingkan setiap kata di pertanyaan dengan setiap kata di chunk, lalu mengeluarkan skor relevansi 0–1.
3. Semua 100 kandidat diurutkan dari skor tertinggi ke terendah, lalu hanya top-K yang dikirim ke prompt LLM.

Karena setiap kata langsung saling melihat, cross-encoder mampu membedakan *"syal merah dan kaus kaki biru"* dari *"syal biru dan kaus kaki merah"*, hal yang sering tertukar di bi-encoder. Harganya adalah kecepatan: skor tidak bisa dihitung di awal karena selalu bergantung pada pasangan pertanyaan dan chunk.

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

Bagian 2 membangun alur pencarian dua tahap, tetapi bagaimana kita tahu apakah hasilnya membaik setelah mengganti model? Bagian 3 melanjutkan ke metrik untuk mengukur mutu urutan pencarian secara objektif.

**Pengertian sederhana:** Metrik retrieval mengukur apakah mesin pencari berhasil menemukan potongan dokumen yang benar dan menaruhnya di urutan paling atas.

Jangan memilih model embedding atau re-ranker berdasarkan perasaan. Siapkan dulu kumpulan pertanyaan nyata beserta daftar chunk yang benar. Langkah demi langkah cara membaca 4 metrik utama pada $K$ hasil teratas (Literatur, CME295 Lecture 6):

1. **RR (*Reciprocal Rank*):** cek di urutan ke berapa dokumen benar pertama muncul, lalu hitung $1 / \text{peringkat}$. Jika muncul di nomor 1, nilainya 1,0; jika di nomor 2, nilainya 0,5.
2. **Recall@K:** hitung berapa bagian dari semua dokumen benar yang berhasil masuk $K$ teratas.
3. **Precision@K:** hitung berapa bagian dari $K$ hasil teratas yang memang benar.
4. **NDCG@K (*Normalized Discounted Cumulative Gain*):** beri bobot lebih besar untuk dokumen benar di urutan atas, lalu bagi dengan skor urutan ideal (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Di sini, $\text{rel}_i$ adalah nilai relevansi dokumen di peringkat $i$ (bernilai 1 jika relevan, dan 0 jika tidak).

### Contoh hitungan: dua urutan untuk pertanyaan yang sama

**Pengertian sederhana:** Contoh ini menunjukkan mengapa kita butuh NDCG@K dan RR, bukan hanya Recall@K atau Precision@K.

Misalkan ada 3 chunk relevan di basis pengetahuan, dan kita mengecek $K = 5$ hasil teratas (Rumus):

1. **Urutan ideal (IDCG@5):** ketiga chunk relevan ada di peringkat 1, 2, dan 3. Skornya $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0{,}631 + 0{,}5 = 2{,}131$.
2. **Urutan A (relevan di peringkat 1 dan 3):** $\text{DCG@5} = 1 + 0{,}5 = 1{,}500$. Maka $\text{NDCG@5} = 1{,}500 / 2{,}131 \approx 0{,}70$ dan $\text{RR} = 1{,}0$.
3. **Urutan B (relevan di peringkat 2 dan 3):** $\text{DCG@5} = 0{,}631 + 0{,}5 = 1{,}131$. Maka $\text{NDCG@5} = 1{,}131 / 2{,}131 \approx 0{,}53$ dan $\text{RR} = 0{,}5$.

| Urutan | Peringkat relevan | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Urutan A | 1 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 1,00 | 0,70 |
| Urutan B | 2 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 0,50 | 0,53 |

Lihat tabelnya: `Recall@5` dan `Precision@5` memberi skor persis sama untuk keduanya. Padahal Urutan A jauh lebih bagus karena menaruh dokumen relevan di nomor 1. Di sinilah **NDCG@K** dan **RR** berperan.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, konflik tool, dan router

Bagian 2 dan 3 menutup batas pertama LLM (pengetahuan usang) lewat dokumen. Bagian 4 memecahkan batas kedua (tidak bisa bertindak) dengan memberi model akses ke fungsi program lewat tool calling.

**Pengertian sederhana:** **Tool calling** adalah cara memberi LLM akses ke fungsi program luar (seperti kalkulator, pencarian web, atau database) agar model bisa mengambil data terbaru dan melakukan aksi nyata.

Langkah demi langkah jalannya tool calling untuk pertanyaan *"Berapa hasil 125 × 48?"*:

1. **LLM memilih fungsi dan argumen:** dari daftar definisi API di prompt, model tidak menebak angkanya sendiri. Ia mengeluarkan perintah terstruktur JSON seperti `{"tool": "kalkulator", "ekspresi": "125*48"}`.
2. **Backend menjalankan fungsi:** program di luar LLM mengeksekusi fungsi kalkulator tersebut lalu mengembalikan angka pasti 6.000.
3. **LLM menyusun jawaban:** model membaca angka 6.000 dari hasil fungsi, lalu menulis kalimat jawaban untuk pengguna.

Secara umum ada tiga jenis tool: pencarian data waktu nyata (web, database), hitungan atau eksekusi kode (karena prediksi token kurang akurat untuk aritmetika), dan aksi nyata (mengirim pesan, memperbarui tiket).

### Menulis dan memperbaiki deskripsi tool

**Pengertian sederhana:** Deskripsi tool adalah panduan yang menentukan apakah model memilih fungsi yang tepat atau salah.

Model tidak pernah membaca isi kode di dalam fungsi. Ia hanya melihat nama fungsi, penjelasan singkat (*docstring*), dan skema argumen (sebaiknya memakai tipe ketat atau daftar pilihan tetap).

Langkah demi langkah memperbaiki deskripsi tool lewat siklus **expected vs actual**:

1. Kumpulkan daftar pertanyaan nyata beserta pemanggilan tool yang seharusnya terjadi (`expected`).
2. Jalankan sistem pada daftar tersebut dan catat tool yang benar-benar dipanggil model (`actual`).
3. Periksa setiap kasus yang meleset, lalu perjelas deskripsi atau batasan argumen pada tool tersebut.

### Konflik tool dan router

**Pengertian sederhana:** **Router** adalah penyaring ringan di depan LLM utama yang memilih hanya sedikit tool relevan agar prompt tidak penuh dan model tidak bingung memilih.

Jika puluhan tool dimasukkan sekaligus ke prompt, dua masalah muncul. Pertama, **konflik antar-tool**: konflik ringan (dua tool sama-sama benar) atau konflik merugikan (salah pilih tool membuat jawaban salah). Kedua, **context rot**: akurasi memilih tool ikut turun saat prompt semakin penuh.

Langkah demi langkah kerja router:

1. Pengguna mengirim pertanyaan.
2. Router ringan membaca pertanyaan, riwayat percakapan, profil pengguna, dan hak akses.
3. Router meneruskan hanya 3–5 tool yang paling relevan ke prompt LLM utama.

## 5. MCP dan prompt caching

Bagian 4 menunjukkan cara kerja tool calling dan router, tetapi di sistem produksi muncul dua kendala baru: integrasi tool yang ditulis berulang dan biaya pengiriman definisi tool yang panjang. Bagian 5 (MCP dan prompt caching) memecahkan keduanya.

**Pengertian sederhana:** Bagian ini membahas dua pondasi produksi untuk sistem tool: **MCP** agar integrasi tool tidak ditulis berulang-ulang, dan **prompt caching** agar pengiriman definisi tool yang panjang tidak memboroskan biaya.

### Model Context Protocol (MCP)

**Pengertian sederhana:** **MCP** adalah standar penghubung bersama antara aplikasi AI dan layanan luar, sehingga satu konektor layanan cukup ditulis sekali lalu bisa dipakai oleh banyak aplikasi.

Tanpa standar bersama, tiap aplikasi LLM harus menulis ulang penghubung untuk setiap layanan luar. MCP memisahkan sistem menjadi dua pihak (Literatur, spesifikasi MCP):

1. **MCP server:** membungkus integrasi layanan dan aturan bisnis. Cukup ditulis sekali.
2. **MCP client (host):** berada di aplikasi pengguna (chatbot, IDE, atau agent) dan bisa tersambung ke banyak MCP server sekaligus.

Satu MCP server dapat menyediakan tiga hal: **Tools** (fungsi yang dipanggil model), **Prompts** (pintasan alur kerja), dan **Resources** (data atau dokumen yang dibaca klien).

### Prompt caching dan aturan urutan prompt

**Pengertian sederhana:** **Prompt caching** menyimpan hasil pemrosesan bagian awal prompt yang selalu sama antar request, sehingga server tidak perlu membacanya ulang dari nol.

Banyak penyedia API memberi diskon sekitar 10 kali untuk token input yang dibaca dari cache. Masa simpan cache (*time-to-live* / TTL) umumnya 5 menit atau 1 jam. Di dokumentasi Anthropic, membaca cache berharga 0,1 kali harga input biasa (Literatur). Pada server sendiri seperti vLLM, trik yang sama bernama *prefix caching* dan mempercepat waktu munculnya token pertama (TTFT).

Langkah demi langkah menyusun urutan prompt agar cache selalu aktif (karena cache hanya cocok jika awalan prompt sama persis):

1. **Paling depan (selalu tetap):** taruh system prompt dan seluruh definisi tool.
2. **Bagian tengah (jarang berubah):** taruh konteks pengguna seperti profil atau lokasi.
3. **Paling belakang (selalu berubah):** taruh jam/tanggal terbaru dan pertanyaan pengguna.

Contoh hitungan biaya untuk 1.000 request per hari. Tiap request berisi 3.000 token definisi tool + system prompt, 200 token konteks pengguna, dan 100 token pertanyaan. Harga input $10 per juta token dan harga cache $1 per juta token (Rumus):

- **Urutan salah (pertanyaan atau jam di depan):** tidak ada awalan yang sama. Semua $3.300 \times 1.000 = 3{,}3$ juta token dibayar penuh, jadi biayanya **$33 per hari**.
- **Urutan benar (definisi tool di depan):** 3,0 juta token dibaca dari cache ($3) dan 0,3 juta token sisanya dibayar penuh ($3). Totalnya hanya **$6 per hari**, hemat sekitar **82%**.

!!! warning "Jebakan umum"
    Menaruh jam atau stempel waktu (*timestamp*) yang berubah tiap detik di baris pertama system prompt langsung merusak cache untuk semua request berikutnya. Taruh semua info yang berubah di bagian belakang prompt.

## 6. Agent, harness, loop ReAct, compaction, dan memori

Bagian 2 sampai 5 memberi model dokumen (RAG) dan alat (tool calling) untuk satu giliran. Bagian 6 melanjutkan ke tahap berikutnya: menggabungkan keduanya dalam putaran multi-langkah bernama agent.

**Pengertian sederhana:** **Agent** adalah gabungan **Model + Harness** yang bisa memecah tugas menjadi beberapa langkah, memanggil tool berulang kali, dan memeriksa hasilnya sampai tuntas. Jika model adalah mesin mobil, *harness* adalah badan mobil di sekelilingnya: daftar tool, urutan kerja, cara meringkas konteks, memori, dan aturan izin.

Jantung kerja agent adalah putaran **ReAct** (*Reason + Act*, Yao dkk. 2023). Langkah demi langkah contoh tugas *"Cek jadwal rapat besok lalu kirim ringkasannya"*:

1. **Observe:** agent membaca permintaan pengguna (atau hasil tool dari langkah sebelumnya).
2. **Plan:** agent memutuskan langkah pertama, yaitu memanggil tool kalender untuk mengambil daftar rapat besok.
3. **Act:** agent memanggil tool kalender, lalu kembali ke **Observe** untuk membaca jadwal yang dikembalikan.
4. **Ulangi sampai selesai:** pada putaran kedua, agent merencanakan pemanggilan tool kirim pesan dengan isi ringkasan jadwal, lalu berhenti begitu tugas selesai.

### Compaction dan memori

**Pengertian sederhana:** **Compaction** adalah cara memangkas atau meringkas riwayat percakapan saat jendela konteks mulai penuh, sedangkan **memori** adalah cara menyimpan informasi penting agar tetap diingat di sesi berikutnya.

Tiga strategi compaction yang sering digabung pada tugas panjang:

1. **Hapus (*drop*):** membuang output tool lama yang sudah tidak dibutuhkan lagi.
2. **Sliding window:** menyimpan beberapa giliran percakapan terakhir saja.
3. **Ringkas (*summarize*):** merangkum percakapan lama ke poin tetap (progres saat ini, batasan, sisa kerja, dan daftar file), lalu melanjutkan sesi dari ringkasan itu.

Untuk **memori**, isi jendela konteks berperan sebagai memori jangka pendek. Memori jangka panjang lintas sesi dibangun dengan dua cara: menjalankan RAG atas riwayat percakapan lama, atau memberi model *tool memori* khusus untuk mencatat fakta penting agar bisa dimuat lagi di sesi berikutnya.

## 7. Coding agents, sub-agent, dan protokol A2A

Bagian 6 membahas arsitektur umum sebuah agent (ReAct, compaction, dan memori). Bagian 7 melanjutkan ke penerapan yang paling matang di praktik saat ini, yaitu coding agent, serta standar komunikasi antar-agent.

**Pengertian sederhana:** **Coding agent** adalah agent khusus pemrograman yang langsung membaca file, menjalankan perintah terminal, dan mengecek hasil tes secara mandiri.

Coding agent menjadi bentuk agent paling matang saat ini karena lingkungan eksekusinya jelas dan objektif. Langkah demi langkah cara kerja coding agent saat memperbaiki bug (Literatur, CME295 Lecture 6):

1. **Cari lokasi kode memakai `grep`:** di dalam kode program, nama fungsi dan variabel butuh kecocokan persis, bukan sekadar kemiripan makna seperti RAG klasik. Agent menebak beberapa variasi nama lalu menjalankan `grep` (perintah terminal untuk mencari teks persis di dalam file).
2. **Baca konvensi proyek:** agent membaca `AGENTS.md` (file Markdown berisi aturan proyek dan perintah tes) atau *Skills* (folder berisi resep prompt dan skrip untuk alur kerja berulang).
3. **Ubah kode dan uji dengan auto-approval:** agent mengedit file lalu menjalankan uji unit. Model yang lebih kecil memeriksa apakah perintah terminal aman dijalankan otomatis tanpa terus-menerus meminta izin pengguna.
4. **Ulangi jika tes gagal:** agent membaca pesan galat dari uji unit dan memperbaiki kode sampai lulus.

Banyak pengembang juga memakai **harness minimal (seperti Pi)** agar prompt pembungkus tetap ringkas dan performa antar-model mudah dibandingkan secara adil.

Di luar satu coding agent, ekosistemnya berkembang ke empat arah:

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
