# RAG, tool calling, dan AI agents

!!! info "Sumber"
    Dirangkum dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 6 (AI Agents) serta paper dan dokumentasi teknis di [Referensi](#referensi).

Model bahasa yang sudah dilatih dan berjalan cepat di server tetap punya dua batas besar. Pengetahuannya berhenti pada tanggal akhir data latih (*cutoff*), dan keluarannya terbatas pada teks tanpa kemampuan menjalankan aksi nyata.

Halaman ini membahas cara menutup kedua batas tersebut. Kita memakai **RAG** untuk mengambil dokumen relevan, **tool calling** untuk memanggil fungsi luar, dan **agent** untuk menjalankan keduanya secara berulang di dalam sebuah *harness*.

## Kamus singkat

Berikut arti singkat delapan istilah utama yang dipakai di halaman ini:

| Istilah | Arti singkat |
|---|---|
| **Knowledge cutoff** | Tanggal batas akhir data latihan model. Peristiwa sesudah tanggal ini tidak diketahui model. |
| **RAG** | *Retrieval-Augmented Generation*: mencari potongan dokumen yang relevan terlebih dahulu, lalu menempelkannya ke prompt sebelum model menjawab. |
| **Chunk & Embedding** | *Chunk* adalah potongan kecil dari dokumen panjang. *Embedding* adalah daftar angka yang mewakili makna potongan itu. |
| **BM25 & Re-ranker** | BM25 (algoritma pencocokan kata kunci persis) mencari kecocokan kata. *Re-ranker* menilai ulang kandidat teratas agar yang paling tepat naik ke urutan paling atas. |
| **Tool calling** | Kemampuan model meminta program luar menjalankan fungsi, seperti mencari di web atau menghitung memakai kalkulator. |
| **MCP** | *Model Context Protocol*: antarmuka standar agar satu konektor layanan bisa dipakai oleh banyak aplikasi AI tanpa ditulis ulang. |
| **Prompt caching** | Menyimpan hasil baca bagian awal prompt yang selalu sama agar biaya dan waktu tunggu turun drastis. |
| **Agent & Harness** | *Agent* adalah model yang dapat merencanakan dan bertindak berulang kali. *Harness* adalah perangkat lunak pembungkus yang mengatur alat, memori, dan aturan izinnya. |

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

Setelah model dilatih dan dijalankan cepat di server (lihat [Sistem](sistem.md)), LLM berdiri sendiri tetap memiliki dua batas bawaan (Literatur, CME295 Lecture 6):

1. **Pengetahuan berhenti di tanggal cutoff:** model tidak tahu berita setelah masa training-nya selesai. Ia juga tidak mengenal dokumen lokal, arsip prosedur operasional (SOP), atau kode privat yang tidak pernah masuk data latih.
2. **Hanya menghasilkan teks, tidak bisa bertindak:** jika diminta mengecek cuaca hari ini, menjalankan tes kode, atau membuat tiket, model hanya mampu menulis teks balasan.

Pendekatan paling sederhana untuk batas pertama adalah menempelkan seluruh arsip dokumen, misalnya 10.000 halaman, langsung ke dalam prompt. Di praktik, cara ini gagal karena tiga kendala nyata:

- **Batas jendela konteks:** model modern mampu membaca sampai sekitar 1 juta token, tetapi kapasitas itu tetap jauh lebih kecil daripada seluruh arsip dokumen atau basis kode besar.
- **Mutu turun di tengah teks (*context rot*):** pada uji *needle in a haystack* dan studi *Lost in the Middle* (Liu dkk. 2023), fakta yang terselip di tengah teks panjang jauh lebih sering terlewat dibanding fakta di awal atau akhir (Literatur).
- **Biaya per token input:** setiap token yang dikirim tetap dihitung ke tagihan API atau waktu prefill di server sendiri.

Untuk menghindarinya, kita menyaring potongan dokumen yang benar-benar relevan saja (**RAG**), lalu memberi model akses ke fungsi program yang bisa dieksekusi (**tool calling**).

## 2. RAG dua tahap: saring cepat dulu, urutkan teliti belakangan

Karena menempelkan seluruh dokumen ke prompt tidak layak, **RAG** (*Retrieval-Augmented Generation*) mencari hanya beberapa potongan dokumen yang paling relevan lalu menaruhnya di prompt sebelum LLM menjawab.

Saat pengguna bertanya *"Bagaimana prosedur reset pompa utama?"*, alur RAG dua tahap berjalan dalam empat tahap. Pertama, pencarian cepat menyaring jutaan potongan dokumen menjadi sekitar 100 kandidat memakai gabungan pencarian makna dan kata kunci. Kedua, model penilai ulang membaca 100 kandidat tersebut satu per satu dan memilih 5 potongan paling akurat. Ketiga, 5 potongan itu ditempelkan ke prompt bersama pertanyaan pengguna dengan penanda jelas (**Augment**). Keempat, LLM menulis jawaban akhir berdasarkan fakta di dalam prompt (**Generate**).

Kualitas jawaban RAG paling banyak ditentukan oleh ketepatan pencarian pada dua tahap pertama.

### Menyiapkan basis pengetahuan

Sebelum bisa dicari, dokumen panjang dipecah menjadi potongan kecil (*chunk*) agar tiap potongan fokus membahas satu topik. Ada tiga pengaturan utama saat menyiapkan indeks (Literatur, CME295 Lecture 6):

- **Ukuran chunk:** potong dokumen menjadi bagian berukuran beberapa ratus token, misalnya 300–500 token. Chunk terlalu panjang membuat prompt kembali penuh dan mencampurkan banyak topik.
- **Overlap antar-chunk:** sisakan irisan sekitar 10% di batas antar potongan agar kalimat yang terpotong tidak kehilangan konteksnya.
- **Embedding:** tiap chunk diubah menjadi vektor berisi ribuan angka untuk menangkap nuansa maknanya, lalu disimpan di basis data vektor.

### Tahap 1: mencari kandidat (kejar recall)

Tahap 1 menyaring jutaan chunk menjadi sekitar 100 kandidat secara cepat dan murah, dengan target jangan sampai dokumen yang benar terlewat (*recall* tinggi). Praktik terbaiknya menggabungkan dua metode pencarian:

1. **Bi-encoder (pencarian makna):** pertanyaan dan setiap chunk diubah menjadi vektor secara terpisah oleh model encoder (seperti BERT). Vektor semua chunk dihitung sekali di awal lalu disimpan di *vector database*. Saat ada pertanyaan masuk, sistem hanya mengubah pertanyaan itu menjadi vektor lalu mencari tetangga terdekat (*approximate nearest neighbor*).
2. **BM25 (pencarian kata kunci persis):** pencarian makna sering meleset pada nama unik, kode alat, atau nomor dokumen. BM25 menutup celah ini dengan mencocokkan kata persis.
3. **Penggabungan dengan RRF:** daftar peringkat bi-encoder dan BM25 digabungkan memakai **Reciprocal Rank Fusion (RRF)** (Literatur, Cormack dkk. 2009):

$$\text{skor}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{peringkat}_r(d)}$$

Dokumen yang muncul di urutan atas pada kedua mesin pencari mendapat skor gabungan terbesar. Nilai bawaan $k = 60$ meredam agar peringkat 1 di satu mesin saja tidak terlalu mendominasi.

Tiga teknik tambahan sering menaikkan mutu Tahap 1:

1. **HyDE (*Hypothetical Document Embeddings*):** LLM menulis draf jawaban pendek terlebih dahulu. Vektor draf itu lalu dipakai untuk mencari chunk, karena gaya bahasanya lebih mirip dokumen asli dibanding kalimat tanya (Literatur, Gao dkk. 2022).
2. **Query rewriting:** pertanyaan yang rumit dipecah dulu menjadi beberapa sub-pertanyaan sebelum dicari.
3. **Contextual Retrieval:** potongan teks polos sering kehilangan konteks saat dipisah dari dokumen aslinya. Misalnya, potongan *"Pendapatan perusahaan tumbuh 3% dibanding kuartal sebelumnya"* tidak menyebut nama perusahaan maupun tahunnya. Sebelum diindeks, LLM membaca dokumen utuh lalu menambahkan 1–2 kalimat konteks di depan potongan itu menjadi *"Potongan ini berasal dari laporan kinerja Q2 2023 ACME Corp; pendapatan kuartal sebelumnya $314 juta. Pendapatan perusahaan tumbuh 3% dibanding kuartal sebelumnya."* Dokumen utuh ditaruh di depan prompt agar hemat lewat *prompt caching*. Pada pengujian Anthropic (2024), kegagalan pencarian top-20 turun 35% (dari 5,7% ke 3,7%) dengan cara ini, turun 49% (ke 2,9%) bila digabung BM25, dan turun 67% setelah ditambah re-ranker (Literatur).

### Tahap 2: urutkan ulang dengan cross-encoder (kejar presisi)

Sekitar 100 kandidat dari Tahap 1 kini dinilai ulang memakai **cross-encoder**. Pertanyaan dan 1 kandidat chunk digabung menjadi satu masukan utuh, lalu attention dua arah membandingkan setiap kata di pertanyaan dengan setiap kata di chunk untuk menghasilkan skor relevansi 0–1. Seluruh 100 kandidat diurutkan dari skor tertinggi, dan hanya top-K yang masuk ke prompt LLM.

Karena setiap kata langsung saling melihat, cross-encoder mampu membedakan *"syal merah dan kaus kaki biru"* dari *"syal biru dan kaus kaki merah"*, hal yang sering tertukar di bi-encoder. Batasannya adalah kecepatan: skor tidak bisa dihitung di awal karena selalu bergantung pada pasangan pertanyaan dan chunk.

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

Alur pencarian dua tahap hanya bisa diperbaiki secara terarah jika kita mengukur hasilnya dengan angka, bukan perasaan. Siapkan kumpulan pertanyaan nyata beserta daftar chunk yang benar, lalu hitung 4 metrik utama pada $K$ hasil teratas (Literatur, CME295 Lecture 6):

- **RR (*Reciprocal Rank*):** $1 / \text{peringkat dokumen benar pertama}$. Jika muncul di nomor 1, nilainya 1,0; jika di nomor 2, nilainya 0,5.
- **Recall@K:** proporsi dari semua dokumen benar yang berhasil masuk $K$ teratas.
- **Precision@K:** proporsi dari $K$ hasil teratas yang memang benar.
- **NDCG@K (*Normalized Discounted Cumulative Gain*):** memberi bobot lebih besar untuk dokumen benar di urutan atas, lalu dibagi dengan skor urutan ideal (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Di sini, $\text{rel}_i$ adalah nilai relevansi dokumen di peringkat $i$ (bernilai 1 jika relevan, dan 0 jika tidak).

### Contoh hitungan: dua urutan untuk pertanyaan yang sama

Contoh berikut memperlihatkan mengapa kita butuh NDCG@K dan RR, bukan hanya Recall@K atau Precision@K. Misalkan ada 3 chunk relevan di basis pengetahuan, dan kita mengecek $K = 5$ hasil teratas (Rumus):

- **Urutan ideal (IDCG@5):** ketiga chunk relevan ada di peringkat 1, 2, dan 3. Skornya $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0{,}631 + 0{,}5 = 2{,}131$.
- **Urutan A (relevan di peringkat 1 dan 3):** $\text{DCG@5} = 1 + 0{,}5 = 1{,}500$. Maka $\text{NDCG@5} = 1{,}500 / 2{,}131 \approx 0{,}70$ dan $\text{RR} = 1{,}0$.
- **Urutan B (relevan di peringkat 2 dan 3):** $\text{DCG@5} = 0{,}631 + 0{,}5 = 1{,}131$. Maka $\text{NDCG@5} = 1{,}131 / 2{,}131 \approx 0{,}53$ dan $\text{RR} = 0{,}5$.

| Urutan | Peringkat relevan | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Urutan A | 1 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 1,00 | 0,70 |
| Urutan B | 2 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 0,50 | 0,53 |

`Recall@5` dan `Precision@5` memberi skor persis sama untuk keduanya, padahal Urutan A jauh lebih baik karena menaruh dokumen relevan di nomor 1.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, konflik tool, dan router

RAG menutup batas pertama LLM (pengetahuan usang) lewat dokumen, tetapi model tetap belum bisa mengambil data waktu nyata atau menjalankan aksi. **Tool calling** menutup batas kedua itu dengan memberi model akses ke fungsi program luar seperti kalkulator, pencarian web, atau database.

Ambil contoh pertanyaan *"Berapa hasil 125 × 48?"*:

1. **LLM memilih fungsi dan argumen:** dari daftar definisi API di prompt, model tidak menebak angkanya sendiri. Ia mengeluarkan perintah terstruktur JSON seperti `{"tool": "kalkulator", "ekspresi": "125*48"}`.
2. **Backend menjalankan fungsi:** program di luar LLM mengeksekusi fungsi kalkulator tersebut lalu mengembalikan angka pasti 6.000.
3. **LLM menyusun jawaban:** model membaca angka 6.000 dari hasil fungsi, lalu menulis jawaban akhir untuk pengguna.

Secara umum ada tiga jenis tool: pencarian data waktu nyata (web, database), hitungan atau eksekusi kode (karena prediksi token kurang akurat untuk aritmetika), dan aksi nyata (mengirim pesan, memperbarui tiket).

### Menulis dan memperbaiki deskripsi tool

Model tidak pernah membaca isi kode di dalam fungsi. Ia hanya melihat nama fungsi, penjelasan singkat (*docstring*), dan skema argumen (sebaiknya memakai tipe ketat atau daftar pilihan tetap). Karena itu, kualitas deskripsi tool sangat menentukan ketepatan pilihan model.

Cara paling andal memperbaikinya adalah siklus **expected vs actual**: kumpulkan daftar pertanyaan nyata beserta pemanggilan tool yang diharapkan (`expected`), jalankan sistem untuk mencatat tool yang benar-benar dipanggil (`actual`), lalu perjelas deskripsi atau batasan argumen pada setiap kasus yang meleset.

### Konflik tool dan router

Memasukkan puluhan tool sekaligus ke satu prompt menimbulkan dua masalah. Pertama, **konflik antar-tool**, baik konflik ringan (dua tool sama-sama benar) maupun konflik merugikan (salah pilih tool membuat jawaban salah). Kedua, **context rot**: akurasi memilih tool turun saat prompt semakin penuh.

Solusinya adalah memasang **router** ringan di depan LLM utama. Saat pertanyaan masuk, router membaca pertanyaan, riwayat percakapan, profil pengguna, dan hak akses, lalu meneruskan hanya 3–5 tool yang paling relevan ke prompt LLM utama.

## 5. MCP dan prompt caching

Saat sistem tool calling masuk ke produksi, muncul dua kendala teknis: konektor tool yang harus ditulis ulang untuk tiap aplikasi, dan biaya besar akibat mengirim definisi tool panjang pada setiap request.

### Model Context Protocol (MCP)

Tanpa standar bersama, tiap aplikasi LLM harus menulis ulang penghubung untuk setiap layanan luar. **MCP** menyediakan antarmuka standar dengan memisahkan sistem menjadi dua pihak (Literatur, spesifikasi MCP):

1. **MCP server:** membungkus integrasi layanan dan aturan bisnis. Cukup ditulis sekali.
2. **MCP client (host):** berada di aplikasi pengguna (chatbot, IDE, atau agent) dan bisa tersambung ke banyak MCP server sekaligus.

Satu MCP server dapat menyediakan tiga hal: **Tools** (fungsi yang dipanggil model), **Prompts** (pintasan alur kerja), dan **Resources** (data atau dokumen yang dibaca klien).

### Prompt caching dan aturan urutan prompt

**Prompt caching** menyimpan hasil pemrosesan bagian awal prompt yang selalu sama antar request, sehingga server tidak perlu membacanya ulang dari nol. Banyak penyedia API memberi diskon sekitar 10 kali untuk token input yang dibaca dari cache, dengan masa simpan cache (*time-to-live* / TTL) umumnya 5 menit atau 1 jam. Di dokumentasi Anthropic, membaca cache berharga 0,1 kali harga input biasa (Literatur). Pada server sendiri seperti vLLM, mekanisme yang sama bernama *prefix caching* dan mempercepat waktu munculnya token pertama (TTFT).

Karena cache hanya aktif apabila awalan prompt sama persis, susunan prompt harus mengikuti urutan dari paling tetap ke paling dinamis:

1. **Paling depan (selalu tetap):** system prompt dan seluruh definisi tool.
2. **Bagian tengah (jarang berubah):** konteks pengguna seperti profil atau lokasi.
3. **Paling belakang (selalu berubah):** jam/tanggal terbaru dan pertanyaan pengguna.

Contoh hitungan biaya untuk 1.000 request per hari, masing-masing berisi 3.000 token definisi tool + system prompt, 200 token konteks pengguna, dan 100 token pertanyaan, pada harga input $10 per juta token dan cache $1 per juta token (Rumus):

- **Urutan salah (pertanyaan atau jam di depan):** tidak ada awalan yang sama. Semua $3.300 \times 1.000 = 3{,}3$ juta token dibayar penuh, jadi biayanya **$33 per hari**.
- **Urutan benar (definisi tool di depan):** 3,0 juta token dibaca dari cache ($3) dan 0,3 juta token sisanya dibayar penuh ($3). Totalnya hanya **$6 per hari**, hemat sekitar **82%**.

!!! warning "Jebakan umum"
    Menaruh jam atau stempel waktu (*timestamp*) yang berubah tiap detik di baris pertama system prompt langsung merusak cache untuk semua request berikutnya. Taruh semua info yang berubah di bagian belakang prompt.

## 6. Agent, harness, loop ReAct, compaction, dan memori

RAG dan tool calling sejauh ini baru bekerja untuk satu giliran. **Agent** menggabungkan keduanya di dalam sebuah putaran multi-langkah untuk menyelesaikan tugas kompleks. Secara arsitektur, **Agent = Model + Harness**: model mengambil keputusan di setiap langkah, sementara *harness* adalah perangkat lunak pembungkus yang mengatur daftar tool, urutan eksekusi, peringkasan konteks, memori, dan aturan izin.

Mekanisme dasarnya adalah putaran **ReAct** (*Reason + Act*, Yao dkk. 2023). Pada tugas *"Cek jadwal rapat besok lalu kirim ringkasannya"*, agent berjalan sebagai berikut:

1. **Observe:** agent membaca permintaan pengguna (atau hasil tool dari langkah sebelumnya).
2. **Plan:** agent memutuskan langkah pertama, yaitu memanggil tool kalender untuk mengambil daftar rapat besok.
3. **Act:** agent memanggil tool kalender, lalu kembali ke **Observe** untuk membaca jadwal yang dikembalikan.
4. **Ulangi sampai selesai:** pada putaran kedua, agent merencanakan pemanggilan tool kirim pesan berisi ringkasan jadwal, lalu berhenti begitu tugas tuntas.

### Compaction dan memori

Pada tugas panjang, jendela konteks lama-kelamaan penuh. **Compaction** memangkas atau meringkas riwayat percakapan lewat tiga strategi yang sering digabung:

1. **Hapus (*drop*):** membuang output tool lama yang sudah tidak dibutuhkan lagi.
2. **Sliding window:** menyimpan beberapa giliran percakapan terakhir saja.
3. **Ringkas (*summarize*):** merangkum percakapan lama ke poin tetap (progres saat ini, batasan, sisa kerja, dan daftar file), lalu melanjutkan sesi dari ringkasan itu.

Untuk **memori**, isi jendela konteks berperan sebagai memori jangka pendek. Memori jangka panjang lintas sesi dibangun dengan dua cara: menjalankan RAG atas riwayat percakapan lama, atau memberi model *tool memori* khusus untuk mencatat fakta penting agar bisa dimuat lagi di sesi berikutnya.

## 7. Coding agents, sub-agent, dan protokol A2A

Dari seluruh penerapan agent saat ini, **coding agent** adalah yang paling matang karena lingkungan eksekusinya (file, terminal, dan uji unit) memberi umpan balik yang cepat dan objektif. Saat memperbaiki bug, coding agent biasanya mengikuti alur berikut (Literatur, CME295 Lecture 6):

1. **Cari lokasi kode memakai `grep`:** di dalam kode program, nama fungsi dan variabel butuh kecocokan persis, bukan sekadar kemiripan makna seperti RAG klasik. Agent menebak beberapa variasi nama lalu menjalankan `grep` (perintah terminal untuk mencari teks persis di dalam file).
2. **Baca konvensi proyek:** agent membaca `AGENTS.md` (file Markdown berisi aturan proyek dan perintah tes) atau *Skills* (folder berisi resep prompt dan skrip untuk alur kerja berulang).
3. **Ubah kode dan uji dengan auto-approval:** agent mengedit file lalu menjalankan uji unit. Model yang lebih kecil memeriksa apakah perintah terminal aman dijalankan otomatis tanpa terus-menerus meminta izin pengguna.
4. **Ulangi jika tes gagal:** agent membaca pesan galat dari uji unit dan memperbaiki kode sampai lulus.

Banyak pengembang juga memakai **harness minimal (seperti Pi)** agar prompt pembungkus tetap ringkas dan performa antar-model mudah dibandingkan secara adil.

Di luar satu coding agent, ekosistemnya berkembang ke empat arah:

- **Computer use:** agent membaca tangkapan layar lalu mengklik antarmuka langsung, meski saat ini masih lambat dan mahal.
- **Sub-agent dan agent swarm:** mendelegasikan pecahan tugas ke agent lain, dengan catatan tiap sub-agent tetap membayar biaya konteks sendiri.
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
