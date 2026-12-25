# RAG, tool calling, dan AI agents

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 6 (AI Agents), ditambah paper dan dokumentasi teknis yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri.

Model bahasa yang sudah dilatih dan dijalankan di server cepat tetap punya dua batas mendasar: pengetahuannya berhenti di tanggal *cutoff* data latih, dan ia hanya bisa menghasilkan teks tanpa bisa bertindak. Halaman ini membahas bagaimana kedua batas itu ditutup lewat **RAG** (mengambil dokumen relevan), **tool calling** (memanggil fungsi luar), dan **agent** (menjalankan keduanya secara berulang di dalam sebuah *harness*).

| Bagian | Pertanyaan |
|---|---|
| 1. Dua batas LLM | Kenapa kita tidak cukup menjejalkan semua dokumen ke prompt? |
| 2. RAG dua tahap | Bagaimana mencari dokumen relevan dari jutaan potongan teks? |
| 3. Metrik retrieval | Bagaimana mengukur apakah urutan hasil pencarian sudah bagus? |
| 4. Tool calling & router | Bagaimana LLM memanggil fungsi, dan apa yang terjadi saat tool-nya banyak? |
| 5. MCP & prompt caching | Bagaimana tool distandarkan, dan kenapa urutan isi prompt memengaruhi biaya? |
| 6. Agent, ReAct, & memori | Apa beda model dan harness, serta bagaimana konteks panjang diringkas? |
| 7. Coding agents & A2A | Kenapa coding agent memakai `grep`, dan bagaimana agent saling berkomunikasi? |

## 1. Dua batas LLM dan kenapa prompt raksasa tidak cukup

LLM dasar memiliki dua keterbatasan bawaan (Literatur, CME295 L6):

1. **Pengetahuan berhenti di tanggal cutoff:** model tidak tahu peristiwa setelah tanggal akhir data latihnya, dan tidak mengenal dokumen lokal, arsip SOP, atau basis kode privat yang tidak pernah dilihatnya.
2. **Hanya bisa menjawab, tidak bisa bertindak:** jika diminta mengecek cuaca hari ini, menjalankan tes kode, atau membuat tiket, model hanya bisa menuliskan teks balasan.

Cara paling naif untuk batas pertama adalah memasukkan semua dokumen ke dalam prompt. Ada tiga hambatan nyata yang membuat cara ini gagal di praktik:

- **Batas jendela konteks:** meski model modern mendukung hingga sekitar 1 juta token, itu tetap jauh lebih kecil daripada seluruh arsip dokumen atau basis kode besar.
- **Mutu turun di input panjang (*context rot*):** pada uji *needle in a haystack* dan studi *Lost in the Middle* (Liu dkk. 2023), fakta yang terselip di tengah konteks panjang jauh lebih sering terlewat dibanding di awal atau akhir (Literatur).
- **Biaya per token input:** setiap token yang dikirim dihitung dalam tagihan API atau waktu prefill di server sendiri.

Solusinya adalah memasukkan hanya potongan dokumen yang relevan dengan pertanyaan (**RAG**), dan memberi model akses ke fungsi yang bisa dieksekusi (**tool calling**).

## 2. RAG dua tahap: ambil kandidat murah, urutkan ulang dengan teliti

**RAG** (*Retrieval-Augmented Generation*) berjalan dalam tiga langkah: **Retrieve** (cari potongan dokumen relevan), **Augment** (tempelkan ke prompt dengan penanda jelas), lalu **Generate** (model menyusun jawaban dari prompt tersebut). Kualitas RAG paling banyak ditentukan oleh langkah pertama.

### Menyiapkan knowledge base

Dokumen dipecah menjadi potongan (*chunk*) sebelum diindeks. Ada tiga pengaturan utama (Literatur, CME295 L6):

- **Ukuran embedding:** biasanya ribuan dimensi untuk menangkap nuansa makna dokumen.
- **Ukuran chunk:** biasanya ratusan token (misalnya 300–500 token). Chunk terlalu besar membuat prompt kembali penuh dan mengaburkan topik.
- **Overlap antar-chunk:** sekitar 10%, agar kalimat yang terpotong di batas chunk tidak kehilangan konteksnya.

### Tahap 1: mencari kandidat (kejar recall)

Tahap 1 menyaring ribuan sampai jutaan chunk menjadi sekitar 100 kandidat secara cepat dan murah:

- **Bi-encoder (pencarian makna):** query dan setiap chunk diubah menjadi vektor secara terpisah memakai model encoder (seperti BERT). Karena vektor chunk bisa dihitung di muka dan disimpan di *vector database*, pencarian saat runtime hanya perlu meng-encode query lalu mencari tetangga terdekat (*approximate nearest neighbor*).
- **BM25 (pencarian kata kunci persis):** embedding sering meleset pada nama unik, kode peralatan, atau nomor dokumen karena mengutamakan kemiripan makna. BM25 mencocokkan kata persis secara leksikal.
- **Hybrid search + RRF:** menggabungkan daftar peringkat bi-encoder dan BM25 biasanya mengalahkan masing-masing metode sendiri. Cara gabung yang populer adalah **Reciprocal Rank Fusion (RRF)** (Literatur, Cormack dkk. 2009):

$$\text{skor}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{peringkat}_r(d)}$$

dengan nilai bawaan lazim $k = 60$.

Tiga trik tambahan yang sering menaikkan mutu Tahap 1:

1. **HyDE (*Hypothetical Document Embeddings*):** LLM menulis jawaban rekaan pendek dari pertanyaan, lalu vektor jawaban rekaan itulah yang dibandingkan ke chunk dokumen karena gaya kalimatnya lebih serasi (Literatur, Gao dkk. 2022).
2. **Query rewriting:** memecah pertanyaan majemuk menjadi beberapa sub-pertanyaan sebelum dicari.
3. **Contextual Retrieval:** LLM menambahkan 1–2 kalimat konteks untuk tiap chunk berdasarkan dokumen utuhnya sebelum diindeks (dokumen utuh ditaruh di awal prompt agar hemat lewat prompt caching). Pada pengujian Anthropic (2024), kegagalan pencarian top-20 turun 35% (dari 5,7% ke 3,7%) dengan konteks pada embedding, turun 49% (ke 2,9%) bila digabung BM25, dan turun 67% jika ditambah re-ranker (Literatur).

### Tahap 2: re-ranking dengan cross-encoder (kejar presisi)

Untuk sekitar 100 kandidat hasil Tahap 1, sistem menjalankan **cross-encoder**: query dan satu chunk digabung menjadi satu masukan dengan self-attention dua arah, lalu menghasilkan skor relevansi 0–1. Karena setiap kata di query langsung "melihat" setiap kata di chunk, cross-encoder mampu membedakan detail seperti *"syal merah dan kaus kaki biru"* vs *"syal biru dan kaus kaki merah"* yang sering tertukar di bi-encoder. Harganya, skor tidak bisa dihitung di muka karena bergantung pada pasangan query dan chunk.

```mermaid
flowchart LR
  Q[Query pengguna] --> B[Bi-encoder]
  Q --> M[BM25]
  B --> RRF[Hybrid RRF<br>~100 kandidat]
  M --> RRF
  RRF --> CE[Cross-encoder<br>re-ranker]
  CE --> P[Top-K chunk<br>ke prompt LLM]
```

## 3. Mengukur mutu retrieval

Sebelum memilih model embedding atau menambah re-ranker, siapkan dataset evaluasi berisi pertanyaan nyata beserta label chunk yang benar. Ada empat metrik utama pada $K$ hasil teratas (Literatur, CME295 L6):

- **RR (*Reciprocal Rank*):** $1 / \text{peringkat dokumen relevan pertama}$.
- **Recall@K:** proporsi dokumen relevan yang berhasil masuk $K$ teratas.
- **Precision@K:** proporsi dokumen di $K$ teratas yang benar-benar relevan.
- **NDCG@K (*Normalized Discounted Cumulative Gain*):** memberi bobot lebih besar untuk dokumen relevan di peringkat atas, lalu dinormalisasi terhadap urutan ideal (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

### Contoh hitungan: dua urutan untuk pertanyaan yang sama

Misalkan ada 3 chunk relevan di knowledge base dan kita evaluasi pada $K = 5$ (Rumus):

- **Urutan ideal (IDCG@5):** 3 relevan di peringkat 1, 2, 3 memberi $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0{,}631 + 0{,}5 = 2{,}131$.
- **Urutan A (relevan di peringkat 1 dan 3):** $\text{DCG@5} = 1 + 0{,}5 = 1{,}500$, sehingga $\text{NDCG@5} = 1{,}500 / 2{,}131 \approx 0{,}70$ dan $\text{RR} = 1{,}0$.
- **Urutan B (relevan di peringkat 2 dan 3):** $\text{DCG@5} = 0{,}631 + 0{,}5 = 1{,}131$, sehingga $\text{NDCG@5} = 1{,}131 / 2{,}131 \approx 0{,}53$ dan $\text{RR} = 0{,}5$.

| Urutan | Peringkat relevan | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Urutan A | 1 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 1,00 | 0,70 |
| Urutan B | 2 dan 3 | 0,67 (2/3) | 0,40 (2/5) | 0,50 | 0,53 |

`Recall@5` dan `Precision@5` tidak membedakan kedua urutan, padahal Urutan A menaruh dokumen relevan paling atas. Di sinilah **NDCG@K** dan **RR** dibutuhkan.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, konflik tool, dan router

Untuk pertanyaan yang butuh data waktu nyata atau aksi nyata, model diberi daftar fungsi (*tools*). Proses **tool calling** berjalan dalam tiga tahap:

1. **LLM memilih fungsi dan argumen:** dari daftar definisi API, model mengeluarkan nama fungsi beserta argumen JSON.
2. **Backend menjalankan fungsi:** kode di luar LLM mengeksekusi fungsi tersebut dan mengembalikan hasil terstruktur.
3. **LLM menyusun jawaban:** model membaca hasil fungsi lalu merangkumnya untuk pengguna.

Tiga jenis tool yang paling umum adalah pengambilan informasi waktu nyata (pencarian web, database), perhitungan atau eksekusi kode (karena prediksi token tidak andal untuk aritmetika), dan aksi (mengirim pesan, memperbarui status).

### Menulis dan melatih deskripsi tool

Model hanya melihat nama fungsi, docstring, dan skema parameter (sebaiknya terstruktur dengan enum atau tipe ketat), bukan isi kode di dalamnya. Model modern sudah memiliki kemampuan umum memanggil tool sejak training, sehingga tool baru cukup dijelaskan lewat prompt. Cara paling efektif memperbaiki deskripsi tool adalah siklus **expected vs actual**: kumpulkan query nyata beserta pemanggilan tool yang diharapkan (`expected`), jalankan sistem untuk mencatat hasil nyata (`actual`), lalu perbaiki deskripsi tool pada kasus yang meleset.

### Konflik tool dan router

Semakin banyak tool dimasukkan ke prompt, muncul dua masalah: **konflik antar-tool** (konflik ringan ketika dua tool sama-sama benar, atau konflik merugikan ketika salah pilih tool membuat jawaban keliru) dan **context rot** (akurasi memanggil tool turun saat konteks penuh). Solusinya adalah memakai **router** ringan di depan LLM utama untuk memilih sebagian kecil tool yang relevan berdasarkan riwayat percakapan, profil pengguna, dan pengaturan izin.

## 5. MCP dan prompt caching

### Model Context Protocol (MCP)

Tanpa standar bersama, setiap aplikasi LLM harus menulis ulang konektor untuk setiap layanan. **MCP** memisahkan dua pihak (Literatur, spesifikasi MCP):

- **MCP server:** membungkus integrasi sistem dan logika bisnis, ditulis sekali.
- **MCP client (host):** berada di aplikasi pengguna (chatbot, IDE, atau agent) dan bisa terhubung ke banyak MCP server.

Sebuah MCP server dapat menyediakan tiga jenis kemampuan: **Tools** (fungsi yang dipanggil model), **Prompts** (pintasan alur kerja), dan **Resources** (data atau dokumen yang dibaca klien).

### Prompt caching dan aturan urutan prompt

Banyak penyedia API memberi diskon sekitar 10 kali untuk token input yang dibaca dari cache, dengan masa hidup (*TTL*) umumnya 5 menit atau 1 jam. Di dokumentasi Anthropic, membaca cache berharga 0,1 kali harga input penuh (Literatur). Pada server sendiri seperti vLLM, manfaat yang sama muncul lewat *prefix caching* yang memangkas waktu prefill (TTFT).

Syarat utamanya: **cache hanya cocok untuk awalan (*prefix*) yang sama persis**. Karena itu, bagian yang tetap (system prompt dan definisi tool) wajib diletakkan paling depan, diikuti konteks pengguna yang berubah (jam, tanggal, lokasi), baru pertanyaan pengguna di paling belakang.

Contoh hitungan biaya untuk 1.000 request per hari dengan 3.000 token definisi tool + system prompt, 200 token konteks pengguna, dan 100 token pertanyaan, pada harga input $10 per juta token dan cache $1 per juta token (Rumus):

- **Urutan salah (pertanyaan atau jam di depan):** tidak ada awalan yang sama, sehingga seluruh $3.300 \times 1.000 = 3{,}3$ juta token dibayar penuh = **$33 per hari**.
- **Urutan benar (definisi tool di depan):** 3,0 juta token terbaca dari cache ($3) dan 0,3 juta token sisanya dibayar penuh ($3), total sekitar **$6 per hari** (hemat sekitar **82%**).

!!! warning "Jebakan umum"
    Menaruh stempel waktu (*timestamp*) yang berubah setiap detik di baris pertama system prompt langsung membatalkan prompt cache untuk seluruh request berikutnya. Pindahkan informasi dinamis ke bagian belakang prompt.

## 6. Agent, harness, loop ReAct, compaction, dan memori

**Agent = Model + Harness.** Jika model adalah mesinnya, *harness* adalah seluruh badan mobil yang mengelilinginya: daftar tool, urutan eksekusi, strategi *compaction*, memori, dan aturan izin.

Inti kerja agent adalah loop **ReAct** (*Reason + Act*, Yao dkk. 2023):

1. **Observe:** baca keadaan saat ini atau hasil tool sebelumnya.
2. **Plan:** putuskan langkah berikutnya.
3. **Act:** panggil tool atau jalankan aksi, lalu kembali ke *Observe* sampai tugas selesai.

### Compaction dan memori

Pada tugas panjang, jendela konteks akhirnya penuh. Tiga strategi **compaction** yang biasa digabung:

- **Hapus (*drop*):** buang output tool lama yang sudah tidak dipakai.
- **Sliding window:** simpan hanya beberapa giliran percakapan terbaru.
- **Ringkas (*summarize*):** rangkum percakapan lama ke kategori tetap (progres saat ini, batasan, sisa kerja, dan referensi file) lalu lanjutkan sesi dari ringkasan tersebut.

Untuk **memori**, isi context window berfungsi sebagai memori jangka pendek. Memori jangka panjang lintas sesi umumnya dibangun lewat dua cara: menjalankan RAG atas riwayat percakapan lama, atau menyediakan *tool memori* khusus yang menyimpan fakta penting agar dimuat di sesi berikutnya.

## 7. Coding agents, sub-agent, dan protokol A2A

**Coding agent** adalah bentuk agent paling matang saat ini karena terhubung langsung ke lingkungan eksekusi nyata (file, shell, dan uji unit). Beberapa pola desain utamanya (Literatur, CME295 L6):

- **Memakai `grep`, bukan RAG klasik:** untuk kode program, nama fungsi dan simbol membutuhkan pencocokan persis; agent menebak beberapa variasi nama lalu menjalankan `grep`.
- **Auto-approval:** model yang lebih ringan menilai apakah aksi shell atau baca file aman dijalankan otomatis tanpa mengganggu pengguna di setiap langkah.
- **`AGENTS.md` dan Skills:** `AGENTS.md` adalah file Markdown terbuka berisi konvensi proyek dan perintah uji yang dibaca di setiap sesi; *Skills* adalah folder berisi resep prompt dan skrip untuk alur kerja berulang.
- **Harness minimal (seperti Pi):** menjaga prompt pembungkus tetap ramping agar performa model mudah dibandingkan secara adil.

Di luar satu coding agent, ekosistem berkembang ke **computer use** (membaca tangkapan layar lalu mengklik, saat ini masih lambat dan mahal), **sub-agent** (mendelegasikan sub-tugas, tetapi tiap sub-agent membawa biaya konteks sendiri), dan **agent swarm**. Pengukuran METR (2025) mencatat bahwa durasi tugas yang mampu diselesaikan agent berlipat dua sekitar setiap 7 bulan sejak 2019 (Literatur). Untuk komunikasi antar-agent lintas sistem, protokol **A2A** (*Agent2Agent*, Linux Foundation 2025) menyediakan *agent card* yang menjelaskan kemampuan dan cara memanggil sebuah agent, melengkapi peran MCP untuk tool.

## Ringkasan

| Masalah | Teknik | Manfaat utama |
|---|---|---|
| fakta lewat tanggal cutoff | RAG dua tahap (Hybrid + Cross-encoder) | menyuntikkan dokumen relevan tanpa memenuhi prompt |
| mengukur mutu pencarian | NDCG@K dan RR | menghargai dokumen relevan yang muncul di peringkat atas |
| model tidak bisa bertindak | Tool calling + Router | menjalankan fungsi luar sambil menjaga konteks tetap ramping |
| integrasi tool berulang | MCP | server ditulis sekali, dipakai banyak aplikasi host |
| biaya input tinggi | Prompt caching (prefix tetap di depan) | membaca cache ~10 kali lebih murah dan memangkas TTFT |
| tugas butuh banyak langkah | Loop ReAct + Compaction + Memori | agent merencanakan, mengeksekusi, dan bertahan di tugas panjang |
| navigasi basis kode | `grep`, `AGENTS.md`, Skills | pencarian simbol presisi dan aturan proyek konsisten |

## Soal latihan

??? question "1. Sebutkan tiga alasan kenapa kita tidak cukup memasukkan seluruh dokumen ke dalam prompt."
    Batas ukuran jendela konteks, penurunan mutu pada input panjang (*context rot* / *Lost in the Middle*), dan biaya (atau waktu prefill) per token input.

??? question "2. Kenapa RAG tahap 1 memakai bi-encoder sedangkan tahap 2 memakai cross-encoder, bukan sebaliknya?"
    Bi-encoder menghitung vektor chunk di muka sehingga cepat menyaring jutaan chunk menjadi ~100 kandidat. Cross-encoder lebih teliti karena query dan chunk dilihat bersama oleh attention dua arah, tetapi tidak bisa dihitung di muka sehingga hanya layak untuk jumlah kandidat kecil.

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
