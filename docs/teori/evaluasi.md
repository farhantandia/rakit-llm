# Evaluasi LLM dan agent

!!! info "Sumber"
    Disusun dari catatan belajar penulis atas kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 7 (evaluasi LLM), ditambah paper yang dirujuk (daftar di [Referensi](#referensi)). Teks ditulis ulang dengan kata-kata sendiri, dan diagramnya dibuat sendiri.

Di [Modul 0](../lab/modul0.md) sampai [Modul 7](../lab/modul7.md), semua keputusan arsitektur dan pelatihan diukur memakai `val_loss` dan *bits-per-byte* (`bpb`) pada data validasi IDWiki. Pada Modul 7, resep modern (`10.979.328` parameter) mencapai `val_loss = 2,8546` dan `bpb = 1,2423` (Terukur), lebih rendah daripada resep GPT-2 (`12.256.512` parameter) dengan `val_loss = 2,9932` dan `bpb = 1,3027` (Terukur).

Angka `val_loss` sangat membantu untuk mengukur seberapa baik model memampatkan teks saat *pretraining*. Masalahnya, `val_loss` berhenti berguna begitu model masuk ke tahap pemakaian nyata. Setelah *fine-tuning* dan *alignment*, apakah jawaban model benar-benar membantu dan aman? Setelah kuantisasi atau optimasi *serving*, apakah kualitas jawaban ikut turun? Dan begitu model dihubungkan ke RAG, *tool calling*, dan *agent loop*, apakah agen benar-benar menyelesaikan tugas tanpa boros token atau salah memanggil fungsi?

Halaman ini memetakan lima lapisan evaluasi LLM modern, dari penilaian manusia sampai cara membaca *benchmark* publik tanpa terjebak optimasi angka semata.

!!! note "Mini-Lab pendamping"
    Halaman ini membahas teori dan contoh hitungannya. Praktik evaluasi lengkapnya (menghitung Cohen's kappa, ROUGE/BLEU/`pass@k`, uji bias *LLM-as-a-Judge*, evaluasi mini-agent lokal, serta plot *Pareto frontier* dari checkpoint Modul 7) tersedia di [Modul 8 · Evaluasi LLM dan agent](../lab/modul8.md).

| Bagian | Pertanyaan |
|---|---|
| 1. Penilaian manusia & Cohen's kappa | Kapan label manusia cukup konsisten untuk dipercaya? |
| 2. Metrik berbasis aturan | Bagaimana mengevaluasi kode (`pass@k`) dan teks referensi (BLEU, ROUGE, METEOR) secara otomatis? |
| 3. LLM-as-a-Judge | Bagaimana melatih prompt penilai otomatis dan menahan tiga bias utamanya? |
| 4. Evaluasi agent | Kenapa hasil akhir saja tidak cukup tanpa mengukur lintasan, alat, dan biaya? |
| 5. Benchmark publik & Pareto frontier | Bagaimana menghindari kontaminasi data, *benchmaxxing*, dan memilih model yang seimbang? |

## 1. Penilaian manusia dan kesepakatan antar-penilai

Evaluasi LLM berbeda jauh dari evaluasi model klasifikasi tradisional. Untuk satu perintah (*prompt*) terbuka seperti meringkas laporan atau menulis penjelasan teknis, ada banyak jawaban yang sama-sama benar dengan gaya, panjang, dan struktur berbeda. Karena tidak ada satu jawaban tunggal, penilaian manusia tetap menjadi acuan emas (*gold standard*) untuk tugas teks bebas (Literatur).

Dalam praktiknya, penilaian manusia biasanya mengambil satu dari dua bentuk:

1. **Skala absolut (Likert 1–5):** penilai memberi skor pada satu jawaban berdasarkan rubrik tertulis, misalnya kejelasan, ketepatan fakta, dan kelengkapan.
2. **Perbandingan berpasangan (*pairwise preference*):** penilai melihat dua jawaban (A dan B) untuk perintah yang sama, lalu memilih mana yang lebih baik (atau seri). Cara ini umumnya lebih konsisten karena manusia lebih mudah membandingkan dua hal secara relatif daripada menjaga standar skor absolut di ratusan soal.

Tantangan utamanya mencakup biaya, kecepatan, dan subjektivitas. Dua penilai manusia bisa memberi label berbeda pada jawaban yang sama. Sebelum memakai dataset berlabel manusia untuk mengambil keputusan atau melatih penilai otomatis, kita wajib mengukur **kesepakatan antar-penilai** (*inter-rater agreement*).

### Kenapa persentase kesepakatan mentah bisa menipu

Persentase kesepakatan mentah (*raw agreement*, $p_o$) sering terlihat tinggi padahal penilainya tidak benar-benar sepakat. Bayangkan kumpulan jawaban di mana 90% memang sudah bagus. Dua penilai yang menebak secara acak dengan kecenderungan 90% memberi label "Baik" pun akan setuju secara kebetulan pada $0,9 \times 0,9 + 0,1 \times 0,1 = 82\%$ kasus (Rumus).

**Cohen's kappa** ($\kappa$) memperbaiki kelemahan ini dengan mengurangkan peluang kesepakatan kebetulan (*chance agreement*, $p_e$) dari kesepakatan yang teramati (Rumus, Cohen 1960):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Keterangan:

- $p_o$: proporsi sampel di mana Penilai A dan Penilai B memberi label sama.
- $p_e$: proporsi kesepakatan yang diharapkan muncul secara kebetulan berdasarkan total marjinal masing-masing penilai.

Nilai $\kappa = 1$ berarti kesepakatan sempurna, $\kappa = 0$ berarti kesepakatan tidak lebih baik dari tebakan acak sesuai proporsi masing-masing penilai, dan $\kappa < 0$ berarti kedua penilai justru lebih sering bertolak belakang daripada kebetulan.

### Contoh hitungan: tabel kontingensi 2×2

Misalkan dua penilai mengevaluasi $N = 50$ jawaban model berbahasa Indonesia dengan label biner **Baik** atau **Buruk**:

| Penilai A \ Penilai B | Baik | Buruk | Total A |
|---|---:|---:|---:|
| **Baik** | 28 | 4 | 32 |
| **Buruk** | 6 | 12 | 18 |
| **Total B** | 34 | 16 | **50** |

Langkah perhitungannya (Rumus):

1. **Kesepakatan teramati ($p_o$):** kedua penilai sepakat pada 28 kasus "Baik" dan 12 kasus "Buruk":
   $$p_o = \frac{28 + 12}{50} = \frac{40}{50} = 0,8000$$
2. **Kesepakatan kebetulan ($p_e$):** Penilai A memberi label "Baik" sebanyak 32/50 = 0,64 dan Penilai B sebanyak 34/50 = 0,68. Untuk "Buruk", proporsinya 18/50 = 0,36 dan 16/50 = 0,32:
   $$p_e = (0,64 \times 0,68) + (0,36 \times 0,32) = 0,4352 + 0,1152 = 0,5504$$
3. **Nilai Cohen's kappa ($\kappa$):**
   $$\kappa = \frac{0,8000 - 0,5504}{1 - 0,5504} = \frac{0,2496}{0,4496} \approx 0,5552$$

Walaupun kedua penilai terlihat sepakat pada 80% sampel ($p_o = 0,8000$), setelah dikoreksi faktor kebetulan, nilai $\kappa = 0,5552$ baru masuk kategori **sedang**. Acuan interpretasi yang paling sering dirujuk berasal dari Landis dan Koch (1977) (Literatur):

| Rentang $\kappa$ | Interpretasi kesepakatan |
|---|---|
| $< 0,00$ | Lebih buruk dari tebakan acak |
| $0,00 - 0,20$ | Sangat lemah (*slight*) |
| $0,21 - 0,40$ | Cukup (*fair*) |
| $0,41 - 0,60$ | Sedang (*moderate*) |
| $0,61 - 0,80$ | Kuat (*substantial*) |
| $0,81 - 1,00$ | Hampir sempurna (*almost perfect*) |

!!! warning "Jebakan umum"
    Jangan melatih *LLM-as-a-Judge* atau menarik kesimpulan eksperimen dari data berlabel manusia jika $\kappa < 0,60$. Nilai $\kappa$ rendah hampir selalu menandakan rubrik penilaian masih kabur. Perjelas kriteria rubrik dan tambahkan contoh kasus batas (*edge cases*) sebelum memperbesar jumlah sampel yang dilabeli.

## 2. Metrik berbasis aturan dan otomatis

Ketika suatu tugas memiliki kebenaran objektif, misalnya kode yang bisa dijalankan, soal matematika dengan hasil akhir pasti, atau terjemahan yang punya referensi baku, metrik berbasis aturan jauh lebih cepat, murah, dan deterministik daripada penilai manusia.

### a. `pass@k` untuk evaluasi berbasis eksekusi

Pada generasi kode atau pemecahan soal penalaran, model biasanya dipakai dengan *sampling* (*temperature* $> 0$) untuk menghasilkan beberapa kandidat solusi. Metrik `pass@k` mengukur peluang bahwa **setidaknya 1** dari $k$ kandidat solusi lolos seluruh uji unit (*unit test*).

Jika kita hanya membangkitkan tepat $k$ sampel per soal lalu memeriksa apakah ada yang lolos, estimasinya punya varians sangat tinggi. Cara yang jauh lebih stabil adalah membangkitkan $n \ge k$ sampel per soal, menghitung berapa sampel yang lolos uji ($c$), lalu memakai **estimator tak-bias** (*unbiased estimator*) dari paper Codex (Rumus, Chen dkk. 2021):

$$\text{pass@}k = \mathbb{E}_{\text{soal}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]$$

Intuisinya langsung terbaca dari pecahan tersebut: $\frac{\binom{n-c}{k}}{\binom{n}{k}}$ adalah peluang mengambil $k$ sampel yang **semuanya gagal** dari total $n$ sampel (karena ada $n - c$ sampel gagal). Maka $1$ dikurangi peluang gagal semua adalah peluang minimal 1 sampel berhasil. Jika $n - c < k$, tidak mungkin semua $k$ sampel gagal, sehingga $\binom{n-c}{k} = 0$ dan $\text{pass@}k = 1$.

### Contoh hitungan: `pass@k` untuk $n = 10, c = 3$

Misalkan untuk 1 soal pemrograman, model menghasilkan $n = 10$ kandidat dan $c = 3$ di antaranya lolos semua uji unit (artinya $n - c = 7$ kandidat gagal) (Rumus):

- **`pass@1`:**
  $$1 - \frac{\binom{7}{1}}{\binom{10}{1}} = 1 - \frac{7}{10} = 0,3000 \text{ (30,0\%)}$$
- **`pass@3`:**
  $$1 - \frac{\binom{7}{3}}{\binom{10}{3}} = 1 - \frac{35}{120} = 1 - 0,2917 = 0,7083 \text{ (70,8\%)}$$
- **`pass@5`:**
  $$1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} = 1 - 0,0833 = 0,9167 \text{ (91,7\%)}$$

Peluang berhasil melonjak dari 30,0% menjadi 91,7% begitu sistem diizinkan mencoba 5 kandidat dan menyaringnya dengan uji unit. Di lapangan, `pass@1` mencerminkan keandalan model dalam sekali jalan, sedangkan `pass@k` dengan $k$ lebih besar menunjukkan seberapa banyak potensi solusi yang bisa digali ketika model dipasangkan dengan verifikator atau *test-time compute*.

### b. Metrik tumpang-tindih teks: BLEU, ROUGE, dan METEOR

Untuk terjemahan mesin dan ringkasan, literatur NLP klasik banyak memakai metrik kecocokan *n-gram* terhadap teks referensi (Literatur):

| Metrik | Fokus utama | Rumus inti | Kelebihan | Kekurangan |
|---|---|---|---|---|
| **BLEU** (Papineni dkk., 2002) | **Presisi** *n-gram* + *brevity penalty* (BP) | $\text{BP} \cdot \exp\left(\sum w_n \log p_n\right)$ | Cepat, standar historis terjemahan mesin | Buta terhadap sinonim dan parafrase; tidak mengukur *recall* |
| **ROUGE** (Lin, 2004) | **Recall** *n-gram* (ROUGE-1/2) & *Longest Common Subsequence* (ROUGE-L) | $\text{ROUGE-N} = \frac{\text{overlap } n\text{-gram}}{\text{total } n\text{-gram referensi}}$ (sering dilaporkan sebagai F1) | Cocok untuk mengecek cakupan poin pada ringkasan | Mudah naik karena salin-tempel; mengabaikan kebenaran fakta |
| **METEOR** (Banerjee & Lavie, 2005) | Rata-rata harmonik presisi & *recall* berbobot ($R$ berbobot $9\times$) + sinonim/stemming + penalti fragmentasi | $F_{\text{mean}} = \frac{10PR}{R + 9P}$, $\text{METEOR} = F_{\text{mean}}(1 - \text{Pen})$ | Korelasi lebih baik dengan manusia dibanding BLEU; peka terhadap sinonim dan urutan frasa | Butuh kamus sinonim atau stemmer per bahasa; tetap lemah untuk penalaran bebas |

### Contoh hitungan: BLEU-1, ROUGE-1, dan METEOR

Ambil pasangan kalimat pendek dengan 6 kata pada referensi dan 5 kata pada kandidat:

- **Referensi** ($L_r = 6$ kata): `"pembangkit listrik tenaga uap memakai batubara"`
- **Kandidat** ($L_c = 5$ kata): `"pembangkit listrik tenaga uap bersih"`

Unigram yang cocok ada $m = 4$ kata (`pembangkit`, `listrik`, `tenaga`, `uap`). Keempat kata itu berurutan rapi tanpa terputus, sehingga membentuk 1 potongan urutan (*chunk* $= 1$).

Perhitungannya langkah demi langkah (Rumus):

1. **Presisi dan Recall unigram:**
   $$P = \frac{4}{5} = 0,8000, \qquad R = \frac{4}{6} = 0,6667$$
2. **ROUGE-1 F1:**
   $$\text{ROUGE-1 F1} = \frac{2 \cdot P \cdot R}{P + R} = \frac{2 \times 0,8000 \times 0,6667}{0,8000 + 0,6667} = 0,7273$$
3. **BLEU-1 dengan *Brevity Penalty*** karena kandidat lebih pendek dari referensi ($L_c < L_r$):
   $$\text{BP} = \exp\left(1 - \frac{L_r}{L_c}\right) = \exp\left(1 - \frac{6}{5}\right) = \exp(-0,2) = 0,8187$$
   $$\text{BLEU-1} = \text{BP} \times P = 0,8187 \times 0,8000 = 0,6550$$
4. **METEOR** (tanpa kamus sinonim tambahan, penalti fragmentasi $\text{Pen} = 0,5 \times (\text{chunk}/m)^3$):
   $$F_{\text{mean}} = \frac{10 \times 0,8000 \times 0,6667}{0,6667 + 9 \times 0,8000} = \frac{5,3333}{7,8667} = 0,6780$$
   $$\text{Pen} = 0,5 \times \left(\frac{1}{4}\right)^3 = 0,5 \times \frac{1}{64} = 0,0078$$
   $$\text{METEOR} = 0,6780 \times (1 - 0,0078) = 0,6727$$

!!! warning "Jebakan umum"
    Kandidat `"pembangkit listrik tenaga uap bersih"` mendapat ROUGE-1 F1 sebesar `0,7273`, padahal isinya meleset dari fakta di referensi. Lebih parah lagi, jika kandidat diganti menjadi `"pembangkit listrik tenaga uap tidak memakai batubara"`, skor tumpang-tindih katanya justru melonjak meski maknanya berbalik total. Untuk pengecekan fakta atau jawaban terbuka, jangan pernah mengandalkan BLEU atau ROUGE sendirian.

## 3. LLM-as-a-Judge

Banyak tugas nyata berada di tengah: terlalu bebas untuk BLEU/ROUGE, tetapi terlalu mahal atau terlalu lambat jika harus dinilai manusia setiap kali kita mengubah prompt atau *checkpoint*. Praktik yang kini menjadi standar industri adalah memakai LLM yang lebih kuat sebagai penilai otomatis, dikenal sebagai **LLM-as-a-Judge** (Literatur, Zheng dkk. 2023).

### a. Mode penilaian: Pointwise vs Pairwise

Ada dua pola utama dalam merancang *judge*:

- **Pointwise (penilaian tunggal):** *judge* melihat 1 prompt dan 1 jawaban, lalu memberi skor absolut (misalnya skala 1–5 atau biner Lulus/Gagal) sesuai rubrik. Biayanya tumbuh linier $O(M)$ terhadap jumlah model $M$. Kelemahannya, skor absolut sering tidak stabil lintas soal: skor 4 di pertanyaan sulit belum tentu bermakna sama dengan skor 4 di pertanyaan mudah.
- **Pairwise (perbandingan berpasangan):** *judge* menerima 1 prompt bersama 2 jawaban (A dan B), lalu menentukan pemenang (A, B, atau Seri). Penilaian relatif ini biasanya lebih stabil dan lebih selaras dengan preferensi manusia, terutama ketika selisih kualitas kedua model tipis. Jika jawaban acuan tersedia, baik *pointwise* maupun *pairwise* dapat dijalankan secara *reference-guided* agar *judge* tidak mudah tertipu halusinasi fakta.

### b. Prompt hillclimbing dan structured outputs

Penilai otomatis yang andal jarang jadi dalam sekali tulis prompt. Alur kerja yang direkomendasikan di CME295 Lecture 7 adalah **prompt hillclimbing** berbasis data validasi manusia:

```mermaid
flowchart LR
    A["1. Siapkan 50-100 contoh\nlabel manusia (kappa tinggi)"] --> B["2. Tulis rubrik awal +\nminta alasan (CoT)"]
    B --> C["3. Ukur kesepakatan\njudge vs manusia (kappa)"]
    C --> D{"4. Analisis kasus\ntidak cocok"}
    D -- "Perbaiki rubrik /\ntambah few-shot" --> B
    D -- "kappa stabil" --> E["5. Uji akhir di\nheld-out test set"]
```

Langkah-langkahnya:

1. Siapkan himpunan validasi kecil berlabel manusia (sekitar 50–100 contoh dengan kesepakatan antar-penilai $\kappa$ tinggi).
2. Tulis rubrik penilaian yang tegas, lalu minta *judge* menuliskan alasan singkat terlebih dahulu (*chain-of-thought*) sebelum mengeluarkan skor akhir.
3. Ukur kesepakatan antara keputusan *judge* dan label manusia memakai Cohen's kappa atau korelasi peringkat.
4. Periksa contoh yang masih meleset, perbaiki definisi rubrik atau tambahkan contoh *few-shot*, lalu ulangi sampai $\kappa$ tidak naik lagi.
5. Jalankan evaluasi akhir pada *held-out test set* yang belum pernah disentuh selama penyetelan prompt agar rubrik tidak *overfit* ke contoh validasi.

Agar keluaran *judge* bisa langsung diolah skrip evaluasi tanpa rusak oleh perubahan kalimat, paksakan **structured outputs** memakai skema JSON ketat (*constrained decoding* atau *JSON schema*). Contoh skema minimal:

```json
{
  "alasan": "Jawaban B langsung menjawab inti pertanyaan tanpa mengulang kalimat.",
  "skor_a": 3,
  "skor_b": 4,
  "pemenang": "B"
}
```

### c. Tiga bias sistematis dan cara mitigasinya

Penelitian Zheng dkk. (2023) dan materi CME295 L7 menyoroti tiga bias sistematis pada *LLM-as-a-Judge* yang bisa memutarbalikkan hasil eksperimen jika dibiarkan (Literatur):

| Jenis bias | Gejala di lapangan | Mitigasi konkret |
|---|---|---|
| **Position bias** | *Judge* condong memilih jawaban di posisi pertama (atau posisi tertentu) meski kualitasnya kalah. | **Position swapping:** jalankan setiap pasangan 2 kali dengan urutan `(A, B)` dan `(B, A)`. Catat menang hanya jika pilihan konsisten di kedua urutan; jika berbalik, catat sebagai **Seri** dan laporkan *flip rate*. |
| **Verbosity bias** | *Judge* memberi skor lebih tinggi pada jawaban yang lebih panjang, berpoin-poin rapi, atau terdengar yakin walaupun isinya bertele-tele atau keliru. | Tulis aturan eksplisit di rubrik untuk menghukum pengulangan dan basa-basi; gunakan evaluasi terkontrol panjang (*length-controlled*) atau bandingkan jawaban dengan batas panjang setara. |
| **Self-enhancement bias** | *Judge* lebih menyukai teks yang dihasilkan oleh dirinya sendiri atau keluarga model yang sama karena kecocokan gaya dan distribusi token. | Pakai model *judge* dari **keluarga berbeda** dengan model yang diuji, samarkan identitas model (*blind evaluation*), atau gunakan panel beberapa *judge* (*LLM jury*) lalu ambil suara mayoritas. |

### Contoh hitungan: mengukur *position bias* dengan *swapping*

Misalkan kita membandingkan Model A dan Model B pada 20 pasangan pertanyaan:

- Pada urutan `(A, B)`, *judge* memilih A sebanyak 14 kali dan B sebanyak 6 kali.
- Saat urutan dibalik menjadi `(B, A)`, *judge* memilih A hanya 8 kali dan B sebanyak 12 kali.
- Setelah dicek per pasangan, ternyata ada 6 pasangan yang pemenangnya **berbalik** hanya karena posisinya ditukar.

Maka **flip rate** $= 6 / 20 = 30\%$ (Rumus). Tanpa *position swapping*, kita akan keliru menyimpulkan Model A unggul telak (70% vs 30%). Setelah kasus yang tidak konsisten dicatat sebagai Seri, hasil nyatanya jauh lebih tipis: 8 menang A, 6 menang B, dan 6 Seri.

!!! warning "Jebakan umum"
    Jangan memakai model yang sama untuk membangkitkan jawaban sekaligus menilai eksperimen *fine-tuning* pada model tersebut. Tanpa kontrol terhadap *self-enhancement bias*, kenaikan skor *judge* sering kali hanya mencerminkan kesamaan gaya tulis, bukan kenaikan mutu jawaban yang sebenarnya.

<div class="viz" data-viz="eval-bias"></div>

## 4. Evaluasi agent

Pada sistem *agent* (misalnya gabungan RAG, *tool calling*, dan *agent loop*), LLM tidak berhenti di satu giliran teks. Agen membaca tujuan, merencanakan langkah, memanggil alat (*tool*), membaca keluaran alat, memperbaiki galat bila perlu, lalu menyusun jawaban akhir. Evaluasi satu giliran (*single-turn*) tidak mampu menangkap kegagalan yang terjadi di tengah rantai langkah ini.

Karena itu, evaluasi agen memisahkan dua sudut pandang yang saling melengkapi:

1. **Outcome-based evaluation (evaluasi hasil akhir):** memeriksa keadaan nyata pada lingkungan setelah agen selesai bekerja. Pada agen pemrograman seperti SWE-bench, yang dinilai bukan seberapa meyakinkan penjelasan teksnya, melainkan apakah *patch* kode yang dibuat lolos seluruh *unit test* di repositori asli.
2. **Trajectory-based evaluation (evaluasi lintasan langkah):** memeriksa urutan keputusan di setiap langkah. Dua agen bisa sama-sama mencapai jawaban akhir benar, tetapi Agen 1 cukup memanggil 2 alat dalam 1,8 detik, sedangkan Agen 2 berputar-putar 9 langkah dan membakar 5× lebih banyak token.

Empat metrik pokok yang dicatat saat mengevaluasi agen (Literatur):

- **Outcome success rate:** persentase tugas yang mencapai kondisi akhir benar di lingkungan nyata atau *sandbox*.
- **Tool-use accuracy:** ketepatan memilih alat yang relevan, keabsahan skema argumen (JSON valid dan tipe parameter cocok), serta kemampuan pulih (*error recovery*) ketika alat mengembalikan pesan galat.
- **Efisiensi lintasan (*trajectory efficiency*):** rata-rata jumlah langkah dan persentase pemanggilan alat yang berulang atau tidak perlu.
- **Biaya dan latensi per tugas berhasil (*cost per solved task*):** total token input dan output, *Time to First Token* (TTFT), *Time Per Output Token* (TPOT), serta total waktu dinding (*wall-clock time*) dibagi jumlah tugas yang benar-benar tuntas.

### Contoh hitungan: biaya per tugas berhasil

Misalkan 2 konfigurasi agen diuji pada 100 tugas pencarian dan perhitungan:

| Agen | Outcome success | Rata-rata langkah | Rata-rata biaya per tugas | Biaya per tugas berhasil |
|---|---:|---:|---:|---:|
| **Agen Cepat** | 60% (60/100) | 2,4 | $0,015 | $(100 \times 0,015) / 60 = \$0,025$ |
| **Agen Reflektif** | 75% (75/100) | 6,0 | $0,045 | $(100 \times 0,045) / 75 = \$0,060$ |

Agen Reflektif menyelesaikan 15 tugas lebih banyak, tetapi biaya efektif per tugas yang berhasil naik menjadi 2,4× lebih mahal (Rumus: $0,060 / 0,025 = 2,4$). Tanpa menggabungkan metrik *outcome* dan biaya sekaligus, tim tidak punya dasar kuat untuk memutuskan apakah tambahan keberhasilan 15% sepadan dengan lonjakan biaya dan waktu tunggu pengguna.

!!! warning "Jebakan umum"
    Menilai agen memakai kecocokan lintasan kaku (*exact trajectory match*) bisa menghukum strategi yang sah namun berbeda urutan. Jika ada dua urutan pemanggilan alat yang sama-sama valid untuk mencapai kondisi akhir yang benar, jadikan pemeriksaan keadaan akhir (*state-based check*) sebagai syarat lulus utama, lalu gunakan jumlah langkah dan biaya sebagai ukuran efisiensi.

## 5. Benchmark publik, kontaminasi, benchmaxxing, dan Pareto frontier

*Benchmark* publik memudahkan perbandingan cepat antar model lintas laboratorium: pengetahuan umum (MMLU, GPQA), matematika (AIME), pemrograman agen (SWE-bench), papan peringkat preferensi manusia (Chatbot Arena / LMArena), hingga agregator lintas dimensi seperti **Artificial Analysis** yang memetakan kualitas terhadap kecepatan (`tok/s`) dan harga (Literatur).

Meskipun berguna sebagai saringan awal, papan peringkat publik membawa dua jebakan besar:

1. **Data contamination (kontaminasi data):** soal atau kunci jawaban *benchmark* publik ikut masuk ke data *pretraining* atau *post-training*, baik disengaja maupun tidak. Akibatnya model tampak cerdas karena menghafal soal, bukan karena menalar. Cara menguranginya adalah memakai *benchmark* dinamis yang terus diperbarui (seperti LiveBench) dan selalu memelihara himpunan uji privat (*private held-out eval*) yang mewakili tugas nyata pengguna sendiri.
2. **Benchmaxxing dan Hukum Goodhart:** *"Ketika sebuah ukuran menjadi target, ia berhenti menjadi ukuran yang baik."* *Benchmaxxing* muncul saat tim menyetel prompt, data latih, atau *post-training* secara sempit demi mendongkrak skor di papan peringkat publik, padahal performa pada kasus pemakaian nyata justru jalan di tempat atau turun.

### Pareto frontier: kualitas vs kecepatan dan biaya

Di lingkungan produksi, pilihan terbaik jarang berarti model dengan skor *benchmark* tertinggi saja. Kita selalu menyeimbangkan **kualitas**, **kecepatan** (*throughput* atau latensi), dan **biaya**.

Sebuah model disebut **Pareto-optimal** jika tidak ada model lain yang sekaligus lebih baik kualitasnya **dan** lebih cepat (atau lebih murah). Kumpulan seluruh model Pareto-optimal membentuk garis batas **Pareto frontier**. Model yang berada di bawah batas tersebut disebut **terdominasi** (*dominated*) karena ada kandidat lain yang menang di kedua sumbu sekaligus.

### Contoh nyata dari hasil lab Modul 7

Data berikut diambil langsung dari hasil terukur Modul 7 pada GPU RTX 4050 6 GB (Terukur):

| Model lokal (IDWiki BPE 4k) | Parameter | `val_loss` | `bpb` | Decode cache batch 16 (`tok/s`) | KV cache batch 16 FP32 (`MB`) | Status Pareto (kualitas vs kecepatan) |
|---|---:|---:|---:|---:|---:|---|
| `ckpt/modul7_gpt2.pt` | 12.256.512 | 2,9932 | 1,3027 | **6.131** | 72,0 | **Pareto-optimal** (lebih cepat) |
| `ckpt/modul7_modern.pt` | 10.979.328 | **2,8546** | **1,2423** | 3.665 | **24,0** | **Pareto-optimal** (lebih akurat & 3× lebih hemat KV cache) |

Kedua model tersebut sama-sama duduk di *Pareto frontier* pada sumbu kualitas vs kecepatan *decode* batch 16. Resep modern unggul pada kualitas bahasa (`val_loss` 2,8546 vs 2,9932) dan menghemat memori KV cache 3× lipat (24,0 MB vs 72,0 MB berkat GQA 2 head), sedangkan resep GPT-2 unggul pada kecepatan *decode* mentah di implementasi PyTorch standar (6.131 vs 3.665 `tok/s`). Jika muncul model ketiga dengan `val_loss` 3,05 dan kecepatan 3.000 `tok/s`, model ketiga itu **terdominasi** oleh keduanya karena kalah baik sekaligus kalah cepat.

!!! warning "Jebakan umum"
    Jangan memilih model produksi hanya karena menduduki peringkat nomor 1 di satu papan peringkat publik. Selalu plot *Pareto frontier* di himpunan uji privat milik sendiri (kualitas tugas spesifik vs latensi atau biaya) agar terlihat jelas apakah lonjakan biaya memang memberi peningkatan kualitas yang sepadan.

## Ringkasan

| Lapisan evaluasi | Metrik / teknik utama | Kapan dipakai | Risiko utama yang perlu dijaga |
|---|---|---|---|
| Penilaian manusia | Likert 1–5, *pairwise*, Cohen's kappa ($\kappa$) | Tugas teks terbuka, membangun himpunan validasi emas | Rubrik ambigu ($\kappa < 0,60$), mahal dan lambat |
| Berbasis aturan | `pass@k`, BLEU, ROUGE, METEOR | Kode dengan uji unit, matematika, cek overlap ringkasan | Overlap kata tinggi tapi makna terbalik |
| LLM-as-a-Judge | *Pointwise/pairwise*, *prompt hillclimbing*, JSON schema | Evaluasi skala menengah–besar untuk teks terbuka | *Position*, *verbosity*, dan *self-enhancement bias* |
| Evaluasi agent | *Outcome success*, *tool-use accuracy*, *cost per solved task* | Agen multi-langkah dengan RAG dan pemanggilan alat | Menilai lintasan terlalu kaku atau lupa menghitung biaya |
| Benchmark & pemilihan model | *Private held-out eval*, *Pareto frontier* | Membandingkan kandidat model sebelum *deployment* | Kontaminasi data dan *benchmaxxing* |

## Soal latihan

??? question "1. Dua penilai mengevaluasi 40 jawaban model dengan label Baik/Buruk. Keduanya sepakat Baik di 20 kasus dan sepakat Buruk di 10 kasus. Penilai A memberi Baik di 6 kasus yang dilabeli Buruk oleh B, dan B memberi Baik di 4 kasus yang dilabeli Buruk oleh A. Hitung p_o, p_e, dan Cohen's kappa."
    Total A: Baik = 26 (0,65), Buruk = 14 (0,35). Total B: Baik = 24 (0,60), Buruk = 16 (0,40). Kesepakatan teramati $p_o = (20 + 10) / 40 = 0,7500$. Kesepakatan kebetulan $p_e = (0,65 \times 0,60) + (0,35 \times 0,40) = 0,3900 + 0,1400 = 0,5300$. Maka $\kappa = (0,7500 - 0,5300) / (1 - 0,5300) = 0,2200 / 0,4700 \approx 0,4681$ (kategori sedang, jadi rubrik masih perlu diperjelas).

??? question "2. Sebuah model menghasilkan n = 8 solusi untuk 1 soal kode, dan c = 2 di antaranya lolos uji unit. Hitung estimator tak-bias pass@1 dan pass@2."
    Jumlah solusi gagal adalah $n - c = 6$. Untuk `pass@1`: $1 - \binom{6}{1}/\binom{8}{1} = 1 - 6/8 = 0,2500$ (25,0%). Untuk `pass@2`: $1 - \binom{6}{2}/\binom{8}{2} = 1 - 15/28 = 13/28 \approx 0,4643$ (46,4%).

??? question "3. Mengapa metrik BLEU-1 dan ROUGE-1 tidak aman dipakai sendirian untuk mengevaluasi ketepatan fakta?"
    Keduanya hanya menghitung tumpang-tindih kata (*n-gram*), bukan makna. Menambahkan satu kata negasi seperti "tidak" atau menukar angka penting hanya menurunkan sedikit skor overlap kata, padahal kebenaran faktanya sudah berbalik 100%.

??? question "4. Dalam uji pairwise LLM-as-a-Judge pada 50 pasangan, urutan (A, B) memenangkan A sebanyak 35 kali, sedangkan urutan terbalik (B, A) memenangkan A sebanyak 25 kali, dengan total 14 pasangan yang keputusannya berbalik. Berapa flip rate-nya dan apa artinya?"
    *Flip rate* $= 14 / 50 = 28\%$. Artinya lebih dari seperempat keputusan *judge* dipengaruhi posisi tampil, bukan mutu jawaban. Seluruh 14 kasus tersebut wajib dicatat sebagai Seri agar keunggulan A tidak dibesar-besarkan.

??? question "5. Model X mencapai akurasi tugas 80% dengan biaya $0,04 per tugas, sedangkan Model Y mencapai akurasi 72% dengan biaya $0,05 per tugas. Mana yang terdominasi di Pareto frontier?"
    Model Y terdominasi oleh Model X. Model X sekaligus lebih akurat (80% vs 72%) dan lebih murah ($0,04 vs $0,05 per tugas), sehingga biaya per tugas berhasilnya juga jauh lebih rendah ($0,0500 vs $0,0694).

## Referensi

- Stanford CME295, [situs kursus](https://cme295.stanford.edu/), Lecture 7: *LLM Evaluation* ([video kuliah](https://youtu.be/uoSynlTDyMs)).
- Cohen (1960). *A Coefficient of Agreement for Nominal Scales*. Educational and Psychological Measurement.
- Landis dan Koch (1977). *The Measurement of Observer Agreement for Categorical Data*. Biometrics.
- Papineni dkk. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/). ACL.
- Lin (2004). [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/). ACL Workshop.
- Banerjee dan Lavie (2005). [METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/). ACL Workshop.
- Chen dkk. (2021). [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374).
- Zheng dkk. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS.
- Artificial Analysis, [artificialanalysis.ai](https://artificialanalysis.ai/), pembanding independen kualitas, kecepatan, dan harga model LLM.
