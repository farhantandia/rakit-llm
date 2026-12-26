---
icon: lucide/clipboard-check
---

# Evaluasi LLM dan agent

!!! info "Sumber"
    Dirangkum dari kuliah [Stanford CME295](https://cme295.stanford.edu/) Lecture 7 (evaluasi LLM) beserta paper rujukannya (lihat [Referensi](#referensi)).

Di [Modul 0](../lab/modul0.md) sampai [Modul 7](../lab/modul7.md), kita menilai model memakai 2 angka: `val_loss` dan `bpb` (*bits-per-byte*). Keduanya mengukur seberapa pintar model menebak kata berikutnya di data latihan. Pada Modul 7, resep modern (`10.979.328` parameter) meraih `val_loss = 2,8546` dan `bpb = 1,2423` (Terukur). Resep GPT-2 (`12.256.512` parameter) mencatat `val_loss = 2,9932` dan `bpb = 1,3027` (Terukur).

Angka `val_loss` cocok untuk mengecek tahap belajar dasar model. Namun, angka itu tidak bisa menjawab pertanyaan sehari-hari saat AI mulai dipakai orang. Apakah jawaban AI benar-benar membantu dan aman? Jika AI disuruh mencari dokumen lalu menghitung angka, apakah langkahnya tepat dan hemat biaya?

Halaman ini membahas 5 cara mengukur kualitas LLM dan agen AI. Kita mulai dari penilaian manusia, lanjut ke rumus otomatis, hingga cara membaca daftar peringkat (*leaderboard*) publik tanpa tertipu skor tinggi.

!!! note "Mini-Lab pendamping"
    Halaman ini fokus pada konsep dan contoh hitungannya. Untuk praktik langsung di laptop (menghitung Cohen's kappa, ROUGE/BLEU/`pass@k`, uji bias penilai AI, evaluasi agen mini, dan grafik *Pareto frontier*), buka [Modul 8 · Evaluasi LLM dan agent](../lab/modul8.md).

## Kamus singkat

Sebelum masuk ke materi, kenali dulu 8 istilah yang sering muncul di halaman ini:

| Istilah | Arti sederhana untuk pemula |
|---|---|
| **Prompt** | Perintah atau pertanyaan yang kita ketik ke AI. |
| **Rubrik** | Daftar aturan penilaian, mirip kunci jawaban guru saat menilai esai. |
| **Cohen's kappa ($\kappa$)** | Skor untuk mengecek apakah 2 penilai benar-benar sepakat, bukan hanya kebetulan sama. |
| **Unit test** | Program kecil yang otomatis mengecek apakah kode buatan AI jalan tanpa eror. |
| **LLM-as-a-Judge** | Cara memakai AI yang lebih pintar sebagai juri untuk menilai jawaban AI lain. |
| **Bias penilai** | Kecenderungan juri AI yang tidak adil, misalnya selalu memilih jawaban paling panjang. |
| **Agent (agen AI)** | AI yang tidak hanya menjawab teks, tapi bisa memakai alat (seperti kalkulator atau mesin pencari) berulang kali sampai tugas selesai. |
| **Benchmark** | Kumpulan soal ujian standar untuk membandingkan banyak model AI sekaligus. |

Klik bagian di bawah untuk langsung menuju pembahasannya:

| Bagian | Pertanyaan yang dibahas |
|---|---|
| [1. Penilaian manusia & Cohen's kappa](#1-penilaian-manusia-dan-kesepakatan-antar-penilai) | Kapan penilaian 2 orang cukup kompak untuk dipercaya? |
| [2. Metrik berbasis aturan](#2-metrik-berbasis-aturan-dan-otomatis) | Bagaimana menilai kode (`pass@k`) dan ringkasan (BLEU, ROUGE, METEOR) secara otomatis? |
| [3. LLM-as-a-Judge](#3-llm-as-a-judge) | Bagaimana melatih juri AI dan mencegah 3 bias utamanya? |
| [4. Evaluasi agent](#4-evaluasi-agent) | Kenapa hasil akhir saja tidak cukup tanpa cek langkah dan biaya? |
| [5. Benchmark publik & Pareto frontier](#5-benchmark-publik-soal-bocor-benchmaxxing-dan-pareto-frontier) | Bagaimana menghindari soal bocor dan memilih model yang paling pas? |

## 1. Penilaian manusia dan kesepakatan antar-penilai

Menilai jawaban AI jauh lebih sulit daripada menilai soal pilihan ganda. Kalau kita meminta AI meringkas berita, ada banyak cara menulis yang sama-sama benar. Gaya bahasa, panjang kalimat, dan susunannya bisa berbeda semua. Karena tidak ada 1 kunci jawaban pasti, penilaian manusia masih menjadi standar terbaik untuk teks bebas (Literatur).

Biasanya, penilai manusia diminta melakukan 1 dari 2 hal ini:

1. **Memberi nilai (skala 1–5):** penilai membaca 1 jawaban, lalu memberi skor berdasarkan rubrik. Misalnya menilai kejelasan, kebenaran isi, dan kelengkapan.
2. **Memilih pemenang (*pairwise*):** penilai membaca 2 jawaban (A dan B) untuk soal yang sama, lalu memilih mana yang lebih bagus atau seri. Cara ini lebih mudah bagi manusia karena membandingkan 2 hal lebih stabil daripada menjaga patokan nilai 1–5 di ratusan soal.

Masalahnya ada 3: penilaian manusia mahal, lambat, dan subjektif. Dua orang bisa memberi nilai berbeda untuk jawaban yang persis sama. Sebelum mempercayai data penilaian manusia, kita harus mengecek dulu seberapa kompak kedua penilai itu.

### Kenapa persen sepakat biasa bisa menipu

Menghitung berapa persen 2 penilai memberi label sama (disebut $p_o$) sering terlihat tinggi padahal menipu. Bayangkan 90% jawaban memang sudah bagus. Jika 2 penilai menebak secara acak dengan kecenderungan 90% memilih "Baik", mereka tetap akan sama secara kebetulan pada $0,9 \times 0,9 + 0,1 \times 0,1 = 82\%$ soal (Rumus).

Untuk mengatasi itu, kita memakai **Cohen's kappa** ($\kappa$). Idenya sederhana: kita hitung seberapa sering 2 penilai setuju ($p_o$), lalu kurangi bagian yang terjadi karena kebetulan ($p_e$) (Rumus, Cohen 1960):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Arti angkanya mudah dibaca:

- $\kappa = 1$ berarti kedua penilai kompak 100%.
- $\kappa = 0$ berarti kekompakan mereka tidak lebih baik dari tebakan acak.
- $\kappa < 0$ berarti keduanya justru lebih sering beda pendapat daripada kebetulan.

### Contoh hitungan: menilai 50 jawaban

Misalkan 2 penilai memeriksa $N = 50$ jawaban AI dalam bahasa Indonesia. Setiap jawaban diberi label **Baik** atau **Buruk**:

| Penilai A \ Penilai B | Baik | Buruk | Total A |
|---|---:|---:|---:|
| **Baik** | 28 | 4 | 32 |
| **Buruk** | 6 | 12 | 18 |
| **Total B** | 34 | 16 | **50** |

Mari kita hitung langkah demi langkah (Rumus).

Pertama, hitung seberapa sering mereka sepakat ($p_o$). Keduanya sepakat Baik di 28 soal dan sepakat Buruk di 12 soal:

$$p_o = \frac{28 + 12}{50} = \frac{40}{50} = 0,8000$$

Kedua, hitung peluang sepakat secara kebetulan ($p_e$). Penilai A memilih Baik pada 32/50 = 0,64 soal, sedangkan Penilai B pada 34/50 = 0,68 soal. Untuk Buruk, porsinya 18/50 = 0,36 dan 16/50 = 0,32:

$$p_e = (0,64 \times 0,68) + (0,36 \times 0,32) = 0,4352 + 0,1152 = 0,5504$$

Ketiga, masukkan ke rumus Cohen's kappa:

$$\kappa = \frac{0,8000 - 0,5504}{1 - 0,5504} = \frac{0,2496}{0,4496} \approx 0,5552$$

Sekilas mereka terlihat kompak di 80% soal ($p_o = 0,8000$). Namun setelah dikurangi faktor kebetulan, $\kappa = 0,5552$ baru masuk kategori **sedang**. Berikut patokan umum dari Landis dan Koch (1977) (Literatur):

| Rentang $\kappa$ | Arti tingkat kekompakan |
|---|---|
| $< 0,00$ | Lebih buruk dari tebakan acak |
| $0,00 - 0,20$ | Sangat lemah (*slight*) |
| $0,21 - 0,40$ | Cukup (*fair*) |
| $0,41 - 0,60$ | Sedang (*moderate*) |
| $0,61 - 0,80$ | Kuat (*substantial*) |
| $0,81 - 1,00$ | Hampir sempurna (*almost perfect*) |

!!! warning "Jebakan umum"
    Jangan memakai data label manusia untuk mengambil keputusan jika $\kappa < 0,60$. Nilai rendah hampir selalu berarti aturan rubrik masih membingungkan. Perjelas rubrik dan beri contoh kasus abu-abu dulu sebelum menilai lebih banyak data.

## 2. Metrik berbasis aturan dan otomatis

Tidak semua soal butuh juri manusia. Jika soal punya jawaban pasti, seperti kode program yang bisa dijalankan atau soal matematika, komputer bisa menilainya sendiri. Cara ini jauh lebih cepat, murah, dan hasilnya selalu sama tiap kali dijalankan.

### a. `pass@k` untuk menilai kode program

Saat membuat kode, AI bisa diminta mencoba beberapa kali dengan sedikit variasi. Metrik `pass@k` menjawab pertanyaan sederhana: kalau AI diberi $k$ kali kesempatan menjawab, berapa peluang **minimal 1** kodenya lolos semua *unit test*?

Jika kita hanya meminta AI menulis tepat $k$ kode lalu melihat ada yang benar atau tidak, hasilnya bisa naik-turun karena faktor acak. Agar lebih akurat, kita minta AI membuat $n$ kode (dengan $n \ge k$), hitung berapa yang benar ($c$), lalu pakai rumus tak-bias dari paper Codex (Rumus, Chen dkk. 2021):

$$\text{pass@}k = \mathbb{E}_{\text{soal}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]$$

Logikanya mudah dipahami. Pecahan $\frac{\binom{n-c}{k}}{\binom{n}{k}}$ adalah peluang semua $k$ kode yang kita pilih ternyata gagal semua. Jadi, $1$ dikurangi peluang gagal semua adalah peluang minimal 1 kode berhasil. Kalau jumlah kode gagal ($n - c$) lebih kecil dari $k$, mustahil semuanya gagal, maka $\text{pass@}k = 1$.

### Contoh hitungan: `pass@k` saat $n = 10, c = 3$

Bayangkan untuk 1 soal coding, AI membuat $n = 10$ jawaban. Ternyata $c = 3$ kode lolos tes dan $n - c = 7$ kode gagal (Rumus).

Untuk `pass@1` (hanya 1 kali percobaan):

$$1 - \frac{\binom{7}{1}}{\binom{10}{1}} = 1 - \frac{7}{10} = 0,3000 \text{ (30,0\%)}$$

Untuk `pass@3` (boleh coba 3 kali):

$$1 - \frac{\binom{7}{3}}{\binom{10}{3}} = 1 - \frac{35}{120} = 1 - 0,2917 = 0,7083 \text{ (70,8\%)}$$

Untuk `pass@5` (boleh coba 5 kali):

$$1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} = 1 - 0,0833 = 0,9167 \text{ (91,7\%)}$$

Lihat lompatannya: peluang sukses naik dari 30,0% menjadi 91,7% begitu sistem boleh mencoba 5 kali. Singkatnya, `pass@1` mengukur keandalan AI dalam sekali tebak. Sementara `pass@k` mengukur potensi AI jika dipasangkan dengan mesin pengecek otomatis.

### b. Mengukur kemiripan kata: BLEU, ROUGE, dan METEOR

Untuk tugas terjemahan dan ringkasan, dunia NLP lama memakai cara cepat: menghitung berapa banyak kata (*n-gram*, yaitu potongan 1 kata atau beberapa kata berurutan) yang sama dengan teks kunci jawaban (Literatur).

| Metrik | Fokus utama | Rumus inti | Kelebihan | Kekurangan |
|---|---|---|---|---|
| **BLEU** (Papineni dkk., 2002) | **Presisi** kata + hukuman jika terlalu pendek (BP) | $\text{BP} \cdot \exp\left(\sum w_n \log p_n\right)$ | Cepat, standar lama terjemahan | Tidak paham sinonim; tidak mengecek kelengkapan isi |
| **ROUGE** (Lin, 2004) | **Recall** kata (ROUGE-1/2) & urutan kata terpanjang (ROUGE-L) | $\text{ROUGE-N} = \frac{\text{overlap } n\text{-gram}}{\text{total } n\text{-gram referensi}}$ (sering dipakai F1) | Bagus untuk cek apakah poin penting ringkasan ikut masuk | Bisa diakali salin-tempel; tidak paham salah fakta |
| **METEOR** (Banerjee & Lavie, 2005) | Gabungan presisi & *recall* ($R$ berbobot $9\times$) + sinonim + penalti potongan | $F_{\text{mean}} = \frac{10PR}{R + 9P}$, $\text{METEOR} = F_{\text{mean}}(1 - \text{Pen})$ | Lebih dekat dengan penilaian manusia daripada BLEU | Butuh kamus sinonim tiap bahasa; tetap lemah untuk penalaran |

### Contoh hitungan: BLEU-1, ROUGE-1, dan METEOR

Kita bandingkan 1 kalimat kunci jawaban (6 kata) dengan 1 kalimat buatan AI (5 kata):

- **Referensi** ($L_r = 6$ kata): `"pembangkit listrik tenaga uap memakai batubara"`
- **Kandidat** ($L_c = 5$ kata): `"pembangkit listrik tenaga uap bersih"`

Ada $m = 4$ kata yang cocok (`pembangkit`, `listrik`, `tenaga`, `uap`). Keempat kata itu berurutan rapi tanpa terputus, jadi jumlah potongannya (*chunk*) adalah 1.

Mari kita hitung satu per satu (Rumus).

1. **Presisi ($P$) dan Recall ($R$):** Presisi mengecek berapa persen kata AI yang benar (4 dari 5 kata). Recall mengecek berapa persen kata kunci jawaban yang berhasil disebut AI (4 dari 6 kata):

$$P = \frac{4}{5} = 0,8000, \qquad R = \frac{4}{6} = 0,6667$$

2. **ROUGE-1 F1:** rata-rata harmonik dari Presisi dan Recall:

$$\text{ROUGE-1 F1} = \frac{2 \cdot P \cdot R}{P + R} = \frac{2 \times 0,8000 \times 0,6667}{0,8000 + 0,6667} = 0,7273$$

3. **BLEU-1:** karena jawaban AI lebih pendek dari referensi ($L_c < L_r$), skor presisinya dikali hukuman kependekan (*Brevity Penalty*, BP):

$$\text{BP} = \exp\left(1 - \frac{L_r}{L_c}\right) = \exp\left(1 - \frac{6}{5}\right) = \exp(-0,2) = 0,8187$$

$$\text{BLEU-1} = \text{BP} \times P = 0,8187 \times 0,8000 = 0,6550$$

4. **METEOR:** menggabungkan $P$ dan $R$ dengan bobot lebih berat ke Recall, lalu dikurangi penalti jika urutan katanya terpecah ($\text{Pen} = 0,5 \times (\text{chunk}/m)^3$):

$$F_{\text{mean}} = \frac{10 \times 0,8000 \times 0,6667}{0,6667 + 9 \times 0,8000} = \frac{5,3333}{7,8667} = 0,6780$$

$$\text{Pen} = 0,5 \times \left(\frac{1}{4}\right)^3 = 0,5 \times \frac{1}{64} = 0,0078$$

$$\text{METEOR} = 0,6780 \times (1 - 0,0078) = 0,6727$$

!!! warning "Jebakan umum"
    Lihat contoh di atas: `"pembangkit listrik tenaga uap bersih"` dapat skor ROUGE-1 F1 tinggi (`0,7273`), padahal isinya meleset dari referensi. Lebih bahaya lagi, kalau AI menulis `"pembangkit listrik tenaga uap tidak memakai batubara"`, skornya malah makin naik padahal maknanya berbalik 100%. Jangan pernah memakai BLEU atau ROUGE sendirian untuk mengecek fakta.

## 3. LLM-as-a-Judge

Banyak tugas AI berada di tengah-tengah. Terlalu bebas untuk dinilai dengan hitung kata seperti ROUGE, tapi terlalu mahal kalau harus dibaca manusia setiap hari. Solusi yang banyak dipakai saat ini adalah **LLM-as-a-Judge**: menyuruh model AI yang lebih pintar menjadi juri otomatis (Literatur, Zheng dkk. 2023).

### a. Dua cara menilai: Pointwise vs Pairwise

Ada 2 gaya menilai yang umum dipakai:

- **Pointwise (nilai satu per satu):** juri AI membaca 1 soal dan 1 jawaban, lalu memberi skor (misalnya 1–5 atau Lulus/Gagal). Biayanya hemat, tumbuh lurus $O(M)$ sesuai jumlah model $M$. Kekurangannya, standar skor sering goyang: nilai 4 di soal susah belum tentu sama bagusnya dengan nilai 4 di soal mudah.
- **Pairwise (membandingkan 2 jawaban):** juri AI membaca 1 soal beserta 2 jawaban (A dan B), lalu memilih pemenangnya (A, B, atau Seri). Cara ini lebih stabil dan lebih selaras dengan penilaian manusia, terutama saat selisih kualitasnya tipis. Jika tersedia kunci jawaban, keduanya bisa dilengkapi kunci jawaban tersebut (*reference-guided*) agar juri tidak tertipu kesalahan fakta.

### b. Menyetel juri AI (*prompt hillclimbing*) dan format JSON

Juri AI jarang langsung akurat di percobaan pertama. Kita perlu menyempurnakan instruksinya secara bertahap menggunakan data contoh dari manusia. Proses berulang ini disebut **prompt hillclimbing**:

```mermaid
flowchart LR
    A["1. Siapkan 50-100 contoh\nlabel manusia (kappa tinggi)"] --> B["2. Tulis rubrik awal +\nminta alasan (CoT)"]
    B --> C["3. Ukur kesepakatan\njudge vs manusia (kappa)"]
    C --> D{"4. Analisis kasus\ntidak cocok"}
    D -- "Perbaiki rubrik /\ntambah few-shot" --> B
    D -- "kappa stabil" --> E["5. Uji akhir di\nheld-out test set"]
```

Alurnya terdiri dari 5 langkah:

1. Kumpulkan 50–100 contoh jawaban yang sudah dinilai manusia dengan kekompakan ($\kappa$) tinggi.
2. Tulis rubrik yang jelas. Suruh juri AI menuliskan alasan singkat dulu (*chain-of-thought*) sebelum memberi skor akhir.
3. Hitung seberapa kompak keputusan juri AI dengan manusia memakai Cohen's kappa.
4. Cek soal mana yang masih beda pendapat. Perbaiki rubrik atau tambah contoh soal, lalu ulangi sampai $\kappa$ tidak naik lagi.
5. Terakhir, uji juri di kumpulan soal baru (*held-out test set*) yang belum pernah dilihat saat menyetel rubrik. Tujuannya agar juri tidak hanya menghafal contoh latihan.

Agar hasil juri bisa langsung dibaca oleh program komputer tanpa eror, paksa juri menjawab dalam format baku (**structured outputs**), misalnya JSON seperti ini:

```json
{
  "alasan": "Jawaban B langsung menjawab inti pertanyaan tanpa mengulang kalimat.",
  "skor_a": 3,
  "skor_b": 4,
  "pemenang": "B"
}
```

### c. Tiga bias utama juri AI dan cara mencegahnya

Juri AI punya kelemahan. Penelitian Zheng dkk. (2023) menemukan 3 kebiasaan tidak adil (bias) yang bisa merusak hasil tes jika tidak dicegah (Literatur):

| Jenis bias | Masalah yang terjadi | Cara mencegahnya |
|---|---|---|
| **Position bias (bias urutan)** | Juri cenderung memilih jawaban yang ditaruh di urutan pertama, padahal isinya kalah bagus. | **Tukar posisi (*position swapping*):** uji tiap pasangan 2 kali, `(A, B)` lalu `(B, A)`. Hitung menang hanya jika hasilnya konsisten. Kalau berubah arah, catat sebagai **Seri** dan hitung *flip rate*-nya. |
| **Verbosity bias (bias panjang)** | Juri memberi nilai lebih tinggi pada jawaban yang panjang, berpoin rapi, dan terdengar meyakinkan meski isinya bertele-tele. | Tulis larangan tegas di rubrik untuk menghukum pengulangan dan basa-basi, atau bandingkan jawaban yang panjangnya mirip. |
| **Self-enhancement bias (bias diri sendiri)** | Juri lebih menyukai jawaban buatan dirinya sendiri atau keluarga model yang sama karena gaya bahasanya mirip. | Pakai juri dari **keluarga model berbeda**, sembunyikan nama model (*blind evaluation*), atau pakai beberapa juri sekaligus lalu ambil suara terbanyak. |

### Contoh hitungan: mengecek bias urutan

Misalkan kita mengadu Model A melawan Model B pada 20 pasang pertanyaan:

- Saat urutan `(A, B)`, juri memenangkan A sebanyak 14 kali dan B sebanyak 6 kali.
- Saat urutan dibalik menjadi `(B, A)`, juri memenangkan A hanya 8 kali dan B sebanyak 12 kali.
- Ternyata ada 6 pasang soal yang pemenangnya **berubah** hanya karena posisinya ditukar.

Dari sini, **flip rate** (tingkat berubah pikiran) adalah $6 / 20 = 30\%$ (Rumus). Tanpa menukar posisi, kita bisa salah menyimpulkan Model A menang jauh (70% vs 30%). Setelah 6 kasus yang goyang dicatat sebagai Seri, hasilnya ternyata jauh lebih tipis: 8 menang A, 6 menang B, dan 6 Seri.

!!! warning "Jebakan umum"
    Jangan memakai model yang sama untuk menulis jawaban sekaligus menjadi juri eksperimennya sendiri. Skor bisa terlihat naik hanya karena juri menyukai gaya bahasanya sendiri, bukan karena jawabannya makin benar.

<div class="viz" data-viz="eval-bias"></div>

## 4. Evaluasi agent

Pada sistem **agent** (agen AI), tugasnya tidak selesai dalam 1 kali jawab. Agen membaca tujuan, menyusun rencana, memakai alat (*tool*) seperti kalkulator atau mesin pencari, membaca hasilnya, lalu memperbaiki kesalahan bila ada. Evaluasi tanya-jawab biasa tidak bisa menangkap kesalahan di tengah jalan.

Karena itu, menilai agen dibagi menjadi 2 sudut pandang:

1. **Menilai hasil akhir (*outcome-based*):** mengecek apakah tugasnya benar-benar tuntas di dunia nyata. Pada agen coding seperti SWE-bench, yang dinilai bukan indahnya penjelasan agen, melainkan apakah kode perbaikannya lolos semua *unit test*.
2. **Menilai jejak langkah (*trajectory-based*):** mengecek cara agen bekerja dari awal sampai akhir. Dua agen bisa sama-sama menjawab benar. Namun, Agen 1 hanya butuh 2 kali panggil alat dalam 1,8 detik, sedangkan Agen 2 mengulang langkah hingga 9 tahap dan menghabiskan 5× lebih banyak token.

Ada 4 ukuran utama yang biasa dicatat saat menilai agen (Literatur):

- **Outcome success rate:** berapa persen tugas yang benar-benar berhasil sampai tuntas.
- **Tool-use accuracy:** apakah agen memilih alat yang tepat, mengisi format input alat dengan benar, dan bisa bangkit saat alat memberi pesan eror.
- **Efisiensi langkah:** rata-rata jumlah langkah dan berapa persen panggilan alat yang mubazir.
- **Biaya dan kecepatan per tugas berhasil:** total token, waktu tunggu jawaban pertama (TTFT), jeda antar token (TPOT), serta total waktu dibagi jumlah tugas yang sukses.

### Contoh hitungan: biaya per tugas berhasil

Misalkan 2 jenis agen diuji pada 100 tugas pencarian data dan hitungan:

| Agen | Tugas berhasil | Rata-rata langkah | Rata-rata biaya per tugas | Biaya per tugas berhasil |
|---|---:|---:|---:|---:|
| **Agen Cepat** | 60% (60/100) | 2,4 | $0,015 | $(100 \times 0,015) / 60 = \$0,025$ |
| **Agen Reflektif** | 75% (75/100) | 6,0 | $0,045 | $(100 \times 0,045) / 75 = \$0,060$ |

Agen Reflektif memang menuntaskan 15 tugas lebih banyak. Namun, biaya nyata untuk tiap 1 tugas yang sukses melonjak 2,4× lipat (Rumus: $0,060 / 0,025 = 2,4$). Dengan melihat hasil dan biaya bersamaan, tim bisa menimbang apakah tambahan sukses 15% sepadan dengan tagihan dan waktu tunggu yang makin lama.

!!! warning "Jebakan umum"
    Jangan memaksa agen memakai 1 urutan langkah yang kaku. Jika ada 2 cara berbeda yang sama-sama sah dan hasil akhirnya benar, luluskan keduanya berdasarkan hasil akhir. Pakai jumlah langkah dan biaya untuk mengukur efisiensinya.

## 5. Benchmark publik, soal bocor, benchmaxxing, dan Pareto frontier

**Benchmark** publik adalah ujian standar untuk membandingkan banyak AI sekaligus. Ada ujian pengetahuan umum (MMLU, GPQA), matematika (AIME), coding agen (SWE-bench), *leaderboard* suara manusia (Chatbot Arena / LMArena), serta situs seperti **Artificial Analysis** yang membandingkan kualitas, kecepatan (`tok/s`), dan harga (Literatur).

*Leaderboard* publik bagus untuk saringan awal, tapi punya 2 jebakan besar:

1. **Kontaminasi data (soal bocor):** soal atau kunci jawaban ujian publik ikut terbawa masuk ke data latihan AI. Akibatnya model tampak jenius karena menghafal soal, bukan karena paham. Solusinya adalah memakai ujian yang soalnya rutin diganti (seperti LiveBench) dan menyimpan kumpulan soal tes rahasia milik sendiri (*private held-out eval*).
2. **Benchmaxxing (mengejar skor ujian semata):** Hukum Goodhart berbunyi, *"Ketika sebuah ukuran menjadi target, ia berhenti menjadi ukuran yang baik."* Tim bisa menyetel model secara sempit agar skor ujian publiknya melesat, padahal saat dipakai pengguna biasa hasilnya tidak membaik.

### Pareto frontier: menyeimbangkan kualitas, kecepatan, dan biaya

Di dunia nyata, model terbaik bukan selalu yang skor ujiannya paling tinggi. Kita selalu menimbang 3 hal: **kualitas**, **kecepatan**, dan **biaya**.

Sebuah model disebut **Pareto-optimal** jika tidak ada model lain yang sekaligus lebih pintar **dan** lebih cepat (atau lebih murah). Deretan model Pareto-optimal ini membentuk garis batas bernama **Pareto frontier**. Sebaliknya, model yang kalah pintar sekaligus kalah cepat dari model lain disebut **terdominasi** (*dominated*) dan biasanya langsung dicoret.

### Contoh nyata dari hasil lab Modul 7

Tabel berikut memakai data asli dari eksperimen Modul 7 di GPU RTX 4050 6 GB (Terukur):

| Model lokal (Wikipedia bahasa Indonesia / IDWiki BPE 4k) | Parameter | `val_loss` | `bpb` | Kecepatan decode batch 16 (`tok/s`) | Memori KV cache batch 16 (`MB`) | Status Pareto (kualitas vs kecepatan) |
|---|---:|---:|---:|---:|---:|---|
| `ckpt/modul7_gpt2.pt` | 12.256.512 | 2,9932 | 1,3027 | **6.131** | 72,0 | **Pareto-optimal** (lebih cepat) |
| `ckpt/modul7_modern.pt` | 10.979.328 | **2,8546** | **1,2423** | 3.665 | **24,0** | **Pareto-optimal** (lebih akurat & 3× lebih hemat memori) |

Kedua model ini sama-sama berada di *Pareto frontier*. Resep modern menang di kualitas bahasa (`val_loss` 2,8546 vs 2,9932) dan menghemat memori KV cache 3× lipat (24,0 MB vs 72,0 MB berkat GQA 2 head). Di sisi lain, resep GPT-2 menang di kecepatan mentah pada PyTorch standar (6.131 vs 3.665 `tok/s`). Jika ada model ketiga dengan `val_loss` 3,05 dan kecepatan 3.000 `tok/s`, model itu langsung **terdominasi** oleh keduanya.

!!! warning "Jebakan umum"
    Jangan memilih model untuk produk nyata hanya karena ia juara 1 di 1 *leaderboard* publik. Buat grafik *Pareto frontier* memakai soal tes milik sendiri agar terlihat jelas apakah biaya tambahan memang sebanding dengan kenaikan kualitasnya.

## Ringkasan

| Lapisan evaluasi | Ukuran / cara utama | Kapan dipakai | Risiko yang perlu dijaga |
|---|---|---|---|
| Penilaian manusia | Skala 1–5, *pairwise*, Cohen's kappa ($\kappa$) | Tugas teks bebas, membuat data acuan emas | Rubrik kabur ($\kappa < 0,60$), mahal dan lambat |
| Berbasis aturan | `pass@k`, BLEU, ROUGE, METEOR | Kode dengan *unit test*, matematika, cek kemiripan kata | Kata banyak yang sama tapi makna terbalik |
| LLM-as-a-Judge | *Pointwise/pairwise*, *prompt hillclimbing*, JSON | Menilai banyak teks bebas secara otomatis | Bias posisi, bias panjang, dan bias diri sendiri |
| Evaluasi agent | Hasil akhir, akurasi alat, biaya per tugas sukses | Agen multi-langkah dengan pencari dan alat | Menilai urutan terlalu kaku atau lupa hitung biaya |
| Benchmark & pemilihan | Tes privat, *Pareto frontier* | Memilih kandidat model sebelum dipakai pengguna | Soal bocor (kontaminasi) dan *benchmaxxing* |

## Soal latihan

??? question "1. Dua penilai mengevaluasi 40 jawaban model dengan label Baik/Buruk. Keduanya sepakat Baik di 20 kasus dan sepakat Buruk di 10 kasus. Penilai A memberi Baik di 6 kasus yang dilabeli Buruk oleh B, dan B memberi Baik di 4 kasus yang dilabeli Buruk oleh A. Hitung p_o, p_e, dan Cohen's kappa."
    Total A: Baik = 26 (0,65), Buruk = 14 (0,35). Total B: Baik = 24 (0,60), Buruk = 16 (0,40). Tingkat kesepakatan $p_o = (20 + 10) / 40 = 0,7500$. Peluang sepakat kebetulan $p_e = (0,65 \times 0,60) + (0,35 \times 0,40) = 0,3900 + 0,1400 = 0,5300$. Maka $\kappa = (0,7500 - 0,5300) / (1 - 0,5300) = 0,2200 / 0,4700 \approx 0,4681$ (kategori sedang, jadi rubrik masih perlu diperjelas).

??? question "2. Sebuah model menghasilkan n = 8 solusi untuk 1 soal kode, dan c = 2 di antaranya lolos uji unit. Hitung estimator tak-bias pass@1 dan pass@2."
    Jumlah solusi gagal adalah $n - c = 6$. Untuk `pass@1`: $1 - \binom{6}{1}/\binom{8}{1} = 1 - 6/8 = 0,2500$ (25,0%). Untuk `pass@2`: $1 - \binom{6}{2}/\binom{8}{2} = 1 - 15/28 = 13/28 \approx 0,4643$ (46,4%).

??? question "3. Mengapa metrik BLEU-1 dan ROUGE-1 tidak aman dipakai sendirian untuk mengevaluasi ketepatan fakta?"
    Keduanya hanya menghitung kesamaan kata (*n-gram*), bukan makna. Menambah satu kata seperti "tidak" atau menukar angka penting hanya menurunkan sedikit skor kemiripan kata, padahal kebenaran faktanya sudah berbalik 100%.

??? question "4. Dalam uji pairwise LLM-as-a-Judge pada 50 pasangan, urutan (A, B) memenangkan A sebanyak 35 kali, sedangkan urutan terbalik (B, A) memenangkan A sebanyak 25 kali, dengan total 14 pasangan yang keputusannya berbalik. Berapa flip rate-nya dan apa artinya?"
    *Flip rate* $= 14 / 50 = 28\%$. Artinya lebih dari seperempat keputusan juri dipengaruhi urutan tampil, bukan kualitas jawaban. Semua 14 kasus itu wajib dicatat sebagai Seri agar keunggulan A tidak dibesar-besarkan.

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
