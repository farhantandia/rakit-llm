# Modul 1 · Tokenizer

**Posisi dalam jalur lab:** [Modul 0](modul0.md) telah menyiapkan alat ukur kecepatan, seed, dan pencatatan CSV. Modul 1 melanjutkan ke tahap pertama pemrosesan bahasa: mengubah teks mentah menjadi deretan angka (token) yang siap dimasukkan ke model GPT mini di [Modul 2A](modul2a.md).

Model bahasa seperti GPT tidak dapat membaca huruf secara langsung. Di dalamnya hanya berlangsung perkalian matriks, sehingga masukan yang diterima model hanyalah angka. Sebelum teks masuk ke model, teks diubah menjadi deretan angka, dan saat model menghasilkan jawaban, deretan angka tersebut dikembalikan menjadi teks. Komponen yang menangani kedua arah ini disebut **tokenizer**. Tokenizer memotong teks menjadi unit kecil bernama **token**, lalu memberi setiap token nomor **token id** dari daftar yang disebut **kamus** (*vocabulary*).

```mermaid
flowchart LR
  T["teks: 'Pembangkit listrik'"] --> K[tokenizer] --> I["[412, 873, 95]"] --> G[model GPT] --> N[tebakan token berikutnya]
  style K fill:#3f51b5,color:#fff
```

(Angka token id pada diagram ini hanya ilustrasi.)

Pertanyaan utamanya: teks dipotong sebesar apa? Ada tiga pilihan, dicontohkan dengan kata `pembangkitan`:

| Cara memotong | Contoh | Kelebihan | Kekurangan |
|---|---|---|---|
| per huruf atau per byte | `p e m b a n g k i t a n`, 12 token | kamus kecil (256 byte), semua teks bisa ditulis | teks menjadi sangat panjang, sehingga model lambat |
| per kata | `pembangkitan`, 1 token | teks pendek | kamus sangat besar karena setiap bentuk kata perlu entri sendiri; kata baru atau salah ketik tidak dikenal |
| potongan kata (subword), misalnya BPE | `pembangkit` + `an`, 2 token | teks cukup pendek, kamus berukuran sedang, kata apa pun tetap bisa ditulis | kamusnya harus dibangun dulu dari data |

(Potongan di baris ketiga hanya ilustrasi. Potongan sebenarnya bergantung pada kamus yang dibangun dan terlihat di Langkah 6.)

Hampir semua LLM modern memakai cara ketiga, dengan algoritma **BPE (Byte Pair Encoding)**. Di modul ini kita menulis BPE sendiri dengan Python, membangun kamusnya dari artikel Wikipedia bahasa Indonesia, lalu membandingkannya dengan tokenizer model sungguhan: GPT-2, GPT-4o, Qwen3, dan Qwen3.5. [Modul 0](modul0.md) sudah menyiapkan alat ukur (`bench`, `set_seed`, `log_result`); modul ini memakainya untuk mengukur tokenizer. Kamus yang dihasilkan di sini dipakai [Modul 2A](modul2a.md) untuk men-train model GPT kecil. Semua kode di modul ini berjalan di CPU.

## Tujuan modul

Setelah modul ini, kita bisa:

1. Menjelaskan cara komputer menyimpan teks sebagai byte UTF-8, dan kenapa byte menjadi titik awal tokenizer modern.
2. Menulis dua fungsi inti BPE: `get_stats` untuk menghitung pasangan token yang bersebelahan, dan `merge` untuk menggabungkan satu pasangan.
3. Membangun kamus BPE berukuran 1.000 dan 4.000 token dari Wikipedia bahasa Indonesia.
4. Menjelaskan kenapa teks perlu dipotong per kata dulu (pre-tokenization) sebelum BPE, setelah melihat sendiri masalah yang muncul kalau langkah ini dilewati.
5. Menulis `encode` (teks ke token id) dan `decode` (token id ke teks), lalu membuktikan bahwa tidak ada teks yang hilang.
6. Membandingkan beberapa tokenizer dengan ukuran yang sama untuk semua: token per kata, byte per token, persentase token tidak dikenal, dan waktu encode.
7. Menyimpan tokenizer ke file JSON supaya bisa dipakai di Modul 2A.

Modul ini menjawab tiga pertanyaan: untuk teks bahasa Indonesia, berapa token per kata yang dibutuhkan setiap tokenizer; apa pengaruh pilihan tokenizer terhadap speed dan ukuran model; dan kapan kita perlu membangun kamus sendiri.

## Kenapa ini penting

Tokenizer menentukan berapa banyak token yang harus diproses model untuk teks yang sama. Untuk data validasi bahasa Indonesia di modul ini (27.805 kata), GPT-2 menghasilkan 74.749 token, sedangkan Qwen3.5 hanya 51.641 token (Terukur). Untuk teks yang sama, model dengan tokenizer GPT-2 harus memproses sekitar 45% lebih banyak token (74.749 / 51.641 = 1,45, Rumus). Jumlah token ini berpengaruh ke tiga hal:

| Akibat | Penjelasan |
|---|---|
| Speed dan biaya | Model memproses teks token demi token. Makin banyak token, makin lama training dan inference. Attention bahkan bekerja sebanding dengan kuadrat panjang teks: teks 2 kali lebih panjang butuh sekitar 4 kali kerja attention (Rumus). |
| Context length | Model hanya bisa membaca sejumlah token tertentu sekaligus. Tokenizer yang boros berarti lebih sedikit teks yang muat. |
| Ukuran model | Setiap token di kamus punya satu baris di tabel embedding. Kamus 200.000 token dengan lebar model 256 butuh 200.000 × 256 = 51,2 juta parameter hanya untuk tabel itu (Rumus). |

## Prasyarat

- **Pengetahuan:** Python dasar: list, dictionary, perulangan `for` dan `while`, serta fungsi. Semua istilah tokenizer dijelaskan di glosarium.
- **Modul sebelumnya:** [Modul 0](modul0.md), untuk fungsi `bench`, `set_seed`, dan `log_result`. Notebook Modul 1 mendefinisikan ulang ketiga fungsi itu di sel persiapan, jadi notebook Modul 0 tidak perlu dijalankan lagi.
- **Untuk menjalankan notebook:** GPU tidak diperlukan. Butuh file `Dataset/idwiki_part1.parquet`, yang diunduh oleh `prepare_data.py`, dan beberapa paket Python. Rinciannya ada di bagian [Unduh](#unduh).

Kode persiapan: sel pertama notebook mengimpor paket dan mendefinisikan ulang alat ukur Modul 0. Di sini `bench` hanya memanggil `torch.cuda.synchronize()` kalau ada GPU.

??? example "Kode persiapan: alat ukur dari Modul 0"

    ```python
    import sys, time, random, csv, os, datetime
    import numpy as np
    import torch

    def bench(fn, warmup=3, iters=10):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2]

    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    LOG = "results/modul1.csv"
    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    set_seed(42)
    print(sys.executable)
    ```

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Bagaimana komputer menyimpan teks? | sebagai byte UTF-8; huruf Latin 1 byte, `🔥` 4 byte |
| 2 | Data apa yang dipakai untuk membangun kamus? | 838 artikel Wikipedia Indonesia acak (1.001.954 karakter), ditambah data validasi 200.865 karakter |
| 3 | Pasangan byte mana yang paling sering muncul? | `'an'`, 33.221 kali |
| 4 | Bagaimana menggabungkan satu pasangan? | fungsi `merge`; satu merge `'an'` mengurangi 33.221 token |
| 5 | Bagaimana membangun kamus BPE, dan masalah apa yang muncul? | tanpa pre-tokenization, token terpanjang 279 byte; dengan pre-tokenization, 13 byte |
| 6 | Bagaimana memakai kamus pada teks baru? | `encode` dan `decode`; data validasi kembali utuh, 2,43 byte per token |
| 7 | Seberapa hemat tokenizer kita dibanding tokenizer lain? | BPE kita (1.000) 2,98 token per kata; GPT-2 2,69; Qwen3.5 1,86 |
| 8 | Apa pengaruh ukuran kamus, dan bagaimana menyimpan tokenizer? | kamus 4.000: 2,22 token per kata; disimpan ke `tokenizer/bpe_idwiki_4000.json` |

Setiap angka di halaman ini diberi label **Terukur**, **Rumus**, **Perkiraan**, atau **Literatur**. Artinya dijelaskan di [halaman utama](../index.md).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Token | Satu potongan teks yang diperlakukan model sebagai satu satuan: satu huruf, sebagian kata, satu kata, atau tanda baca. | `' dan'`, `'angk'`, `'.'` |
| Token id | Nomor sebuah token di kamus. Angka inilah yang masuk ke model. | token `'an'` bernomor 256 |
| Tokenizer | Program yang mengubah teks menjadi token id (encode) dan sebaliknya (decode). | fungsi `encode` dan `decode` di Langkah 6 |
| Kamus (vocabulary) | Daftar semua token yang dikenal tokenizer, beserta nomornya. | variabel `vocab2` |
| Ukuran kamus | Jumlah token di kamus. | 1.000 untuk kamus kita; 50.257 untuk GPT-2 |
| Membangun kamus | Menyusun kamus BPE dari data. Di dokumentasi lain sering disebut *training tokenizer*; di halaman ini kata "training" hanya dipakai untuk model. | fungsi `train_bpe` |
| Karakter | Satu huruf, angka, tanda baca, spasi, atau simbol. | `a`, `°`, `德`, `🔥` |
| Bit, byte | Bit adalah satuan data terkecil (0 atau 1). Satu byte = 8 bit, jadi bisa menyimpan 2⁸ = 256 nilai, yaitu 0 sampai 255. | huruf `P` disimpan sebagai byte 80 |
| ASCII | Standar lama yang memberi nomor 0–127 untuk huruf Latin dasar, angka, tanda baca, dan spasi. | `P` = 80, `e` = 101 |
| Unicode | Standar yang memberi nomor unik untuk setiap karakter di semua sistem tulisan, termasuk emoji. Jumlahnya lebih dari 150.000 karakter (Literatur). | |
| UTF-8 | Cara menyimpan karakter Unicode sebagai byte. Karakter ASCII memakai 1 byte; karakter lain 2 sampai 4 byte. | `é` = 2 byte, `≥` = 3 byte |
| Encode, decode | Encode mengubah teks menjadi token id; decode mengubah token id kembali menjadi teks. | Langkah 6 |
| Lossless | Tidak ada informasi yang hilang: `decode(encode(teks))` sama persis dengan `teks`. | diuji di Langkah 6 |
| UNK (unknown) | Token pengganti untuk kata atau karakter yang tidak ada di kamus. Kata aslinya hilang. | word-level di Langkah 7 |
| Char-level, word-level | Tokenisasi satu karakter menjadi satu token, atau satu kata menjadi satu token. | Langkah 7 |
| Subword | Potongan kata: lebih besar dari satu karakter, lebih kecil atau sama dengan satu kata. | `' pemb'`, `'angk'` |
| BPE (Byte Pair Encoding) | Algoritma membangun kamus: mulai dari byte, lalu berulang kali menggabungkan pasangan token bersebelahan yang paling sering muncul. | Langkah 3 sampai 5 |
| Byte-level BPE | BPE yang dimulai dari 256 nilai byte, sehingga teks apa pun bisa ditulis tanpa UNK. Dipakai GPT-2, GPT-4o, Llama, dan Qwen (Literatur). | tokenizer kita |
| Pasangan (pair) | Dua token yang letaknya bersebelahan. | `(97, 110)` artinya `'a'` diikuti `'n'` |
| Merge | Satu kali penggabungan: setiap kemunculan sebuah pasangan diganti dengan satu token baru. | `'a'` + `'n'` menjadi token 256 |
| Daftar merge | Catatan semua merge berurutan. Encode harus menerapkan merge dengan urutan yang sama. | variabel `merges2`, `merges4k` |
| Korpus | Kumpulan teks yang dipakai sebagai bahan. | 221.874 artikel Wikipedia Indonesia |
| Dataset, parquet | Dataset adalah kumpulan data untuk sebuah tugas; parquet adalah format file tabel yang ringkas dan cepat dibaca. | `idwiki_part1.parquet` |
| Data train, data validasi | Data train dipakai untuk membangun kamus. Data validasi adalah teks lain yang tidak ikut dipakai, untuk menguji hasil pada teks baru. | `train_text`, `val_text` |
| Artikel template | Artikel yang dibuat program secara otomatis dengan kalimat yang hampir sama, hanya nama yang berganti. | artikel kumbang famili Cerambycidae |
| Deduplikasi | Membuang dokumen yang identik atau hampir identik dari korpus. | |
| Pre-tokenization | Memotong teks menjadi chunk (kata, angka, tanda baca) sebelum BPE, supaya BPE hanya menggabungkan di dalam satu chunk. | Langkah 5 |
| Chunk | Satu potongan hasil pre-tokenization. | `' tekanan'`, `' 540'`, `','` |
| Regex (regular expression) | Bahasa pola untuk mencari teks. | variabel `PAT` |
| Byte per token | Jumlah byte teks dibagi jumlah token. Makin besar, makin hemat. Disebut juga rasio kompresi. | 2,43 untuk kamus kita |
| Token per kata | Jumlah token dibagi jumlah kata. Makin kecil, makin hemat. | 2,98 untuk kamus kita |
| Embedding, tabel embedding | Tabel di dalam model yang berisi satu baris angka untuk setiap token di kamus. Token id dipakai sebagai nomor baris. | |
| Parameter embedding | Jumlah angka di tabel embedding = ukuran kamus × lebar model. | 1.000 × 256 = 256.000 |
| d_model (lebar model) | Banyaknya angka yang mewakili satu token di dalam model. | 256 di Langkah 8; Modul 2A memakai 384 |
| Context length | Jumlah token maksimum yang bisa dibaca model sekaligus. | |
| Attention | Bagian model yang membandingkan setiap token dengan token sebelumnya. Kerjanya sebanding dengan kuadrat panjang teks. | dibahas di [Modul 3](modul3.md) |
| Inference, streaming | Inference adalah memakai model yang sudah di-train untuk menghasilkan teks; streaming adalah menampilkan hasilnya sedikit demi sedikit. | |
| Special token | Token khusus yang bukan bagian dari teks, misalnya penanda akhir dokumen. | dimatikan di Langkah 7 |
| tiktoken | Pustaka tokenizer dari OpenAI. Intinya ditulis dalam bahasa Rust. | GPT-2, o200k |
| o200k | Nama kamus tokenizer GPT-4o (`o200k_base`), sekitar 200 ribu token. | |
| Hugging Face, `transformers` | Platform berbagi model dan dataset, dan pustaka Python-nya untuk memuat model dan tokenizer. | Qwen3, Qwen3.5 |
| Pretraining, fine-tune | Pretraining adalah training model dari nol; fine-tune adalah melanjutkan training model yang sudah ada. Saat fine-tune, tokenizer ikut model asal. | |
| Cache | Tempat menyimpan hasil yang sudah pernah dihitung, supaya tidak dihitung ulang. | `encode_fast` di Langkah 8 |
| Diminishing returns | Setiap tambahan memberi manfaat yang makin kecil. | Langkah 8 |
| JSON | Format file teks untuk data bertingkat (list, dictionary). | `bpe_idwiki_4000.json` |
| Bits per byte | Ukuran kualitas model bahasa per byte teks, sehingga model dengan tokenizer berbeda bisa dibandingkan. | dipakai di Modul 2A |

## Langkah 1: teks sebagai byte UTF-8

Komputer menyimpan semua data sebagai angka, termasuk teks. Satuan dasarnya adalah **byte** (8 bit), yang bisa menyimpan 256 nilai berbeda, 0 sampai 255. Aturan yang paling umum untuk menerjemahkan karakter menjadi byte adalah **UTF-8**: karakter ASCII (huruf Latin dasar, angka, spasi, tanda baca umum) memakai 1 byte, sedangkan huruf beraksen, simbol, huruf Han, dan emoji memakai 2 sampai 4 byte.

Tokenizer modern (GPT-2, GPT-4o, Llama, Qwen) dimulai dari byte, bukan dari huruf. Hanya ada 256 kemungkinan byte, dan teks apa pun dalam bahasa apa pun bisa ditulis sebagai deretan byte, sehingga tidak pernah ada karakter yang tidak dikenal. Cara ini disebut **byte-level BPE** (Literatur: Radford dkk., 2019).

**Eksperimen:** notebook mengubah kalimat `"Pembangkit listrik tenaga uap"` menjadi byte dengan `text.encode("utf-8")`, lalu mencetak jumlah byte lima karakter contoh dan jumlah karakter serta byte kalimat `"Suhu uap 540°C, tekanan ≥ 16 MPa 🔥"`.

??? example "Kode Langkah 1: teks menjadi byte UTF-8"

    ```python
    text = "Pembangkit listrik tenaga uap"
    ids = list(text.encode("utf-8"))
    print(len(text), len(ids))
    print(ids[:10])
    ```

??? example "Kode Langkah 1: karakter yang memakai lebih dari 1 byte"

    ```python
    for ch in ["a", "é", "°", "≥", "🔥"]:
        b = ch.encode("utf-8")
        print(repr(ch), len(b), list(b))

    t2 = "Suhu uap 540°C, tekanan ≥ 16 MPa 🔥"
    print("\nkarakter:", len(t2), " byte:", len(t2.encode("utf-8")))
    ```

**Hasil (Terukur):** kalimat pertama berisi 29 karakter dan 29 byte; sepuluh byte pertamanya `[80, 101, 109, 98, 97, 110, 103, 107, 105, 116]`, sama dengan nomor ASCII setiap huruf (`P` = 80, `e` = 101). Untuk karakter lain:

| Karakter | Jumlah byte | Nilai byte |
|---|---|---|
| `a` | 1 | 97 |
| `é` | 2 | 195, 169 |
| `°` | 2 | 194, 176 |
| `≥` | 3 | 226, 137, 165 |
| `🔥` | 4 | 240, 159, 148, 165 |

Kalimat kedua berisi 34 karakter tetapi 40 byte.

**Cara membaca hasil:** satu byte hanya bisa menyimpan 256 nilai, sedangkan Unicode berisi lebih dari 150.000 karakter (Literatur). Karena itu UTF-8 memakai beberapa byte untuk karakter di luar ASCII. Kalimat kedua lebih panjang 6 byte daripada jumlah karakternya: `°` menambah 1 byte, `≥` menambah 2 byte, dan `🔥` menambah 3 byte, total 1 + 2 + 3 = 6 (Rumus).

Byte juga bisa diubah kembali menjadi teks. Notebook mengubah `"°C"` menjadi byte `[194, 176, 67]`, membuang byte pertama, lalu men-decode sisanya. Hasilnya `�C` (Terukur): byte 176 sendirian bukan karakter UTF-8 yang sah.

??? example "Kode Langkah 1: byte kembali menjadi teks, dan karakter yang terpotong"

    ```python
    print(bytes(ids).decode("utf-8"))

    # Bagaimana kalau byte-nya terpotong di tengah satu karakter?
    b = "°C".encode("utf-8")
    print(list(b))
    print(b[1:].decode("utf-8", errors="replace"))
    ```

!!! warning "Jebakan umum"
    Satu karakter bisa terbelah di dua token. Model mengeluarkan token satu per satu, dan kalau satu karakter terbelah, token pertama saja tidak bisa ditampilkan dengan benar dan muncul sebagai `�`. Program yang menampilkan hasil model secara streaming harus menunggu sampai byte sebuah karakter lengkap. Contoh nyatanya terlihat di Langkah 6.

Byte bisa langsung dipakai sebagai token, dengan kamus 256 token dan tanpa karakter yang tidak dikenal. Kekurangannya, teks menjadi sangat panjang. Di data validasi Langkah 7, satu kata rata-rata sama dengan 201.484 byte / 27.805 kata = 7,2 byte, termasuk spasi (Rumus dari angka Terukur). Teks 1.000 kata menjadi sekitar 7.200 token, dan satu byte hampir tidak punya makna sendiri. BPE mengatasi masalah ini dengan menggabungkan byte yang sering muncul bersama menjadi token yang lebih panjang.

## Langkah 2: membaca korpus Wikipedia Indonesia

Kamus BPE dibangun dari contoh teks, yaitu **korpus**. Token yang masuk ke kamus adalah potongan yang sering muncul di korpus, jadi isi korpus menentukan isi kamus. Di modul ini korpusnya adalah file `Dataset/idwiki_part1.parquet`, berisi artikel Wikipedia bahasa Indonesia dengan kolom `id`, `url`, `title`, `text`.

**Eksperimen:** notebook membaca file dengan pandas, menghitung panjang setiap artikel, lalu mengacak urutan artikel dengan seed 42 dan mengambil dua sampel yang tidak saling tumpang tindih: data train sekitar 1 juta karakter untuk membangun kamus, dan data validasi sekitar 200 ribu karakter dari artikel sesudahnya. Kita memakai sampel karena BPE yang ditulis dengan Python murni lambat.

??? example "Kode Langkah 2: membaca file parquet"

    ```python
    import pandas as pd

    df = pd.read_parquet("Dataset/idwiki_part1.parquet")
    print(df.shape)
    print(df.columns.tolist())
    print("\n==", df.iloc[0]["title"], "==")
    print(df.iloc[0]["text"][:400])
    ```

??? example "Kode Langkah 2: statistik panjang artikel"

    ```python
    df["n_char"] = df["text"].str.len()
    print(df["n_char"].describe().round(0))
    print(f"\ntotal karakter: {df['n_char'].sum():,}")
    ```

??? example "Kode Langkah 2: mengambil sampel train dan validasi"

    ```python
    s = df.sample(frac=1, random_state=42).reset_index(drop=True)   # acak urutan artikel

    def take(start, budget):
        out, n, i = [], 0, start
        while n < budget:
            out.append(s.at[i, "text"]); n += len(s.at[i, "text"]); i += 1
        return "\n\n".join(out), i

    train_text, nxt = take(0, 1_000_000)
    val_text, _     = take(nxt, 200_000)
    print(f"train: {nxt} artikel, {len(train_text):,} karakter, {len(train_text.encode('utf-8')):,} byte")
    print(f"val  : {len(val_text):,} karakter")
    print("karakter unik di train:", len(set(train_text)))
    print(repr(train_text[:200]))
    ```

**Hasil (Terukur):**

| Statistik korpus | Nilai (karakter) |
|---|---|
| jumlah artikel | 221.874 |
| rata-rata panjang | 1.279 |
| median | 563 |
| 25% artikel lebih pendek dari | 438 |
| 75% artikel lebih pendek dari | 1.067 |
| terpendek | 8 |
| terpanjang | 215.523 |
| total seluruh korpus | 283.772.747 |

| Sampel | Nilai |
|---|---|
| artikel train | 838 |
| karakter train | 1.001.954 |
| byte train | 1.004.901 |
| karakter validasi | 200.865 |
| karakter unik di train | 449 |

**Cara membaca hasil:**

- Rata-rata (1.279) jauh lebih besar dari median (563): sebagian besar artikel pendek, tetapi sedikit artikel yang sangat panjang menarik rata-rata ke atas.
- Jumlah byte hanya 0,3% lebih banyak dari jumlah karakter (1.004.901 / 1.001.954 = 1,0029, Rumus). Hampir semua karakter di Wikipedia Indonesia adalah ASCII.
- Ada 449 karakter unik, padahal huruf, angka, dan tanda baca umum hanya sekitar 100. Sisanya karakter dari artikel tentang negara lain (huruf Han, Hangul) dan simbol seperti `£` dan `°`. Karakter jarang seperti ini akan tetap menjadi byte terpisah, dan itu aman karena byte apa pun tetap bisa ditulis.
- Artikel diacak dulu karena file parquet tidak tersusun acak; artikel pertama di file adalah artikel asteroid `2013 AB43`. Tanpa diacak, kamus akan mempelajari pola satu jenis artikel. Data validasi berisi artikel yang berbeda dari data train, supaya pengujiannya jujur.

## Langkah 3: menghitung pasangan yang paling sering muncul

BPE menyusun kamus dengan cara yang mirip orang membuat singkatan saat mencatat: potongan yang paling sering ditulis diberi singkatan lebih dulu. Algoritmanya:

1. Mulai dari teks dalam bentuk byte. Kamus awal berisi 256 token, satu untuk setiap nilai byte.
2. Hitung semua pasangan token yang bersebelahan dan berapa kali setiap pasangan muncul.
3. Ambil pasangan yang paling sering muncul, misalnya `a` diikuti `n`. Jadikan satu token baru `an`, dan ganti setiap kemunculannya di teks. Langkah ini disebut **merge**.
4. Ulangi langkah 2 dan 3. Token baru bisa digabung lagi, misalnya `ma` + `k` menjadi `mak`.

```mermaid
flowchart LR
  A[teks sebagai byte] --> B[hitung semua pasangan bersebelahan]
  B --> C[pilih pasangan tersering]
  C --> D[ganti dengan token baru, id 256, 257, ...]
  D --> E{kamus sudah penuh?}
  E -- belum --> B
  E -- sudah --> F[daftar merge berurutan = tokenizer]
```

Langkah 3 menulis bagian "hitung" dengan fungsi `get_stats(ids)`, yang mengembalikan dictionary `{pasangan: jumlah kemunculan}`.

**Eksperimen:** `get_stats` dijalankan pada contoh kecil `"makan makanan dimakan"`, lalu pada seluruh data train (1.004.901 byte), dengan waktu diukur memakai `bench`.

??? example "Kode Langkah 3: get_stats pada contoh kecil"

    ```python
    def get_stats(ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    toy = list("makan makanan dimakan".encode("utf-8"))
    stats = get_stats(toy)
    top = sorted(stats.items(), key=lambda kv: kv[1], reverse=True)[:6]
    for (a, b), n in top:
        print(repr(chr(a) + chr(b)), (a, b), n)
    ```

??? example "Kode Langkah 3: get_stats pada data train"

    ```python
    train_ids = list(train_text.encode("utf-8"))

    t = bench(lambda: get_stats(train_ids), warmup=1, iters=3)
    stats = get_stats(train_ids)
    print(f"{len(train_ids):,} byte → {len(stats):,} pasangan unik, waktu {t*1000:.0f} ms\n")

    top = sorted(stats.items(), key=lambda kv: kv[1], reverse=True)[:10]
    for (a, b), n in top:
        print(repr(bytes([a, b]).decode("utf-8", errors="replace")), (a, b), f"{n:,}")
    ```

**Hasil (Terukur):** pada contoh kecil, pasangan teratas adalah `'an'` (4 kali), lalu `'ma'`, `'ak'`, dan `'ka'` (masing-masing 3 kali). Pada data train, ada 4.518 pasangan unik, dihitung dalam 90 ms. Sepuluh pasangan teratas:

| Pasangan | Jumlah | Pasangan | Jumlah |
|---|---|---|---|
| `'an'` | 33.221 | `'ng'` | 15.737 |
| `'n '` | 20.244 | `'da'` | 14.543 |
| `'a '` | 17.167 | `' d'` | 14.202 |
| `'er'` | 16.105 | `'en'` | 11.591 |
| `'i '` | 15.892 | `'ar'` | 11.248 |

**Cara membaca hasil:**

- `'an'` paling sering muncul karena imbuhan `-an`, `-kan`, `pe-an`, `ke-an` (misalnya `pembangkitan`, `digunakan`) dan kata umum seperti `dan`, `yang`, `dengan`.
- Ada 256 × 256 = 65.536 pasangan byte yang mungkin (Rumus), tetapi hanya 4.518 yang muncul. Ketidakmerataan inilah yang dimanfaatkan BPE, dengan prinsip yang sama seperti kompresi file ZIP.
- Spasi juga sebuah byte (nilai 32), jadi pasangan seperti `'n '` ikut dihitung. Empat dari sepuluh pasangan teratas mengandung spasi. Kalau BPE terus menggabungkan pasangan seperti ini, bisa terbentuk token yang berisi ujung satu kata dan awal kata berikutnya. Masalah ini muncul di Langkah 5.

## Langkah 4: menggabungkan satu pasangan (merge)

Fungsi `merge(ids, pair, idx)` membaca `ids` dari kiri ke kanan. Kalau dua token berurutan sama dengan `pair`, keduanya diganti dengan `idx` dan pembacaan melompat 2 posisi; kalau tidak, token disalin apa adanya. Token baru diberi nomor mulai dari 256, karena nomor 0–255 sudah dipakai byte. Contoh: `merge([5, 6, 6, 7, 9, 1], (6, 7), 99)` menghasilkan `[5, 6, 99, 9, 1]` (Terukur).

??? example "Kode Langkah 4: fungsi merge"

    ```python
    def merge(ids, pair, idx):
        new, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new.append(idx)      # pasangan ketemu → ganti dengan token baru
                i += 2               # lompati kedua anggotanya
            else:
                new.append(ids[i])
                i += 1
        return new

    print(merge([5, 6, 6, 7, 9, 1], (6, 7), 99))
    ```

**Eksperimen:** notebook menjalankan 4 putaran hitung-lalu-gabung pada `"makan makanan dimakan"` (21 byte), lalu satu merge `'an'` pada seluruh data train.

??? example "Kode Langkah 4: empat merge pada contoh kecil"

    ```python
    vocab = {i: bytes([i]) for i in range(256)}     # 0..255 = byte asli

    ids = list("makan makanan dimakan".encode("utf-8"))
    print("awal:", len(ids), "token\n")

    for k in range(4):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)              # pasangan paling sering
        idx = 256 + k
        ids = merge(ids, pair, idx)
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
        print(f"merge {k+1}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} → {idx} = {vocab[idx]!r}  ({stats[pair]}×)")
        print("   ", [vocab[t].decode("utf-8") for t in ids], len(ids), "token")
    ```

**Hasil pada contoh kecil (Terukur):**

| Merge | Pasangan | Token baru | Muncul | Jumlah token sesudahnya |
|---|---|---|---|---|
| awal | | | | 21 |
| 1 | `'a'` + `'n'` | 256 = `'an'` | 4 kali | 17 |
| 2 | `'m'` + `'a'` | 257 = `'ma'` | 3 kali | 14 |
| 3 | `'ma'` + `'k'` | 258 = `'mak'` | 3 kali | 11 |
| 4 | `'mak'` + `'an'` | 259 = `'makan'` | 3 kali | 8 |

<div class="viz" data-viz="bpe"></div>

??? example "Kode Langkah 4: satu merge pada data train"

    ```python
    train_ids = list(train_text.encode("utf-8"))
    merged = merge(train_ids, (97, 110), 256)          # 'an' → 256
    print(f"sebelum: {len(train_ids):,}   sesudah: {len(merged):,}   berkurang: {len(train_ids) - len(merged):,}")

    t = bench(lambda: merge(train_ids, (97, 110), 256), warmup=1, iters=3)
    print(f"waktu satu merge: {t*1000:.0f} ms")
    ```

**Hasil pada data train (Terukur):** jumlah token turun dari 1.004.901 menjadi 971.680, berkurang 33.221. Satu merge butuh 73 ms.

**Cara membaca hasil:** pada merge 3 dan 4, token hasil merge sebelumnya digabung lagi, sehingga `'makan'` berisi 5 byte. Jadi panjang token BPE tidak tetap 2 byte, walaupun setiap merge hanya menggabungkan dua token. Di data train, pengurangan 33.221 token sama persis dengan jumlah kemunculan `'an'` di Langkah 3, karena setiap kemunculan mengubah 2 token menjadi 1. Satu putaran BPE (hitung lalu gabung) di data ini butuh sekitar 90 + 73 = 163 ms (Rumus dari angka Terukur).

## Langkah 5: membangun kamus BPE

Membangun kamus berarti menjalankan `get_stats` dan `merge` bergantian berulang kali, sambil mencatat setiap merge secara berurutan. Di dokumentasi lain proses ini disebut *training tokenizer*, tetapi caranya sangat berbeda dari training model:

| | Membangun kamus BPE (Modul 1) | Training model (Modul 2A dan seterusnya) |
|---|---|---|
| Caranya | menghitung pasangan terbanyak, lalu menggabungkannya | mengubah jutaan weight sedikit demi sedikit berdasarkan gradient |
| Ada loss, learning rate, GPU? | tidak | ya |
| Hasilnya | daftar merge dan kamus | weight jaringan saraf |
| Hasil selalu sama kalau datanya sama? | ya | tidak, bergantung seed |

### 5a. Kamus 1.000 token tanpa pre-tokenization

**Eksperimen:** fungsi `train_bpe(text, vocab_size)` menjalankan `vocab_size - 256` putaran. Untuk target 1.000 token, jumlah merge-nya 1.000 − 256 = 744 (Rumus). Fungsi ini dijalankan pada `train_text`.

??? example "Kode Langkah 5a: fungsi train_bpe"

    ```python
    def train_bpe(text, vocab_size, verbose_every=100):
        ids = list(text.encode("utf-8"))                  # mulai dari byte
        merges = {}                                       # (a, b) -> id baru, urutan penting
        vocab = {i: bytes([i]) for i in range(256)}       # id -> byte
        for k in range(vocab_size - 256):
            stats = get_stats(ids)                        # langkah 3: hitung
            pair = max(stats, key=stats.get)              #   pilih yang paling sering
            idx = 256 + k
            ids = merge(ids, pair, idx)                   # langkah 4: gabung
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if (k + 1) % verbose_every == 0:
                print(f"merge {k+1:4d}/{vocab_size-256}: {vocab[idx]!r:18} ({stats[pair]:,}×)  token: {len(ids):,}")
        return merges, vocab, ids
    ```

??? example "Kode Langkah 5a: membangun kamus 1.000 token"

    ```python
    t0 = time.perf_counter()
    merges, vocab, bpe_ids = train_bpe(train_text, vocab_size=1000)
    print(f"\nwaktu latih: {time.perf_counter() - t0:.0f} detik")

    n_byte = len(train_text.encode("utf-8"))
    print(f"{n_byte:,} byte → {len(bpe_ids):,} token  (1 token ≈ {n_byte/len(bpe_ids):.2f} byte)")

    print("\n20 merge pertama:")
    print([vocab[256 + k].decode("utf-8", errors="replace") for k in range(20)])
    ```

**Hasil (Terukur):**

| Merge ke- | Token yang dibuat | Muncul | Jumlah token sesudahnya |
|---|---|---|---|
| 100 | `'ro'` | 1.186 kali | 605.554 |
| 200 | `'an, '` | 529 kali | 527.438 |
| 300 | `' K'` | 330 kali | 486.596 |
| 400 | `'er '` | 256 kali | 457.863 |
| 500 | `'asion'` | 198 kali | 435.522 |
| 600 | `'anet'` | 160 kali | 417.819 |
| 700 | `'it '` | 142 kali | 402.655 |

Waktu 78 detik. Hasil akhir: 1.004.901 byte menjadi 396.635 token, atau 1 token ≈ 2,53 byte.

**Cara membaca hasil:** teks yang sama sekarang ditulis dengan 39% dari jumlah token semula (396.635 / 1.004.901, Rumus). Pengurangan per 100 merge makin kecil: dari merge 0 sampai 100 jumlah token turun 399.347, dari merge 600 sampai 700 hanya 15.164 (Rumus). Pasangan yang paling sering sudah digabung lebih dulu. Waktu 78 detik lebih cepat dari perkiraan 744 × 163 ms = 121 detik (Rumus), karena teks makin pendek setelah setiap merge. Beberapa token berisi huruf diikuti spasi atau koma, seperti `'an, '` dan `'er '`.

### 5b. Masalah: token sepanjang beberapa kalimat

Kamus dibangun dari data, jadi keanehan di data ikut masuk ke kamus. Notebook mengurutkan token dari yang paling panjang.

??? example "Kode Langkah 5b: sepuluh token terpanjang"

    ```python
    terpanjang = sorted(vocab.values(), key=len, reverse=True)[:10]
    for v in terpanjang:
        teks = v.decode("utf-8", errors="replace")
        print(f"{len(v):4d} byte | {teks[:90]!r}")
    ```

**Hasil (Terukur):** token terpanjang berisi 279 byte, potongan kalimat `'ordo Coleoptera, kelas Insecta, filum Arthropoda, dan kingdom Animalia.\n\nLarva kumbang ini'`. Sembilan token berikutnya (141 sampai 192 byte) semuanya diawali kalimat yang sama: `'ini biasanya mengebor ke dalam kayu dan dapat menyebabkan kerusakan pada batang kayu hidup'`.

**Cara membaca hasil:** Wikipedia bahasa Indonesia punya banyak artikel template, misalnya artikel kumbang famili Cerambycidae yang dibuat program dengan kalimat yang hampir sama. Di sampel train, 151 dari 838 artikel menyebut kata `Cerambycidae`, yaitu 18% (Terukur dengan hitungan terpisah di luar notebook; persentasenya Rumus). BPE tidak mengenal batas kata. BPE hanya melihat bahwa sebuah urutan byte muncul berulang kali, lalu terus menggabungkannya sampai satu kalimat template menjadi satu token.

Ada masalah kedua. Bagi `train_bpe`, spasi hanyalah byte biasa, jadi BPE boleh membentuk token `'an d'`, yang berisi ujung kata `makanan`, spasi, dan awal kata `dan`. Aturan yang kita inginkan: spasi hanya boleh ada di awal token (`' dan'`). Fungsi `count_cross_word` memeriksa setiap token baru terhadap aturan ini. Sel itu tidak punya output tersimpan di notebook; saat kode yang sama dijalankan ulang secara terpisah dengan data dan seed yang sama, hasilnya 332 dari 744 token baru melanggar aturan, yaitu 45% (Terukur, run terpisah; persentasenya Rumus). Contohnya `'a '`, `'an '`, `'yang '`, dan `'an d'`. Run terpisah itu menghasilkan jumlah token yang sama persis (396.635), jadi datanya identik.

??? example "Kode Langkah 5b: menghitung token yang berisi bagian dari dua kata"

    ```python
    def count_cross_word(v):
        t = v[1:] if v[:1] == b" " else v              # spasi di depan boleh → buang dulu
        return any(ch in t for ch in b" \n\t") and t.strip() != b""   # masih ada spasi di tengah/akhir?

    pelanggar = [v for k, v in vocab.items() if k >= 256 and count_cross_word(v)]
    print(f"{len(pelanggar)} dari {len(vocab) - 256} token baru berisi potongan dua kata")
    print([v.decode("utf-8", errors="replace") for v in pelanggar[:15]])
    ```

Dua perbaikan yang umum dipakai: **pre-tokenization**, yaitu memotong teks per kata dulu sebelum BPE (dipakai GPT-2 dan tokenizer sesudahnya, Literatur: Radford dkk., 2019), dan **deduplikasi**, yaitu membuang dokumen yang identik atau hampir identik sebelum kamus dibangun. Modul ini mengerjakan yang pertama.

### 5c. Aturan pemotong kata (regex)

Pre-tokenization memotong teks menjadi **chunk** dengan **regex**, lalu BPE hanya boleh menggabungkan token di dalam satu chunk. Pola `PAT` punya 5 alternatif; di setiap posisi teks, alternatif dicoba dari kiri ke kanan dan yang pertama cocok dipakai:

| Pola | Artinya | Contoh chunk |
|---|---|---|
| ` ?\p{L}+` | spasi (boleh ada, boleh tidak) diikuti satu huruf atau lebih, dari sistem tulisan apa pun | `' tekanan'` |
| ` ?\p{N}+` | spasi (boleh ada, boleh tidak) diikuti satu angka atau lebih | `' 540'` |
| ` ?[^\s\p{L}\p{N}]+` | spasi (boleh ada, boleh tidak) diikuti tanda baca atau simbol | `','`, `' ≥'` |
| `\s+(?!\S)` | deretan spasi atau baris baru, kecuali karakter terakhirnya kalau sesudahnya ada kata | `'\n'` |
| `\s+` | sisa spasi atau baris baru | `'\n'` |

Spasi ditempelkan di depan kata, jadi `" tekanan"` menjadi satu chunk. Huruf, angka, dan tanda baca selalu dipisah, jadi token seperti `'an, '` tidak bisa terbentuk lagi. Pola regex GPT-2 sama dengan pola ini, ditambah aturan khusus untuk singkatan bahasa Inggris seperti `'s` dan `'ll` (Literatur), yang tidak dibutuhkan untuk bahasa Indonesia. Pola `\p{L}` butuh paket `regex`, karena modul `re` bawaan Python tidak mendukungnya.

??? example "Kode Langkah 5c: pola PAT pada kalimat contoh"

    ```python
    import regex as re

    PAT = re.compile(r""" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    print(PAT.findall("Suhu uap 540°C, tekanan ≥ 16 MPa.\n\nPLTU Suralaya"))
    ```

??? example "Kode Langkah 5c: memotong data train dan menghitung chunk unik"

    ```python
    from collections import Counter

    chunks = PAT.findall(train_text)
    word_freq = Counter(chunks)
    print(f"total potongan: {len(chunks):,}   potongan unik: {len(word_freq):,}")
    print(word_freq.most_common(10))
    ```

**Hasil (Terukur):** potongan kalimat `"Suhu uap 540°C, tekanan ≥ 16 MPa."` adalah `'Suhu'`, `' uap'`, `' 540'`, `'°'`, `'C'`, `','`, `' tekanan'`, `' ≥'`, `' 16'`, `' MPa'`, `'.'`. Seluruh data train terpotong menjadi 186.627 chunk, tetapi hanya 25.739 yang unik. Chunk terbanyak: `'\n'` (13.138 kali), `'.'` (8.571), `','` (7.638), `' dan'` (3.239), `' yang'` (3.078).

**Cara membaca hasil:** jumlah chunk unik sekitar 7 kali lebih sedikit dari jumlah chunk total (186.627 / 25.739 = 7,3, Rumus). Ini dipakai untuk mempercepat pembangunan kamus: daripada memproses 3.078 salinan `' yang'` satu per satu, cukup proses `' yang'` sekali, lalu kalikan hitungan pasangannya dengan 3.078.

### 5d. Kamus 1.000 token dengan pre-tokenization

**Eksperimen:** fungsi `train_bpe_chunks` mengikuti alur yang sama dengan `train_bpe`, tetapi menghitung pasangan hanya di dalam setiap chunk unik, dikalikan frekuensi chunk itu. Target (1.000 token) dan data (`train_text`) sama dengan Langkah 5a. Satu-satunya perbedaan adalah pre-tokenization.

??? example "Kode Langkah 5d: fungsi train_bpe_chunks"

    ```python
    def train_bpe_chunks(text, vocab_size, verbose_every=100):
        word_freq = Counter(PAT.findall(text))
        words = {w: list(w.encode("utf-8")) for w in word_freq}   # kata unik -> deret token
        merges, vocab = {}, {i: bytes([i]) for i in range(256)}

        def total_token():
            return sum(len(words[w]) * f for w, f in word_freq.items())

        for k in range(vocab_size - 256):
            stats = {}
            for w, ids in words.items():                  # hitung pasangan DI DALAM tiap kata
                f = word_freq[w]
                for pair in zip(ids, ids[1:]):
                    stats[pair] = stats.get(pair, 0) + f  # dikalikan frekuensi kata
            pair = max(stats, key=stats.get)
            idx = 256 + k
            for w in words:                               # gabung di setiap kata
                words[w] = merge(words[w], pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if (k + 1) % verbose_every == 0:
                print(f"merge {k+1:4d}/{vocab_size-256}: {vocab[idx]!r:18} ({stats[pair]:,}×)  token: {total_token():,}")
        return merges, vocab, total_token()
    ```

??? example "Kode Langkah 5d: membangun dan membandingkan kamus"

    ```python
    t0 = time.perf_counter()
    merges2, vocab2, n_token2 = train_bpe_chunks(train_text, vocab_size=1000)
    print(f"\nwaktu latih: {time.perf_counter() - t0:.0f} detik")

    print(f"\n{'':22}{'5b (tanpa potong)':>20}{'5c (potong kata)':>20}")
    print(f"{'jumlah token':22}{len(bpe_ids):>20,}{n_token2:>20,}")
    print(f"{'byte per token':22}{n_byte/len(bpe_ids):>20.2f}{n_byte/n_token2:>20.2f}")

    print("\n20 merge pertama:")
    print([vocab2[256 + k].decode("utf-8", errors="replace") for k in range(20)])
    print("\n10 token terpanjang:")
    for v in sorted(vocab2.values(), key=len, reverse=True)[:10]:
        print(f"{len(v):4d} byte | {v.decode('utf-8', errors='replace')!r}")
    ```

??? example "Kode Langkah 5d: menghitung token lintas kata di kedua kamus"

    ```python
    pelanggar2 = [v for k, v in vocab2.items() if k >= 256 and count_cross_word(v)]
    print(f"5b: {len(pelanggar)} token berisi potongan dua kata")
    print(f"5c: {len(pelanggar2)} token berisi potongan dua kata")
    ```

**Hasil (Terukur):**

| | Langkah 5a, tanpa pre-tokenization | Langkah 5d, dengan pre-tokenization |
|---|---|---|
| waktu membangun kamus | 78 detik | 32 detik |
| jumlah token di data train | 396.635 | 404.851 |
| byte per token | 2,53 | 2,48 |
| token terpanjang | potongan kalimat, 279 byte | `' Cerambycidae'`, 13 byte |
| token yang berisi bagian dari dua kata | 332 dari 744 (run terpisah) | 0 (run terpisah) |

Token terpanjang lainnya juga kata utuh: `' menyebabkan'` (12 byte), `' Arthropoda'`, `' Coleoptera'`, `' Tavakilian'`, `' Sabaruddin'` (masing-masing 11 byte).

**Cara membaca hasil:**

- Token terpanjang sekarang kata utuh yang wajar. Hasil 0 pelanggar sudah pasti dari cara kerjanya: setiap chunk berisi paling banyak satu kata dengan spasi hanya di depan, dan BPE tidak boleh menggabungkan antar chunk.
- Kompresinya sedikit lebih buruk (2,48 dibanding 2,53 byte per token), karena token seperti `'yang '` dan `'an d'` tidak boleh dibuat lagi. Kita tetap memilih versi ini, karena kamus akan dipakai untuk teks lain. Token berisi kalimat template hanya berguna di data train.
- Waktu membangun kamus 2,4 kali lebih cepat (78 / 32, Rumus), karena pasangan dihitung per chunk unik.
- `' Cerambycidae'`, `' Arthropoda'`, `' Coleoptera'`, dan `' Tavakilian'` (nama peneliti di artikel kumbang) masih masuk sepuluh besar. Pre-tokenization tidak menghapus pengaruh artikel template; yang bisa menghapusnya adalah deduplikasi.

Hasil langkah ini, `merges2` (daftar merge berurutan) dan `vocab2` (arti setiap token dalam byte), dipakai di Langkah 6 dan 7.

## Langkah 6: memakai kamus (`encode` dan `decode`)

Kamus baru berguna kalau bisa dipakai pada teks apa pun. Untuk itu kita butuh dua fungsi:

- **decode:** cari arti setiap id di `vocab2` dalam bentuk byte, sambung semua byte, baru ubah ke teks. Byte disambung dulu karena satu karakter multi-byte bisa terbelah di dua token (Langkah 1).
- **encode:** potong teks dengan `PAT` yang sama seperti saat kamus dibangun, lalu di setiap chunk gabungkan pasangan yang ada di daftar merge, sampai tidak ada lagi yang bisa digabung. Kalau ada beberapa pasangan yang bisa digabung, yang dipilih adalah pasangan yang paling awal dibuat (nomor terkecil di `merges2`). Token yang dibuat belakangan tersusun dari token yang lebih dulu, jadi urutannya tidak boleh diacak.

Syarat wajib tokenizer: `decode(encode(teks)) == teks`. Tokenizer yang memenuhi syarat ini disebut **lossless**.

??? example "Kode Langkah 6: fungsi decode"

    ```python
    def decode(ids):
        data = b"".join(vocab2[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    print(decode([80, 101, 109, 98, 97, 110, 103, 107, 105, 116]))   # id 0-255 = byte biasa
    print(decode([256, 257, 258]))                                    # tiga token pertama hasil merge
    ```

**Eksperimen 1:** meng-encode chunk `" pembangkitan"` (13 byte) sambil mencetak setiap merge.

??? example "Kode Langkah 6: fungsi encode_chunk"

    ```python
    def encode_chunk(b, tampilkan=False):
        ids = list(b)                                   # mulai dari byte
        while len(ids) >= 2:
            stats = get_stats(ids)                      # pasangan bersebelahan (fungsi langkah 3)
            pair = min(stats, key=lambda p: merges2.get(p, float("inf")))   # yang paling awal dibuat
            if pair not in merges2:
                break                                   # tidak ada lagi yang bisa digabung
            ids = merge(ids, pair, merges2[pair])       # fungsi langkah 4
            if tampilkan:
                print(f"merge #{merges2[pair]:4d} → {[vocab2[i].decode('utf-8', errors='replace') for i in ids]}")
        return ids

    hasil = encode_chunk(" pembangkitan".encode("utf-8"), tampilkan=True)
    ```

**Hasil (Terukur):**

| Merge nomor | Potongan sesudahnya |
|---|---|
| 256 `an` | `' ', 'p', 'e', 'm', 'b', 'an', 'g', 'k', 'i', 't', 'an'` |
| 264 `ang` | `' ', 'p', 'e', 'm', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 266 `' p'` | `' p', 'e', 'm', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 278 `em` | `' p', 'em', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 303 `it` | `' p', 'em', 'b', 'ang', 'k', 'it', 'an'` |
| 349 `emb` | `' p', 'emb', 'ang', 'k', 'it', 'an'` |
| 638 `angk` | `' p', 'emb', 'angk', 'it', 'an'` |
| 928 `' pemb'` | `' pemb', 'angk', 'it', 'an'`, yaitu 4 token |

**Cara membaca hasil:** nomor merge selalu naik. Merge 638 (`'ang'` + `'k'`) baru bisa terjadi setelah merge 264 membentuk `'ang'`, dan merge 264 sendiri membutuhkan `'an'` dari merge 256. Kalau urutannya diacak, `'angk'` tidak akan terbentuk.

**Eksperimen 2:** meng-encode tiga kalimat dengan `encode`.

??? example "Kode Langkah 6: fungsi encode pada tiga kalimat"

    ```python
    def encode(text):
        ids = []
        for chunk in PAT.findall(text):                 # potong per kata (sama seperti 5c)
            ids.extend(encode_chunk(chunk.encode("utf-8")))
        return ids

    for kalimat in ["Pembangkit listrik tenaga uap",
                    "PLTU Suralaya memakai batubara sebagai bahan bakar boiler.",
                    "makanan dan minuman"]:
        ids = encode(kalimat)
        potongan = [vocab2[i].decode("utf-8", errors="replace") for i in ids]
        print(f"{len(kalimat.encode('utf-8')):3d} byte → {len(ids):3d} token | {potongan}")
    ```

**Hasil (Terukur):**

| Kalimat | Byte | Token | Potongan |
|---|---|---|---|
| `Pembangkit listrik tenaga uap` | 29 | 14 | `'P', 'emb', 'angk', 'it', ' l', 'ist', 'r', 'ik', ' t', 'en', 'aga', ' ', 'u', 'ap'` |
| kalimat tentang PLTU berbahan bakar batubara dengan boiler | 58 | 25 | `PLTU` menjadi `'P', 'L', 'T', 'U'`; `boiler` menjadi `' b', 'o', 'il', 'er'` |
| `makanan dan minuman` | 19 | 8 | `'m', 'akan', 'an', ' dan', ' m', 'in', 'um', 'an'` |

**Cara membaca hasil:** `' dan'` sekarang satu token utuh, dan token `'an d'` tidak ada lagi. Istilah teknis seperti `PLTU` menjadi satu token per huruf, dan `boiler` menjadi 4 token. Kamus 1.000 token yang dibangun dari Wikipedia umum belum mengenal istilah ini; Langkah 8 menguji apakah kamus yang lebih besar menolong.

**Eksperimen 3:** meng-encode seluruh `val_text`, memeriksa apakah hasil decode sama persis, lalu menguji kalimat berisi `°`, `≥`, `🔥`, dan huruf Han `德`, termasuk setelah token terakhirnya dibuang.

??? example "Kode Langkah 6: uji pada data validasi"

    ```python
    t0 = time.perf_counter()
    val_ids = encode(val_text)
    print(f"waktu encode val: {time.perf_counter() - t0:.2f} detik")

    print("decode(encode(val)) == val :", decode(val_ids) == val_text)

    n_byte_val = len(val_text.encode("utf-8"))
    print(f"\nbyte per token  train: {n_byte / n_token2:.2f}   val: {n_byte_val / len(val_ids):.2f}")

    aneh = "Suhu uap 540°C, tekanan ≥ 16 MPa 🔥 德"
    print("\nteks aneh aman:", decode(encode(aneh)) == aneh)
    print("buang 1 token terakhir:", decode(encode(aneh)[:-1]))
    ```

**Hasil (Terukur):**

| Pemeriksaan | Hasil |
|---|---|
| waktu encode data validasi | 0,26 detik |
| `decode(encode(val)) == val` | `True` |
| byte per token di data train | 2,48 |
| byte per token di data validasi | 2,43 |
| kalimat berkarakter khusus kembali utuh | `True` |
| setelah token terakhir dibuang | `Suhu uap 540°C, tekanan ≥ 16 MPa 🔥 �` |

**Cara membaca hasil:** tokenizer kita lossless: seluruh data validasi kembali sama persis. Di teks baru, kompresinya sedikit lebih rendah dari di data train (2,43 dibanding 2,48 byte per token). Selisihnya kecil, jadi kamus ini berlaku juga untuk teks yang tidak ikut membangunnya. Huruf `德` memakai 3 byte dan tidak punya token sendiri di kamus, jadi tersimpan sebagai 3 token byte. Setelah token terakhir dibuang, hanya 2 dari 3 byte yang tersisa, dan hasil decode menampilkan `�`. Ini masalah karakter terbelah dari Langkah 1, sekarang pada tokenizer yang sebenarnya.

## Langkah 7: membandingkan cara tokenisasi

Langkah ini menjawab pertanyaan pertama modul dengan angka. Semua tokenizer diuji pada data yang sama (`val_text`: 27.805 kata, 201.484 byte) dengan fungsi pengukur yang sama.

| Tokenizer | Cara memotong | Kamus |
|---|---|---|
| char-level | satu karakter = satu token | karakter unik di `train_text`, ditambah 1 token UNK |
| word-level (1.000) | satu chunk regex = satu token | 1.000 chunk terbanyak di `train_text`, ditambah UNK |
| word-level (semua) | satu chunk regex = satu token | semua chunk unik di `train_text`, ditambah UNK |
| BPE kita (1.000) | subword, Langkah 5d dan 6 | 1.000 token dari `train_text` |
| GPT-2 | byte-level BPE, kamus dari teks yang sebagian besar berbahasa Inggris (Literatur) | sekitar 50 ribu token |
| Qwen3 | byte-level BPE multibahasa | sekitar 152 ribu token |
| o200k (GPT-4o) | byte-level BPE multibahasa | sekitar 200 ribu token |
| Qwen3.5 | byte-level BPE multibahasa, generasi lebih baru dari Qwen3 | sekitar 248 ribu token |

GPT-2 dan o200k dimuat dengan `tiktoken`. Qwen3 dan Qwen3.5 dimuat dengan `AutoTokenizer` dari `transformers`; yang dimuat hanya file tokenizer, bukan weight model. Special token dimatikan untuk semua tokenizer, jadi perbandingannya setara. Jumlah kata dihitung dengan `val_text.split()`, definisi sederhana yang sama untuk semua.

### 7a. Char-level dan word-level

Dua tokenizer paling sederhana ini menjadi pembanding. Karakter atau kata yang tidak ada di kamus diganti token **UNK**, dan kata aslinya hilang. BPE tidak pernah butuh UNK karena dimulai dari byte.

??? example "Kode Langkah 7a: tokenizer char-level dan word-level"

    ```python
    # char-level
    char_vocab = {c: i for i, c in enumerate(sorted(set(train_text)))}
    CHAR_UNK = len(char_vocab)
    def encode_char(text):
        return [char_vocab.get(c, CHAR_UNK) for c in text]

    # word-level: kamus = n kata terbanyak (None = semua)
    def build_word_level(n):
        kamus = {w: i for i, (w, _) in enumerate(word_freq.most_common(n))}
        unk = len(kamus)
        return kamus, unk, (lambda text: [kamus.get(w, unk) for w in PAT.findall(text)])

    word1k_vocab, WORD1K_UNK, encode_word1k = build_word_level(1000)
    wordall_vocab, WORDALL_UNK, encode_wordall = build_word_level(None)

    contoh = "PLTU Suralaya memakai batubara"
    print("char      :", encode_char(contoh)[:12], "...")
    print("word 1.000:", encode_word1k(contoh), f"(UNK = {WORD1K_UNK})")
    print("word semua:", encode_wordall(contoh), f"(UNK = {WORDALL_UNK})")
    ```

**Hasil (Terukur):** kalimat contoh empat kata yang berisi `PLTU`, sebuah nama tempat, `memakai`, dan `batubara` di-encode oleh word-level (1.000) menjadi `[1000, 1000, 1000, 1000]`: keempat kata menjadi UNK. Dengan word-level (semua), hasilnya `[25739, 25739, 5316, 25739]`: hanya `' memakai'` yang dikenal. Ketiga kata lain tidak pernah muncul di 838 artikel train. BPE kita di Langkah 6 tetap bisa menulis `PLTU` dan `batubara`, walaupun dalam beberapa potongan.

### 7b. Tokenizer model sungguhan pada satu kalimat

Notebook memotong `Pembangkit listrik tenaga uap` dengan empat tokenizer model sungguhan dan dengan tokenizer kita.

??? example "Kode Langkah 7b: memuat GPT-2, o200k, Qwen3, dan Qwen3.5"

    ```python
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"

    import tiktoken
    from transformers import AutoTokenizer

    gpt2  = tiktoken.get_encoding("gpt2")
    o200k = tiktoken.get_encoding("o200k_base")
    qwen3  = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-AWQ")
    qwen35 = AutoTokenizer.from_pretrained("QuantTrio/Qwen3.5-4B-AWQ")

    contoh = "Pembangkit listrik tenaga uap"
    print("GPT-2  :", [gpt2.decode([i]) for i in gpt2.encode_ordinary(contoh)])
    print("Qwen3  :", [qwen3.decode([i]) for i in qwen3.encode(contoh, add_special_tokens=False)])
    print("o200k  :", [o200k.decode([i]) for i in o200k.encode_ordinary(contoh)])
    print("Qwen3.5:", [qwen35.decode([i]) for i in qwen35.encode(contoh, add_special_tokens=False)])
    print("kita   :", [vocab2[i].decode("utf-8") for i in encode(contoh)])
    ```

**Hasil (Terukur):**

| Tokenizer | Potongan `Pembangkit listrik tenaga uap` | Jumlah token |
|---|---|---|
| GPT-2 | `'P', 'emb', 'ang', 'kit', ' list', 'rik', ' ten', 'aga', ' u', 'ap'` | 10 |
| Qwen3 | `'P', 'emb', 'ang', 'kit', ' list', 'rik', ' ten', 'aga', ' u', 'ap'` | 10 |
| o200k | `'P', 'embang', 'kit', ' listrik', ' tenaga', ' u', 'ap'` | 7 |
| Qwen3.5 | `'P', 'embang', 'kit', ' listrik', ' tenaga', ' u', 'ap'` | 7 |
| BPE kita (1.000) | `'P', 'emb', 'angk', 'it', ' l', 'ist', 'r', 'ik', ' t', 'en', 'aga', ' ', 'u', 'ap'` | 14 |

**Cara membaca hasil:** untuk kalimat ini, Qwen3 memotong sama dengan GPT-2, dan Qwen3.5 sama dengan o200k. Satu kalimat belum cukup untuk menyimpulkan bahwa kamusnya sama; di Langkah 7c angka GPT-2 dan Qwen3 berbeda. Kamus o200k dan Qwen3.5 sudah punya token `' listrik'` dan `' tenaga'`.

### 7c. Mengukur semua tokenizer

**Eksperimen:** fungsi `measure` meng-encode `val_text` dengan setiap tokenizer, mengukur waktunya dengan `bench` (1 warmup, median dari 3 kali), menghitung persentase UNK, token per kata, dan byte per token, lalu mencatat hasilnya ke `results/modul1.csv`.

??? example "Kode Langkah 7c: fungsi measure untuk delapan tokenizer"

    ```python
    n_kata = len(val_text.split())
    n_byte_val = len(val_text.encode("utf-8"))

    def measure(nama, ukuran_kamus, fn_encode, unk_id=None):
        ids = fn_encode(val_text)
        t = bench(lambda: fn_encode(val_text), warmup=1, iters=3)
        persen_unk = 100 * sum(1 for i in ids if i == unk_id) / len(ids) if unk_id is not None else 0.0
        baris = {"eksperimen": "banding_tokenizer", "metode": nama, "ukuran_kamus": ukuran_kamus,
                 "jumlah_token": len(ids), "token_per_kata": round(len(ids) / n_kata, 2),
                 "byte_per_token": round(n_byte_val / len(ids), 2), "persen_unk": round(persen_unk, 1),
                 "waktu_encode_ms": round(t * 1000, 1)}
        log_result(baris)
        return baris

    hasil = [
        measure("char-level",         len(char_vocab) + 1,    encode_char,    CHAR_UNK),
        measure("word-level (1.000)", len(word1k_vocab) + 1,  encode_word1k,  WORD1K_UNK),
        measure("word-level (semua)", len(wordall_vocab) + 1, encode_wordall, WORDALL_UNK),
        measure("BPE kita (1.000)",   len(vocab2),            encode),
        measure("GPT-2",              gpt2.n_vocab,           gpt2.encode_ordinary),
        measure("Qwen3",              len(qwen3),             lambda t: qwen3.encode(t, add_special_tokens=False)),
        measure("o200k (GPT-4o)",     o200k.n_vocab,          o200k.encode_ordinary),
        measure("Qwen3.5",            len(qwen35),            lambda t: qwen35.encode(t, add_special_tokens=False)),
    ]
    tabel = pd.DataFrame(hasil).drop(columns="eksperimen")
    print(f"data validasi: {n_kata:,} kata, {n_byte_val:,} byte")
    display(tabel)
    ```

**Hasil (Terukur):**

| Tokenizer | Ukuran kamus | Jumlah token | Token per kata | Byte per token | Persen UNK | Waktu encode |
|---|---|---|---|---|---|---|
| char-level | 450 | 200.865 | 7,22 | 1,00 | 0,0 | 4,4 ms |
| word-level (1.000) | 1.001 | 37.483 | 1,35 | 5,38 | **36,1** | 10,4 ms |
| word-level (semua) | 25.740 | 37.483 | 1,35 | 5,38 | **14,9** | 11,7 ms |
| BPE kita (1.000) | 1.000 | 82.845 | 2,98 | 2,43 | 0,0 | 262,2 ms |
| GPT-2 | 50.257 | 74.749 | 2,69 | 2,70 | 0,0 | 13,5 ms |
| Qwen3 | 151.669 | 64.361 | 2,31 | 3,13 | 0,0 | 61,6 ms |
| o200k (GPT-4o) | 200.019 | 53.004 | 1,91 | 3,80 | 0,0 | 10,1 ms |
| Qwen3.5 | 248.077 | 51.641 | 1,86 | 3,90 | 0,0 | 63,9 ms |

Persen UNK char-level tercatat 0,0 setelah dibulatkan ke satu angka desimal.

??? example "Kode Langkah 7c: grafik token per kata terhadap ukuran kamus"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for _, r in tabel.iterrows():
        warna = "tab:red" if r["persen_unk"] > 0 else "tab:blue"
        ax.scatter(r["ukuran_kamus"], r["token_per_kata"], color=warna, s=60)
        ax.annotate(r["metode"], (r["ukuran_kamus"], r["token_per_kata"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("ukuran kamus (skala log)")
    ax.set_ylabel("token per kata (makin kecil makin hemat)")
    ax.set_title("Bahasa Indonesia (idwiki val): merah = ada teks hilang (UNK)")
    ax.grid(alpha=0.3)
    plt.show()
    ```

![Token per kata per tokenizer](../assets/charts/modul1_tokenizer.svg)

**Cara membaca hasil:**

1. **Char-level: kamus kecil, tetapi paling boros.** 7,22 token per kata, jadi kalimat 10 kata menjadi sekitar 72 token (Rumus).
2. **Word-level: paling sedikit token, tetapi teks hilang.** Walaupun kamusnya berisi semua 25.739 chunk di data train, 14,9% token di data validasi tetap menjadi UNK, karena artikel baru selalu membawa kata baru: nama, istilah, salah ketik. Dengan kamus 1.000, 36,1% token hilang. Model tidak bisa membaca atau menulis kata yang menjadi UNK, jadi cara ini tidak dipakai di LLM modern. Angkanya 1,35, bukan 1,00, karena tanda baca dihitung sebagai token tersendiri.
3. **BPE kita: kamus sama kecilnya dengan word-level (1.000), tetapi 0% UNK.** Token per kata-nya (2,98) tidak jauh dari GPT-2 (2,69), padahal kamus GPT-2 50 kali lebih besar (50.257 / 1.000, Rumus). Kamus kecil kita efisien karena dibangun dari teks bahasa Indonesia.
4. **Tokenizer multibahasa terbaru paling hemat untuk bahasa Indonesia.** o200k dan Qwen3.5 butuh sekitar 1,9 token per kata, tetapi kamusnya 200–250 ribu token. Untuk model berukuran miliaran parameter ini tidak masalah. Untuk model kecil, tabel embedding-nya terlalu besar: 200.019 × 256 = 51,2 juta parameter hanya untuk embedding (Rumus, dengan lebar model 256).
5. **Speed:** tokenizer kita 19 kali lebih lambat dari tiktoken GPT-2 (262,2 / 13,5, Rumus). Algoritmanya sama-sama BPE; inti tiktoken ditulis dalam Rust, sedangkan tokenizer kita Python murni. Langkah 8 mempercepatnya dengan cache.

Pengaruh tokenizer terhadap loss model belum bisa diukur di sini karena belum ada model. Pengukuran itu dilakukan di [Modul 2A](modul2a.md) dengan bits per byte, yang adil untuk tokenizer dengan ukuran kamus berbeda.

## Langkah 8: ukuran kamus, istilah teknis, speed, dan menyimpan tokenizer

Di Langkah 7, BPE kita kalah hemat dari GPT-2 dan Qwen karena kamusnya jauh lebih kecil. Langkah ini menguji apa yang terjadi kalau kamus diperbesar, apakah istilah teknis ikut menjadi lebih hemat, dan apakah tokenizer Python kita bisa dipercepat.

### 8a. Satu kamus besar sekaligus berisi semua kamus kecil

BPE bekerja berurutan: merge ke-1 selalu pasangan terbanyak, merge ke-2 pasangan terbanyak berikutnya, dan seterusnya. Pilihan di merge ke-500 tidak bergantung pada berapa total merge yang direncanakan. Jadi 744 merge pertama dari kamus 4.000 token seharusnya sama persis dengan kamus 1.000 token di Langkah 5d.

**Eksperimen:** membangun kamus 4.000 token (4.000 − 256 = 3.744 merge) dengan `train_bpe_chunks`, lalu memeriksa apakah setiap merge di `merges2` punya nomor yang sama di `merges4k`.

??? example "Kode Langkah 8a: membangun kamus 4.000 dan memeriksa 744 merge pertama"

    ```python
    t0 = time.perf_counter()
    merges4k, vocab4k, _ = train_bpe_chunks(train_text, vocab_size=4000, verbose_every=500)
    print(f"\nwaktu: {time.perf_counter() - t0:.0f} detik")

    # bukti: 744 merge pertama == kamus 1.000 dari 5c
    sama = all(merges4k[pair] == idx for pair, idx in merges2.items())
    print("744 merge pertama sama dengan merges2 (5c):", sama)
    ```

**Hasil (Terukur):**

| Merge ke- | Token yang dibuat | Muncul | Jumlah token di data train |
|---|---|---|---|
| 500 | `'egeri'` | 177 kali | 440.093 |
| 1.000 | `' History'` | 86 kali | 379.009 |
| 1.500 | `'sc'` | 51 kali | 346.489 |
| 2.000 | `'ann'` | 35 kali | 325.409 |
| 2.500 | `'askan'` | 26 kali | 310.344 |
| 3.000 | `' kesehatan'` | 21 kali | 298.709 |
| 3.500 | `' terpisah'` | 17 kali | 289.385 |

Waktu 187 detik. Pemeriksaan 744 merge pertama: `True`.

**Cara membaca hasil:** baris merge ke-500 (`'egeri'`, 177 kali, 440.093 token) sama dengan merge ke-500 di Langkah 5d. Kamus berukuran berapa pun sampai 4.000 cukup diambil dari awal daftar merge, tanpa membangun ulang. Makin belakang, token yang dibuat makin jarang dan makin spesifik, seperti `' kesehatan'`.

### 8b. Mengukur setiap ukuran kamus

**Eksperimen:** fungsi `encode_V(text, V)` hanya memakai merge dari `merges4k` yang nomornya di bawah `V`. Untuk V = 500, 1.000, 2.000, dan 4.000, notebook mengukur token per kata dan byte per token di `val_text`, menghitung parameter embedding = V × 256, dan menghitung jumlah token kalimat uji berisi istilah teknis pembangkit listrik: `PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator.` Angka 256 adalah contoh lebar model untuk model kecil. Kode ini juga meng-encode kalimat kedua (`kalimat_daily`, sebuah pesan error Python) yang hasilnya tidak dimasukkan ke tabel.

??? example "Kode Langkah 8b: encode_V dan tabel per ukuran kamus"

    ```python
    def encode_V(text, V):
        m = {pair: idx for pair, idx in merges4k.items() if idx < V}    # pakai merge dengan id < V saja
        ids = []
        for chunk in PAT.findall(text):
            c = list(chunk.encode("utf-8"))
            while len(c) >= 2:
                stats = get_stats(c)
                pair = min(stats, key=lambda p: m.get(p, float("inf")))
                if pair not in m:
                    break
                c = merge(c, pair, m[pair])
            ids.extend(c)
        return ids

    kalimat_pltu = "PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator."
    kalimat_daily = "ArithmeticError: integer division or modulo by zero"

    baris = []
    for V in [500, 1000, 2000, 4000]:
        ids = encode_V(val_text, V)
        pltu_ids = encode_V(kalimat_pltu, V)
        daily_ids = encode_V(kalimat_daily, V)
        baris.append({"ukuran_kamus": V,
                      "token_per_kata": round(len(ids) / n_kata, 2),
                      "byte_per_token": round(n_byte_val / len(ids), 2),
                      "param_embedding": V * 256,
                      "token_kalimat_pltu": len(pltu_ids)})
        log_result({"eksperimen": "ukuran_kamus", "metode": f"BPE kita ({V})", "ukuran_kamus": V,
                    "jumlah_token": len(ids), "token_per_kata": round(len(ids) / n_kata, 2),
                    "byte_per_token": round(n_byte_val / len(ids), 2), "persen_unk": 0.0, "waktu_encode_ms": ""})
    tabel_V = pd.DataFrame(baris)
    display(tabel_V)

    print("\nKalimat PLTU dengan kamus 4.000:")
    print([vocab4k[i].decode("utf-8", errors="replace") for i in encode_V(kalimat_pltu, 4000)])
    ```

**Hasil (Terukur, kecuali kolom parameter embedding = Rumus):**

| Ukuran kamus | Token per kata | Byte per token | Parameter embedding (V × 256) | Token kalimat uji |
|---|---|---|---|---|
| 500 | 3,68 | 1,97 | 128.000 | 56 |
| 1.000 | 2,98 | 2,43 | 256.000 | 52 |
| 2.000 | 2,54 | 2,86 | 512.000 | 48 |
| 4.000 | **2,22** | 3,27 | 1.024.000 | 47 |

??? example "Kode Langkah 8b: grafik ukuran kamus dan garis pembanding"

    ```python
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tabel_V["ukuran_kamus"], tabel_V["token_per_kata"], "o-", label="BPE kita")
    for nama in ["GPT-2", "Qwen3", "o200k (GPT-4o)"]:
        nilai = tabel.loc[tabel["metode"] == nama, "token_per_kata"].item()
        ax.axhline(nilai, ls="--", alpha=0.5)
        ax.text(4100, nilai, f" {nama} ({nilai})", va="center", fontsize=9)
    ax.set_xlabel("ukuran kamus BPE kita")
    ax.set_ylabel("token per kata (makin kecil makin hemat)")
    ax.set_title("Efek ukuran kamus: garis putus = tokenizer besar (kamus 50–200 ribu)")
    ax.grid(alpha=0.3)
    plt.show()
    ```

![Ukuran kamus BPE vs token per kata](../assets/charts/modul1_kamus.svg)

Baris kamus 1.000 (2,98 token per kata) sama dengan BPE kita di Langkah 7c, sesuai sifat dari Langkah 8a. Dengan kamus 4.000, kalimat uji terpotong menjadi `'P', 'L', 'T', 'U', ' bat', 'ub', 'ara', ' mem', 'ak', 'ai', ' b', 'o', 'il', 'er', ...` sampai 47 token.

**Cara membaca hasil:**

1. **Kamus 4.000 kita lebih hemat dari GPT-2 dan Qwen3 untuk bahasa Indonesia** (2,22 dibanding 2,69 dan 2,31 token per kata), padahal kamusnya 12,6 kali lebih kecil dari GPT-2 (50.257 / 4.000) dan 37,9 kali lebih kecil dari Qwen3 (151.669 / 4.000) (Rumus). o200k (1,91) masih lebih hemat.
2. **Manfaatnya makin kecil (diminishing returns).** Setiap kali kamus diperbesar 2 kali lipat:

    | Perubahan kamus | Token per kata berkurang (Rumus) | Parameter embedding |
    |---|---|---|
    | 500 → 1.000 | 3,68 − 2,98 = 0,70 | naik 2 kali |
    | 1.000 → 2.000 | 2,98 − 2,54 = 0,44 | naik 2 kali |
    | 2.000 → 4.000 | 2,54 − 2,22 = 0,32 | naik 2 kali |

    Pada titik tertentu, menambah kamus tidak lagi sepadan, terutama untuk model kecil, karena tabel embedding bisa menjadi bagian terbesar dari seluruh parameter. Sebagai contoh, Modul 2A memakai kamus ini (4.000 token ditambah 1 token akhir dokumen) dengan lebar model 384, sehingga tabel embedding-nya 4.001 × 384 = 1.536.384 parameter (Rumus).
3. **Istilah teknis hampir tidak terbantu.** Dari kamus 1.000 ke 4.000, kalimat uji hanya turun dari 52 ke 47 token. `PLTU` tetap 4 huruf terpisah, `boiler` tetap `' b'`, `'o'`, `'il'`, `'er'`. Kata-kata ini jarang muncul di Wikipedia umum, jadi BPE tidak punya alasan membuat token untuknya.

!!! warning "Jebakan umum"
    Memperbesar kamus tidak membuat istilah dari bidang tertentu menjadi satu token. BPE hanya membuat token untuk pola yang sering muncul di data pembangun kamus. Kalau istilahnya jarang ada di data itu, misalnya PLTU di Wikipedia umum, tokennya tetap terpecah berapa pun ukuran kamusnya. Yang menolong adalah memasukkan teks dari bidang tersebut ke data pembangun kamus.

### 8c. Mempercepat `encode` dengan cache

Di Langkah 5c, 186.627 chunk hanya terdiri dari 25.739 chunk unik. Tanpa cache, `' yang'` di-encode ulang setiap kali muncul, padahal hasilnya selalu sama. Fungsi `encode_fast` menyimpan hasil setiap chunk di dictionary `cache`, sehingga setiap chunk unik cukup di-encode sekali. Tokenizer GPT-2 versi asli dari OpenAI juga memakai cache seperti ini (Literatur).

??? example "Kode Langkah 8c: encode_fast dengan cache dan perbandingan speed"

    ```python
    cache = {}
    m4k = merges4k

    def encode_fast(text):
        ids = []
        for chunk in PAT.findall(text):
            hasil = cache.get(chunk)
            if hasil is None:                            # belum pernah → hitung seperti biasa, lalu simpan
                c = list(chunk.encode("utf-8"))
                while len(c) >= 2:
                    stats = get_stats(c)
                    pair = min(stats, key=lambda p: m4k.get(p, float("inf")))
                    if pair not in m4k:
                        break
                    c = merge(c, pair, m4k[pair])
                cache[chunk] = hasil = c
            ids.extend(hasil)
        return ids

    t_biasa = bench(lambda: encode_V(val_text, 4000), warmup=0, iters=1)
    cache.clear()
    t0 = time.perf_counter(); a = encode_fast(val_text); t_pertama = time.perf_counter() - t0
    t_kedua = bench(lambda: encode_fast(val_text), warmup=0, iters=3)
    t_tiktoken = bench(lambda: gpt2.encode_ordinary(val_text), warmup=1, iters=3)

    print("hasil sama dengan encode_V:", a == encode_V(val_text, 4000))
    print(f"tanpa cache       : {t_biasa*1000:6.0f} ms")
    print(f"cache, run pertama: {t_pertama*1000:6.0f} ms   (cache terisi {len(cache):,} potongan)")
    print(f"cache, run kedua  : {t_kedua*1000:6.0f} ms")
    print(f"tiktoken (GPT-2)  : {t_tiktoken*1000:6.0f} ms")
    ```

**Hasil (Terukur), encode `val_text` dengan kamus 4.000:**

| Cara | Waktu |
|---|---|
| `encode_V`, tanpa cache | 295 ms |
| `encode_fast`, run pertama (cache terisi 8.026 chunk) | 106 ms |
| `encode_fast`, run kedua | 12 ms |
| tiktoken GPT-2 (Rust) | 13 ms |

Hasil `encode_fast` sama dengan `encode_V`: `True`.

**Cara membaca hasil:** pada run pertama pun cache sudah membuat encode 2,8 kali lebih cepat (295 / 106, Rumus), karena chunk yang berulang di dalam `val_text` hanya dihitung sekali. Pada run kedua semua chunk sudah ada di cache, sehingga waktunya setara tiktoken. Perbandingan ini menguntungkan tokenizer kita, karena teksnya sama dengan run pertama. Untuk teks baru, waktunya berada di antara 12 ms dan 106 ms. Speed tokenizer lebih banyak ditentukan oleh implementasi daripada oleh algoritmanya.

### 8d. Menyimpan tokenizer ke file

Variabel di notebook hilang saat kernel di-restart, padahal Modul 2A membutuhkan tokenizer ini. Yang perlu disimpan hanya dua hal: daftar merge berurutan (karena `vocab` bisa dibangun ulang dari daftar ini) dan pola regex (karena encode wajib memakai aturan potong yang sama). Notebook menyimpan versi 4.000 token ke `tokenizer/bpe_idwiki_4000.json`, lalu memuatnya kembali seolah-olah dari notebook lain.

??? example "Kode Langkah 8d: menyimpan dan memuat ulang tokenizer"

    ```python
    import json

    os.makedirs("tokenizer", exist_ok=True)
    data_tok = {"pattern": PAT.pattern,
                "merges": [[a, b] for (a, b), idx in sorted(merges4k.items(), key=lambda kv: kv[1])]}
    with open("tokenizer/bpe_idwiki_4000.json", "w") as f:
        json.dump(data_tok, f)
    print("tersimpan:", len(data_tok["merges"]), "merge")

    # --- muat ulang, seolah-olah di notebook lain ---
    with open("tokenizer/bpe_idwiki_4000.json") as f:
        dimuat = json.load(f)
    merges_dimuat = {(a, b): 256 + k for k, (a, b) in enumerate(dimuat["merges"])}
    vocab_dimuat = {i: bytes([i]) for i in range(256)}
    for (a, b), idx in merges_dimuat.items():
        vocab_dimuat[idx] = vocab_dimuat[a] + vocab_dimuat[b]

    print("merge sama :", merges_dimuat == merges4k)
    print("vocab sama :", vocab_dimuat == vocab4k)
    ids = encode_V(val_text, 4000)
    print("lossless   :", b"".join(vocab_dimuat[i] for i in ids).decode("utf-8") == val_text)
    ```

**Hasil (Terukur):** tersimpan 3.744 merge. Daftar merge yang dimuat sama dengan `merges4k`, kamusnya sama dengan `vocab4k`, dan data validasi tetap lossless: ketiganya `True`.

## Ringkasan

1. **Token per kata untuk bahasa Indonesia** (Terukur, data validasi 27.805 kata): char-level 7,22; BPE kita 2,98 (kamus 1.000) dan 2,22 (kamus 4.000); GPT-2 2,69; Qwen3 2,31; o200k 1,91; Qwen3.5 1,86. GPT-2 boros karena kamusnya didominasi bahasa Inggris. Tokenizer multibahasa terbaru paling hemat, tetapi kamusnya 200–250 ribu token.
2. **Word-level kelihatan paling hemat (1,35), tetapi 14,9–36,1% tokennya menjadi UNK** dan teksnya hilang (Terukur). BPE tidak pernah kehilangan teks: seluruh data validasi kembali utuh setelah encode lalu decode.
3. **Data menentukan isi kamus.** Tanpa pre-tokenization, artikel template membuat token sepanjang 279 byte. Dengan pre-tokenization, token terpanjang 13 byte, kompresinya turun sedikit (2,53 → 2,48 byte per token), dan kamus dibangun 2,4 kali lebih cepat (78 → 32 detik) (Terukur).
4. **Pengaruh ke speed dan ukuran model.** Untuk teks yang sama, Qwen3.5 menghasilkan 51.641 token dan Qwen3 64.361 token, sekitar 20% lebih sedikit (1 − 51.641 / 64.361 = 0,198, Rumus). Setiap token di kamus menambah satu baris embedding: kamus 4.000 dengan lebar 256 butuh 1.024.000 parameter, kamus 200.019 butuh 51,2 juta (Rumus). Speed tokenizer ditentukan implementasi: dengan cache, tokenizer Python kita setara tiktoken (12 dan 13 ms) pada teks yang sudah pernah di-encode.
5. **Kapan membangun kamus sendiri.** Untuk pretraining dari nol, kamus sendiri layak dibangun: 4.000 token kita lebih hemat dari GPT-2 (50.257) dan Qwen3 (151.669) untuk bahasa Indonesia, dan ukurannya bisa disesuaikan dengan ukuran model. Untuk fine-tune, tokenizer ikut model asal, jadi yang bisa dipilih adalah model asalnya. Istilah teknis seperti `PLTU` dan `boiler` tetap terpecah walaupun kamus diperbesar (52 → 47 token untuk kalimat uji); teks dari bidang itu perlu ikut dalam data pembangun kamus.

Berikutnya, [Modul 2A](modul2a.md) memakai `tokenizer/bpe_idwiki_4000.json` untuk meng-encode korpus, lalu men-train model GPT kecil dari nol dan mengukur loss dengan bits per byte.

## Latihan

1. Kalau byte langsung dipakai sebagai token (kamus 256), apa kelebihan dan kekurangannya? Berapa kira-kira jumlah token untuk teks 1.000 kata?
2. Apa hasil `merge(list(b"aaa"), (97, 97), 256)`? Kenapa `"aaa"` tidak menjadi dua token 256?
3. Kompresi kamus dengan pre-tokenization sedikit lebih buruk (2,48 dibanding 2,53 byte per token). Kenapa kita tetap memilihnya?
4. Word-level punya token per kata paling kecil (1,35). Kenapa cara ini tidak dipakai di LLM modern?
5. Sebuah model di-fine-tune dari Qwen3, model lain dari Qwen3.5. Untuk dokumen bahasa Indonesia, berapa kali lebih banyak token yang diproses model pertama, dan apa artinya untuk biaya inference dan context length?

<details>
<summary>Jawaban</summary>

1. Kelebihan: kamus sangat kecil (256), tidak pernah ada UNK, dan tabel embedding kecil. Kekurangan: teks menjadi sangat panjang. Di data validasi, satu kata rata-rata 7,2 byte termasuk spasi, jadi 1.000 kata menjadi sekitar 7.200 token (Rumus). Kerja attention naik sebanding dengan kuadrat panjang teks, dan model harus belajar mengeja dari nol.
2. Hasilnya `[256, 97]`, didapat dengan menelusuri kode `merge` di Langkah 4. Setelah pasangan di posisi 0 dan 1 digabung, `merge` melompat 2 posisi. Di posisi 2 hanya tersisa satu `a` tanpa pasangan, jadi disalin apa adanya. Byte yang sama tidak bisa dipakai di dua pasangan sekaligus.
3. Kamus akan dipakai untuk teks lain, bukan hanya data train. Token yang melewati batas kata, apalagi token berisi kalimat template, hanya berguna di data train. Dengan pre-tokenization, slot kamus dipakai untuk potongan kata yang berguna di teks mana pun, dan kamusnya 2,4 kali lebih cepat dibangun.
4. Kata yang tidak ada di kamus menjadi UNK dan hilang. Walaupun kamusnya berisi semua kata di data train, 14,9% token di data validasi tetap menjadi UNK. Model tidak bisa membaca atau menulis kata baru, nama, atau salah ketik.
5. 64.361 / 51.641 = 1,25 kali, atau sekitar 25% lebih banyak token (Rumus dari Langkah 7c). Biaya inference naik kira-kira sebanding dengan jumlah token, dan dokumen yang muat di context length yang sama menjadi sekitar 20% lebih pendek.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 2, *Working with text data*: tokenisasi, token id, special token, BPE dengan tiktoken, dan embedding | urutan bahasannya sama dengan modul ini dan Modul 2A, dengan kode yang bisa diikuti baris demi baris |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 2, *Tokens and Embeddings*: perbandingan tokenizer beberapa model pada teks yang sama | banyak ilustrasi visual tentang kenapa tokenizer berbeda memotong teks yang sama secara berbeda |
| Dan Jurafsky dan James H. Martin, *Speech and Language Processing*, edisi ke-3 (draf), gratis di [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | bab tentang kata dan tokenisasi: Unicode, UTF-8, regular expression, dan algoritma BPE | buku teks standar pemrosesan bahasa; penjelasan BPE-nya runtut dengan contoh kecil yang dikerjakan tangan |
| Lewis Tunstall, Leandro von Werra, dan Thomas Wolf, *Natural Language Processing with Transformers*, edisi revisi, O'Reilly, 2022 | bab tentang training transformer dari nol, bagian membangun tokenizer sendiri | membahas kapan tokenizer yang ada kurang cocok untuk data tertentu dan cara membangun kamus baru dengan pustaka Hugging Face |
| Hugging Face, *LLM Course*, gratis di [huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course) | Bab 6, pustaka Tokenizers: pre-tokenization, BPE, membangun tokenizer dari korpus | versi praktis dari Langkah 5 sampai 8 dengan pustaka yang dipakai di industri |
| Andrej Karpathy, video *Let's build the GPT Tokenizer* (YouTube, 2024) dan repositori [github.com/karpathy/minbpe](https://github.com/karpathy/minbpe) | seluruh video | membangun BPE dari nol dengan Python seperti modul ini, termasuk pola regex GPT-2 dan GPT-4 |
| Rico Sennrich, Barry Haddow, dan Alexandra Birch, *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016, [arxiv.org/abs/1508.07909](https://arxiv.org/abs/1508.07909) | bagian 3, BPE untuk subword | paper yang memperkenalkan BPE untuk tokenisasi; pendek dan mudah dibaca |
| Alec Radford dkk., *Language Models are Unsupervised Multitask Learners* (paper GPT-2), OpenAI, 2019 | bagian 2.2, *Input Representation* | sumber asli byte-level BPE dan alasan mencegah merge melewati jenis karakter yang berbeda |
| Aleksandar Petrov dkk., *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023, [arxiv.org/abs/2305.15425](https://arxiv.org/abs/2305.15425) | seluruh paper | mengukur bahwa teks yang sama membutuhkan jumlah token sangat berbeda di setiap bahasa, seperti di Langkah 7 |

## Unduh

- [Notebook Modul 1 (.ipynb)](../downloads/modul1.ipynb), tanpa output. Jalankan sel dari atas ke bawah; banyak sel memakai variabel dari sel sebelumnya (misalnya `train_text`, `merges2`, `vocab2`), jadi kalau kernel di-restart, mulai lagi dari sel pertama.
- Data: jalankan [prepare_data.py](../downloads/prepare_data.py) di folder yang sama dengan notebook. Script ini mengunduh Wikipedia Indonesia ke `Dataset/idwiki_part1.parquet` (±140 MB, dari dataset `wikimedia/wikipedia` di Hugging Face) dan `Dataset/tinyshakespeare.txt`.
- Paket: `torch`, `numpy`, `pandas`, `pyarrow`, `regex`, `tiktoken`, `transformers`, `matplotlib`. Modul ini jalan di CPU; GPU tidak diperlukan.
- `tiktoken` mengunduh kamus GPT-2 dan o200k saat pertama kali dipakai. Langkah 7 memuat tokenizer Qwen3 dan Qwen3.5 dari cache Hugging Face dengan `HF_HUB_OFFLINE=1`. Kalau cache-nya belum ada, hapus baris itu supaya file tokenizer diunduh otomatis; yang diunduh hanya file tokenizer, bukan weight model.
- Notebook menulis `tokenizer/bpe_idwiki_4000.json` (dipakai Modul 2A) dan `results/modul1.csv`.
- Waktu jalan: sekitar 5–10 menit di CPU laptop (Perkiraan). Tiga sel terlama butuh 78, 32, dan 187 detik (Terukur).

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
