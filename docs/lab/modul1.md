# Modul 1 · Tokenizer

## Tujuan & posisi

Model hanya mengerti angka. **Tokenizer** mengubah teks jadi deretan angka (token id) dan mengembalikannya lagi. Di modul ini kita membangun tokenizer BPE sendiri dari nol, lalu mengukurnya terhadap tokenizer yang dipakai model sungguhan.

Pertanyaan yang dijawab:

1. Berapa token per kata untuk teks bahasa Indonesia?
2. Apa efek pilihan tokenizer ke kecepatan dan ukuran model?
3. Perlukah tokenizer sendiri, misalnya supaya istilah teknis seperti PLTU atau boiler tidak terpecah-pecah?

```mermaid
flowchart LR
  T["teks: 'Pembangkit listrik'"] --> K[tokenizer] --> I["[412, 873, 95]"] --> G[model GPT] --> N[tebakan token berikutnya]
  style K fill:#3f51b5,color:#fff
```

Alat ukur dari [Modul 0](modul0.md) (`bench`, `set_seed`, `log_result`) dipakai lagi di sini.

## Teori

### 1. Teks dipotong sebesar apa?

| Cara memotong | Contoh "pembangkitan" | Kelebihan | Kekurangan |
|---|---|---|---|
| per huruf atau byte | `p e m b a n g k i t a n`, 12 token | kamus kecil, semua teks bisa ditulis | kalimat jadi sangat panjang |
| per kata | `pembangkitan`, 1 token | kalimat pendek | kamus raksasa, kata baru jadi `UNK` (tidak dikenal) |
| potongan kata (BPE) | `pembangkit` `an`, 2 token | jalan tengah | kamusnya harus dibangun dulu dari data |

Panjang penting karena model memproses teks per token. Biaya attention bahkan naik kuadratik: 2 kali token berarti sekitar 4 kali kerja (Rumus). Konteks model juga dibatasi jumlah token, jadi tokenizer yang boros membuat dokumen yang muat lebih sedikit.

### 2. Mulai dari byte

Semua teks bisa ditulis sebagai byte UTF-8, angka 0–255. Tokenizer modern (GPT-2, Llama, Qwen) mulai dari sini, disebut *byte-level BPE*. Karena kamus awalnya sudah berisi 256 byte, tidak pernah ada kata yang benar-benar tidak dikenal.

| Karakter | Byte UTF-8 | Jumlah byte |
|---|---|---|
| `a` | 97 | 1 |
| `é` | 195, 169 | 2 |
| `°` | 194, 176 | 2 |
| `≥` | 226, 137, 165 | 3 |
| `🔥` | 240, 159, 148, 165 | 4 |

Teks Indonesia hampir seluruhnya huruf Latin, jadi satu karakter kira-kira satu byte.

!!! warning "Jebakan umum"
    Satu karakter bisa terbelah di dua token. Kalau byte `176` dari `°` muncul sendirian, decode menghasilkan `�`. Saat model menghasilkan teks token demi token, decoder harus menunggu sampai byte-nya lengkap sebelum menampilkannya.

### 3. Ide BPE: cari pasangan tersering, gabungkan, ulangi

BPE (*byte pair encoding*) punya dua bagian:

1. **hitung**: cari pasangan token bersebelahan yang paling sering muncul;
2. **gabung**: ganti setiap kemunculan pasangan itu dengan satu token baru.

Kedua langkah diulang sampai kamus mencapai ukuran yang diinginkan. Karena kamus sudah berisi 256 byte, kamus 1.000 token berarti 744 kali penggabungan.

```mermaid
flowchart LR
  A[teks sebagai byte] --> B[hitung semua pasangan bersebelahan]
  B --> C[pilih pasangan tersering]
  C --> D[ganti dengan token baru, id 256, 257, ...]
  D --> E{kamus sudah penuh?}
  E -- belum --> B
  E -- sudah --> F[daftar merge berurutan = tokenizer]
```

Contoh dari lab dengan teks `makan makanan dimakan` (Terukur):

| Langkah | Pasangan digabung | Muncul | Jumlah token |
|---|---|---|---|
| awal | | | 21 |
| merge 1 | `a` + `n` → `an` | 4 kali | 17 |
| merge 2 | `m` + `a` → `ma` | 3 kali | 14 |
| merge 3 | `ma` + `k` → `mak` | 3 kali | 11 |
| merge 4 | `mak` + `an` → `makan` | 3 kali | 8 |

Token hasil merge bisa digabung lagi (`ma` → `mak` → `makan`), jadi panjang token BPE tidak tetap.

Di korpus Wikipedia Indonesia, pasangan paling sering adalah `an` (33.221 kali dalam sekitar 1 juta byte), berkat imbuhan seperti -an, -kan, pe-an dan kata umum seperti dan, yang, dengan.

<div class="viz" data-viz="bpe"></div>

### 4. Jebakan data: token sepanjang satu kalimat

Kamus pertama di lab berisi token raksasa, yang terpanjang 279 byte: kalimat utuh tentang kumbang ordo Coleoptera. Penyebabnya, Wikipedia Indonesia punya banyak artikel buatan bot dengan template yang sama persis. BPE tidak tahu batas kata, jadi urutan byte yang sering berulang terus digabung.

Perbaikannya disebut **pre-tokenization**: potong teks per kata dulu dengan regex, lalu BPE hanya boleh menggabung **di dalam** satu potongan. Cara ini dipakai GPT-2, GPT-4, Llama 3 dan Qwen.

| Pola regex | Artinya | Contoh |
|---|---|---|
| ` ?\p{L}+` | spasi (opsional) + huruf | `" tekanan"` |
| ` ?\p{N}+` | spasi (opsional) + angka | `" 540"` |
| ` ?[^\s\p{L}\p{N}]+` | spasi (opsional) + tanda baca atau simbol | `","`, `" ≥"` |
| `\s+(?!\S)` dan `\s+` | sisa spasi dan baris baru | `"\n"` |

Spasi ditempel di depan kata, sehingga token seperti `an d` (ujung kata "makanan" + awal kata "dan") tidak mungkin lagi terbentuk.

Ada bonus kecepatan: dari 186.627 potongan, hanya 25.739 yang unik. Tiap kata unik cukup diproses sekali lalu dikalikan frekuensinya, sehingga membangun kamus jadi 78 detik → 32 detik (Terukur).

Perbaikan kedua, yang tidak dikerjakan di lab tapi dipakai tim LLM sungguhan, adalah **deduplikasi data**: buang dokumen yang (hampir) identik sebelum membangun kamus.

### 5. Encode dan decode

- **decode**: cari arti tiap id (dalam byte), sambung semua byte, baru ubah ke teks. Disambung sebagai byte dulu karena satu karakter bisa terbelah di dua token.
- **encode**: potong teks dengan regex yang sama, lalu di tiap potongan terapkan merge **sesuai urutan saat kamus dibangun**. Token yang dibuat belakangan tersusun dari token yang lebih dulu, jadi urutannya tidak boleh diacak.

Contoh encode `" pembangkitan"` (13 byte) dengan kamus 1.000 token (Terukur):

| Merge (id) | Hasil |
|---|---|
| 256 `an` | `' ' p e m b an g k i t an` |
| 264 `ang` | `' ' p e m b ang k i t an` |
| 266 `' p'` | `' p' e m b ang k i t an` |
| 278 `em` | `' p' em b ang k i t an` |
| 303 `it` | `' p' em b ang k it an` |
| 349 `emb` | `' p' emb ang k it an` |
| 638 `angk` | `' p' emb angk it an` |
| 928 `' pemb'` | `' pemb' angk it an` → **4 token** |

Syarat wajib tokenizer: `decode(encode(teks)) == teks`. Di lab, seluruh data validasi (200.865 karakter) lolos uji ini.

### 6. Ukuran kamus: makin besar makin hemat, tapi tambahannya mengecil

Kamus yang lebih besar membuat teks lebih pendek, tapi setiap token butuh satu baris di tabel embedding model. Dengan lebar model `d_model` = 256, kamus V token butuh V × 256 parameter embedding (Rumus).

Karena BPE bekerja berurutan, 744 merge pertama dari kamus 4.000 sama persis dengan kamus 1.000. Satu kali membangun kamus besar sudah memberi semua kamus yang lebih kecil (di lab terbukti: `True`).

!!! warning "Jebakan umum"
    Memperbesar kamus tidak membuat istilah domain jadi satu token. BPE hanya membuat token untuk pola yang sering muncul di data pembangun kamus. Kalau istilahnya jarang ada di data itu, tokennya tetap terpecah berapa pun ukuran kamusnya.

## Hasil lab

Setup: Wikipedia Indonesia (221.874 artikel). Kamus dibangun dari 838 artikel acak (1.001.954 karakter). Semua tokenizer diuji di data validasi dari artikel lain: 27.805 kata, 201.484 byte.

**Perbandingan tokenizer di data validasi (Terukur)**

| Tokenizer | Ukuran kamus | Token per kata | Byte per token | % UNK | Waktu encode |
|---|---|---|---|---|---|
| char-level | 450 | 7,22 | 1,00 | 0 | 4,4 ms |
| word-level (1.000) | 1.001 | 1,35 | 5,38 | **36,1** | 10,4 ms |
| word-level (semua) | 25.740 | 1,35 | 5,38 | **14,9** | 11,7 ms |
| BPE kita (1.000) | 1.000 | 2,98 | 2,43 | 0 | 262,2 ms |
| GPT-2 | 50.257 | 2,69 | 2,70 | 0 | 13,5 ms |
| Qwen3 | 151.669 | 2,31 | 3,13 | 0 | 61,6 ms |
| o200k (GPT-4o) | 200.019 | 1,91 | 3,80 | 0 | 10,1 ms |
| Qwen3.5 | 248.077 | 1,86 | 3,90 | 0 | 63,9 ms |

![Token per kata per tokenizer](../assets/charts/modul1_tokenizer.svg)

Word-level kelihatan paling hemat, tapi 15–36% tokennya jadi `UNK`: teksnya hilang dan tidak bisa dikembalikan. BPE tidak pernah kehilangan teks.

**Ukuran kamus BPE kita (Terukur, kecuali kolom embedding = Rumus)**

| Ukuran kamus | Token per kata | Byte per token | Parameter embedding (V × 256) | Token kalimat PLTU |
|---|---|---|---|---|
| 500 | 3,68 | 1,97 | 128.000 | 56 |
| 1.000 | 2,98 | 2,43 | 256.000 | 52 |
| 2.000 | 2,54 | 2,86 | 512.000 | 48 |
| 4.000 | **2,22** | 3,27 | 1.024.000 | 47 |

![Ukuran kamus BPE vs token per kata](../assets/charts/modul1_kamus.svg)

Setiap kali kamus dilipatgandakan, beban embedding naik 2 kali, tapi penghematannya mengecil: −0,70, lalu −0,44, lalu −0,32 token per kata (Rumus, dari tabel).

Kalimat uji domain: *"PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator."* Dengan kamus 4.000, `PLTU` tetap 4 huruf terpisah dan `boiler` tetap `b o il er`.

**Pre-tokenization (Terukur)**

| | Tanpa potong kata | Potong kata dulu |
|---|---|---|
| jumlah token korpus train | 396.635 | 404.851 |
| byte per token | 2,53 | 2,48 |
| waktu membangun kamus | 78 detik | 32 detik |
| token terpanjang | kalimat 279 byte | kata utuh, mis. `' Cerambycidae'` |

Kompresinya sedikit lebih buruk karena satu token tidak boleh lagi berisi dua kata, tapi kamusnya berisi potongan kata yang masuk akal.

**Kecepatan encode kamus 4.000 di data validasi (Terukur)**

| Cara | Waktu |
|---|---|
| Python murni, tanpa cache | 295 ms |
| dengan cache, run pertama | 106 ms |
| dengan cache, run kedua | 12 ms |
| tiktoken (GPT-2, ditulis dalam Rust) | 13 ms |

## Kesimpulan

1. **Token per kata untuk bahasa Indonesia:** GPT-2 boros (2,69) karena kamusnya didominasi bahasa Inggris. Tokenizer multibahasa modern paling hemat (o200k 1,91, Qwen3.5 1,86) tapi kamusnya 200–250 ribu token. Kamus 4.000 kita yang dibangun dari teks Indonesia sudah lebih hemat dari GPT-2 dan Qwen3 (2,22), dengan kamus 12 kali dan 38 kali lebih kecil.
2. **Efek ke kecepatan:** lebih sedikit token berarti training dan inference lebih cepat dan konteks muat lebih banyak. Kecepatan tokenizer sendiri ditentukan implementasi (cache, Rust), bukan algoritmanya. Efek ke loss diukur di Modul 2 dengan *bits per byte*, supaya adil antar ukuran kamus.
3. **Perlu tokenizer sendiri untuk pretraining dari nol:** ya. Kamus yang dibangun dari bahasa sasaran jauh lebih efisien per slot. Tapi istilah domain hanya jadi token utuh kalau teks domain ikut masuk ke data pembangun kamus.

Berikutnya, [Modul 2A](modul2a.md) melatih GPT kecil dengan tokenizer ini.

## Unduh

- [Notebook Modul 1 (.ipynb)](../downloads/modul1.ipynb), tanpa output.
- Data: jalankan [prepare_data.py](../downloads/prepare_data.py) di folder yang sama dengan notebook. Script ini mengunduh `Dataset/idwiki_part1.parquet` (±140 MB, Wikipedia Indonesia dari Hugging Face) dan `Dataset/tinyshakespeare.txt`.
- Paket: `pandas`, `pyarrow`, `regex`, `tiktoken`, `transformers`. Modul ini jalan di CPU.
- Langkah 7 memuat tokenizer Qwen3 dan Qwen3.5 dari cache Hugging Face (`HF_HUB_OFFLINE=1`). Kalau belum punya cache-nya, hapus baris itu supaya tokenizer diunduh otomatis.
- Notebook menyimpan tokenizer ke `tokenizer/bpe_idwiki_4000.json`, yang dipakai Modul 2.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
