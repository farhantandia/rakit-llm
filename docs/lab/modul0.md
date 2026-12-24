# Modul 0 · GPU dan alat ukur

## Tujuan & posisi

Sebelum membandingkan arsitektur atau metode training, kita butuh alat ukur yang bisa dipercaya. Modul ini membangun empat alat yang dipakai di semua modul berikutnya:

| Alat | Mengukur | Dipakai untuk |
|---|---|---|
| `bench` | waktu sebuah operasi GPU | token/detik, ms per step |
| `mem_mb` / `peak_mb` | memori GPU saat ini dan puncaknya | menebak kapan *out of memory* |
| `set_seed` | mengunci semua sumber acak | eksperimen yang bisa diulang |
| `log_result` | mencatat satu eksperimen sebagai satu baris CSV | tabel dan grafik perbandingan |

```mermaid
flowchart LR
  M0[Modul 0<br/>alat ukur] --> M1[Modul 1<br/>tokenizer] --> M2[Modul 2<br/>GPT & posisi] --> M3[Modul 3<br/>attention]
  style M0 fill:#3f51b5,color:#fff
```

Label angka di situs ini: **Terukur** = hasil lab, **Rumus** = hasil hitungan, **Perkiraan** = dugaan yang belum diukur.

## Teori

### 1. GPU bekerja asinkron, jadi timer biasa menipu

Saat Python menjalankan `y = x @ x` di GPU, Python hanya *mengirim* perintah ke antrean GPU lalu langsung lanjut ke baris berikutnya. Kalau waktu diukur dengan `time.perf_counter()` saja, yang terukur hanya waktu mengirim perintah.

```mermaid
sequenceDiagram
  participant P as Python
  participant G as GPU
  P->>G: kirim matmul ke antrean
  Note over P: perf_counter() berhenti di sini<br/>kalau tanpa sync
  G-->>G: menghitung ±27 ms
  P->>G: torch.cuda.synchronize()
  G-->>P: selesai
  Note over P: baru sekarang waktunya benar
```

Contoh dari lab, matmul 4096 × 4096 di fp32:

| Cara ukur | Waktu | Label |
|---|---|---|
| tanpa `synchronize()` | 0,785 ms | Terukur |
| dengan `synchronize()` | 27,201 ms | Terukur |

Dari waktu yang benar kita bisa menghitung kecepatan hitung. Matmul N × N butuh 2 · N³ operasi (satu perkalian dan satu penjumlahan per elemen per langkah):

2 · 4096³ = 137.438.953.472 FLOP ≈ 1,374 × 10¹¹ FLOP, lalu 1,374 × 10¹¹ / 0,027201 detik ≈ **5,05 TFLOPS** (Rumus).

Fungsi `bench` menggabungkan tiga kebiasaan yang benar: **warmup** beberapa kali dulu, **sync** setelah tiap ulangan, dan ambil **median**, bukan rata-rata. Median tahan terhadap satu-dua ulangan yang lambat karena gangguan sistem.

!!! warning "Jebakan umum"
    Run pertama tanpa sync bisa memakan ±100 ms (Terukur). Itu biaya inisialisasi cuBLAS yang terjadi sekali di awal, bukan waktu hitung. Tanpa warmup, angka ini ikut masuk ke hasil.

<div class="viz" data-viz="async"></div>

### 2. Format angka: fp32, tf32, bf16, fp16

Komputer menyimpan bilangan desimal seperti notasi ilmiah, misalnya 1,2345 × 10³. Bit-nya dibagi tiga: **sign** (tanda), **exponent** (jangkauan, seberapa besar atau kecil) dan **mantissa** (ketelitian, berapa digit penting).

![Pembagian bit fp32, tf32, bf16, fp16](../assets/diagrams/format-bit.svg)

| Format | Exponent | Mantissa | Ketelitian | Nilai maksimum | Dipakai untuk |
|---|---|---|---|---|---|
| fp32 | 8 | 23 | ±7 digit | 3,4 × 10³⁸ | bobot master, state optimizer |
| tf32 | 8 | 10 | ±3 digit | 3,4 × 10³⁸ | mode hitung Tensor Core untuk matmul fp32 |
| bf16 | 8 | 7 | ±2–3 digit | 3,4 × 10³⁸ | training dan inference LLM modern |
| fp16 | 5 | 10 | ±3 digit | 65.504 | inference lama, training perlu *loss scaling* |

bf16 dipilih untuk LLM karena exponent-nya 8 bit, sama dengan fp32. Nilai besar seperti aktivasi dan gradient tidak berubah jadi `inf`. Yang dikorbankan cuma ketelitian, dan jaringan saraf cukup toleran terhadap itu.

Contoh nyata dari lab (Terukur):

| Format | 1/3 tersimpan sebagai | 1 + 0,001 | eps (jarak terkecil di sekitar 1) |
|---|---|---|---|
| fp32 | 0,3333333433 | 1,001000 | 1,2 × 10⁻⁷ |
| bf16 | 0,3339843750 | **1,000000** | 7,8 × 10⁻³ |
| fp16 | 0,3332519531 | 1,000977 | 9,8 × 10⁻⁴ |

Di bf16, 1 + 0,001 tetap 1. Jarak terkecil di sekitar 1 adalah 0,0078, jadi bf16 hanya bisa menyimpan 1,0000 lalu langsung 1,0078. Nilai 1,001 lebih dekat ke 1,0000 dan dibulatkan ke sana.

Inilah alasan **mixed precision**. Update bobot `w = w − lr · grad` sering bernilai sangat kecil, misalnya 0,0001. Kalau bobot disimpan di bf16, update itu hilang di setiap step dan model tidak belajar. Jadi matmul berat dihitung di bf16 supaya cepat, sedangkan bobot master dan state AdamW tetap di fp32.

### 3. Memori: yang berbahaya adalah puncaknya

*Out of memory* terjadi karena puncak sesaat, bukan pemakaian akhir. Tiga angka dari PyTorch:

| Fungsi | Arti |
|---|---|
| `torch.cuda.memory_allocated()` | memori yang sedang dipakai tensor |
| `torch.cuda.max_memory_allocated()` | puncak sejak `reset_peak_memory_stats()` |
| `torch.cuda.memory_reserved()` | memori yang dipesan PyTorch dari GPU (cache) |

Hitungan cepat: tensor fp32 4096 × 4096 = 16.777.216 angka × 4 byte = 67.108.864 byte = **64 MB** (Rumus, 1 MB = 2²⁰ byte).

Contoh puncak ≠ akhir: `s = (a @ a).relu().sum()` hanya menyisakan satu angka, tapi selama dihitung ada dua hasil antara 64 MB yang hidup bersamaan. Saat training, aktivasi tiap layer disimpan selama forward untuk dipakai backward, jadi puncaknya jauh di atas ukuran model.

Patokan kasar training AdamW di fp32: **16 byte per parameter** (bobot 4 + gradient 4 + dua state Adam 4 + 4), belum termasuk aktivasi.

| Model | Hitungan | Hasil (Rumus) |
|---|---|---|
| 20 juta parameter | 20.000.000 × 16 byte | ±305 MB |
| 1 miliar parameter | 1.000.000.000 × 16 byte | ±14,9 GB, tidak muat di GPU 6 GB |

### 4. Seed: hasil yang bisa diulang, dan seberapa besar faktor keberuntungan

Semua "acak" di komputer adalah *pseudo-random*: deret angka yang ditentukan satu angka awal, yaitu **seed**. `set_seed` mengunci tiga sumber acak sekaligus: `random`, `numpy` dan `torch`.

Seed juga menunjukkan seberapa besar keberuntungan memengaruhi hasil. Di lab, model kecil yang sama persis dilatih dengan data yang sama, hanya seed inisialisasinya yang beda. Loss akhirnya berbeda sampai ±2,3 kali (tabel di Hasil lab).

!!! warning "Jebakan umum"
    Satu run per metode belum cukup untuk menyimpulkan metode A lebih baik dari B. Kalau selisihnya lebih kecil dari variasi antar seed, anggap seri. Di modul-modul berikutnya, selisih kecil selalu dibaca dengan aturan ini.

### 5. Satu eksperimen = satu baris CSV

`log_result` menambahkan satu baris ke CSV (mode *append*) beserta kolom waktu. Hasil tidak tercecer di output cell yang hilang saat notebook dijalankan ulang, dan semua run bisa dibandingkan dalam satu tabel. Semua grafik di situs ini digambar ulang langsung dari CSV lab tersebut.

## Hasil lab

Setup: NVIDIA GeForce RTX 4050 Laptop GPU 6 GB, PyTorch 2.14 (CUDA 13.0), matmul N = 4096, median dari 10 ulangan setelah 3 kali warmup.

**Kecepatan matmul (Terukur)**

| Format | ms | TFLOPS |
|---|---|---|
| fp32 | 24,41 | 5,6 |
| tf32 | 12,82 | 10,7 |
| bf16 | 6,49 | 21,2 |

Run kedua yang dicatat ke CSV memberi fp32 27,29 ms (5,0 TFLOPS) dan bf16 6,82 ms (20,2 TFLOPS). Selisih antar run 5–12% itu wajar di GPU laptop.

![Matmul 4096 × 4096 di RTX 4050](../assets/charts/modul0_matmul.svg)

**Memori (Terukur)**

| Kejadian | Memori |
|---|---|
| sebelum mulai | 8,1 MB |
| setelah membuat `a` (fp32 4096 × 4096) | 72,1 MB |
| setelah `b = a @ a` | 136,1 MB |
| `(a @ a).relu().sum()`: naik di akhir | 0,0 MB |
| `(a @ a).relu().sum()`: naik di puncak | 128,0 MB |

**Ketelitian bf16 (Terukur):** selisih maksimum hasil matmul fp32 vs bf16 adalah 1,2467. Nilai hasil matmul ini berskala sekitar √4096 = 64, jadi selisih itu berarti kesalahan relatif bf16 sekitar 1–2% (Rumus).

**Pengaruh seed (Terukur)**, model MLP kecil, 200 step, data sama:

| Seed | Loss akhir |
|---|---|
| 1 | 0,00324 |
| 2 | 0,00213 |
| 3 | 0,00143 |
| 1 (diulang) | 0,00324 |

## Kesimpulan

- Ukur waktu GPU selalu dengan warmup, `synchronize()` dan median. Tanpa sync, angka 0,785 ms jauh dari waktu sebenarnya, 27,2 ms.
- bf16 hampir 4 kali lebih cepat dari fp32 di GPU ini (6,49 ms vs 24,41 ms) dan memorinya separuh. Harganya ketelitian, sehingga bobot master tetap fp32.
- Yang menentukan *out of memory* adalah puncak, bukan pemakaian akhir.
- Variasi antar seed bisa sebesar 2 kali lipat di model kecil. Selisih kecil antar metode perlu beberapa seed sebelum disimpulkan.

Berikutnya, [Modul 1](modul1.md) membangun tokenizer sendiri dan mengukurnya dengan alat-alat ini.

## Unduh

- [Notebook Modul 0 (.ipynb)](../downloads/modul0.ipynb). Tanpa output: jalankan sendiri, lalu bandingkan dengan angka di atas.
- Butuh GPU NVIDIA dengan CUDA. Bagian bf16 butuh GPU generasi Ampere atau lebih baru (RTX 30xx, A100, RTX 40xx). GPU T4 di Colab gratis tidak mendukung bf16 dengan baik, jadi angka bf16-mu akan berbeda.
- Modul ini tidak butuh dataset. Modul berikutnya memakai [prepare_data.py](../downloads/prepare_data.py) untuk mengunduh data.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
