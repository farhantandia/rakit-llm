# Modul 0 · GPU dan alat ukur

**Posisi dalam jalur lab:** Modul 0 adalah titik awal seluruh praktikum Rakit LLM. Sebelum merakit tokenizer ([Modul 1](modul1.md)) atau melatih GPT mini ([Modul 2A](modul2a.md)), kita perlu memastikan alat ukur kecepatan, memori, dan reproduksibilitas GPU benar-benar akurat.

Setiap modul di lab ini membandingkan dua metode secara adil: dua tokenizer, dua metode posisi, atau dua jenis attention. Perbandingan tersebut hanya bermakna jika cara mengukurnya tepat dan konsisten. Sebelum menyentuh model apa pun, kita harus mampu menjawab tiga pertanyaan dengan angka yang benar: berapa lama sebuah operasi berjalan di GPU (*Graphics Processing Unit*), berapa memori GPU yang dipakai, dan apakah hasilnya identik ketika eksperimen diulang.

Contohnya, perkalian dua matriks 4.096 × 4.096 di GPU laptop kita terukur 0,785 ms kalau diukur dengan cara yang salah, dan 27,201 ms kalau diukur dengan benar (Terukur). Selisihnya sekitar 35 kali. Kalau angka yang salah dipakai, semua kesimpulan tentang speed di modul berikutnya ikut salah.

Modul ini adalah modul pertama, jadi belum ada hasil dari modul lain. Semua angka di halaman ini diukur di laptop dengan GPU NVIDIA GeForce RTX 4050 Laptop (6 GB). Di GPU lain angkanya berbeda, tetapi polanya sama. Hasil modul ini dipakai lagi oleh [Modul 1](modul1.md) dan seterusnya: fungsi `bench`, `mem_mb`, `peak_mb`, `set_seed`, dan `log_result`, ditambah patokan kecepatan GPU 21,2 TFLOPS di bf16.

```mermaid
flowchart LR
  M0[Modul 0<br/>alat ukur] --> M1[Modul 1<br/>tokenizer] --> M2[Modul 2<br/>GPT & posisi] --> M3[Modul 3<br/>attention]
  style M0 fill:#3f51b5,color:#fff
```

## Tujuan modul

Setelah modul ini, kita bisa:

1. Mengukur waktu operasi GPU dengan benar, dan menjelaskan kenapa `time.perf_counter()` saja memberi angka yang salah.
2. Menghitung kecepatan GPU dalam TFLOPS dari waktu yang terukur.
3. Menjelaskan perbedaan format angka fp32, tf32, bf16, dan fp16, beserta untung dan ruginya.
4. Mengukur memori GPU yang sedang terpakai dan memori puncak (peak memory) sebuah operasi.
5. Membuat eksperimen yang bisa diulang dengan seed, dan menilai seberapa besar pengaruh faktor acak pada hasil.
6. Mencatat setiap hasil eksperimen ke file CSV supaya semua hasil bisa dibandingkan dalam satu tabel.

## Kenapa ini penting

Ada tiga kesalahan pengukuran yang sering terjadi. Ketiganya dibahas di modul ini:

| Kesalahan | Akibatnya | Dibahas di |
|---|---|---|
| Mengukur waktu GPU tanpa menunggu GPU selesai bekerja | waktu terlihat puluhan kali lebih cepat dari kenyataan | Langkah 2 |
| Hanya melihat memori setelah operasi selesai | program kehabisan memori, padahal angka akhirnya kecil | Langkah 5 |
| Menarik kesimpulan dari satu kali run | perbedaan karena faktor acak dianggap perbedaan karena metode | Langkah 6 |

Pilihan format angka juga berdampak langsung pada model sungguhan. Weight model terbuka seperti Llama 3 dan Qwen3 dibagikan dalam format bf16, yang memakai 2 byte per parameter. Model 1 miliar parameter butuh 4 GB di fp32 dan 2 GB di bf16 (Rumus). Untuk GPU 6 GB, selisih ini menentukan model mana yang bisa dijalankan.

## Prasyarat

- **Pengetahuan:** Python dasar dan sedikit PyTorch, yaitu membuat tensor dan memakai operator `@` untuk perkalian matriks. Pengetahuan tentang GPU tidak diperlukan; semua istilah dijelaskan di glosarium.
- **Modul sebelumnya:** tidak ada. Ini modul pertama.
- **Untuk menjalankan notebook:** satu GPU NVIDIA yang mendukung CUDA, dan paket `torch` versi CUDA, `numpy`, `pandas`, `matplotlib`. Tidak butuh dataset. Rinciannya ada di bagian [Unduh](#unduh).

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Apakah GPU terbaca oleh PyTorch? | ya: RTX 4050 Laptop, 6,00 GiB, PyTorch 2.14.0 dengan CUDA 13.0 |
| 2 | Kenapa timer biasa salah untuk GPU? | tanpa synchronize terukur 0,785 ms, dengan synchronize 27,201 ms |
| 3 | Bagaimana mengukur waktu GPU dengan benar? | fungsi `bench`: warmup 3 kali, lalu median dari 10 kali |
| 4 | Apa beda fp32, tf32, bf16, dan fp16? | bf16 21,2 TFLOPS, fp32 5,6 TFLOPS; tetapi di bf16, 1 + 0,001 = 1 |
| 5 | Berapa memori yang dipakai sebuah operasi? | memori puncak naik 128,0 MB, padahal pemakaian akhir naik 0,0 MB |
| 6 | Bagaimana membuat hasil bisa diulang? | seed sama memberi angka identik; seed berbeda membuat loss berbeda sampai 2,3 kali |
| 7 | Bagaimana mencatat semua hasil? | `log_result` menulis satu baris per eksperimen ke `results/modul0.csv` |

Setiap angka di halaman ini diberi label **Terukur**, **Rumus**, **Perkiraan**, atau **Literatur**. Artinya dijelaskan di [halaman utama](../index.md).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| GPU (Graphics Processing Unit) | Prosesor dengan ribuan inti kecil yang mengerjakan banyak hitungan sederhana secara bersamaan. Sangat cocok untuk perkalian matriks. | RTX 4050 Laptop |
| CPU (Central Processing Unit) | Prosesor utama komputer. Di lab ini CPU menjalankan Python dan mengirim perintah ke GPU. | |
| CUDA | Platform dari NVIDIA untuk menjalankan program di GPU. PyTorch memakainya di balik layar. | `device="cuda"` |
| VRAM | Memori milik GPU, terpisah dari RAM komputer. Tensor yang dihitung di GPU harus berada di sini. | 6 GB |
| Tensor | Kumpulan angka berbentuk tabel berdimensi satu, dua, atau lebih. Satuan data di PyTorch. | tabel 4.096 × 4.096 angka acak |
| Matmul (matrix multiplication) | Perkalian matriks, operasi utama di jaringan saraf. | `x @ x` |
| Kernel | Satu program kecil yang dijalankan di GPU, misalnya satu matmul. | |
| cuBLAS | Pustaka dari NVIDIA berisi kernel matmul yang sudah dioptimalkan. PyTorch memakainya untuk operator `@`. | |
| Asinkron (asynchronous) | CPU mengirim perintah ke GPU lalu langsung lanjut ke baris berikutnya tanpa menunggu hasilnya. | Langkah 2 |
| Synchronize | Membuat CPU menunggu sampai semua perintah di GPU selesai. | `torch.cuda.synchronize()` |
| Warmup | Menjalankan operasi beberapa kali sebelum diukur, supaya biaya persiapan yang hanya terjadi sekali di awal tidak ikut terukur. | 3 kali di `bench` |
| Benchmark | Pengukuran kecepatan dengan cara yang tetap, supaya hasilnya bisa dibandingkan. | |
| Median | Nilai tengah setelah data diurutkan. Tidak terpengaruh satu atau dua nilai ekstrem. | median dari 1, 2, 3, 4, 100 adalah 3 |
| Outlier | Nilai yang jauh berbeda dari kebanyakan nilai lain, misalnya satu run yang terganggu proses lain. | |
| FLOP (floating point operation) | Satu operasi hitung pada bilangan desimal: satu penjumlahan atau satu perkalian. | |
| TFLOPS | Tera-FLOP per detik, yaitu 10¹² FLOP per detik. Satuan kecepatan hitung. | 21,2 TFLOPS di bf16 |
| Floating point | Cara komputer menyimpan bilangan desimal, mirip notasi ilmiah 1,2345 × 10³. | |
| Exponent | Bagian bilangan floating point yang menentukan jangkauan: seberapa besar atau kecil angka yang bisa disimpan. | pangkat 10³ |
| Mantissa | Bagian bilangan floating point yang menentukan ketelitian: berapa digit yang tersimpan. | 1,2345 |
| fp32, fp16, bf16 | Format floating point 32 bit, 16 bit, dan 16 bit versi *brain float* yang dirancang Google untuk deep learning. | Langkah 4 |
| tf32 (TensorFloat-32) | Mode hitung matmul fp32 di Tensor Core: data tetap disimpan 32 bit, tetapi ketelitian di dalam perkalian dikurangi supaya lebih cepat. | Langkah 4 |
| Tensor Core | Bagian khusus di GPU NVIDIA yang menghitung matmul format rendah (tf32, bf16, fp16) jauh lebih cepat daripada inti biasa. | |
| eps (machine epsilon) | Selisih antara 1 dan bilangan terkecil sesudah 1 yang bisa disimpan sebuah format. Makin kecil, makin teliti. | bf16: 0,0078 |
| Mixed precision | Teknik training: hitungan berat dijalankan di bf16 supaya cepat, tetapi weight utama disimpan di fp32 supaya perubahan kecil tidak hilang. | Langkah 4 |
| Allocated memory | Memori GPU yang sedang dipakai tensor. | `torch.cuda.memory_allocated()` |
| Reserved memory | Memori GPU yang sudah dipesan PyTorch, termasuk bagian yang sedang kosong. Selalu sama atau lebih besar dari allocated. | `torch.cuda.memory_reserved()` |
| Peak memory | Pemakaian memori tertinggi selama operasi berjalan. | `torch.cuda.max_memory_allocated()` |
| CUDA out of memory (OOM) | Error yang muncul saat program meminta memori GPU lebih dari yang tersedia. | |
| CUDA context | Memori yang dipakai driver dan CUDA sendiri. Tidak dihitung oleh PyTorch, tetapi terlihat di `nvidia-smi`. | |
| Hasil antara (intermediate) | Tensor sementara yang dibuat di tengah perhitungan lalu dibuang. | hasil `a @ a` sebelum `.relu()` |
| Activation | Hasil antara tiap layer jaringan saraf. Selama training, activation disimpan untuk menghitung gradient. | |
| Forward pass, backward pass | Forward: menghitung tebakan model dari input. Backward: menghitung gradient dari loss ke setiap weight. | |
| Loss | Angka yang mengukur seberapa salah tebakan model. Makin kecil, makin baik. | 0,00324 di Langkah 6 |
| Gradient | Untuk setiap weight: arah dan besar perubahan yang membuat loss turun. | |
| Optimizer, AdamW | Optimizer adalah algoritma yang mengubah weight berdasarkan gradient. AdamW adalah optimizer yang paling umum dipakai untuk LLM. | |
| Learning rate | Besar perubahan weight di setiap update. | `lr=1e-2` di Langkah 6 |
| Step | Satu kali update weight selama training: hitung loss, hitung gradient, ubah weight. | 200 step di Langkah 6 |
| Seed | Angka awal pembangkit bilangan acak. Seed sama menghasilkan deret angka acak yang sama. | `set_seed(42)` |
| Pseudo-random | Deret angka yang terlihat acak tetapi seluruhnya ditentukan oleh seed. | |
| CSV (comma-separated values) | File tabel berbentuk teks: satu baris per data, kolom dipisah koma. Bisa dibuka di Excel atau pandas. | `results/modul0.csv` |

## Langkah 1: memeriksa GPU

Sebelum mengukur apa pun, kita pastikan PyTorch bisa memakai GPU. Sel pertama notebook mencetak lokasi program Python, versi PyTorch, versi CUDA yang dipakai saat PyTorch dibuat, apakah GPU tersedia, lalu nama GPU dan total memorinya.

??? example "Kode Langkah 1: memeriksa GPU dan versi PyTorch"

    ```python
    import sys, torch
    print(sys.executable)
    print(torch.__version__, "| CUDA build:", torch.version.cuda)
    print("GPU tersedia:", torch.cuda.is_available())
    props = torch.cuda.get_device_properties(0)
    print(props.name, f"{props.total_memory / 2**30:.2f} GiB")
    ```

**Hasil (Terukur):** PyTorch 2.14.0 dengan CUDA 13.0, `GPU tersedia: True`, dan GPU NVIDIA GeForce RTX 4050 Laptop dengan memori 6,00 GiB (1 GiB = 2³⁰ byte).

**Cara membaca hasil:** kalau baris ketiga mencetak `GPU tersedia: False`, PyTorch tidak melihat GPU. Dua penyebab yang paling umum: paket PyTorch yang terpasang adalah versi tanpa CUDA, atau driver NVIDIA belum terpasang. Semua sel berikutnya membutuhkan GPU, jadi masalah ini harus diperbaiki dulu.

## Langkah 2: kenapa timer biasa salah untuk GPU

Saat Python menjalankan `y = x @ x` dengan tensor di GPU, CPU tidak menghitung perkalian itu sendiri. CPU hanya mengirim perintah ke antrean GPU, lalu langsung lanjut ke baris berikutnya. Cara kerja ini disebut **asinkron**. Keuntungannya, CPU bisa menyiapkan perintah berikutnya sementara GPU masih menghitung. Akibatnya untuk pengukuran: kalau jam dibaca tepat setelah baris `x @ x`, yang terukur hanya waktu CPU mengirim perintah.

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

<div class="viz" data-viz="async"></div>

**Eksperimen:** notebook membuat tensor `x` berukuran 4.096 × 4.096 berisi angka acak fp32, lalu mengukur waktu `x @ x` dengan `time.perf_counter()` dua kali. Percobaan A membaca jam akhir langsung setelah `x @ x`. Percobaan B memanggil `torch.cuda.synchronize()` dulu, sehingga CPU menunggu GPU selesai sebelum jam akhir dibaca. Tensor dan operasinya sama di kedua percobaan.

??? example "Kode Langkah 2: percobaan A, tanpa synchronize"

    ```python
    import time
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()          # pastikan pembuatan x sudah selesai

    t0 = time.perf_counter()
    y = x @ x
    t1 = time.perf_counter()
    print(f"tanpa sync : {(t1 - t0) * 1000:.3f} ms")
    ```

??? example "Kode Langkah 2: percobaan B, dengan synchronize"

    ```python
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = x @ x
    torch.cuda.synchronize()          # tunggu GPU benar-benar selesai
    t1 = time.perf_counter()
    print(f"dengan sync: {(t1 - t0) * 1000:.3f} ms")
    ```

**Hasil (Terukur):**

| Percobaan | Waktu terukur | Yang sebenarnya terukur |
|---|---|---|
| A, tanpa synchronize | 0,785 ms | waktu CPU mengirim perintah ke antrean GPU |
| B, dengan synchronize | 27,201 ms | waktu GPU menghitung matmul |

**Dari waktu ke kecepatan (Rumus).** Perkalian dua matriks N × N membutuhkan kira-kira N³ perkalian dan N³ penjumlahan, jadi sekitar 2 × N³ FLOP. Untuk N = 4.096:

$$2 \times 4.096^3 = 137.438.953.472 \text{ FLOP} \approx 1{,}37 \times 10^{11} \text{ FLOP}$$

Dibagi waktu percobaan B: 1,37 × 10¹¹ FLOP / 0,0272 detik ≈ 5,1 × 10¹² FLOP per detik, yaitu 5,1 TFLOPS. Kalau dibagi waktu percobaan A, hasilnya sekitar 175 TFLOPS, angka yang mustahil untuk GPU laptop ini.

**Cara membaca hasil:** angka A sekitar 35 kali lebih kecil dari angka B (27,201 / 0,785). Kalau sebuah benchmark melaporkan kecepatan yang jauh di atas kemampuan GPU, penyebab paling mungkin adalah pengukuran tanpa synchronize. Setiap pengukuran waktu GPU harus diakhiri `torch.cuda.synchronize()`.

!!! warning "Jebakan umum"
    Pada run pertama setelah notebook dibuka, percobaan A bisa mencapai sekitar 100 ms (Terukur), karena PyTorch menyiapkan cuBLAS satu kali di awal. Itu biaya persiapan, bukan waktu hitung. Tanpa warmup, biaya ini ikut masuk ke hasil.

## Langkah 3: fungsi `bench` untuk mengukur waktu

Semua angka waktu di lab ini diukur dengan satu fungsi yang sama, `bench(fn, warmup=3, iters=10)`. Cara kerjanya:

1. Menjalankan `fn` sebanyak 3 kali tanpa diukur (warmup), untuk membuang biaya persiapan seperti persiapan cuBLAS di Langkah 2.
2. Memanggil `torch.cuda.synchronize()` supaya pekerjaan warmup selesai sebelum pengukuran dimulai.
3. Menjalankan `fn` sebanyak 10 kali. Setiap kali, jam akhir dibaca setelah `torch.cuda.synchronize()`.
4. Mengurutkan 10 waktu itu dan mengembalikan median-nya, dalam detik.

`bench` memakai median, bukan rata-rata, karena satu run yang terganggu proses lain di laptop bisa menarik rata-rata jauh ke atas. Contoh (Rumus): median dari 10, 11, 10, 12, 95 ms adalah 11 ms, sedangkan rata-ratanya 27,6 ms.

??? example "Kode Langkah 3: fungsi bench"

    ```python
    def bench(fn, warmup=3, iters=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2]   # median, tahan terhadap outlier
    ```

Langkah ini hanya mendefinisikan fungsi, jadi tidak ada hasil terukur. Hasilnya terlihat di Langkah 4.

## Langkah 4: format angka fp32, tf32, bf16, dan fp16

Komputer menyimpan bilangan desimal dalam format **floating point**, yang mirip notasi ilmiah 1,2345 × 10³. Bit-bit bilangan dibagi menjadi tiga bagian:

| Bagian | Fungsinya | Dalam contoh 1,2345 × 10³ |
|---|---|---|
| sign (1 bit) | tanda positif atau negatif | + |
| exponent | jangkauan: seberapa besar atau kecil angka yang bisa disimpan | 10³ |
| mantissa | ketelitian: berapa digit yang tersimpan | 1,2345 |

![Pembagian bit fp32, tf32, bf16, fp16](../assets/diagrams/format-bit.svg)

Makin banyak bit, makin teliti angkanya, tetapi makin besar memori yang dipakai dan makin lambat dihitung. Empat format yang umum di deep learning:

| Format | Total bit | Bit exponent | Bit mantissa | Ketelitian | Angka terbesar | Dipakai untuk |
|---|---|---|---|---|---|---|
| fp32 (float32) | 32 | 8 | 23 | ±7 digit desimal | ±3,4 × 10³⁸ | format bawaan PyTorch; weight utama saat training |
| tf32 (TensorFloat-32) | 19, disimpan dalam 32 | 8 | 10 | ±3 digit | ±3,4 × 10³⁸ | mode hitung matmul fp32 di Tensor Core, bukan format penyimpanan |
| bf16 (bfloat16) | 16 | 8 | 7 | ±2–3 digit | ±3,4 × 10³⁸ | training dan inference LLM modern |
| fp16 (float16) | 16 | 5 | 10 | ±3 digit | 65.504 | inference; training butuh teknik tambahan bernama *loss scaling* |

bf16 dan fp32 punya exponent yang sama besar (8 bit), jadi jangkauannya sama; bf16 hanya mengurangi ketelitian. fp16 sedikit lebih teliti daripada bf16, tetapi angka terbesarnya hanya 65.504. Nilai yang lebih besar menjadi tak hingga (`inf`) dan merusak training. Karena itu LLM modern umumnya di-train dengan bf16. Untuk tf32, data tetap disimpan 32 bit di memori, dan mantissa hanya dipotong menjadi 10 bit di dalam perkalian. Mode ini diaktifkan dengan `torch.set_float32_matmul_precision("high")` tanpa mengubah kode lain.

### 4a. Kecepatan setiap format

**Eksperimen:** notebook membuat matriks acak `a32` (fp32, 4.096 × 4.096) dan salinannya `a16` (bf16), lalu mengukur matmul dengan `bench` dalam tiga setting: fp32 murni (mode `"highest"`), fp32 dengan tf32 (mode `"high"`), dan bf16. Ukuran matriks dan cara ukurnya sama. Kecepatan dihitung dengan rumus Langkah 2: 2 × N³ / waktu.

??? example "Kode Langkah 4a: kecepatan fp32, tf32, dan bf16"

    ```python
    N = 4096
    flop = 2 * N**3
    a32 = torch.randn(N, N, device="cuda")
    a16 = a32.to(torch.bfloat16)

    torch.set_float32_matmul_precision("highest")
    t = bench(lambda: a32 @ a32); print(f"fp32       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")

    torch.set_float32_matmul_precision("high")      # izinkan TF32 (Tensor Core)
    t = bench(lambda: a32 @ a32); print(f"tf32       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")

    t = bench(lambda: a16 @ a16); print(f"bf16       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")
    torch.set_float32_matmul_precision("highest")   # kembalikan default
    ```

**Hasil (Terukur):**

| Format | Waktu | Kecepatan | Dibanding fp32 |
|---|---|---|---|
| fp32 | 24,41 ms | 5,6 TFLOPS | 1× |
| tf32 | 12,82 ms | 10,7 TFLOPS | 1,9× lebih cepat |
| bf16 | 6,49 ms | 21,2 TFLOPS | 3,8× lebih cepat |

![Matmul 4096 × 4096 di RTX 4050](../assets/charts/modul0_matmul.svg)

**Cara membaca hasil:**

- tf32 dan bf16 lebih cepat karena keduanya memakai Tensor Core. bf16 juga hanya membaca setengah jumlah byte dibanding fp32, karena setiap angka 2 byte, bukan 4 byte.
- Kecepatan fp32 di sini (5,6 TFLOPS) sedikit lebih tinggi dari Langkah 2 (5,1 TFLOPS). Langkah 2 mengukur satu kali tanpa warmup, sedangkan `bench` mengambil median 10 kali setelah warmup. Angka dari `bench` yang dipakai.
- Angka 21,2 TFLOPS (bf16) menjadi patokan kecepatan GPU ini di modul-modul berikutnya.

### 4b. Ketelitian setiap format

**Eksperimen:** untuk fp32, bf16, dan fp16, notebook menyimpan angka 1/3, menghitung 1 + 0,001, lalu mencetak eps dan angka terbesar setiap format dengan `torch.finfo`.

??? example "Kode Langkah 4b: ketelitian setiap format"

    ```python
    for dt in [torch.float32, torch.bfloat16, torch.float16]:
        sepertiga = torch.tensor(1/3, dtype=dt)
        satu_plus = torch.tensor(1.0, dtype=dt) + torch.tensor(0.001, dtype=dt)
        info = torch.finfo(dt)
        print(f"{str(dt):15} 1/3={sepertiga.item():.10f}  1+0.001={satu_plus.item():.6f}  "
              f"eps={info.eps:.1e}  maks={info.max:.1e}")
    ```

**Hasil (Terukur):**

| Format | 1/3 tersimpan sebagai | Hasil 1 + 0,001 | eps | Angka terbesar |
|---|---|---|---|---|
| fp32 | 0,3333333433 | 1,001000 | 1,2 × 10⁻⁷ | 3,4 × 10³⁸ |
| bf16 | 0,3339843750 | **1,000000** | 7,8 × 10⁻³ | 3,4 × 10³⁸ |
| fp16 | 0,3332519531 | 1,000977 | 9,8 × 10⁻⁴ | 6,6 × 10⁴ |

**Cara membaca hasil:** eps bf16 adalah 0,0078. Setelah 1,0000, bilangan berikutnya yang bisa disimpan bf16 adalah 1,0078; tidak ada bilangan di antaranya. Hasil 1,001 lebih dekat ke 1,0000, jadi dibulatkan ke 1,0000 dan tambahan 0,001 hilang.

Akibatnya untuk training: setiap weight `w` diubah dengan rumus `w = w - lr * grad`. Nilai `lr * grad` sering sangat kecil, misalnya 0,0001. Kalau weight 1,0 disimpan dalam bf16, hasil 1,0 − 0,0001 dibulatkan kembali ke 1,0. Kalau ini terjadi di setiap step, weight tidak pernah berubah dan model tidak belajar. Solusi yang umum dipakai adalah **mixed precision**: matmul di forward pass dan backward pass dijalankan di bf16 supaya cepat, sedangkan weight utama dan nilai yang disimpan optimizer tetap di fp32.

### 4c. Selisih hasil matmul bf16 dibanding fp32

**Eksperimen:** notebook menghitung `a32 @ a32` (fp32) dan `a16 @ a16` (bf16), lalu mencari selisih terbesar di antara 16.777.216 elemen hasilnya.

??? example "Kode Langkah 4c: selisih terbesar bf16 dibanding fp32"

    ```python
    (a32 @ a32 - (a16 @ a16).float()).abs().max()
    ```

**Hasil (Terukur):** selisih terbesar 1,2467.

**Cara membaca hasil:** selisih ini perlu dibandingkan dengan besar angkanya. Setiap elemen hasil adalah jumlah dari 4.096 perkalian dua angka acak, sehingga besarnya biasanya sekitar √4.096 = 64 (Rumus, untuk angka acak dengan rata-rata 0 dan simpangan baku 1). Selisih terbesar 1,25 dari angka yang biasanya sekitar 64 berarti sekitar 2%. Untuk jaringan saraf, kesalahan sebesar ini umumnya masih bisa diterima. Untuk update weight seperti di Langkah 4b, tidak.

Ada tiga batasan bf16 yang perlu diingat:

1. **Percepatan hampir 4× hanya berlaku untuk operasi besar** seperti matmul 4.096 × 4.096. Untuk operasi kecil, atau operasi selain matmul seperti softmax dan layer normalization, waktu lebih banyak habis untuk mengirim perintah dan membaca-menulis memori. Saat men-train model utuh, percepatan total biasanya di bawah 4× (Perkiraan).
2. **Butuh GPU yang Tensor Core-nya mendukung bf16**, yaitu NVIDIA generasi Ampere (misalnya RTX 30xx dan A100) atau yang lebih baru. RTX 4050 termasuk generasi Ada dan mendukung bf16. GPU lama seperti T4 dan V100 tidak.
3. **bf16 memakai setengah memori fp32.** Model 1 miliar parameter butuh 4 GB di fp32 (4 byte per parameter) dan 2 GB di bf16 (2 byte per parameter) (Rumus).

## Langkah 5: mengukur memori GPU

Error **CUDA out of memory** muncul saat program meminta memori GPU lebih dari yang tersedia, walaupun hanya sesaat. Jadi yang menentukan adalah pemakaian tertinggi (peak memory) selama operasi berjalan, bukan pemakaian setelah operasi selesai. PyTorch menyediakan tiga fungsi:

| Fungsi | Artinya |
|---|---|
| `torch.cuda.memory_allocated()` | memori yang sedang dipakai tensor saat ini |
| `torch.cuda.max_memory_allocated()` | memori tertinggi sejak terakhir kali `torch.cuda.reset_peak_memory_stats()` dipanggil |
| `torch.cuda.memory_reserved()` | memori yang sudah dipesan PyTorch dari GPU, termasuk bagian yang sedang kosong |

Notebook membungkus dua fungsi pertama menjadi `mem_mb()` dan `peak_mb()`, yang mengembalikan angka dalam MB. Di modul ini 1 MB = 2²⁰ byte = 1.048.576 byte, sama dengan cara PyTorch menghitung. Angka di `nvidia-smi` (program pemantau GPU dari NVIDIA) lebih besar dari ketiga angka ini, karena `nvidia-smi` juga menghitung CUDA context, sekitar 300–500 MB (Perkiraan).

**Hitungan sebelum eksperimen (Rumus):** tensor fp32 berukuran 4.096 × 4.096 berisi 16.777.216 angka. Setiap angka fp32 memakai 4 byte, jadi totalnya 67.108.864 byte = 64 MB.

**Eksperimen:** setelah menghapus tensor dari Langkah 4 dan membersihkan memori, notebook membuat tensor `a` (fp32, 4.096 × 4.096), menghitung `b = a @ a`, lalu menghitung `s = (a @ a).relu().sum()`. Perhitungan terakhir membuat dua hasil antara berukuran 64 MB (hasil `a @ a`, lalu hasil `.relu()`), lalu `.sum()` menjumlahkan semuanya menjadi satu angka dan kedua hasil antara dibuang. Catatan memori puncak direset sebelum setiap pengukuran.

??? example "Kode Langkah 5: fungsi mem_mb, peak_mb, dan membersihkan memori"

    ```python
    import gc

    def mem_mb():  return torch.cuda.memory_allocated() / 2**20
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20

    for name in ["x", "y", "a32", "a16", "ref", "out", "rel"]:
        globals().pop(name, None)            # hapus kalau ada
    gc.collect(); torch.cuda.empty_cache()
    print(f"allocated: {mem_mb():.1f} MB   reserved: {torch.cuda.memory_reserved()/2**20:.1f} MB")
    ```

??? example "Kode Langkah 5: memori sebuah matmul"

    ```python
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(4096, 4096, device="cuda")      # fp32
    print(f"setelah a     : {mem_mb():7.1f} MB")
    b = a @ a
    print(f"setelah a @ a : {mem_mb():7.1f} MB")
    print(f"puncak        : {peak_mb():7.1f} MB")
    # del a, b
    # gc.collect(); torch.cuda.empty_cache()
    # print(f"{mem_mb():.1f} MB")
    ```

??? example "Kode Langkah 5: puncak memori hasil antara"

    ```python
    torch.cuda.reset_peak_memory_stats()
    before = mem_mb()
    s = (a @ a).relu().sum()      # hasil antara dibuat lalu dibuang, yang tersisa hanya 1 angka
    print(f"sekarang naik : {mem_mb() - before:7.1f} MB")
    print(f"puncak naik   : {peak_mb() - before:7.1f} MB")
    ```

**Hasil (Terukur):**

| Titik pengukuran | Memori | Penjelasan |
|---|---|---|
| awal, setelah dibersihkan | 8,1 MB allocated, 22,0 MB reserved | tensor kecil yang masih dipakai PyTorch |
| setelah `a` dibuat | 72,1 MB | 8,1 MB sisa awal + 64 MB untuk `a` |
| setelah `b = a @ a` | 136,1 MB | ditambah 64 MB untuk hasil `b` |
| puncak selama `b = a @ a` | 136,1 MB | sama dengan pemakaian akhir, karena tidak ada tensor sementara |
| `(a @ a).relu().sum()`: kenaikan pemakaian akhir | 0,0 MB | yang tersisa hanya satu angka `s` |
| `(a @ a).relu().sum()`: kenaikan puncak | 128,0 MB | dua hasil antara 64 MB sempat ada bersamaan |

**Cara membaca hasil:** angka 72,1 dan 136,1 MB cocok dengan hitungan 64 MB per tensor. Dua baris terakhir menunjukkan kenapa angka akhir bisa menipu: pemakaian akhir tidak berubah, tetapi selama dihitung, memori naik 128,0 MB. Saat training, activation setiap layer disimpan selama forward pass karena dibutuhkan untuk menghitung gradient di backward pass. Semua activation itu ada di memori pada saat yang sama, sehingga batas memori training ditentukan oleh puncaknya. Angka yang harus dipantau adalah `peak_mb()`.

**Patokan kasar memori training (Rumus).** Training dengan AdamW di fp32 butuh sekitar 16 byte per parameter, belum termasuk activation: weight 4 byte, gradient 4 byte, dan dua nilai yang disimpan AdamW untuk setiap parameter, masing-masing 4 byte.

| Model | Hitungan | Hasil |
|---|---|---|
| 20 juta parameter | 20.000.000 × 16 byte = 320.000.000 byte | ±305 MB |
| 1 miliar parameter | 1.000.000.000 × 16 byte = 16.000.000.000 byte | ±14,9 GB, tidak muat di GPU 6 GB |

## Langkah 6: seed dan hasil yang bisa diulang

Training memakai angka acak di beberapa tempat: nilai awal weight model, urutan data, dan dropout (mematikan sebagian neuron secara acak selama training). Angka acak di komputer sebenarnya **pseudo-random**: deret yang terlihat acak, tetapi seluruhnya ditentukan oleh satu angka awal, yaitu **seed**. Seed yang sama selalu menghasilkan deret yang sama.

Di lab ini ada tiga sumber angka acak, dan fungsi `set_seed(seed=42)` mengatur ketiganya sekaligus:

| Sumber | Fungsi untuk mengatur seed |
|---|---|
| modul `random` bawaan Python | `random.seed(seed)` |
| `numpy` | `np.random.seed(seed)` |
| `torch` | `torch.manual_seed(seed)`, sekaligus untuk CPU dan semua GPU |

### 6a. Menguji `set_seed`

**Eksperimen:** notebook membuat 3 angka acak setelah `set_seed(42)`, mengulanginya setelah `set_seed(42)` lagi, lalu membuat 3 angka acak berikutnya tanpa mengatur seed ulang.

??? example "Kode Langkah 6a: fungsi set_seed dan ujinya"

    ```python
    import random
    import numpy as np

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    set_seed(42); print(torch.randn(3, device="cuda"))
    set_seed(42); print(torch.randn(3, device="cuda"))
    print(torch.randn(3, device="cuda"))      # tanpa set_seed ulang
    ```

**Hasil (Terukur):** baris pertama dan kedua identik, yaitu 0,1940; 2,1614; −0,1721. Baris ketiga berbeda (0,1391; −0,1082; −0,7174), karena pembangkit angka acak melanjutkan deretnya dari posisi terakhir.

### 6b. Seberapa besar pengaruh seed pada hasil training?

**Eksperimen:** fungsi `train_toy(seed)` men-train jaringan saraf kecil (16 input → 64 neuron → 1 output) selama 200 step dengan AdamW (learning rate 0,01), untuk menebak nilai `sin` dari jumlah 16 angka input. Datanya selalu dibuat dengan seed 0, jadi sama persis di setiap run. Hanya nilai awal weight yang memakai `seed` dari argumen. Fungsi mengembalikan loss akhir berupa *mean squared error*, yaitu rata-rata kuadrat selisih antara tebakan model dan jawaban yang benar. Notebook menjalankan seed 1, 2, dan 3, lalu mengulang seed 1.

??? example "Kode Langkah 6b: train_toy dengan tiga seed"

    ```python
    def train_toy(seed, steps=200):
        set_seed(0)                                    # data selalu sama
        X = torch.randn(512, 16, device="cuda")
        Y = torch.sin(X.sum(1, keepdim=True))
        set_seed(seed)                                 # hanya inisialisasi model yang beda
        model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(steps):
            loss = torch.nn.functional.mse_loss(model(X), Y)
            opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

    for s in [1, 2, 3]:
        print(f"seed {s}: loss akhir {train_toy(s):.5f}")
    print(f"ulang seed 1: {train_toy(1):.5f}")
    ```

**Hasil (Terukur):**

| Seed | Loss akhir |
|---|---|
| 1 | 0,00324 |
| 2 | 0,00213 |
| 3 | 0,00143 |
| 1, diulang | 0,00324 |

**Cara membaca hasil:** model, data, dan cara training identik, tetapi loss seed 1 sekitar 2,3 kali loss seed 3 (0,00324 / 0,00143, Rumus). Seed 1 yang diulang memberi angka yang sama persis, jadi perbedaan antar seed murni berasal dari nilai awal weight. Ini model mainan dengan loss sangat kecil. Variasi antar seed di model bahasa bisa lebih kecil atau lebih besar, dan perlu diukur sendiri.

!!! warning "Jebakan umum"
    Misalkan metode A memberi loss 3,10 dan metode B memberi loss 3,13, masing-masing dari satu run. Selisih 0,03 itu bisa berasal dari metode, bisa juga dari seed. Untuk menyimpulkan bahwa A lebih baik, jalankan setiap metode dengan 2–3 seed. Kalau selisih kedua metode lebih kecil dari variasi antar seed, hasilnya dianggap seri. Modul-modul berikutnya membaca selisih kecil dengan aturan ini.

## Langkah 7: mencatat hasil ke CSV

Output sel hilang saat notebook dijalankan ulang, sedangkan file tetap tersimpan. Karena itu setiap eksperimen dicatat sebagai satu baris di file CSV dengan fungsi `log_result(row)`:

1. `row` adalah dictionary berisi nama kolom dan nilainya, misalnya `{"dtype": "fp32", "ms": 24.41}`.
2. Fungsi menambahkan kolom `waktu` berisi tanggal dan jam saat itu, supaya setiap baris bisa dibedakan.
3. Kalau `results/modul0.csv` belum ada, fungsi membuat folder `results/` dan menulis baris judul kolom lebih dulu.
4. Baris baru ditulis dengan mode `"a"` (append), yaitu ditambahkan di bawah tanpa menghapus isi lama.

Semua baris dalam satu file CSV harus punya kolom yang sama. Eksperimen dengan kolom berbeda ditulis ke file lain, misalnya `results/modul1.csv` untuk Modul 1. Semua grafik di panduan ini digambar dari CSV lab seperti ini.

??? example "Kode Langkah 7: fungsi log_result"

    ```python
    import csv, os, datetime

    LOG = "results/modul0.csv"

    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:          # "a" = append, tambah di bawah
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru:
                w.writeheader()
            w.writerow(row)
    ```

**Eksperimen:** untuk fp32 dan bf16, notebook membuat matriks acak `m` (4.096 × 4.096), mereset catatan memori puncak, mengukur `m @ m` dengan `bench`, lalu mencatat format, ukuran, waktu, kecepatan, dan memori puncak dengan `log_result`. File CSV lalu dibaca kembali dengan pandas dan digambar sebagai grafik batang.

??? example "Kode Langkah 7: mencatat matmul fp32 dan bf16 ke CSV"

    ```python
    N = 4096
    for nama, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        m = torch.randn(N, N, device="cuda", dtype=dt)
        torch.cuda.reset_peak_memory_stats()
        t = bench(lambda: m @ m)
        log_result({"eksperimen": "matmul", "dtype": nama, "N": N,
                    "ms": round(t * 1000, 2),
                    "tflops": round(2 * N**3 / t / 1e12, 1),
                    "peak_mb": round(peak_mb(), 1)})
        del m
    print("tercatat di", LOG)
    ```

??? example "Kode Langkah 7: membaca CSV dan membuat grafik"

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(LOG)
    display(df)

    df.groupby("dtype")[["tflops"]].mean().plot.bar(legend=False, ylabel="TFLOPS", title="Matmul 4096×4096", rot=0)
    plt.show()
    ```

**Hasil (Terukur):**

| Format | Waktu | Kecepatan | Memori puncak |
|---|---|---|---|
| fp32 | 27,29 ms | 5,0 TFLOPS | 272,3 MB |
| bf16 | 6,82 ms | 20,2 TFLOPS | 208,3 MB |

**Cara membaca hasil:**

- Kecepatannya sedikit berbeda dari Langkah 4a (5,6 dan 21,2 TFLOPS), karena baris CSV ini diukur di sesi lain. GPU laptop menyesuaikan kecepatannya dengan suhu dan daya, sehingga hasil antar sesi bisa berbeda beberapa persen. Angka yang akan dibandingkan sebaiknya diukur di sesi yang sama.
- Memori puncak mencakup semua tensor yang masih ada, bukan hanya `m`. Tensor `a` dan `b` dari Langkah 5 masih ada (2 × 64 MB), ditambah sisa awal 8,1 MB, jadi titik awalnya 136,1 MB. Untuk fp32, `m` dan hasil `m @ m` masing-masing 64 MB, sehingga puncaknya 136,1 + 128 = 264,1 MB (Rumus). Untuk bf16, keduanya masing-masing 32 MB, sehingga puncaknya 136,1 + 64 = 200,1 MB (Rumus). Kedua angka terukur sekitar 8 MB lebih tinggi dari hitungan; selisih ini kemungkinan ruang kerja (workspace) yang dipakai cuBLAS selama matmul (Perkiraan).
- Kalau sel pencatat dijalankan sekali lagi, tabel berisi empat baris, karena `log_result` menambah baris tanpa menghapus yang lama. Kolom `waktu` menunjukkan run mana yang menghasilkan baris mana.

## Ringkasan

1. Mengukur waktu GPU tanpa `torch.cuda.synchronize()` memberi 0,785 ms untuk matmul yang sebenarnya butuh 27,201 ms (Terukur). Fungsi `bench` selalu memakai warmup, synchronize, dan median.
2. Patokan kecepatan matmul 4.096 × 4.096 di RTX 4050 Laptop: fp32 5,6; tf32 10,7; bf16 21,2 TFLOPS (Terukur). Antar sesi, angkanya bisa bergeser beberapa persen (fp32 5,0 dan bf16 20,2 TFLOPS di sesi lain).
3. bf16 hampir 4 kali lebih cepat dari fp32 dan memakai setengah memori, tetapi perubahan kecil hilang: 1 + 0,001 = 1 karena eps bf16 = 0,0078 (Terukur). Karena itu weight utama tetap disimpan di fp32 (mixed precision).
4. Memori puncak bisa jauh di atas pemakaian akhir: naik 128,0 MB, padahal pemakaian akhir naik 0,0 MB (Terukur). Yang menentukan out of memory adalah puncaknya.
5. Hanya karena seed, loss model kecil yang sama berbeda sampai 2,3 kali (Terukur). Selisih kecil antar metode perlu beberapa seed sebelum disimpulkan.

Berikutnya, [Modul 1](modul1.md) membangun tokenizer, bagian yang mengubah teks menjadi angka sebelum masuk ke model, dan mengukurnya dengan alat-alat ini.

## Latihan

1. Kenapa `bench` memakai median, bukan rata-rata?
2. Sebuah benchmark matmul di GPU laptop melaporkan 175 TFLOPS. Apa kemungkinan kesalahannya?
3. Kenapa LLM modern di-train dengan bf16, bukan fp16, padahal keduanya sama-sama 16 bit?
4. Metode A memberi loss 3,10 dan metode B memberi loss 3,13, masing-masing dengan satu seed. Apakah A sudah pasti lebih baik? Apa yang perlu dilakukan?
5. Kalau tensor `a` di Langkah 5 dibuat dalam bf16, berapa MB memorinya?

<details>
<summary>Jawaban</summary>

1. Satu run yang terganggu, misalnya oleh proses lain, bisa menarik rata-rata jauh ke atas. Median tidak berubah oleh satu atau dua nilai ekstrem.
2. Pengukuran kemungkinan besar tidak memanggil `torch.cuda.synchronize()`, sehingga yang terukur hanya waktu mengirim perintah ke GPU (Langkah 2).
3. bf16 punya exponent 8 bit seperti fp32, jadi jangkauannya sama (sampai ±3,4 × 10³⁸). fp16 hanya sampai 65.504; nilai di atasnya menjadi tak hingga dan merusak training.
4. Belum pasti. Di Langkah 6b, seed saja bisa membuat loss berbeda sampai 2,3 kali. Jalankan setiap metode dengan 2–3 seed, lalu bandingkan selisih kedua metode dengan variasi antar seed.
5. 16.777.216 angka × 2 byte = 33.554.432 byte = 32 MB (Rumus), setengah dari fp32.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Lampiran A, pengantar PyTorch, termasuk menjalankan training di GPU | pengantar PyTorch yang ringkas, ditulis untuk orang yang akan membangun LLM |
| Eli Stevens, Luca Antiga, dan Thomas Viehmann, *Deep Learning with PyTorch*, Manning, 2020 | Bab 3, tensor: tipe data, penyimpanan, dan memindahkan tensor ke GPU | penjelasan tensor yang runtut dari dasar |
| Stas Bekman, *Machine Learning Engineering Open Book*, gratis di [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | bagian tentang accelerator (GPU) dan tipe data (fp32, bf16, fp16, mixed precision) | ditulis dari pengalaman men-train LLM besar; sangat praktis |
| Dokumentasi PyTorch, [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html) | bagian *Asynchronous execution* dan *Memory management* | sumber resmi untuk perilaku asinkron dan fungsi memori yang dipakai di modul ini |
| David Kirk, Wen-mei Hwu, dan Izzat El Hajj, *Programming Massively Parallel Processors*, edisi ke-4, Morgan Kaufmann, 2022 | Bab 1 dan 2, cara kerja GPU | untuk yang ingin memahami GPU lebih dalam; lebih teknis dari bacaan lain di daftar ini |
| Paulius Micikevicius dkk., *Mixed Precision Training*, 2017, [arxiv.org/abs/1710.03740](https://arxiv.org/abs/1710.03740) | seluruh paper | sumber asli resep mixed precision: weight utama di fp32 dan loss scaling untuk fp16 |
| Dhiraj Kalamkar dkk., *A Study of BFLOAT16 for Deep Learning Training*, 2019, [arxiv.org/abs/1905.12322](https://arxiv.org/abs/1905.12322) | seluruh paper | menunjukkan bahwa training dengan bf16 bisa menyamai fp32 tanpa loss scaling |

## Unduh

- [Notebook Modul 0 (.ipynb)](../downloads/modul0.ipynb), tanpa output: jalankan sendiri sel demi sel dari atas, lalu bandingkan dengan angka di halaman ini. Beberapa sel memakai variabel dari sel sebelumnya, jadi kalau kernel di-restart, mulai lagi dari sel pertama.
- Butuh GPU NVIDIA dengan CUDA. Bagian bf16 butuh GPU generasi Ampere atau lebih baru (RTX 30xx, A100, RTX 40xx). GPU T4 di Colab gratis tidak mendukung bf16 dengan baik, jadi angka bf16 di sana akan berbeda.
- Paket: `torch` versi CUDA, `numpy`, `pandas`, `matplotlib`.
- Modul ini tidak butuh dataset atau file dari modul lain. Notebook menulis `results/modul0.csv`. Modul berikutnya memakai [prepare_data.py](../downloads/prepare_data.py) untuk mengunduh data.
- Waktu jalan di RTX 4050 Laptop: di bawah 5 menit (Perkiraan); sel terlama adalah benchmark matmul dan `train_toy`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
