---
icon: lucide/cpu
---

# Modul 2A · GPT mini pertama

**Model bahasa** (language model) adalah program yang menerima sepotong teks lalu memberi peluang untuk setiap kemungkinan token berikutnya. Token adalah satuan teks hasil tokenizer: satu kata, sebagian kata, atau satu tanda baca. Contohnya, diberi teks "Pembangkit listrik tenaga", model yang baik memberi peluang besar untuk token `" uap"` dan peluang sangat kecil untuk token `" kucing"`. Tugas ini disebut **next-token prediction**. Kalau tebakan diulang (tebak satu token, tempelkan ke teks, tebak lagi), model bisa menulis teks panjang.

**GPT** (Generative Pre-trained Transformer) adalah keluarga model bahasa dari OpenAI. Generative karena model menghasilkan teks, pre-trained karena model di-train lebih dulu dengan teks dalam jumlah besar, dan Transformer adalah nama arsitekturnya (Vaswani dkk., 2017). Model publik seperti Llama dan Qwen memakai susunan dasar yang sama dengan sedikit variasi.

Di [Modul 1](modul1.md) kita membangun kamus tokenizer BPE berisi 4.000 token dari Wikipedia bahasa Indonesia. Di modul ini kita memakai tokenizer itu untuk membangun GPT kecil dari nol, lalu men-train-nya sampai bisa menulis kalimat sendiri. Model kita berisi 12,3 juta parameter, sekitar sepersepuluh GPT-2 small (124 juta parameter, Literatur). Semua modul sesudahnya memakai model ini sebagai titik awal: [Modul 2B](modul2b.md) mengganti cara model mengetahui urutan token, lalu membandingkan hasilnya dengan model di modul ini.

```mermaid
flowchart LR
  T[teks] --> K[tokenizer<br/>Modul 1] --> E[embedding<br/>token + posisi]
  E --> B["6 × Block<br/>(attention + MLP)"] --> L[LayerNorm akhir] --> H[lm_head] --> P[peluang token berikutnya]
  style B fill:#3f51b5,color:#fff
```

## Tujuan modul

Setelah modul ini selesai, kita bisa:

1. Mengubah korpus Wikipedia Indonesia menjadi deret id token, lengkap dengan token penanda akhir artikel, lalu menyimpannya ke file.
2. Membentuk batch berisi input dan target, dan menjelaskan kenapa satu chunk berisi 256 token sama dengan 256 soal tebak-token sekaligus.
3. Menulis sendiri embedding token, embedding posisi, dan causal self-attention, lalu memperluasnya menjadi multi-head attention.
4. Menyusun MLP, LayerNorm, dan residual connection menjadi satu Block, menyusun 6 Block menjadi kelas `GPT`, dan menghitung jumlah parameternya.
5. Menjelaskan cross-entropy loss dan memeriksa bahwa loss model yang belum di-train mendekati ln(4.001) = 8,29.
6. Men-train model selama 3.000 step dengan AdamW, learning rate warmup lalu cosine, gradient clipping, dan bf16.
7. Mengukur hasil training dengan validation loss dan bits per byte, lalu membandingkannya dengan model unigram, gzip, dan xz.
8. Membuat model menulis teks sendiri, dan memeriksa apakah embedding kata yang mirip menjadi berdekatan setelah training.

## Kenapa ini penting

Hampir semua LLM yang dipakai sekarang tersusun dari komponen yang sama dengan model kecil ini: embedding, attention, MLP, LayerNorm, residual connection, dan training dengan AdamW. Perbedaannya terutama ukuran dan beberapa komponen pengganti. Llama dan Qwen, misalnya, memakai RoPE untuk posisi, RMSNorm untuk normalisasi, dan SwiGLU di MLP (Literatur). Setelah membangun versi kecil sendiri, istilah di paper dan dokumentasi model seperti "head", "residual stream", atau "weight tying" menjadi konkret, karena kita sudah melihat angka dan bentuk tensornya.

Modul 2B dan [Modul 3](modul3.md) memakai kelas `GPT`, fungsi `train_model`, dan fungsi `evaluate` dari modul ini. Setiap eksperimen di sana hanya mengganti satu komponen, jadi val loss 2,993 dari modul ini menjadi patokan perbandingan.

## Prasyarat

- **Pengetahuan:** Python dan PyTorch dasar: tensor, operator `@` untuk perkalian matriks, `nn.Module`, dan `nn.Linear`. Dari matematika cukup perkalian matriks dan dot product (kalikan angka yang seposisi di dua vektor, lalu jumlahkan). Latar belakang teori ada di halaman [Fondasi transformer](../teori/fondasi.md).
- **Dari [Modul 0](modul0.md):** alat ukur `bench`, `mem_mb`, `peak_mb`, `set_seed`, dan `log_result`, serta pemahaman format bf16. Kodenya disalin ulang di awal notebook, jadi Modul 0 tidak perlu dijalankan lagi.
- **Dari [Modul 1](modul1.md):** file tokenizer `tokenizer/bpe_idwiki_4000.json`, berisi aturan pemecah teks (regex) dan daftar 3.744 merge BPE.
- **Untuk menjalankan notebook:** GPU NVIDIA yang mendukung CUDA dan bf16, data Wikipedia dari `prepare_data.py`, dan paket Python yang disebut di bagian Unduh. Peak memory GPU saat training 1.313 MB (Terukur).

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Bagaimana teks Wikipedia menjadi data training? | 84.984.943 token train dan 872.246 token validation, 2 byte per token, file train 162 MB |
| 2 | Bagaimana membentuk soal latihan untuk model? | satu batch 32 × 256 berisi 8.192 soal tebak-token; `get_batch` butuh 3,58 ms |
| 3 | Bagaimana sebuah token mengambil informasi dari token sebelumnya? | causal self-attention 6 head, 589.824 parameter; jalur flash 4,70 ms dibanding manual 8,14 ms |
| 4 | Bagaimana semua komponen disusun menjadi GPT utuh? | 12.256.512 parameter; loss awal 8,334, dekat ln(4.001) = 8,294; bf16 3,0 kali lebih cepat dari fp32 |
| 5 | Bagaimana men-train, mengukur, dan memakai model? | 3.000 step dalam 3,6 menit; val loss 2,993 dan bpb 1,303, lebih baik dari xz (2,031) |

!!! note "Label angka"
    Setiap angka diberi label asalnya: **Terukur** (keluar dari menjalankan notebook), **Rumus** (dihitung dari rumus), **Perkiraan** (taksiran kasar), dan **Literatur** (dari paper, buku, atau dokumentasi yang disebut namanya). Penjelasan lengkapnya ada di [halaman utama](../index.md).

## Glosarium

Istilah teknis ditulis dalam bahasa Inggris karena dalam bentuk itulah istilah tersebut muncul di paper, kode, dan pesan error. Urutan tabel mengikuti urutan kemunculan di halaman ini.

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Model bahasa (language model) | Model yang memberi peluang untuk setiap kemungkinan token berikutnya, diberi teks sebelumnya. | GPT mini 12,3 juta parameter |
| Token | Satuan teks hasil tokenizer: kata, sebagian kata, byte, atau tanda baca. | `'Pemb'`, `' l'`, `'enaga'` |
| Tokenizer, BPE | Tokenizer memecah teks menjadi token dan mengubahnya menjadi id. BPE (Byte Pair Encoding) membangun kamus dengan berulang kali menggabungkan pasangan yang paling sering muncul berdampingan. | 3.744 merge dari Modul 1 |
| Kamus (vocabulary) | Daftar semua token yang dikenal tokenizer, masing-masing punya nomor. | 4.000 token ditambah 1 token khusus |
| Token id | Nomor urut sebuah token di kamus. Nomor ini tidak membawa makna. | `' Pada'` adalah id 1025 |
| `encode`, `decode` | `encode` mengubah teks menjadi list id; `decode` mengubah list id kembali menjadi teks. | Langkah 1 |
| Lossless | `decode(encode(teks))` menghasilkan teks yang persis sama. | `lossless: True` |
| EOT (end of text) | Token khusus penanda akhir sebuah artikel, ditambahkan di luar kamus BPE. | `<|eot|>`, id 4000 |
| Korpus, dataset | Korpus adalah kumpulan teks mentah; dataset adalah data yang sudah disiapkan untuk training atau evaluasi. | 221.874 artikel; `data/idwiki_train.bin` |
| Data train, data validation | Data train dipakai untuk mengubah weight. Data validation disisihkan dan hanya dipakai untuk mengukur. | 99% dan 1% artikel |
| memmap | Membaca file seolah-olah array di RAM, padahal isinya tetap di disk dan hanya bagian yang diakses yang dibaca. | `np.memmap` |
| Chunk | Potongan berurutan dari deret token sepanjang T token; satu baris di batch. | 256 token |
| Context length | Jumlah token maksimum yang bisa dilihat model sekaligus. | `BLOCK_SIZE = 256` |
| Batch | Sekumpulan chunk yang diproses bersamaan dalam satu forward pass. | 32 chunk |
| Input dan target | Input `x` adalah chunk token; target `y` adalah chunk yang sama digeser satu token, yaitu jawaban untuk setiap posisi. | `xb`, `yb` |
| Epoch | Satu kali membaca seluruh data train. | 10.374 batch |
| Parameter, weight | Angka di dalam model yang diubah oleh training. Weight adalah sebutan umum untuk isi matriks di `nn.Linear` dan `nn.Embedding`. | 12.256.512 parameter |
| Embedding | Tabel berisi satu vektor untuk setiap token id (atau setiap posisi). Mengambil vektor dari tabel disebut lookup. | `nn.Embedding(4001, 384)` |
| Cosine similarity | Ukuran kemiripan arah dua vektor: 1 berarti arah sama, 0 tidak berhubungan, −1 berlawanan. | Januari dan Februari 0,854 setelah training |
| Learned positional embedding | Tabel vektor untuk setiap nomor posisi, ditambahkan ke vektor token. Isinya ikut di-train. | `nn.Embedding(256, 384)` |
| Attention, self-attention | Mekanisme yang membuat setiap token mengambil campuran informasi dari token lain dalam teks yang sama, dengan weight sesuai relevansinya. | Langkah 3 |
| Query, key, value (q, k, v) | Tiga vektor dari setiap token. Query: informasi yang dicari. Key: informasi yang ditawarkan. Value: isi yang diberikan kalau token itu dipilih. | `Wq`, `Wk`, `Wv` |
| Skor attention | Dot product query token *i* dengan key token *j*, dibagi √`head_size`. | `skor[i, j]` |
| Causal mask | Matriks segitiga bawah yang melarang token melihat token sesudahnya; skor yang dilarang diganti −∞. | `torch.tril` |
| Softmax, attention weight | Softmax mengubah deret skor menjadi angka ≥ 0 yang jumlahnya 1. Hasilnya disebut attention weight. | baris `att` |
| One-hot | Deret angka yang satu elemennya 1 dan sisanya 0. | softmax tanpa pembagi √64 |
| Head, multi-head attention | Satu head adalah satu set q, k, v berukuran kecil. Multi-head attention menjalankan beberapa head paralel lalu menyambung hasilnya. | 6 head × 64 |
| Flash attention | Cara menghitung attention per blok kecil sehingga matriks skor T × T tidak pernah disimpan utuh. Hasilnya sama, lebih cepat dan hemat memori. | `F.scaled_dot_product_attention` |
| MLP | Dua `nn.Linear` dengan fungsi non-linear di tengah, diterapkan ke setiap token secara terpisah. | 384 → 1.536 → 384 |
| GELU, ReLU | Fungsi non-linear. ReLU mengubah angka negatif menjadi 0; GELU melengkung halus di sekitar 0. | GELU(−0,5) = −0,154 |
| Activation | Hasil antara setiap layer saat forward pass; disimpan untuk menghitung gradient. | `e`, 12 MB |
| LayerNorm | Normalisasi per token: kurangi rata-rata, bagi dengan simpangan baku (std), lalu kalikan `gamma` yang di-train. | `nn.LayerNorm(384)` |
| Residual connection | Hasil sub-layer ditambahkan ke input-nya (`x = x + f(x)`). Jalur `x` yang terus dijumlahi disebut residual stream. | Langkah 4 |
| Pre-LN | Susunan Block dengan LayerNorm sebelum attention dan MLP, di dalam cabang residual. | `x + attn(ln_1(x))` |
| Block, layer | Satu lapis Transformer: LayerNorm, attention, LayerNorm, MLP, dengan dua residual connection. | 6 Block |
| Logits, `lm_head` | Logits adalah skor mentah untuk setiap token di kamus sebelum softmax. `lm_head` adalah `nn.Linear` terakhir yang menghasilkannya. | `[32, 256, 4001]` |
| Weight tying | Memakai matriks yang sama untuk embedding token dan `lm_head`. | hemat 1.536.384 parameter |
| Loss, cross-entropy | Loss mengukur seberapa salah tebakan; cross-entropy adalah −ln(peluang ke jawaban benar), dirata-rata untuk semua soal. | 8,334 sebelum training |
| nat, bit | Satuan informasi. Loss dengan logaritma natural bersatuan nat; dibagi ln 2 menjadi bit. | 2,993 nat = 4,32 bit per token |
| Forward pass, backward pass, gradient | Forward menghitung tebakan dan loss. Backward menghitung gradient, yaitu arah dan besar perubahan setiap parameter yang membuat loss naik. | `loss.backward()` |
| Mixed precision, autocast | Perkalian matriks dihitung di bf16, weight tetap disimpan di fp32. | `torch.autocast` |
| FLOP, TFLOPS, MFU | FLOP adalah satu operasi hitung bilangan desimal; TFLOPS adalah 10¹² FLOP per detik. MFU (model FLOPs utilization) adalah persentase speed hitung yang tercapai dibanding speed maksimum GPU. | 7,4 TFLOPS |
| Optimizer, AdamW | Optimizer mengubah weight berdasarkan gradient. AdamW menyimpan rata-rata gradient (momentum) dan rata-rata kuadratnya untuk setiap parameter, dengan weight decay terpisah. | `betas=(0.9, 0.95)` |
| Learning rate, step | Learning rate adalah besar perubahan weight per step. Satu step adalah satu kali update: ambil batch, forward, backward, update. | 1e-3; 3.000 step |
| Warmup, cosine decay | Warmup menaikkan learning rate pelan-pelan dari hampir 0; cosine decay menurunkannya mengikuti setengah gelombang cosinus. | 200 step; 1e-3 ke 1e-4 |
| Weight decay | Menarik setiap weight sedikit ke arah 0 di setiap step. | 0,1 |
| Gradient clipping, `grad_norm` | `grad_norm` adalah panjang total vektor gradient. Kalau melebihi batas, gradient diperkecil sampai sama dengan batas itu. | batas 1,0 |
| Val loss, overfitting | Val loss adalah loss rata-rata di data validation. Overfitting terjadi kalau model menghafal data train sehingga loss train jauh lebih rendah dari val loss. | 2,993 |
| Bits per byte (bpb) | Loss diubah menjadi rata-rata bit per byte teks asli, sehingga bisa dibandingkan antar tokenizer. | 1,303 |
| Unigram | Model yang memberi peluang setiap token sesuai frekuensinya di data train, tanpa melihat konteks. | bpb 3,003 |
| Checkpoint | File berisi weight model dan config-nya. | `ckpt/modul2_learned.pt` |
| Generate, prompt, sampling | Generate membuat teks token demi token dari teks awal (prompt). Sampling memilih token secara acak sesuai peluangnya. | `"Jakarta adalah"` |
| Temperature, top-k | Temperature membagi logits sebelum softmax; top-k hanya membolehkan k token dengan logits tertinggi. | 0,8; k = 50 |
| Pretraining | Training awal model bahasa dengan tugas menebak token berikutnya pada teks dalam jumlah besar. | seluruh Langkah 5 |

### Notasi bentuk tensor

Bentuk tensor ditulis dalam kurung siku. `[32, 256, 384]` berarti 32 chunk, masing-masing 256 token, masing-masing token diwakili 384 angka.

| Huruf | Arti | Nilai di modul ini |
|---|---|---|
| B | batch size: jumlah chunk yang diproses bersamaan | 32 |
| T | context length: jumlah token per chunk | 256 |
| C atau d | dimensi embedding: jumlah angka per token | 384 |
| `n_head` | jumlah head attention | 6 |
| `head_size` | dimensi per head, C / `n_head` | 64 |
| V | ukuran kamus | 4.001 |

## Langkah 1: menyiapkan data

**Kode persiapan.** Sel pertama notebook menyalin alat ukur dari Modul 0 (`bench`, `mem_mb`, `peak_mb`, `set_seed`, `log_result`) dan mencetak versi PyTorch serta nama GPU.

??? example "Kode persiapan: alat ukur dari Modul 0"

    ```python
    import sys, os, time, json, math, random, csv, datetime
    import numpy as np
    import torch

    # ── bench(fn): ukur waktu fn() yang akurat di GPU (Modul 0, langkah 2) ──
    #   warmup  : jalankan dulu 3x tanpa diukur (CUDA perlu "panas" dulu)
    #   synchronize : tunggu GPU benar-benar selesai, karena GPU jalan asinkron
    #   hasil   : median dari 10 kali ukur, dalam DETIK (float), misal 0.0065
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

    # ── memori GPU (Modul 0, langkah 4) ──
    #   mem_mb()  → MB yang sedang terpakai tensor SAAT INI
    #   peak_mb() → MB tertinggi sejak awal / sejak reset_peak_memory_stats()
    def mem_mb():  return torch.cuda.memory_allocated() / 2**20
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20

    # ── set_seed: angka acak sama setiap run → hasil bisa diulang (Modul 0, langkah 5) ──
    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # ── log_result(row): tambahkan 1 baris hasil eksperimen ke CSV ──
    #   row  : dict, misal {"pos": "rope", "val_loss": 3.21}
    #   kolom "waktu" ditambahkan otomatis; header ditulis hanya saat file baru
    #   mode "a" (append) → hasil lama tidak tertimpa
    LOG = "results/modul2.csv"
    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    set_seed(42)
    # Output: lokasi python (harus vllm-env), versi torch, nama GPU
    print(sys.executable, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
    ```

**Konsep.** Model tidak membaca huruf. Input model adalah deret token id. Seluruh korpus, 221.874 artikel Wikipedia Indonesia dari file `idwiki_part1.parquet`, di-encode sekali lalu disimpan ke file, sehingga training cukup membaca file itu.

Tokenizer dari Modul 1 berisi 256 byte tunggal (id 0–255) dan 3.744 merge (id 256–3.999), jadi 256 + 3.744 = 4.000 token (Rumus). Kita menambahkan satu token khusus, `<|eot|>` dengan id 4000, di akhir setiap artikel. Tanpa penanda ini, akhir artikel tentang asteroid langsung menempel ke awal artikel tentang wahana antariksa, dan model mengira keduanya satu teks. GPT-2 memakai cara yang sama dengan token `<|endoftext|>` (Literatur). Ukuran kamus model menjadi 4.000 + 1 = 4.001.

Sebanyak 1% artikel disisihkan sebagai data validation. Pembagiannya per artikel, bukan per token. Kalau deret token dipotong di tengah, separuh artikel bisa masuk train dan separuh lagi masuk validation, sehingga model "sudah pernah membaca" awal artikel validation dan val loss terlihat lebih bagus dari kenyataannya.

**Eksperimen.** Urutan artikel diacak dengan seed 42, 2.218 artikel terakhir menjadi validation, setiap artikel di-encode dan ditutup `<|eot|>`, lalu disimpan sebagai `uint16` (2 byte per angka, cukup karena id terbesar 4.000). Sebagai cek, kalimat "Pembangkit listrik tenaga uap" di-encode lalu di-decode kembali.

??? example "Kode Langkah 1: memuat tokenizer dan menambahkan token EOT"

    ```python
    import regex as re

    # ── 1. Baca file tokenizer hasil Modul 1 (langkah 8d) ──
    #   tok["pattern"] : regex pemecah teks per kata (langkah 5c)
    #   tok["merges"]  : list 3.744 pasangan, urut sesuai urutan dibuat
    #                    contoh 3 pertama: [[97,110], [101,114], [32,100]] = 'a'+'n', 'e'+'r', ' '+'d'
    with open("tokenizer/bpe_idwiki_4000.json") as f:
        tok = json.load(f)

    # PAT : regex yang sudah dikompilasi
    #   PAT.findall("Pembangkit listrik tenaga uap")
    #   → ['Pembangkit', ' listrik', ' tenaga', ' uap']
    PAT = re.compile(tok["pattern"])

    # merges : dict {(a, b): id_baru}. Merge ke-k mendapat id 256+k
    #   contoh: {(97,110): 256, (101,114): 257, (32,100): 258, ...}
    #   id kecil = dibuat lebih dulu = prioritas lebih tinggi saat encode
    merges = {(a, b): 256 + k for k, (a, b) in enumerate(tok["merges"])}

    # vocab : dict {id: bytes}, kebalikan dari merges, dipakai untuk decode
    #   id 0–255   → 1 byte asli, misal vocab[97] = b'a'
    #   id 256–3999 → gabungan dua token, misal vocab[256] = b'an', vocab[258] = b' d'
    #   total 256 + 3.744 = 4.000 entri
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), idx in merges.items():
        vocab[idx] = vocab[a] + vocab[b]

    # ── 2. Token khusus akhir artikel ──
    EOT = len(vocab)              # = 4000. id ini tidak ada di vocab, jadi tidak bentrok
    VOCAB_SIZE = len(vocab) + 1   # = 4001. Nanti jadi jumlah baris tabel embedding model

    # ── 3. Alat BPE (sama dengan Modul 1 langkah 3–4) ──
    # get_stats([1,2,1,2]) → {(1,2): 2, (2,1): 1}   hitung tiap pasangan bertetangga
    def get_stats(ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    # merge([1,2,3,1,2], (1,2), 99) → [99, 3, 99]   ganti setiap pasangan dengan id baru
    def merge(ids, pair, idx):
        new, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new.append(idx); i += 2
            else:
                new.append(ids[i]); i += 1
        return new

    # ── 4. encode(teks) → list id token (versi cepat dengan cache, Modul 1 langkah 8c) ──
    #   cache : dict {potongan_kata: list_id}. Kata yang sudah pernah di-encode tidak dihitung ulang
    #   alur untuk satu potongan, misal ' uap':
    #     bytes [32, 117, 97, 112] → terus gabungkan pasangan yang merge-nya paling awal
    #     → berhenti kalau tidak ada pasangan yang ada di merges → [id(' '), id('u'), id('ap')]
    cache = {}
    def encode(text):
        ids = []
        for chunk in PAT.findall(text):              # pecah per kata dulu
            hasil = cache.get(chunk)
            if hasil is None:                        # belum pernah → hitung BPE
                c = list(chunk.encode("utf-8"))
                while len(c) >= 2:
                    stats = get_stats(c)
                    pair = min(stats, key=lambda p: merges.get(p, float("inf")))
                    if pair not in merges:
                        break
                    c = merge(c, pair, merges[pair])
                cache[chunk] = hasil = c
            ids.extend(hasil)
        return ids

    # ── 5. decode(ids) → teks ──
    #   sambung bytes setiap id, lalu ubah ke string UTF-8
    #   EOT tidak ada di vocab, jadi ditampilkan sebagai "\n<|eot|>\n" supaya terlihat batas artikelnya
    def decode(ids):
        data = b"".join(vocab[i] if i != EOT else b"\n<|eot|>\n" for i in ids)
        return data.decode("utf-8", errors="replace")

    # ── 6. Cek ──
    contoh = "Pembangkit listrik tenaga uap"
    ids = encode(contoh)                             # list 11 angka (id token)
    print(len(ids), "token:", [decode([i]) for i in ids])
    print("lossless:", decode(ids) == contoh, "| VOCAB_SIZE =", VOCAB_SIZE, "| EOT =", EOT)
    ```

??? example "Kode Langkah 1: meng-encode korpus dan membagi train dan validation"

    ```python
    import pandas as pd

    # ── 1. Baca korpus dan acak urutan artikel ──
    #   df      : DataFrame 221.874 baris, kolom ['id', 'url', 'title', 'text']
    #   artikel : list 221.874 string (isi kolom "text"), sudah diacak dengan seed 42
    #   n_val   : 2.218 = 1% artikel untuk validasi
    df = pd.read_parquet("Dataset/idwiki_part1.parquet")
    artikel = df["text"].sample(frac=1, random_state=42).tolist()
    n_val = len(artikel) // 100

    # ── 2. Encode setiap artikel + tempel EOT di akhirnya ──
    #   potongan : list 221.874 array numpy. Satu array = satu artikel
    #              contoh: array([1234, 567, ..., 4000], dtype=uint16), dengan 4000 = EOT
    #   uint16   : 2 byte per angka, cukup karena id maksimum 4000 < 65.535
    t0 = time.perf_counter()
    potongan = [np.array(encode(teks) + [EOT], dtype=np.uint16) for teks in artikel]
    print(f"encode {len(artikel):,} artikel: {time.perf_counter() - t0:.0f} detik")

    # ── 3. Sambung jadi satu deret panjang, dibagi per artikel ──
    #   train_ids : array 1D ±85 juta token dari 219.656 artikel pertama
    #   val_ids   : array 1D ±872 ribu token dari 2.218 artikel terakhir
    train_ids = np.concatenate(potongan[:-n_val])
    val_ids = np.concatenate(potongan[-n_val:])

    # ── 4. Hitung jumlah byte teks asli (UTF-8) untuk bits-per-byte nanti ──
    #   n_byte_train : int, ±282 juta byte
    #   n_byte_val   : int, ±2,9 juta byte
    n_byte_train = sum(len(t.encode("utf-8")) for t in artikel[:-n_val])
    n_byte_val = sum(len(t.encode("utf-8")) for t in artikel[-n_val:])

    # Output: jumlah artikel, jumlah token, rata-rata byte per token (±3,3)
    print(f"train: {len(artikel) - n_val:,} artikel → {len(train_ids):,} token ({n_byte_train / len(train_ids):.2f} byte/token)")
    print(f"val  : {n_val:,} artikel → {len(val_ids):,} token ({n_byte_val / len(val_ids):.2f} byte/token)")

    # ── 5. Bebaskan RAM: yang dibutuhkan selanjutnya hanya train_ids dan val_ids ──
    del potongan, df; cache.clear()
    ```

??? example "Kode Langkah 1: menyimpan ke file biner dan memeriksa isinya"

    ```python
    # ── 1. Simpan deret token ke file biner ──
    #   .tofile() menulis angka mentah tanpa header: 2 byte per token (uint16)
    #   data/idwiki_train.bin : ±85 juta × 2 byte ≈ 162 MB
    #   data/idwiki_val.bin   : ±872 ribu × 2 byte ≈ 1,7 MB
    os.makedirs("data", exist_ok=True)
    train_ids.tofile("data/idwiki_train.bin")
    val_ids.tofile("data/idwiki_val.bin")

    # ── 2. Simpan info pendukung ke meta.json ──
    #   meta : dict berisi semua angka yang dibutuhkan saat training,
    #          supaya notebook berikutnya tidak perlu encode ulang
    #          (vocab_size → ukuran embedding, eot → tanda berhenti, n_byte → hitung bpb)
    meta = {"vocab_size": VOCAB_SIZE, "eot": EOT,
            "n_token_train": int(len(train_ids)), "n_token_val": int(len(val_ids)),
            "n_byte_train": n_byte_train, "n_byte_val": n_byte_val,
            "tokenizer": "tokenizer/bpe_idwiki_4000.json"}
    with open("data/meta.json", "w") as f:
        json.dump(meta, f, indent=1)

    # ── 3. Baca ulang dengan memmap ──
    #   train_data, val_data : np.memmap. Bentuknya seperti array biasa,
    #   tetapi isinya tetap di disk dan hanya bagian yang diakses yang dibaca ke RAM.
    #   Contoh: train_data[:120] hanya membaca 240 byte
    #   dtype harus sama dengan saat menyimpan (uint16), karena file tidak punya header
    train_data = np.memmap("data/idwiki_train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/idwiki_val.bin", dtype=np.uint16, mode="r")

    # ── 4. Cek: ukuran file, isi sama, dan teksnya terbaca ──
    print("ukuran file train:", os.path.getsize("data/idwiki_train.bin") // 2**20, "MB")
    print("sama dengan sebelum disimpan:", np.array_equal(train_data[:1000], train_ids[:1000]))
    print("\n--- 120 token pertama ---")
    print(decode(train_data[:120].tolist()))
    ```

**Hasil (Terukur).** Kalimat contoh menjadi 11 token: `'Pemb' 'angk' 'it' ' l' 'istr' 'ik' ' t' 'enaga' ' ' 'u' 'ap'`, dan hasil decode-nya sama persis (`lossless: True`). Encode seluruh korpus butuh 68 detik.

| Bagian | Artikel | Token | Byte per token |
|---|---|---|---|
| train | 219.656 | 84.984.943 | 3,32 |
| validation | 2.218 | 872.246 | 3,31 |

File `data/idwiki_train.bin` berukuran 162 MB, dan 120 token pertamanya ter-decode menjadi awal artikel "Magellan (pesawat ruang angkasa), juga disebut sebagai Venus Radar Mapper, ...".

**Cara membaca hasil:**

- Satu token rata-rata mewakili 3,3 byte teks asli, kira-kira 3 huruf. Angka train dan validation hampir sama, jadi kedua bagian berisi teks yang mirip jenisnya.
- Kata `" listrik"` terpecah menjadi tiga token karena kamus kita kecil, sehingga tidak semua kata umum punya token sendiri.
- Ukuran file cocok dengan hitungan: 84.984.943 token × 2 byte = 169.969.886 byte = 162 MB, dengan 1 MB = 2²⁰ byte (Rumus). Dengan `int64`, tipe bawaan PyTorch untuk indeks, file menjadi 4 kali lebih besar.
- Aturan Chinchilla (Hoffmann dkk., 2022; Literatur) menyarankan sekitar 20 token data untuk setiap parameter. Untuk 12.256.512 parameter, itu sekitar 245 juta token (Rumus). Data train kita 85 juta token, dan training 3.000 step di Langkah 5 hanya memakai 24,6 juta token. Model di modul ini belum di-train sampai batas kemampuannya. Untuk memahami komponen dan membandingkan metode dengan budget yang sama di Modul 2B, jumlah ini cukup.

## Langkah 2: batch, pasangan input dan target

**Konsep.** Model belajar dari **chunk** pendek sepanjang T = 256 token. Setiap chunk dipasangkan dengan **target**, yaitu chunk yang sama digeser satu token ke kanan. Contoh dengan 5 token `A B C D E`:

| Posisi | Input yang boleh dilihat | Target (jawaban) |
|---|---|---|
| 1 | A | B |
| 2 | A B | C |
| 3 | A B C | D |
| 4 | A B C D | E |

Input `x = A B C D` dan target `y = B C D E`. Dari 5 token kita mendapat 4 soal, dan model mengerjakan keempatnya dalam satu forward pass. Inilah yang membuat training GPT efisien. Saat menebak posisi ke-*t*, model hanya boleh melihat token 1 sampai *t*; aturan ini dijaga oleh causal mask di Langkah 3. Batch kita berisi B = 32 chunk, jadi berbentuk `[32, 256]`.

<div class="viz" data-viz="nexttoken"></div>

**Eksperimen.** Dari 9 token pertama data train dibentuk `x` (token 1–8) dan `y` (token 2–9). Lalu fungsi `get_batch(split)` dibuat: ia memilih 32 posisi awal acak, mengambil 256 token dari setiap posisi sebagai `x` dan 256 token yang dimulai satu posisi lebih jauh sebagai `y`, mengubahnya ke `int64`, dan mengirimnya ke GPU. Pergeseran diperiksa untuk seluruh batch, karena `y` yang salah geser membuat model belajar tugas yang salah tanpa error apa pun.

??? example "Kode Langkah 2: satu chunk berisi banyak soal"

    ```python
    # ── 1. Buka data dari disk (tidak perlu Cell 3–4 lagi) ──
    #   meta       : dict dari langkah 1d, misal meta["n_token_train"] = 84984943
    #   train_data : np.memmap uint16, panjang 84.984.943. Isinya tetap di disk
    #   val_data   : np.memmap uint16, panjang 872.246
    with open("data/meta.json") as f:
        meta = json.load(f)
    train_data = np.memmap("data/idwiki_train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/idwiki_val.bin", dtype=np.uint16, mode="r")
    print("train:", len(train_data), "token | val:", len(val_data), "token")

    # ── 2. Ambil 9 token pertama, bentuk x dan y ──
    #   potongan : array 9 angka → [77, 336, 604, 256, 309, 112, 285, 1666, 396]
    #   x        : 8 angka pertama → [77, 336, ..., 1666]   (input)
    #   y        : 8 angka terakhir → [336, 604, ..., 396]  (jawaban, digeser 1)
    potongan = train_data[:9].astype(np.int64)
    x, y = potongan[:-1], potongan[1:]
    print("x:", x.tolist())
    print("y:", y.tolist())

    # ── 3. Cetak 8 soal yang ada di dalam satu potongan ──
    #   soal ke-t: model melihat x[0..t], harus menebak y[t]
    print()
    for t in range(len(x)):
        konteks = decode(x[:t + 1].tolist())
        jawaban = decode([int(y[t])])
        print(f"soal {t + 1}: {konteks!r:22} → {jawaban!r}")
    ```

??? example "Kode Langkah 2: fungsi get_batch"

    ```python
    BLOCK_SIZE = 256   # T: panjang konteks (token per potongan)
    BATCH_SIZE = 32    # B: jumlah potongan per batch
    device = "cuda"

    # ── get_batch(split) → (x, y), masing-masing tensor [B, T] int64 di GPU ──
    #   data : train_data atau val_data (memmap)
    #   ix   : tensor [32] berisi posisi awal acak, misal tensor([5310729, 70283120, ...])
    #   x[b] : data[ix[b]     : ix[b] + 256]   → input potongan ke-b
    #   y[b] : data[ix[b] + 1 : ix[b] + 257]   → jawaban (digeser 1 token)
    def get_batch(split, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

    # ── Coba satu batch ──
    set_seed(42)                     # supaya posisi acak sama dengan contoh di bawah
    xb, yb = get_batch("train")      # xb, yb : tensor [32, 256], int64, cuda:0
    print("xb:", tuple(xb.shape), xb.dtype, xb.device)
    print("yb:", tuple(yb.shape), yb.dtype, yb.device)

    # ── Lihat isi baris pertama ──
    #   xb[0, :8] dan yb[0, :8]: 8 id token pertama. yb sama dengan xb tetapi mulai satu langkah lebih jauh
    print("\nxb[0, :8] =", xb[0, :8].tolist())
    print("yb[0, :8] =", yb[0, :8].tolist())
    print("\nx teks:", repr(decode(xb[0, :20].tolist())))
    print("y teks:", repr(decode(yb[0, :20].tolist())))
    ```

??? example "Kode Langkah 2: memeriksa dan mengukur batch"

    ```python
    # ── 1. Cek pergeseran untuk semua 32 baris ──
    #   xb[:, 1:]  : token ke-2..256 dari setiap baris  → [32, 255]
    #   yb[:, :-1] : token ke-1..255 dari setiap baris  → [32, 255]
    #   harus identik → True
    print("pergeseran benar:", torch.equal(xb[:, 1:], yb[:, :-1]))

    # ── 2. Kecepatan get_batch ──
    #   t_batch : detik (float), median dari 10 kali panggil
    t_batch = bench(lambda: get_batch("train"))
    print(f"get_batch: {t_batch * 1000:.2f} ms")

    # ── 3. Skala ──
    #   token_per_batch : 32 × 256 = 8.192
    #   batch_per_epoch : 84.984.943 / 8.192 ≈ 10.374
    #   mb_batch        : xb + yb, masing-masing 8.192 × 8 byte (int64)
    token_per_batch = BATCH_SIZE * BLOCK_SIZE
    batch_per_epoch = len(train_data) // token_per_batch
    mb_batch = (xb.numel() + yb.numel()) * xb.element_size() / 2**20
    print(f"token per batch : {token_per_batch:,}")
    print(f"batch per epoch : {batch_per_epoch:,}")
    print(f"memori GPU xb+yb: {mb_batch:.3f} MB")

    # ── 4. Potongan yang melewati batas artikel ──
    #   (xb == EOT)            : tensor bool [32, 256], True di posisi <|eot|>
    #   .any(dim=1)            : [32], True jika baris itu berisi minimal satu <|eot|>
    n_eot = (xb == EOT).sum().item()
    n_baris = (xb == EOT).any(dim=1).sum().item()
    print(f"\n<|eot|> di batch: {n_eot} buah, di {n_baris} dari {BATCH_SIZE} baris")

    # Tampilkan satu baris yang melewati batas artikel
    b = int((xb == EOT).any(dim=1).nonzero()[0])
    p = int((xb[b] == EOT).nonzero()[0])
    print(f"\ncontoh baris {b}, sekitar posisi {p}:")
    print(decode(xb[b, max(0, p - 15):p + 15].tolist()))
    ```

**Hasil (Terukur).** Delapan soal dari 9 token pertama:

| Soal | Konteks yang dilihat | Jawaban |
|---|---|---|
| 1 | `M` | `ag` |
| 2 | `Mag` | `ell` |
| 3 | `Magell` | `an` |
| 4 | `Magellan` | `' ('` |
| 5 | `Magellan (` | `p` |
| 6 | `Magellan (p` | `es` |
| 7 | `Magellan (pes` | `awat` |
| 8 | `Magellan (pesawat` | `' r'` |

| Pemeriksaan `get_batch` | Hasil |
|---|---|
| bentuk `xb` dan `yb` | `(32, 256)`, `int64`, di GPU |
| pergeseran benar untuk seluruh batch | `True` |
| waktu satu panggilan | 3,58 ms |
| token per batch | 8.192 |
| batch per epoch | 10.374 |
| memori GPU `xb` + `yb` | 0,125 MB |
| `<|eot|>` di batch | 20 buah, di 13 dari 32 baris |

**Cara membaca hasil:**

- Soal 1 sulit, karena dari huruf `M` saja ada ribuan kemungkinan kelanjutan. Soal 8 lebih mudah: setelah "pesawat", kelanjutan seperti " ruang" atau " terbang" jauh lebih mungkin. Makin banyak konteks, makin mudah tebakan, dan karena itu context length adalah setting penting.
- Satu step training bf16 butuh 81,1 ms (Langkah 4), jadi mengambil data hanya sekitar 4% dari waktu satu step (3,58 / 81,1; Rumus). Data bukan penghambat.
- 0,125 MB = 2 tensor × 8.192 angka × 8 byte = 131.072 byte (Rumus). Yang nanti memakan memori GPU adalah activation di dalam model, bukan batch input.
- Satu epoch = 84.984.943 / 8.192 = 10.374 batch (Rumus). Training 3.000 step hanya melihat sekitar 0,29 epoch.
- Di 13 dari 32 baris, model menebak awal artikel berikutnya sambil masih melihat isi artikel sebelumnya. Token `<|eot|>` memberi tanda bahwa konteks sebelumnya tidak relevan lagi.

Fungsi `get_batch` di file `train.py` repositori [nanoGPT](https://github.com/karpathy/nanoGPT) milik Andrej Karpathy bekerja dengan cara yang sama.

## Langkah 3: embedding dan causal self-attention

Langkah ini membangun dua komponen pertama di dalam GPT. Ukurannya sama dengan konfigurasi kecil `config/train_shakespeare_char.py` di nanoGPT: dimensi embedding 384, 6 head, 64 dimensi per head (6 × 64 = 384), context length 256.

### Embedding token dan embedding posisi

**Konsep.** Token id hanyalah nomor urut kamus. Id 1025 (`' Pada'`) tidak lebih dekat ke 1026 daripada ke 3. Karena itu setiap id diganti dengan satu vektor 384 angka dari tabel `tok_emb` berbentuk `[4001, 384]`. Mengambil baris dari tabel disebut lookup; tidak ada perkalian. Isi tabel awalnya acak, lalu diubah oleh training.

Attention hanya membandingkan isi vektor. Tanpa informasi posisi, kalimat "anjing menggigit orang" dan "orang menggigit anjing" terlihat sama bagi model. Solusi paling sederhana adalah tabel kedua, `pos_emb` berbentuk `[256, 384]`, satu vektor untuk setiap posisi 0 sampai 255. Vektor posisi ditambahkan ke vektor token: `x = tok_emb(xb) + pos_emb(pos)`. Isi tabel ini ikut di-train, jadi disebut learned positional embedding. GPT-2 dan nanoGPT memakai cara ini (Literatur).

**Eksperimen.** Batch `xb` diubah menjadi vektor, lalu tiga pasangan kata diukur cosine similarity-nya selagi tabel masih acak. Untuk posisi, dua token `'\n'` berturut-turut (posisi 3 dan 4 di baris 0) dibandingkan tanpa dan dengan `pos_emb`.

??? example "Kode Langkah 3: embedding token dan cosine similarity"

    ```python
    import torch.nn as nn
    import torch.nn.functional as F

    N_EMBD = 384   # d: panjang vektor untuk setiap token

    # ── 1. Tabel embedding token ──
    #   tok_emb.weight : tensor [4001, 384], satu baris vektor untuk setiap id token
    #                    diisi angka acak kecil saat awal; nilainya diubah oleh training
    set_seed(42)
    tok_emb = nn.Embedding(VOCAB_SIZE, N_EMBD).to(device)
    print("tabel tok_emb:", tuple(tok_emb.weight.shape), f"= {tok_emb.weight.numel():,} parameter")

    # ── 2. Ubah batch id → batch vektor ──
    #   xb : [32, 256]        id token
    #   e  : [32, 256, 384]   setiap id diganti barisnya di tabel
    e = tok_emb(xb)
    print("xb", tuple(xb.shape), "→ e", tuple(e.shape))
    print(f"memori e: {e.numel() * e.element_size() / 2**20:.0f} MB (fp32)")

    # ── 3. Embedding = mengambil baris tabel (lookup), bukan perhitungan ──
    #   xb[0, 5] = 1025 ('Pada') → e[0, 5] harus sama persis dengan baris ke-1025
    print("\nxb[0, 5] =", xb[0, 5].item(), repr(decode([xb[0, 5].item()])))
    print("e[0, 5] == tok_emb.weight[1025]:", torch.equal(e[0, 5], tok_emb.weight[1025]))
    print("8 angka pertama vektor 'Pada':", e[0, 5, :8].detach().cpu().numpy().round(2))

    # ── 4. Kemiripan antar token, SEBELUM training ──
    #   cosine similarity: 1 = arah vektor sama, 0 = tidak berhubungan, -1 = berlawanan
    #   kata yang dipilih masing-masing tepat 1 token di kamus kita
    #   (' listrik' tidak bisa dipakai, karena terpecah jadi ' l' 'istr' 'ik')
    #   vektor masih acak → semua pasangan ≈ 0, termasuk pasangan yang maknanya mirip
    def similarity(a, b):
        ia, ib = encode(a), encode(b)
        assert len(ia) == 1 and len(ib) == 1, "kata harus tepat 1 token"
        return F.cosine_similarity(tok_emb.weight[ia[0]], tok_emb.weight[ib[0]], dim=0).item()

    print()
    for a, b in [(" Januari", " Februari"), (" kota", " desa"), (" film", " kumbang")]:
        print(f"similarity({a!r}, {b!r}) = {similarity(a, b):+.3f}")
    ```

??? example "Kode Langkah 3: embedding posisi (learned)"

    ```python
    # ── 1. Tabel embedding posisi (learned) ──
    #   pos_emb.weight : tensor [256, 384], satu vektor untuk setiap posisi 0..255
    #   sama seperti tok_emb, isinya dipelajari saat training (cara GPT-2)
    set_seed(42)
    pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD).to(device)
    print("tabel pos_emb:", tuple(pos_emb.weight.shape), f"= {pos_emb.weight.numel():,} parameter")

    # ── 2. Gabungkan: vektor token + vektor posisi ──
    #   pos : tensor [256] = [0, 1, 2, ..., 255]
    #   pos_emb(pos) : [256, 384], ditambahkan ke SETIAP baris batch (broadcasting)
    #   x : [32, 256, 384], input untuk attention
    T = xb.shape[1]
    pos = torch.arange(T, device=device)
    x = tok_emb(xb) + pos_emb(pos)
    print("x = tok_emb(xb) + pos_emb(pos):", tuple(x.shape))

    # ── 3. Bukti: token yang sama di posisi berbeda ──
    #   baris 0 posisi 3 dan 4 sama-sama '\n' (id 10), dari teks '97.\n\nPada'
    print("\nxb[0, 3] =", xb[0, 3].item(), "| xb[0, 4] =", xb[0, 4].item())
    print("tanpa posisi, vektor sama?  ", torch.equal(e[0, 3], e[0, 4]))
    print("dengan posisi, vektor sama? ", torch.equal(x[0, 3], x[0, 4]))
    ```

**Hasil (Terukur).**

| Ukuran | Nilai |
|---|---|
| parameter `tok_emb` | 1.536.384 (4.001 × 384; Rumus) |
| parameter `pos_emb` | 98.304 (256 × 384; Rumus) |
| bentuk dan memori `e = tok_emb(xb)` | `(32, 256, 384)`, 12 MB (fp32) |
| vektor dua `'\n'` sama tanpa posisi? | `True` |
| vektor dua `'\n'` sama dengan posisi? | `False` |

| Pasangan | Cosine similarity sebelum training |
|---|---|
| `' Januari'`, `' Februari'` | +0,036 |
| `' kota'`, `' desa'` | −0,064 |
| `' film'`, `' kumbang'` | −0,028 |

**Cara membaca hasil:**

- 12 MB = 32 × 256 × 384 angka × 4 byte = 12.582.912 byte (Rumus). Batch id `xb` hanya 32 × 256 × 8 byte = 0,0625 MB, jadi setelah embedding memori menjadi 192 kali lebih besar. Activation, bukan data input, yang memakan memori GPU.
- Semua cosine similarity mendekati 0 karena tabel masih acak. Pasangan yang sama diperiksa lagi setelah training di Langkah 5.
- Dengan `pos_emb`, dua `'\n'` berturut-turut punya vektor berbeda, sehingga model bisa membedakan baris baru pertama dan kedua.

!!! warning "Jebakan umum"
    Tabel posisi learned hanya punya 256 baris. Kalau model diberi chunk 300 token tanpa dipotong, terjadi error: di CPU `IndexError`, di GPU `CUDA error: device-side assert triggered`, dan kernel harus di-restart. Model dengan learned position tidak bisa menerima input lebih panjang dari saat training. Modul 2B menguji metode lain (sinusoidal, RoPE, ALiBi) yang tidak punya batas tabel.

### Attention 1 head pada 6 token

**Konsep.** Attention membuat setiap token mengambil campuran informasi dari token-token yang boleh dilihatnya. Setiap token membuat tiga vektor dari vektor `x`-nya, masing-masing lewat `nn.Linear` 384 → 64:

| Vektor | Peran | Analogi di perpustakaan |
|---|---|---|
| query (q) | informasi apa yang sedang dicari token ini | pertanyaan yang ditulis pengunjung |
| key (k) | informasi apa yang ditawarkan token ini | judul di punggung buku |
| value (v) | isi yang diberikan kalau token ini dipilih | isi buku |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

1. **Skor:** `skor[i, j] = q[i] · k[j] / √64` mengukur seberapa cocok query token *i* dengan key token *j*.
2. **Causal mask:** skor untuk *j* > *i* (token sesudahnya) diganti −∞. Baris adalah token yang bertanya, kolom adalah token yang dilihat; hanya kolom ≤ baris yang boleh.
3. **Softmax per baris:** skor menjadi attention weight yang ≥ 0 dan jumlahnya 1. Rumusnya $att_j = e^{skor_j} / \sum_k e^{skor_k}$, dan $e^{-\infty} = 0$, sehingga kolom yang di-mask tidak ikut.
4. **Output:** token *i* menerima rata-rata berbobot dari value token-token yang dilihatnya.

**Eksperimen.** Enam token pertama kalimat "Pembangkit listrik tenaga uap" (`'Pemb' 'angk' 'it' ' l' 'istr' 'ik'`) dihitung dengan satu head berweight acak. Pola yang muncul belum bermakna; tujuannya melihat mekanismenya.

??? example "Kode Langkah 3: attention 1 head pada 6 token"

    ```python
    # ── 1. Contoh kecil: 6 token pertama kalimat PLTU ──
    #   ids6   : 6 id token
    #   label  : teks setiap token, untuk judul baris/kolom tabel
    #   x6     : [6, 384] vektor (token + posisi 0..5)
    ids6 = encode("Pembangkit listrik tenaga uap")[:6]
    print("6 token pertama:", ids6)
    label = [decode([i]) for i in ids6]
    print("label:", label)
    x6 = tok_emb(torch.tensor(ids6, device=device)) + pos_emb(torch.arange(6, device=device))
    print("x6:", tuple(x6.shape), "memori:", x6.numel() * x6.element_size() / 2**20, "MB")
    # ── 2. Tiga proyeksi: query, key, value ──
    #   q (query) : "aku sedang mencari informasi apa?"
    #   k (key)   : "aku punya informasi apa?"
    #   v (value) : "ini informasi yang aku berikan kalau dipilih"
    #   masing-masing [6, 64] (HEAD_SIZE = 64)
    HEAD_SIZE = 64
    set_seed(42)
    Wq = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    Wk = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    Wv = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    q, k, v = Wq(x6), Wk(x6), Wv(x6)

    # ── 3. Skor: seberapa cocok query token i dengan key token j ──
    #   skor : [6, 6]; skor[i, j] = q[i] · k[j] / √64
    skor = q @ k.T / math.sqrt(HEAD_SIZE)
    print(skor)
    # ── 4. Causal mask: token i hanya boleh melihat token 0..i ──
    #   mask : [6, 6] segitiga bawah berisi 1; di atas diagonal 0
    #   skor di atas diagonal diganti -inf → setelah softmax menjadi 0
    mask = torch.tril(torch.ones(6, 6, device=device))
    skor = skor.masked_fill(mask == 0, float("-inf"))

    # ── 5. Softmax per baris → bobot perhatian ──
    #   att : [6, 6], setiap baris berjumlah 1
    att = F.softmax(skor, dim=-1)

    # ── 6. Output: rata-rata berbobot dari value ──
    #   out : [6, 64]; out[i] = Σ_j att[i, j] · v[j]
    out = att @ v

    import pandas as pd
    print("mask:")
    print(pd.DataFrame(mask.int().cpu().numpy(), index=label, columns=label))
    print("\natt (bobot perhatian, dibulatkan):")
    print(pd.DataFrame(att.detach().cpu().numpy().round(2), index=label, columns=label))
    print("\njumlah tiap baris:", att.sum(-1).detach().cpu().numpy().round(3))
    print("out:", tuple(out.shape))
    ```

??? example "Kode Langkah 3: softmax dihitung manual"

    ```python
    # ── 1. Skor SEBELUM mask (Cell 10 sudah menimpa `skor` dengan versi yang dimask) ──
    #   skor_asli : [6, 6] = q @ k.T / √64, belum ada -inf
    skor_asli = (q @ k.T / math.sqrt(HEAD_SIZE)).detach()
    print("skor sebelum mask:")
    print(pd.DataFrame(skor_asli.cpu().numpy().round(3), index=label, columns=label))

    # ── 2. Softmax dihitung manual untuk 4 baris pertama ──
    #   untuk baris i, hanya kolom 0..i yang dipakai (sisanya dimask → e^-inf = 0)
    #   e_skor : e^skor untuk kolom yang boleh dilihat
    #   total  : jumlah e_skor → pembagi
    #   bobot  : e_skor / total → jumlahnya pasti 1
    for i in range(4):
        s = skor_asli[i, :i + 1]
        e_skor = torch.exp(s)
        total = e_skor.sum()
        bobot = e_skor / total
        print(f"\nbaris {label[i]!r}")
        print("  skor   :", s.cpu().numpy().round(3))
        print("  e^skor :", e_skor.cpu().numpy().round(3), f"→ jumlah {total.item():.3f}")
        print("  bobot  :", bobot.cpu().numpy().round(2))

    # ── 3. Cocokkan dengan hasil F.softmax di Cell 10 ──
    manual = torch.zeros(6, 6, device=device)
    for i in range(6):
        manual[i, :i + 1] = F.softmax(skor_asli[i, :i + 1], dim=0)
    print("\nmanual == att Cell 10:", torch.allclose(manual, att.detach(), atol=1e-6))
    ```

**Hasil (Terukur).** Attention weight setelah mask dan softmax (baris = token yang bertanya, kolom = token yang dilihat):

| | Pemb | angk | it | ' l' | istr | ik |
|---|---|---|---|---|---|---|
| Pemb | 1,00 | | | | | |
| angk | 0,80 | 0,20 | | | | |
| it | 0,12 | 0,43 | 0,45 | | | |
| ' l' | 0,20 | 0,35 | 0,23 | 0,22 | | |
| istr | 0,12 | 0,10 | 0,39 | 0,10 | 0,28 | |
| ik | 0,16 | 0,21 | 0,21 | 0,07 | 0,20 | 0,15 |

<div class="viz" data-viz="mask"></div>

**Cara membaca hasil:**

- Segitiga kanan atas kosong karena mask: tidak ada token yang melihat token sesudahnya. Baris `Pemb` selalu 1,00 karena token pertama hanya bisa melihat dirinya sendiri, berapa pun skornya. Skor terbesar di baris itu sebenarnya 1,214 ke `istr`, tetapi weight-nya tetap 0.
- Contoh hitungan baris `angk` (Rumus): skor yang boleh dilihat 0,030 dan −1,338. e^0,030 = 1,031 dan e^−1,338 = 0,262, jumlahnya 1,293. Weight-nya 1,031 / 1,293 = 0,80 dan 0,262 / 1,293 = 0,20, sama dengan hasil `torch.softmax`.
- Weight tidak sebanding lurus dengan skor. Selisih skor di baris `angk` hanya 1,368, tetapi weight-nya berbeda 4 kali, karena e^1,368 ≈ 3,9 (Rumus). Eksponen memperbesar selisih.

### Kenapa skor dibagi √64

**Konsep.** Dot product `q · k` adalah jumlah 64 perkalian. Kalau setiap angka di `q` dan `k` acak dengan rata-rata 0 dan std 1, std jumlahnya sekitar √64 = 8 (Rumus). Skor selebar itu membuat softmax hampir one-hot: satu token mendapat hampir semua weight secara kebetulan, dan gradient untuk token lain hampir 0. Membagi dengan √64 mengembalikan std skor ke sekitar 1. Karena pembagi ini, paper Transformer menyebutnya scaled dot-product attention (Literatur).

**Eksperimen.** Dua tensor acak `[256, 64]` dengan rata-rata 0 dan std 1, softmax per baris, tanpa dan dengan pembagi.

??? example "Kode Langkah 3: eksperimen pembagi √64"

    ```python
    # ── Eksperimen: kenapa skor dibagi √HEAD_SIZE ──
    #   qa, ka : [256, 64] vektor acak dengan nilai rata-rata 0 dan std 1
    #   tanpa pembagi, q·k menjumlahkan 64 perkalian → std skor ≈ √64 = 8
    #   dengan pembagi √64, std skor ≈ 1
    set_seed(0)
    qa = torch.randn(256, HEAD_SIZE)
    ka = torch.randn(256, HEAD_SIZE)
    for nama, s in [("tanpa / √d", qa @ ka.T), ("dengan / √d", qa @ ka.T / math.sqrt(HEAD_SIZE))]:
        a = F.softmax(s, dim=-1)                  # [256, 256]
        puncak = a.max(dim=-1).values.mean()      # rata-rata bobot terbesar per baris
        print(f"{nama:12}: std skor = {s.std():5.2f} | bobot terbesar rata-rata = {puncak:.2f}")
    ```

**Hasil (Terukur).**

| Skor | Std skor | Rata-rata weight terbesar per baris |
|---|---|---|
| tanpa pembagi | 8,04 | 0,75 |
| dibagi √64 | 1,01 | 0,04 |

**Cara membaca hasil:** tanpa pembagi, rata-rata 75% weight jatuh ke satu token dari 256, padahal q dan k acak dan tidak ada token yang benar-benar cocok. Dengan pembagi, weight terbesar rata-rata hanya 4%, sedangkan weight yang rata sempurna adalah 1/256 ≈ 0,4% (Rumus). Perhatian masih tersebar, sehingga model bisa belajar dari banyak token sebelum menentukan mana yang penting.

### Multi-head attention dan kelas `CausalSelfAttention`

**Konsep.** Satu head hanya bisa membagi perhatian dengan satu cara. Padahal setelah "Pada musim 2015-16, Leganés memperoleh, untuk pertama", model perlu melihat token tepat sebelumnya untuk menebak `' kal'` (dari "kalinya"), melihat "musim" untuk tahu topiknya olahraga, dan melihat "Leganés" untuk tahu subjeknya. Multi-head attention menjalankan 6 head paralel, masing-masing dengan q, k, v berdimensi 64. Hasil keenam head disambung kembali menjadi 384 angka, lalu dicampur oleh `nn.Linear` 384 → 384 bernama `c_proj`.

Dalam kode, q, k, v untuk semua head dibuat oleh satu `nn.Linear` 384 → 1.152 (`c_attn`), lalu dipecah dengan `view` dan `transpose` menjadi `[32, 6, 256, 64]`. Skor untuk 32 chunk × 6 head = 192 matriks 256 × 256 dihitung dalam satu operasi. Kelas `CausalSelfAttention` punya dua jalur: manual (membuat matriks skor utuh) dan flash (`F.scaled_dot_product_attention` dengan `is_causal=True`, yang tidak menyimpan matriks skor utuh).

**Eksperimen.** Kedua jalur dijalankan pada batch `[32, 256, 384]`, hasilnya dibandingkan, lalu waktu forward dan peak memory tambahannya diukur. Setelah itu dilakukan causal test: vektor di posisi 100 diganti angka acak, lalu dilihat output posisi mana yang berubah.

??? example "Kode Langkah 3: memecah vektor menjadi 6 head"

    ```python
    # ── 1. Contoh mainan: 2 token, vektor 12 angka, dipecah menjadi 3 head × 4 ──
    #   mainan   : [1, 2, 12]   (B=1, T=2, C=12). Token 0 = 0..11, token 1 = 12..23
    #   dipecah  : [1, 2, 3, 4] (B, T, head, dim). 12 angka setiap token → 3 kelompok × 4
    #   dibalik  : [1, 3, 2, 4] (B, head, T, dim). Sumbu head dipindah ke depan
    mainan = torch.arange(24.).view(1, 2, 12)
    dipecah = mainan.view(1, 2, 3, 4)
    dibalik = dipecah.transpose(1, 2)
    print("mainan [B, T, C], satu baris per token:")
    print(mainan[0])
    print("\nsetelah view + transpose [B, head, T, dim]:")
    for h in range(3):
        print(f"head {h}:", dibalik[0, h].tolist())

    # ── 2. Yang sama untuk data asli: 384 → 6 head × 64 ──
    #   Qh, Kh, Vh : [32, 6, 256, 64]
    #   Qh[b, h]   : [256, 64] = query semua token di potongan b, hanya untuk head h
    B, T, C = x.shape
    HS = C // N_HEAD                                    # 64
    Qh = Q.view(B, T, N_HEAD, HS).transpose(1, 2)
    Kh = K.view(B, T, N_HEAD, HS).transpose(1, 2)
    Vh = V.view(B, T, N_HEAD, HS).transpose(1, 2)
    print("\nQ  :", tuple(Q.shape), "→ Qh:", tuple(Qh.shape))

    # ── 3. Bukti: head 2 = angka ke-128..191 dari vektor setiap token ──
    print("Qh[0, 2, 5] == Q[0, 5, 128:192]:", torch.equal(Qh[0, 2, 5], Q[0, 5, 128:192]))
    ```

??? example "Kode Langkah 3: kelas CausalSelfAttention, manual dibanding flash"

    ```python
    N_HEAD = 6     # 6 head × 64 = 384 = N_EMBD

    # ── CausalSelfAttention: 6 head attention sekaligus ──
    #   c_attn : satu Linear 384 → 3×384, menghasilkan q, k, v untuk semua head sekaligus
    #            (lihat Cell 12a)
    #   c_proj : Linear 384 → 384, mencampur hasil 6 head kembali menjadi satu vektor
    #   flash  : True  → F.scaled_dot_product_attention (kernel cepat PyTorch)
    #            False → cara manual seperti Cell 10 / 12c
    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, flash=True):
            super().__init__()
            self.n_head, self.flash = n_head, flash
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

        def forward(self, x):
            B, T, C = x.shape                                  # [32, 256, 384]
            q, k, v = self.c_attn(x).split(C, dim=2)           # masing-masing [32, 256, 384]
            # pecah 384 menjadi 6 head × 64, lalu pindahkan head ke depan
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [32, 6, 256, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            if self.flash:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                skor = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))       # [32, 6, 256, 256]
                skor = skor.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
                y = F.softmax(skor, dim=-1) @ v                              # [32, 6, 256, 64]
            y = y.transpose(1, 2).contiguous().view(B, T, C)   # gabung 6 head → [32, 256, 384]
            return self.c_proj(y)

    # ── Satu modul, dua cara hitung: hasil harus sama ──
    set_seed(42)
    attn = CausalSelfAttention(N_EMBD, N_HEAD, BLOCK_SIZE).to(device)
    n_param = sum(p.numel() for p in attn.parameters())
    print(f"parameter attention: {n_param:,}  (= 4 × 384²)")

    with torch.no_grad():
        attn.flash = False; y_manual = attn(x)
        attn.flash = True;  y_flash = attn(x)
    print("y:", tuple(y_flash.shape))
    print("manual ≈ flash:", torch.allclose(y_manual, y_flash, atol=1e-5),
          f"| selisih maks {(y_manual - y_flash).abs().max().item():.1e}")

    # ── Kecepatan dan memori puncak (forward saja, fp32) ──
    for flash in [False, True]:
        attn.flash = flash
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        with torch.no_grad():
            t = bench(lambda: attn(x))
        print(f"{'flash ' if flash else 'manual'}: {t * 1000:5.2f} ms | memori tambahan puncak {peak_mb() - awal:5.0f} MB")
    ```

??? example "Kode Langkah 3: causal test"

    ```python
    # ── Uji causal: ubah token di posisi 100, lihat output mana yang berubah ──
    #   x_ubah : salinan x, tetapi vektor di posisi 100 diganti angka acak
    #   kalau mask benar: output posisi 0..99 TIDAK berubah, posisi 100..255 berubah
    attn.flash = True
    x_ubah = x.clone()
    x_ubah[:, 100] = torch.randn_like(x_ubah[:, 100])
    with torch.no_grad():
        selisih = (attn(x_ubah) - attn(x)).abs().amax(dim=(0, 2))   # [256], selisih terbesar per posisi
    print(f"posisi   0– 99: selisih maks = {selisih[:100].max().item():.1e}")
    print(f"posisi 100–255: selisih maks = {selisih[100:].max().item():.1e}")
    print("masa depan tidak bocor ke masa lalu:", selisih[:100].max().item() == 0)
    ```

**Hasil (Terukur).**

| Cara | Waktu forward | Peak memory tambahan |
|---|---|---|
| manual | 8,14 ms | 156 MB |
| flash | 4,70 ms | 60 MB |

| Ukuran | Nilai |
|---|---|
| parameter attention per Block | 589.824 |
| matriks skor `[32, 6, 256, 256]` fp32 | 48 MB |
| selisih terbesar manual dan flash | 7,2 × 10⁻⁷ |
| causal test: selisih terbesar di posisi 0–99 | 0 |
| causal test: selisih terbesar di posisi 100–255 | 0,22 |

**Cara membaca hasil:**

- 589.824 = 4 × 384² (Rumus): `c_attn` berisi 3 × 384² untuk q, k, v dan `c_proj` berisi 384². Jumlah head tidak mengubah jumlah parameter.
- Jalur flash 1,7 kali lebih cepat (8,14 / 4,70; Rumus) dan hemat 96 MB. Selisih itu sama dengan 2 × 48 MB, yaitu matriks skor dan hasil softmax yang disimpan jalur manual. Ukuran matriks ini sebanding dengan T², jadi penghematannya membesar cepat saat context length diperpanjang. Model memakai jalur flash mulai dari sini.
- Selisih 7,2 × 10⁻⁷ berasal dari rounding fp32: kedua jalur menjumlahkan angka dengan urutan berbeda.
- Causal test lolos: output posisi 0–99 tidak berubah sama sekali, bukan sekadar sedikit. Kalau mask salah, model bisa melihat jawaban saat training, loss turun sangat cepat, tetapi model gagal saat generate. Kesalahan ini tidak menimbulkan error, jadi harus di-test langsung.

Sel ini memakai input fp32, sehingga PyTorch kemungkinan memilih kernel memory-efficient attention, bukan kernel FlashAttention yang hanya menerima fp16 atau bf16 (Perkiraan; kernel yang dipakai tidak dicetak). Idenya serupa: matriks skor tidak disimpan utuh. Cara kerja kernel ini dibahas di halaman [Attention saat inference](../teori/sistem.md).

## Langkah 4: MLP, Block, dan GPT utuh

Attention hanya memindahkan informasi antar token. Langkah ini menambahkan komponen yang belum ada, lalu menyusun semuanya menjadi model yang menerima `xb` dan menghasilkan loss.

```mermaid
flowchart TB
  X0["x (residual stream)"] --> N1[LayerNorm] --> A[attention] --> P1(("+"))
  X0 --> P1
  P1 --> N2[LayerNorm] --> M["MLP 384 → 1536 → 384"] --> P2(("+"))
  P1 --> P2
  P2 --> X1[x ke Block berikutnya]
```

### MLP dan LayerNorm

**Konsep.** MLP terdiri dari `nn.Linear` 384 → 1.536, fungsi non-linear GELU, lalu `nn.Linear` 1.536 → 384. MLP diterapkan ke setiap token secara terpisah: attention mencampur informasi antar token, MLP mengolah informasi di dalam setiap token. Lebar 4 kali (1.536) berasal dari paper Transformer dan GPT-2 (Literatur). Tanpa GELU, dua `nn.Linear` berturut-turut sama dengan satu `nn.Linear`, karena perkalian dua matriks hasilnya juga satu matriks. Banyak pengetahuan fakta model tersimpan di weight MLP (Literatur: Geva dkk., 2021).

LayerNorm menormalkan setiap token: kurangi rata-rata 384 angkanya, bagi dengan std-nya, lalu kalikan dengan `gamma` (384 angka yang di-train, nilai awal 1):

$$\text{LN}(x) = \gamma \cdot \frac{x - \text{rata-rata}(x)}{\sqrt{\text{variance}(x) + \epsilon}}$$

Angka kecil ε = 10⁻⁵ mencegah pembagian dengan 0. LayerNorm dibutuhkan karena setiap Block menambahkan hasilnya ke `x`, sehingga skala angka di `x` bisa membesar atau berbeda jauh antar token. Model kita memakai `bias=False`, jadi tidak ada parameter pergeseran. Llama dan Qwen memakai RMSNorm, versi tanpa pengurangan rata-rata (Literatur).

**Eksperimen.** ReLU dan GELU dibandingkan pada tujuh angka. Untuk MLP, token di posisi 100 diubah, lalu dilihat posisi mana yang output-nya berubah. Untuk LayerNorm, token 0 dikecilkan 10 kali dan token 1 dibesarkan 10 kali sebelum dinormalkan.

??? example "Kode Langkah 4: MLP, ReLU dibanding GELU, MLP per token"

    ```python
    # ── 1. MLP: dua Linear dengan GELU di tengah ──
    #   c_fc   : Linear 384 → 1536 (4× lebih lebar)
    #   gelu   : fungsi non-linear, diterapkan ke setiap angka satu per satu
    #   c_proj : Linear 1536 → 384, kembali ke ukuran semula
    class MLP(nn.Module):
        def __init__(self, n_embd):
            super().__init__()
            self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.gelu = nn.GELU()
            self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)

        def forward(self, x):                  # x : [B, T, 384]
            h = self.gelu(self.c_fc(x))        # h : [B, T, 1536]
            return self.c_proj(h)              # → [B, T, 384]

    set_seed(42)
    mlp = MLP(N_EMBD).to(device)
    print(f"parameter MLP: {sum(p.numel() for p in mlp.parameters()):,}  (= 8 × 384²)")
    with torch.no_grad():
        print("x", tuple(x.shape), "→ mlp(x)", tuple(mlp(x).shape))

    # ── 2. GELU vs ReLU: apa yang dilakukan fungsi non-linear ──
    #   ReLU: angka negatif → 0, positif tetap
    #   GELU: mirip ReLU tetapi halus; negatif kecil masih sedikit "lolos"
    z = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    print("\nz    :", z.numpy())
    print("ReLU :", F.relu(z).numpy().round(3))
    print("GELU :", F.gelu(z).numpy().round(3))

    # ── 3. Bukti: MLP memproses setiap token SENDIRI-SENDIRI ──
    #   Latar belakang: nn.Linear pada tensor [B, T, 384] hanya mengalikan SUMBU TERAKHIR (384).
    #   Artinya, untuk setiap (b, t), vektor x[b, t] (384 angka) dikalikan dengan weight yang SAMA,
    #   tanpa melihat x[b, t-1] atau token lain. GELU juga bekerja per angka.
    #   Jadi MLP ≈ menjalankan fungsi yang sama 32 × 256 = 8.192 kali, sekali untuk setiap token.
    #   (Attention berbeda: skor q·k menghubungkan token i dengan token j.)

    # 3a. MLP pada seluruh batch vs MLP pada SATU vektor token saja → harus sama
    #     x[0, 5]      : [384], vektor token 'Pada' saja, tanpa token lain
    #     satu_token   : mlp dari vektor itu sendirian
    #     dari_batch   : baris yang sama dari mlp(x) seluruh batch
    with torch.no_grad():
        satu_token = mlp(x[0, 5])
        dari_batch = mlp(x)[0, 5]
    print("\nmlp(1 token sendirian) == mlp(batch)[0, 5]:", torch.allclose(satu_token, dari_batch, atol=1e-5))

    # 3b. Ubah token di posisi 100 → output MLP hanya berubah di posisi 100
    #     (bandingkan dengan attention di 3f: posisi 100..255 ikut berubah)
    x_ubah = x.clone()
    x_ubah[:, 100] = torch.randn_like(x_ubah[:, 100])
    with torch.no_grad():
        beda = (mlp(x_ubah) - mlp(x)).abs().amax(dim=(0, 2))     # [256]
    berubah = (beda > 0).nonzero().flatten().tolist()
    print("posisi yang outputnya berubah:", berubah)
    ```

??? example "Kode Langkah 4: LayerNorm"

    ```python
    # ── 1. LayerNorm: normalisasi vektor SETIAP token ──
    #   untuk setiap token: kurangi rata-rata 384 angkanya, bagi dengan std-nya
    #   → setiap token rata-rata 0, std 1
    #   lalu dikalikan gamma dan ditambah beta (dipelajari; awalnya 1 dan 0)
    ln = nn.LayerNorm(N_EMBD, bias=False).to(device)
    print("parameter LayerNorm:", sum(p.numel() for p in ln.parameters()), "(gamma saja, 384 angka)")

    # ── 2. Buat input yang skalanya tidak rata antar token ──
    #   x_skala : x dengan token 0 dikecilkan 10×, token 1 dibesarkan 10×
    x_skala = x.detach().clone()
    x_skala[:, 0] *= 0.1
    x_skala[:, 1] *= 10
    with torch.no_grad():
        x_norm = ln(x_skala)

    print("\n               rata-rata    std")
    for t in range(3):
        print(f"token {t} sebelum: {x_skala[0, t].mean():+8.3f} {x_skala[0, t].std():8.3f}"
              f"   | sesudah: {x_norm[0, t].mean():+7.3f} {x_norm[0, t].std():6.3f}")

    # ── 3. Sama dengan rumus manual ──
    #   (x - rata-rata) / √(variance + eps), dihitung di sumbu terakhir (384 angka)
    mu = x_skala.mean(-1, keepdim=True)
    var = x_skala.var(-1, keepdim=True, unbiased=False)
    manual = (x_skala - mu) / torch.sqrt(var + 1e-5)
    print("\nmanual == nn.LayerNorm:", torch.allclose(manual, x_norm, atol=1e-5))
    ```

**Hasil (Terukur).** Parameter MLP 1.179.648; parameter LayerNorm 384. Mengubah token di posisi 100 hanya mengubah output posisi 100.

| z | −3 | −1 | −0,5 | 0 | 0,5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0,5 | 1 | 3 |
| GELU | −0,004 | −0,159 | −0,154 | 0 | 0,346 | 0,841 | 2,996 |

| Token | Rata-rata sebelum | Std sebelum | Rata-rata sesudah | Std sesudah |
|---|---|---|---|---|
| 0 | −0,002 | 0,146 | 0,000 | 1,001 |
| 1 | +0,826 | 14,055 | 0,000 | 1,001 |
| 2 | −0,018 | 1,471 | 0,000 | 1,001 |

**Cara membaca hasil:**

- 1.179.648 = 384 × 1.536 + 1.536 × 384 = 8 × 384² (Rumus). MLP dua kali lebih besar dari attention, jadi sebagian besar parameter setiap Block ada di MLP.
- Untuk −0,5, ReLU memberi 0 sedangkan GELU memberi −0,154, sehingga gradient untuk angka negatif kecil tidak langsung 0. Untuk angka besar seperti 3, keduanya hampir sama.
- Di causal test attention, mengubah posisi 100 mengubah output posisi 100–255. Di MLP hanya posisi 100 sendiri yang berubah, jadi MLP tidak melihat token lain.
- Std token 1 sekitar 96 kali std token 0 (14,055 / 0,146; Rumus). Setelah LayerNorm keduanya ber-std 1. Arah vektor tetap; yang diseragamkan hanya skalanya.

### Block dan residual connection

**Konsep.** Satu Block berisi dua baris:

```python
x = x + attn(ln_1(x))     # token mengambil informasi dari token sebelumnya
x = x + mlp(ln_2(x))      # setiap token mengolah informasinya sendiri
```

Bagian `x + ...` disebut residual connection. Hasil attention dan MLP ditambahkan ke `x`, tidak menggantikannya, sehingga vektor asli selalu tersedia di jalur utama (residual stream). Saat backward pass, penjumlahan ini memberi gradient jalur langsung dari loss ke layer pertama, sehingga model dengan puluhan sampai ratusan layer tetap bisa di-train. Susunan ini disebut pre-LN: LayerNorm dipasang di dalam cabang, sehingga jalur utama tidak pernah dinormalisasi. Paper Transformer asli memakai post-LN; GPT-2 dan model sesudahnya memakai pre-LN karena training-nya lebih stabil (Literatur: Xiong dkk., 2020).

**Eksperimen.** 24 Block berweight acak ditumpuk dan dijalankan pada satu chunk, sekali tanpa residual dan sekali dengan residual. Setelah Block 1, 6, 12, dan 24 diukur dua hal: rata-rata cosine similarity antar token yang berbeda (mendekati 1 berarti semua token sudah menjadi vektor yang sama), dan rata-rata cosine similarity setiap token dengan input-nya sendiri (mendekati 0 berarti output tidak lagi berhubungan dengan token aslinya).

??? example "Kode Langkah 4: kelas Block dan eksperimen tanpa residual"

    ```python
    # ── 1. Block: pre-LayerNorm + residual connection ──
    #   x = x + attn(ln_1(x))   → token mengumpulkan informasi dari token sebelumnya
    #   x = x + mlp(ln_2(x))    → setiap token mengolah informasinya sendiri
    #   "x + ..." = residual: hasil sub-layer DITAMBAHKAN ke x, bukan mengganti x
    class Block(nn.Module):
        def __init__(self, n_embd, n_head, block_size):
            super().__init__()
            self.ln_1 = nn.LayerNorm(n_embd, bias=False)
            self.attn = CausalSelfAttention(n_embd, n_head, block_size)
            self.ln_2 = nn.LayerNorm(n_embd, bias=False)
            self.mlp = MLP(n_embd)

        def forward(self, x, residual=True):
            if residual:
                x = x + self.attn(self.ln_1(x))
                x = x + self.mlp(self.ln_2(x))
            else:                                   # hanya untuk eksperimen di bawah
                x = self.attn(self.ln_1(x))
                x = self.mlp(self.ln_2(x))
            return x

    set_seed(42)
    blk = Block(N_EMBD, N_HEAD, BLOCK_SIZE).to(device)
    print(f"parameter 1 block: {sum(p.numel() for p in blk.parameters()):,}  (≈ 12 × 384²)")

    # ── 2. Eksperimen: kenapa residual perlu? ──
    #   tumpuk 24 block (bobot acak), jalankan 1 potongan, lalu ukur setelah block 1, 6, 12, 24:
    #   antar_token : rata-rata kemiripan (cosine) antara vektor token-token BERBEDA
    #                 1.0 = semua token jadi vektor yang sama → informasi token hilang
    #   ke_input    : kemiripan output setiap token dengan vektor input token itu sendiri
    #                 ≈ 0 = output tidak lagi berhubungan dengan token aslinya
    def test_residual(residual, n_block=24):
        set_seed(42)
        blocks = nn.ModuleList([Block(N_EMBD, N_HEAD, BLOCK_SIZE) for _ in range(n_block)]).to(device)
        h0 = x.detach()[:1]                         # 1 potongan: [1, 256, 384]
        h = h0
        with torch.no_grad():
            for i, b in enumerate(blocks, start=1):
                h = b(h, residual=residual)
                if i in (1, 6, 12, 24):
                    v = F.normalize(h[0], dim=-1)                       # [256, 384], panjang 1
                    cs = v @ v.T                                        # [256, 256] kemiripan semua pasangan
                    antar_token = (cs.sum() - cs.diag().sum()) / (T * (T - 1))
                    ke_input = F.cosine_similarity(h[0], h0[0], dim=-1).mean()
                    print(f"  setelah block {i:2}: antar_token = {antar_token:.3f} | ke_input = {ke_input:+.3f}")

    for r in [False, True]:
        print(f"residual = {r}")
        test_residual(r)
    ```

**Hasil (Terukur).** Parameter satu Block 1.770.240.

| Setelah Block | Tanpa residual: antar token | Tanpa residual: ke input | Dengan residual: antar token | Dengan residual: ke input |
|---|---|---|---|---|
| 1 | 0,672 | +0,010 | 0,010 | +0,990 |
| 6 | 0,958 | 0,000 | 0,028 | +0,940 |
| 12 | 0,998 | +0,004 | 0,053 | +0,887 |
| 24 | 1,000 | −0,006 | 0,115 | +0,795 |

**Cara membaca hasil:**

- Tanpa residual, setelah satu Block saja output sudah tidak berhubungan dengan input (+0,010). Setelah 24 Block, semua 256 token menjadi vektor yang sama (1,000), dan model tidak mungkin menebak token berikutnya. Attention menghitung rata-rata berbobot, dan rata-rata yang dirata-rata berulang kali makin lama makin seragam.
- Dengan residual, setelah 24 Block setiap token masih berbeda (0,115) dan masih membawa informasi aslinya (0,795).
- 1.770.240 = 589.824 (attention) + 1.179.648 (MLP) + 768 (2 LayerNorm × 384) (Rumus). Rumus cepat 12 × d² per Block berlaku untuk GPT pada umumnya dan berguna untuk memperkirakan ukuran model.

### Kelas `GPT` dan loss sebelum training

**Konsep.** Semua komponen disusun dalam kelas `GPT`, dengan ukuran disimpan di `GPTConfig` (`vocab_size=4001`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `pos="learned"`). Field `pos` dipakai di Modul 2B untuk mengganti metode posisi. Bagian baru:

- `ln_f`, LayerNorm setelah Block terakhir, dan `lm_head`, `nn.Linear` 384 → 4.001 yang menghasilkan logits.
- **Weight tying:** `lm_head` memakai matriks yang sama dengan embedding token (Literatur: Press dan Wolf, 2017).
- **Inisialisasi:** semua weight awal acak dengan std 0,02, seperti GPT-2. `nn.Linear` terakhir di attention dan MLP diperkecil lagi dengan faktor 1/√(2 × 6), karena ada 12 cabang yang menambahkan hasilnya ke residual stream.

**Cross-entropy loss** untuk satu soal adalah −ln(peluang yang diberikan model ke jawaban benar):

| Peluang ke jawaban benar | Loss (Rumus) |
|---|---|
| 1,0 (yakin dan benar) | 0 |
| 0,5 | 0,69 |
| 1/4.001 (menebak rata) | 8,29 |
| 0,0001 (yakin tetapi salah) | 9,21 |

Dengan weight awal kecil, logits mendekati 0 dan tebakan awal hampir rata. Loss awal seharusnya mendekati ln(4.001). Kalau jauh lebih besar, misalnya 15, inisialisasinya terlalu besar dan model "yakin tetapi salah".

??? example "Kode Langkah 4: GPTConfig, kelas GPT, dan jumlah parameter"

    ```python
    from dataclasses import dataclass

    # ── 1. Konfigurasi model: semua ukuran di satu tempat ──
    #   pos : cara memberi informasi posisi. Sekarang hanya "learned";
    #         di Bagian B kita tambahkan "sinusoidal", "rope", "alibi" tanpa mengubah bagian lain
    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "learned"

    # ── 2. GPT: embedding → 6 block → LayerNorm akhir → lm_head ──
    #   wte     : embedding token [4001, 384]          (Cell 8)
    #   wpe     : embedding posisi [256, 384]          (Cell 9)
    #   h       : 6 Block                              (Cell 16)
    #   ln_f    : LayerNorm terakhir
    #   lm_head : Linear 384 → 4001, skor untuk setiap kandidat token berikutnya
    #             weight-nya DIBAGI dengan wte (weight tying), lihat penjelasan
    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            if cfg.pos == "learned":
                self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
            self.h = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.block_size) for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight          # weight tying

            # inisialisasi: semua weight ~ N(0, 0.02); c_proj diperkecil 1/√(2 × n_layer)
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            B, T = idx.shape                                        # [32, 256]
            x = self.wte(idx)                                       # [32, 256, 384]
            if self.cfg.pos == "learned":
                x = x + self.wpe(torch.arange(T, device=idx.device))
            for block in self.h:
                x = block(x)                                        # [32, 256, 384]
            x = self.ln_f(x)
            logits = self.lm_head(x)                                # [32, 256, 4001]
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    # ── 3. Buat model, hitung parameter per bagian ──
    set_seed(42)
    cfg = GPTConfig()
    model = GPT(cfg).to(device)
    count_params = lambda m: sum(p.numel() for p in m.parameters())
    print(cfg)
    print(f"\nwte (= lm_head) : {count_params(model.wte):>11,}")
    print(f"wpe             : {count_params(model.wpe):>11,}")
    print(f"6 block         : {count_params(model.h):>11,}   ({count_params(model.h[0]):,} per block)")
    print(f"ln_f            : {count_params(model.ln_f):>11,}")
    print(f"TOTAL           : {count_params(model):>11,}")
    print("\nlm_head.weight adalah wte.weight yang sama?", model.lm_head.weight is model.wte.weight)
    ```

??? example "Kode Langkah 4: forward pertama dan loss sebelum training"

    ```python
    # ── 1. Forward pertama: model belum dilatih ──
    #   logits : [32, 256, 4001], skor mentah untuk 4.001 kandidat di setiap posisi
    #   loss   : cross-entropy rata-rata dari 8.192 soal tebak-token
    with torch.no_grad():
        logits, loss = model(xb, yb)
    print("logits:", tuple(logits.shape), f"= {logits.numel() * 4 / 2**20:.0f} MB (fp32)")
    print(f"loss awal       : {loss.item():.3f}")
    print(f"ln(VOCAB_SIZE)  : {math.log(VOCAB_SIZE):.3f}   ← loss kalau menebak rata (1/4001 per token)")

    # ── 2. Cross-entropy = −ln(peluang yang diberikan ke jawaban benar) ──
    #   ambil soal pertama: potongan 0, posisi 0. Jawaban benar = yb[0, 0]
    #   probs   : [4001], softmax dari logits → peluang setiap token, jumlahnya 1
    #   p_benar : peluang yang diberikan model ke token jawaban
    probs = F.softmax(logits[0, 0], dim=-1)
    jawaban = yb[0, 0].item()
    p_benar = probs[jawaban].item()
    print(f"\nsoal 1: konteks {decode([xb[0, 0].item()])!r} → jawaban {decode([jawaban])!r}")
    print(f"  peluang ke jawaban : {p_benar:.6f}  (1/4001 = {1 / VOCAB_SIZE:.6f})")
    print(f"  −ln(peluang)       : {-math.log(p_benar):.3f}")

    # ── 3. Tebakan model sekarang: 5 token dengan peluang terbesar ──
    top = probs.topk(5)
    print("  5 tebakan teratas  :", [(decode([i]), round(p, 5)) for i, p in zip(top.indices.tolist(), top.values.tolist())])
    ```

**Hasil (Terukur).**

| Bagian | Parameter |
|---|---|
| `wte`, embedding token (dipakai juga sebagai `lm_head`) | 1.536.384 |
| `wpe`, embedding posisi | 98.304 |
| 6 Block × 1.770.240 | 10.621.440 |
| `ln_f` | 384 |
| Total | 12.256.512 |

Loss awal pada satu batch 8,334, sedangkan ln(4.001) = 8,294. Tensor `logits` berbentuk `(32, 256, 4001)` dan memakai 125 MB (fp32).

**Cara membaca hasil:**

- Tanpa weight tying, model punya 1.536.384 parameter lebih banyak. 87% parameter ada di Block (10.621.440 / 12.256.512; Rumus). Kalau kamus kita sebesar kamus Qwen (sekitar 151 ribu token; Literatur), embedding saja menjadi 151.000 × 384 ≈ 58 juta parameter (Rumus).
- Loss 8,334 dekat dengan 8,294, jadi inisialisasinya benar: model belum tahu apa-apa dan menebak hampir rata.
- 125 MB = 32 × 256 × 4.001 angka × 4 byte = 131.104.768 byte (Rumus), lebih besar dari activation satu layer mana pun. Ukuran logits sebanding dengan B × T × V, jadi kamus besar juga mahal di memori setiap step.

### Satu step training: fp32 dibanding bf16

**Konsep.** Satu step training adalah forward pass, backward pass, lalu update weight. Dengan bf16 autocast (mixed precision), weight tetap disimpan di fp32, tetapi perkalian matriks dihitung di bf16 yang bisa memakai Tensor Core ([Modul 0](modul0.md)). Operasi yang sensitif terhadap rounding, seperti softmax, LayerNorm, dan cross-entropy, tetap di fp32. Jumlah FLOP satu step diperkirakan dengan rumus 6 × N × D, dengan N jumlah parameter dan D jumlah token (Literatur: Kaplan dkk., 2020). Rumus ini tidak menghitung perkalian di dalam attention.

**Eksperimen.** Forward dan backward untuk satu batch 8.192 token diukur dengan `bench`, sekali di fp32 dan sekali dengan bf16 autocast.

??? example "Kode Langkah 4: satu step training, fp32 dibanding bf16"

    ```python
    # ── Satu langkah training (forward + backward): waktu dan memori ──
    #   fp32 vs bf16 autocast (Modul 0 langkah 3): bf16 dipakai untuk perkalian matriks,
    #   weight tetap disimpan fp32
    #   tok/s : token yang diproses per detik = 8.192 / waktu
    def make_train_step(dtype):
        def f():
            with torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                _, l = model(xb, yb)
            l.backward()
            model.zero_grad(set_to_none=True)
        return f

    hasil = {}
    for nama, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        t = bench(make_train_step(dt))
        hasil[nama] = t
        print(f"{nama}: {t * 1000:6.1f} ms/langkah | {BATCH_SIZE * BLOCK_SIZE / t:9,.0f} tok/s"
              f" | memori tambahan puncak {peak_mb() - awal:5.0f} MB")
    print(f"\nbf16 {hasil['fp32'] / hasil['bf16']:.1f}× lebih cepat")

    # perkiraan: 6 × parameter × token (Modul 0) → TFLOPS yang benar-benar tercapai
    n_param = sum(p.numel() for p in model.parameters())
    flop = 6 * n_param * BATCH_SIZE * BLOCK_SIZE
    print(f"≈ {flop / hasil['bf16'] / 1e12:.1f} TFLOPS tercapai (bf16), tanpa menghitung attention")
    ```

**Hasil (Terukur).**

| Format | Waktu per step | Token per detik | Peak memory tambahan |
|---|---|---|---|
| fp32 | 244,1 ms | 33.565 | 1.690 MB |
| bf16 | 81,1 ms | 101.019 | 1.077 MB |

**Cara membaca hasil:**

- bf16 3,0 kali lebih cepat (244,1 / 81,1; Rumus) dan memakai 613 MB lebih sedikit, karena activation yang disimpan untuk backward pass berukuran 2 byte per angka, bukan 4. Mulai Langkah 5, training selalu memakai bf16.
- TFLOPS yang tercapai: 6 × 12.256.512 × 8.192 = 6,02 × 10¹¹ FLOP per step, dibagi 0,0811 detik = 7,4 TFLOPS (Rumus). Itu sekitar 35% dari speed matmul bf16 terukur di Modul 0 (21,2 TFLOPS). Sisanya habis untuk operasi yang bukan perkalian matriks besar: softmax, LayerNorm, GELU, cross-entropy, dan banyak pemanggilan kernel kecil. MFU resmi dihitung terhadap speed maksimum teoretis GPU, jadi 35% di sini adalah versi kasar. Laporan PaLM (2022) menyebut MFU 46% untuk training model besar di GPU pusat data (Literatur).
- Peak memory tambahan sekitar 1,1 GB dari 6 GB memori GPU, jadi batch masih bisa diperbesar kalau dibutuhkan.

## Langkah 5: training, evaluasi, dan generate

**Konsep.** Model sudah lengkap, tetapi masih menebak rata. Training mengulang step yang sama ribuan kali: ambil batch, hitung loss, hitung gradient, lalu geser setiap weight sedikit ke arah yang menurunkan loss. Setting berikut dipakai sama persis untuk semua metode posisi di Modul 2B:

| Setting | Nilai | Keterangan |
|---|---|---|
| batch | 32 × 256 = 8.192 token | Langkah 2 |
| jumlah step | 3.000 | 3.000 × 8.192 = 24.576.000 token, sekitar 0,29 epoch (Rumus) |
| learning rate | 1e-3 turun ke 1e-4, warmup 200 step | warmup lalu cosine decay |
| optimizer | AdamW, `betas = (0.9, 0.95)`, weight decay 0,1 | weight decay hanya untuk matriks |
| gradient clipping | 1,0 | |
| presisi | bf16 autocast | Langkah 4 |
| seed | 42 | |

### Learning rate schedule dan AdamW

**Konsep.** Learning rate menentukan seberapa jauh weight digeser per step. Kalau terlalu besar, loss naik turun atau menjadi `nan`; kalau terlalu kecil, 3.000 step tidak cukup.

| Fase | Step | Learning rate | Alasan |
|---|---|---|---|
| warmup | 0–199 | naik lurus dari 5e-6 ke 1e-3 | weight masih acak dan gradient besar (`grad_norm` 4,79 di step 0), dan AdamW belum punya perkiraan skala gradient yang baik |
| cosine decay | 200–2.999 | turun mengikuti curve cosinus ke 1e-4 | di awal update besar supaya cepat mendekati weight yang baik; di akhir update kecil supaya tidak melompati titik terbaik |

Learning rate maksimum 1e-3 sama dengan config Shakespeare di nanoGPT; model besar memakai nilai lebih kecil, misalnya 3e-4 untuk LLaMA 7B (Literatur: Touvron dkk., 2023).

AdamW menyimpan dua catatan untuk setiap parameter: `m`, rata-rata gradient beberapa step terakhir (momentum), dan `v`, rata-rata kuadrat gradient, supaya setiap parameter melangkah sesuai skala gradient-nya sendiri. `betas = (0.9, 0.95)` berarti `m` kira-kira mengingat 10 step terakhir dan `v` kira-kira 20 step (Rumus, perkiraan kasar). Nilai 0,95 dipakai di GPT-3, LLaMA, dan nanoGPT (Literatur). Weight decay 0,1 hanya diterapkan ke matriks. `gamma` LayerNorm tidak di-decay, karena nilai 1 berarti "tidak mengubah apa pun" dan menariknya ke 0 justru mematikan output LayerNorm.

??? example "Kode Langkah 5: membersihkan memori dan learning rate schedule"

    ```python
    # ── 1. Bersihkan tensor demo dari langkah 3–4 supaya VRAM lega untuk training ──
    #   globals().pop(nama, None): hapus variabel kalau ada, abaikan kalau tidak ada
    for nama in ["e", "x", "x6", "x_ubah", "x_skala", "x_norm", "qkv", "Q", "K", "V", "Qh", "Kh", "Vh",
                 "skor_h", "att_h", "y_h", "y_t", "y_gabung", "out_attn", "y_manual", "y_flash",
                 "logits", "probs", "attn", "mlp", "blk", "c_attn", "c_proj", "model"]:
        globals().pop(nama, None)
    import gc; gc.collect(); torch.cuda.empty_cache()
    print(f"VRAM terpakai tensor sekarang: {mem_mb():.0f} MB")

    # ── 2. Learning rate schedule: warmup linear lalu cosine turun ──
    #   LR_MAX     : learning rate tertinggi
    #   LR_MIN     : learning rate di akhir = LR_MAX / 10
    #   WARMUP     : jumlah langkah awal untuk naik dari ±0 ke LR_MAX
    #   MAX_STEPS  : total langkah training
    LR_MAX, LR_MIN = 1e-3, 1e-4
    WARMUP, MAX_STEPS = 200, 3000

    def get_lr(step):
        if step < WARMUP:                                      # 1) naik linear
            return LR_MAX * (step + 1) / WARMUP
        rasio = (step - WARMUP) / (MAX_STEPS - WARMUP)         # 0 → 1
        coeff = 0.5 * (1 + math.cos(math.pi * rasio))          # 1 → 0 mengikuti kurva cosine
        return LR_MIN + coeff * (LR_MAX - LR_MIN)              # 2) turun halus ke LR_MIN

    for s in [0, 100, 199, 200, 1000, 1600, 2500, 2999]:
        print(f"step {s:5}: lr = {get_lr(s):.2e}")

    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 2.5))
    plt.plot([get_lr(s) for s in range(MAX_STEPS)])
    plt.xlabel("step"); plt.ylabel("learning rate"); plt.title("warmup + cosine"); plt.grid(alpha=0.3)
    plt.show()
    ```

??? example "Kode Langkah 5: optimizer AdamW dengan dua kelompok parameter"

    ```python
    # ── Optimizer AdamW dengan 2 kelompok parameter ──
    #   decay    : weight berdimensi ≥ 2 (matriks Linear, embedding) → dikenai weight decay
    #   no_decay : parameter 1 dimensi (gamma LayerNorm) → tanpa weight decay
    #   betas    : (0.9, 0.95) → seberapa panjang "ingatan" Adam untuk gradien dan kuadratnya
    #   fused    : kernel CUDA gabungan, lebih cepat
    def make_optimizer(model, lr=LR_MAX, weight_decay=0.1):
        params = [p for p in model.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        grup = [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(grup, lr=lr, betas=(0.9, 0.95), fused=True), decay, no_decay

    set_seed(42)
    model = GPT(GPTConfig()).to(device)
    opt, decay, no_decay = make_optimizer(model)
    print(f"decay   : {len(decay):2} tensor, {sum(p.numel() for p in decay):>11,} parameter")
    print(f"no_decay: {len(no_decay):2} tensor, {sum(p.numel() for p in no_decay):>11,} parameter")

    # ── Memori untuk training (Modul 0): weight + gradien + 2 state Adam, semuanya fp32 ──
    #   4 byte × 4 salinan = 16 byte per parameter
    n_param = sum(p.numel() for p in model.parameters())
    print(f"\nweight+grad+Adam: {n_param:,} × 16 byte = {n_param * 16 / 2**20:.0f} MB")
    ```

**Hasil (Terukur).** Learning rate di step 1.000 adalah 8,31e-4. Kelompok `decay` berisi 26 tensor dengan 12.251.520 parameter, kelompok `no_decay` berisi 13 tensor dengan 4.992 parameter, dan memori weight, gradient, dan dua catatan AdamW adalah 187 MB.

**Cara membaca hasil:**

- Contoh hitungan step 1.000 (Rumus): rasio = (1.000 − 200) / (3.000 − 200) = 0,286; cos(π × 0,286) = 0,623; koefisien = 0,5 × (1 + 0,623) = 0,812; learning rate = 1e-4 + 0,812 × 9e-4 = 8,31e-4. Sama dengan hasil terukur.
- 26 tensor decay = 6 Block × 4 `nn.Linear` + `wte` + `wpe`. 13 tensor no_decay = 6 Block × 2 LayerNorm + `ln_f`, dan 13 × 384 = 4.992 (Rumus).
- 187 MB = 12.256.512 × 16 byte (weight, gradient, `m`, `v`, masing-masing 4 byte fp32; Rumus). Untuk model 1 miliar parameter, bagian ini saja menjadi sekitar 15 GB (Rumus), lebih dari memori GPU laptop ini.

### Evaluasi: val loss, bits per byte, dan tiga pembanding

**Konsep.** Fungsi `evaluate(model)` menghitung loss rata-rata di data validation. Chunk validation selalu sama dan berurutan, tidak acak, supaya angka antar model bisa dibandingkan langsung. Data validation dibagi menjadi 3.407 chunk 256 token; dalam batch 32, itu 106 batch penuh, sehingga 3.392 chunk dihitung (Rumus).

Loss per token bergantung pada tokenizer. Tokenizer dengan token lebih panjang membuat setiap tebakan lebih sulit, tetapi jumlah tebakannya lebih sedikit. **Bits per byte** membagi dengan jumlah byte teks asli, sehingga model dengan tokenizer berbeda, bahkan program kompresi file, dinilai dengan satuan yang sama:

$$\text{bpb} = \frac{\text{loss} / \ln 2}{\text{byte per token}}$$

Byte per token data validation adalah 2.891.446 byte / 872.246 token = 3,315 (Rumus). Pembandingnya model yang belum di-train, model unigram (frekuensi token di data train, tanpa konteks), serta gzip dan xz, dua program kompresi file biasa. Model bahasa yang baik juga kompresor yang baik: token yang mudah ditebak bisa disimpan dengan sedikit bit.

**Eksperimen.** `train_model(GPTConfig(pos="learned"), "learned")` menjalankan 3.000 step, mencetak train loss setiap 100 step dan val loss dari 20 batch setiap 250 step, lalu menghitung val loss dengan seluruh data validation di akhir. Weight disimpan ke `ckpt/modul2_learned.pt` dan hasilnya dicatat ke `results/modul2.csv`.

??? example "Kode Langkah 5: evaluate, unigram, gzip, dan xz"

    ```python
    # ── Evaluasi: val loss dan bits-per-byte (bpb) ──
    #   Selalu memakai potongan val yang SAMA dan berurutan (tidak acak), supaya angka antar
    #   checkpoint dan antar model bisa dibandingkan langsung.
    #   n_batch=None → seluruh data val (106 batch × 8.192 token)
    #   bpb = (loss / ln 2) / byte_per_token
    #     loss / ln 2     : loss dalam bit per token (ln → log2)
    #     byte_per_token  : 2.891.446 byte / 872.246 token = 3,31 (dari meta.json)
    BYTE_PER_TOKEN_VAL = meta["n_byte_val"] / meta["n_token_val"]

    @torch.no_grad()
    def evaluate(model, n_batch=None, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        model.eval()
        n_potong = (len(val_data) - 1) // block_size           # 3.407 potongan tanpa tumpang tindih
        total_batch = n_potong // batch_size
        if n_batch is not None:
            total_batch = min(n_batch, total_batch)
        jumlah_loss = 0.0
        for b in range(total_batch):
            mulai = torch.arange(b * batch_size, (b + 1) * batch_size) * block_size
            xv = torch.stack([torch.from_numpy(val_data[i:i + block_size].astype(np.int64)) for i in mulai]).to(device)
            yv = torch.stack([torch.from_numpy(val_data[i + 1:i + 1 + block_size].astype(np.int64)) for i in mulai]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xv, yv)
            jumlah_loss += loss.item()
        model.train()
        val_loss = jumlah_loss / total_batch
        bpb = val_loss / math.log(2) / BYTE_PER_TOKEN_VAL
        return val_loss, bpb

    t0 = time.perf_counter()
    vl, bpb = evaluate(model)
    print(f"model belum dilatih : val_loss = {vl:.3f} | bpb = {bpb:.3f} | {time.perf_counter() - t0:.1f} detik (seluruh val)")

    # ── Pembanding: model "frekuensi saja" (unigram) ──
    #   tebak setiap token hanya dari seberapa sering ia muncul di train, tanpa melihat konteks
    #   p[i] = jumlah token i di train / total. loss = rata-rata −ln p[token val]
    hitung_tok = np.bincount(train_data, minlength=VOCAB_SIZE).astype(np.float64) + 1   # +1 supaya tidak ada p = 0
    p_unigram = hitung_tok / hitung_tok.sum()
    loss_unigram = -np.log(p_unigram[val_data[1:]]).mean()
    print(f"unigram (frekuensi) : val_loss = {loss_unigram:.3f} | bpb = {loss_unigram / math.log(2) / BYTE_PER_TOKEN_VAL:.3f}")

    # ── Pembanding: kompresor file biasa pada teks val yang sama ──
    #   bpb kompresor = ukuran file terkompresi (bit) / ukuran teks asli (byte)
    #   teks_val : teks val asli (bytes), dibangun ulang dari token, tanpa <|eot|>
    import gzip, lzma
    teks_val = b"".join(vocab[i] for i in val_data.tolist() if i != EOT)
    print(f"\nteks val: {len(teks_val):,} byte (sama dengan meta n_byte_val = {meta['n_byte_val']:,})")
    for nama_k, kompres in [("gzip -9", lambda d: gzip.compress(d, 9)), ("xz -9", lambda d: lzma.compress(d, preset=9))]:
        print(f"{nama_k:7}: bpb = {len(kompres(teks_val)) * 8 / len(teks_val):.3f}")
    ```

??? example "Kode Langkah 5: fungsi train_model"

    ```python
    # ── Training loop, ditulis sebagai fungsi supaya bisa dipakai ulang di Bagian B ──
    #   cfg        : GPTConfig, misal GPTConfig(pos="rope") nanti
    #   nama       : label untuk log CSV dan file checkpoint
    #   eval_every : setiap berapa langkah val loss diukur (pakai 20 batch val supaya cepat)
    #   riwayat    : dict berisi list step, train_loss, val_loss → untuk grafik
    def train_model(cfg, nama, max_steps=MAX_STEPS, eval_every=250, log_every=100, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt, _, _ = make_optimizer(model)
        riwayat = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
        torch.cuda.reset_peak_memory_stats()
        t_mulai = time.perf_counter()

        for step in range(max_steps):
            # 1) atur learning rate untuk langkah ini
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr

            # 2) ambil batch, forward dalam bf16
            xb, yb = get_batch("train")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb)

            # 3) backward → gradien; clip supaya satu batch aneh tidak merusak model
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # 4) update weight
            opt.step()

            # 5) catat
            if step % log_every == 0 or step == max_steps - 1:
                riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                dt = time.perf_counter() - t_mulai
                print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f} | {dt:5.0f} s")
            if (step > 0 and step % eval_every == 0) or step == max_steps - 1:
                vl, _ = evaluate(model, n_batch=20)
                riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
                print(f"           val_loss {vl:.3f}")

        durasi = time.perf_counter() - t_mulai
        tok_per_s = max_steps * BATCH_SIZE * BLOCK_SIZE / durasi
        vl, bpb = evaluate(model)                                  # eval akhir: seluruh val
        hasil = {"nama": nama, "pos": cfg.pos, "steps": max_steps, "val_loss": round(vl, 4),
                 "bpb": round(bpb, 4), "tok_per_s": round(tok_per_s), "peak_mb": round(peak_mb()),
                 "menit": round(durasi / 60, 1), "seed": seed}
        print(f"\nSELESAI {nama}: val_loss {vl:.3f} | bpb {bpb:.3f} | {tok_per_s:,.0f} tok/s"
              f" | puncak {peak_mb():.0f} MB | {durasi / 60:.1f} menit")
        return model, riwayat, hasil
    ```

??? example "Kode Langkah 5: menjalankan training, menyimpan checkpoint, dan grafik loss"

    ```python
    # ── Jalankan training: model learned-position, 3.000 langkah (±4–5 menit) ──
    #   del model lama dulu supaya tidak ada 2 model di VRAM
    globals().pop("model", None); globals().pop("opt", None); torch.cuda.empty_cache()
    model, riwayat, hasil = train_model(GPTConfig(pos="learned"), nama="learned")
    log_result(hasil)

    # ── Simpan checkpoint untuk langkah 9 (uji konteks panjang) ──
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()}, "ckpt/modul2_learned.pt")
    print("tersimpan: ckpt/modul2_learned.pt")

    # ── Grafik loss ──
    plt.figure(figsize=(7, 3.5))
    plt.plot(riwayat["step"], riwayat["train_loss"], label="train (1 batch)", alpha=0.6)
    plt.plot(riwayat["val_step"], riwayat["val_loss"], "o-", label="val (20 batch)")
    plt.axhline(loss_unigram, color="gray", ls="--", label=f"unigram {loss_unigram:.2f}")
    plt.xlabel("step"); plt.ylabel("loss"); plt.ylim(2, 9); plt.legend(); plt.grid(alpha=0.3)
    plt.title("learned position, 12,3 juta parameter")
    plt.show()
    ```

**Hasil (Terukur).**

| Step | Train loss (1 batch) | Val loss (20 batch) | Learning rate | `grad_norm` | Waktu |
|---|---|---|---|---|---|
| 0 | 8,353 | | 5,0e-6 | 4,79 | 0 detik |
| 200 | 5,087 | 4,826 | 1,0e-3 | 0,78 | 16 detik |
| 500 | 4,365 | 4,341 | 9,7e-4 | 0,74 | 37 detik |
| 1.000 | 3,674 | 3,832 | 8,3e-4 | 0,75 | 73 detik |
| 1.500 | 3,493 | 3,421 | 6,0e-4 | 0,81 | 108 detik |
| 2.000 | 3,252 | 3,209 | 3,5e-4 | 0,83 | 144 detik |
| 2.500 | 2,933 | 3,089 | 1,7e-4 | 0,80 | 179 detik |
| 2.999 | 2,979 | 3,030 | 1,0e-4 | 0,81 | 215 detik |

Evaluasi akhir dengan seluruh data validation: val loss 2,993, bpb 1,303, 114.247 token per detik, peak memory 1.313 MB, durasi 3,6 menit.

![Bits per byte: model belum di-train, unigram, gzip, xz, dan GPT kita](../assets/charts/modul2_bpb.svg)

| Model atau kompresor | Val loss | bpb |
|---|---|---|
| model belum di-train | 8,345 | 3,632 |
| unigram | 6,901 | 3,003 |
| gzip -9 | | 2,673 |
| xz -9 | | 2,031 |
| GPT kita, 3.000 step | 2,993 | 1,303 |

**Cara membaca hasil:**

- Hitungan bpb (Rumus): 2,993 / 0,693 = 4,32 bit per token, dibagi 3,315 byte per token = 1,303 bit per byte. Teks asli memakai 8 bit per byte; model kita hanya butuh 1,3 bit, 36% lebih sedikit dari xz ((2,031 − 1,303) / 2,031; Rumus).
- Loss 2,993 berarti e^−2,993 ≈ 0,050 (Rumus). Secara rata-rata geometrik, model memberi peluang sekitar 5% ke jawaban benar, kira-kira setara memilih acak dari 20 kandidat, padahal kamus berisi 4.001 token.
- Unigram (bpb 3,003) masih kalah dari gzip, karena gzip memanfaatkan pengulangan kata dan frasa, sedangkan unigram tidak melihat konteks.
- `grad_norm` turun dari 4,79 ke sekitar 0,8 dan tetap stabil, tanda training sehat.
- Train loss bergerigi (antara 2,67 dan 3,13 di 500 step terakhir) karena setiap angka berasal dari 1 batch. Train loss dan val loss hampir sama, jadi tidak ada overfitting; model baru melihat 0,29 epoch.
- Val loss masih turun di akhir (3,051 di step 2.750 menjadi 3,030 di step 2.999), jadi training lebih lama akan memberi model yang lebih baik. Untuk perbandingan di Modul 2B, ini tidak masalah selama semua metode mendapat 3.000 step yang sama.
- Angka ini dari satu seed. Training ulang dengan seed lain bisa memberi val loss yang sedikit berbeda, jadi selisih di bawah sekitar 0,02 antar model di modul berikutnya dianggap seri.

### Generate dan embedding setelah training

**Konsep.** Generate mengulang tiga hal: tebak peluang token berikutnya, pilih satu token, tempelkan ke teks. Fungsi `generate` hanya memakai logits posisi terakhir, memotong konteks ke 256 token terakhir (batas `wpe`), membagi logits dengan temperature 0,8 supaya pilihan lebih yakin, hanya membolehkan 50 token teratas (top-k), lalu memilih secara acak sesuai peluang (sampling). Greedy decoding, yang selalu memilih token tertinggi, membuat model kecil cenderung mengulang frasa yang sama. Generate berhenti setelah 60 token baru atau saat model memilih `<|eot|>`.

Untuk embedding, model tidak pernah diberi tahu bahwa Januari dan Februari mirip; model hanya di-train menebak token berikutnya. Kalau kemiripan itu muncul, model menemukannya sendiri karena kedua kata muncul di konteks yang mirip, misalnya "pada tanggal 5 ___ 2010".

??? example "Kode Langkah 5: fungsi generate"

    ```python
    # ── Generate: model menulis teks sendiri, satu token demi satu token ──
    #   idx         : [1, T] id token konteks awal (prompt)
    #   setiap langkah:
    #     1) potong konteks ke 256 token terakhir (batas wpe)
    #     2) forward → ambil logits posisi TERAKHIR saja → [4001]
    #     3) bagi dengan temperature, simpan hanya top_k skor tertinggi
    #     4) sampling 1 token sesuai peluang, tempel ke idx
    #     5) berhenti kalau token = <|eot|>
    @torch.no_grad()
    def generate(model, prompt, max_new_tokens=60, temperature=0.8, top_k=50, seed=0):
        model.eval()
        g = torch.Generator(device=device).manual_seed(seed)
        idx = torch.tensor([encode(prompt)], device=device)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.cfg.block_size:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float() / temperature              # [1, 4001]
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")                    # selain top_k → peluang 0
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=g)                 # [1, 1]
            idx = torch.cat([idx, nxt], dim=1)
            if nxt.item() == EOT:
                break
        model.train()
        return decode(idx[0].tolist())

    for prompt in ["Pembangkit listrik tenaga uap", "Jakarta adalah", "Pada tahun 1945,"]:
        print("─" * 70)
        print(generate(model, prompt))
    ```

??? example "Kode Langkah 5: embedding setelah training"

    ```python
    # ── 1. Embedding setelah training: apakah kata yang mirip jadi berdekatan? ──
    #   sama dengan Cell 8, tetapi memakai model.wte (sudah dilatih)
    def similarity_trained(a, b):
        ia, ib = encode(a), encode(b)
        assert len(ia) == 1 and len(ib) == 1
        return F.cosine_similarity(model.wte.weight[ia[0]], model.wte.weight[ib[0]], dim=0).item()

    print("                              sebelum   sesudah")
    sebelum = {(" Januari", " Februari"): +0.036, (" kota", " desa"): -0.064, (" film", " kumbang"): -0.028}
    for (a, b), s in sebelum.items():
        print(f"similarity({a!r:11}, {b!r:11}) : {s:+.3f}    {similarity_trained(a, b):+.3f}")

    # ── 2. Tetangga terdekat: 5 token yang vektornya paling mirip ──
    #   W : [4001, 384] embedding, dinormalisasi panjang 1 → W @ W[i] = cosine ke semua token
    W = F.normalize(model.wte.weight.detach(), dim=-1)
    for kata in [" Januari", " kota", " sungai", " 1945"]:
        ids = encode(kata)
        if len(ids) != 1:
            print(f"\n{kata!r} bukan 1 token, dilewati"); continue
        cs = W @ W[ids[0]]
        top = cs.topk(6).indices.tolist()[1:]            # [0] adalah token itu sendiri
        print(f"\ntetangga {kata!r}:", [decode([i]) for i in top])
    ```

**Hasil (Terukur).** Dua dari tiga prompt, tanpa disunting:

```text
Pembangkit listrik tenaga uap, sehingga tidak dapat digunakan untuk menjaga sistem pemedahan pergerakan pembangkit yang diperluas.

Pembangkit listrik tenaga uap harus memiliki rasa listrik yang dapat dioperasikan di industri dan listrik, berfungsi
```

```text
Pada tahun 1945, ketika ia tidak pernah menjalankan tugas sebagai pilot pada Agustus 1941.

Referensi 

Kemudian pada tahun 1943
Tokoh dari Bandung
Politikus Indonesia
Anggota DPR RI 2019-2024
Anggota DPR RI 2019-2024
<|eot|>
```

| Pasangan | Sebelum training | Sesudah training |
|---|---|---|
| `' Januari'`, `' Februari'` | +0,036 | +0,854 |
| `' kota'`, `' desa'` | −0,064 | +0,456 |
| `' film'`, `' kumbang'` | −0,028 | +0,078 |

| Kata | 5 tetangga terdekat |
|---|---|
| `' Januari'` | `' Februari'`, `' Maret'`, `' Desember'`, `' Agustus'`, `' November'` |
| `' kota'` | `' Kota'`, `' kawasan'`, `' sungai'`, `' desa'`, `' provinsi'` |
| `' sungai'` | `' Sungai'`, `'egunungan'`, `'gai'`, `' gunung'`, `' pantai'` |
| `' 1945'` | `' 1943'`, `' 1949'`, `' 194'`, `' 1975'`, `' 1992'` |

**Cara membaca hasil:**

- Ejaan dan tata bahasa hampir selalu benar, dan model meniru struktur artikel Wikipedia: bagian Referensi, daftar kategori di akhir ("Tokoh dari Bandung", "Politikus Indonesia"), lalu `<|eot|>`. Topik juga bertahan dalam satu kalimat: prompt pembangkit listrik dilanjutkan dengan "pembangkit", "listrik", "industri".
- Makna dan fakta belum dipelajari. "Rasa listrik" benar secara bentuk tetapi tidak masuk akal, tahun-tahunnya saling bertentangan, dan baris kategori terulang. Pola ini umum pada model kecil yang di-train singkat: bentuk bahasa dikuasai lebih dulu, makna dan fakta membutuhkan model dan data yang jauh lebih besar.
- Kemiripan Januari dan Februari naik dari 0,036 ke 0,854, dan kelima tetangga `' Januari'` adalah nama bulan. Film dan kumbang tetap mendekati 0 (0,078) karena memang tidak berhubungan. Tetangga `'gai'` dan `'egunungan'` adalah sisa cara BPE memecah "sungai" dan "pegunungan".
- Teks hasil generate bergantung pada seed sampling dan pada operasi GPU yang tidak sepenuhnya deterministik, jadi training ulang bisa memberi teks lain.

## Ringkasan

1. Korpus 221.874 artikel menjadi 84.984.943 token train dan 872.246 token validation, sekitar 3,3 byte per token, disimpan sebagai `uint16` (Terukur).
2. Satu batch 32 × 256 berisi 8.192 soal tebak-token sekaligus, karena target adalah input yang digeser satu token (Rumus).
3. Pembagi √64 menjaga softmax tetap tersebar: weight terbesar rata-rata 0,04, dibanding 0,75 tanpa pembagi (Terukur). Jalur flash 1,7 kali lebih cepat dan hemat 96 MB dibanding attention manual (Terukur).
4. Tanpa residual connection, 24 Block membuat semua token menjadi vektor yang sama (cosine similarity 1,000); dengan residual, token tetap berbeda (0,115) (Terukur).
5. GPT 6 layer, 6 head, d = 384 berisi 12.256.512 parameter, dengan sekitar 12 × d² per Block (Terukur dan Rumus). Loss awal 8,334, dekat ln(4.001) = 8,294 (Terukur).
6. bf16 autocast 3,0 kali lebih cepat dari fp32 (81,1 ms dibanding 244,1 ms per step) dan mencapai sekitar 7,4 TFLOPS (Terukur dan Rumus).
7. Training 3.000 step dalam 3,6 menit memberi val loss 2,993 dan bpb 1,303, lebih baik dari unigram (3,003), gzip (2,673), dan xz (2,031) (Terukur).
8. Model menulis bahasa Indonesia dengan bentuk yang benar tetapi isi yang belum bermakna, dan embedding kata yang mirip menjadi berdekatan (Januari dan Februari 0,854) hanya dari tugas menebak token berikutnya (Terukur).

Model learned ini (val loss 2,993) menjadi patokan [Modul 2B](modul2b.md), yang menguji sinusoidal, RoPE, dan ALiBi dengan setting yang sama, termasuk pada teks lebih panjang dari 256 token.

## Latihan

1. File `.bin` memakai `uint16`. Kenapa tipe ini cukup untuk kamus kita, tetapi tidak cukup untuk kamus sekitar 151 ribu token seperti milik Qwen?
2. Kalau `y` sama dengan `x` (lupa digeser), apa yang dipelajari model dan bagaimana loss-nya?
3. Kalau `BLOCK_SIZE` dinaikkan dari 256 ke 1.024, berapa MB matriks skor `[32, 6, T, T]` fp32 untuk attention manual?
4. Berapa parameter model kalau `n_layer = 12` dan `n_embd = 768` (ukuran GPT-2 small), dengan kamus kita (4.001 token) dan context length 256? Pakai rumus 12 × d² per Block.
5. Model lain dengan tokenizer berbeda mendapat val loss 3,40 pada teks validation yang sama. Apakah model itu pasti lebih buruk dari model kita (val loss 2,993)?

<details>
<summary>Jawaban</summary>

1. `uint16` menyimpan bilangan 0–65.535, dan id terbesar kita 4.000. Kamus 151 ribu token punya id sampai sekitar 151.000, lebih dari 65.535, sehingga butuh `uint32` (4 byte). File menjadi dua kali lebih besar.
2. Model hanya belajar menyalin input ke output. Tugas ini sangat mudah, jadi loss turun mendekati 0 dengan cepat, tetapi model tidak bisa menghasilkan teks. Loss yang terlalu bagus justru harus dicurigai. Karena itu pergeseran diperiksa di Langkah 2.
3. 32 × 6 × 1.024 × 1.024 × 4 byte = 805.306.368 byte = 768 MB per matriks, 16 kali dari 48 MB untuk T = 256. Jalur manual menyimpan dua matriks (skor dan hasil softmax), jadi sekitar 1,5 GB untuk satu layer saja. Dengan 6 layer dan backward pass, memori GPU 6 GB tidak cukup, sehingga jalur flash diperlukan.
4. Block: 12 × 12 × 768² = 84.934.656. Embedding token: 4.001 × 768 = 3.072.768. Embedding posisi: 256 × 768 = 196.608. Total sekitar 88,2 juta. GPT-2 small punya 124 juta parameter; sebagian besar selisihnya dari kamus GPT-2 yang berisi 50.257 token (50.257 × 768 ≈ 38,6 juta).
5. Belum tentu. Loss per token bergantung pada tokenizer, jadi yang dibutuhkan adalah byte per token model itu pada teks yang sama, untuk menghitung bpb-nya. Kalau 2,7 byte per token, bpb = 3,40 / 0,693 / 2,7 = 1,82, lebih buruk dari model kita (1,303). Kalau 4,0 byte per token, bpb = 1,23, lebih baik.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 2 (data teks, pasangan input dan target, embedding token dan posisi), Bab 3 (attention, causal mask, multi-head), Bab 4 (LayerNorm, GELU, shortcut atau residual connection, kelas GPT), Bab 5 (pretraining, loss, temperature, top-k), Lampiran D (warmup, cosine decay, gradient clipping) | urutannya hampir sama dengan modul ini, kodenya PyTorch, dan setiap bentuk tensor dijelaskan |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, *Looking Inside Large Language Models* | banyak ilustrasi alur forward pass, pemilihan token, dan attention; cocok dibaca sebelum Langkah 3 |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, gratis di [udlbook.github.io](https://udlbook.github.io/udlbook/) | Bab 5 (loss function, termasuk cross-entropy), Bab 6 (SGD, momentum, Adam), Bab 11 (residual networks), Bab 12 (transformers) | penjelasan matematika yang runtut dengan gambar, berguna untuk memahami alasan di balik residual connection dan normalisasi |
| Daniel Jurafsky dan James H. Martin, *Speech and Language Processing*, edisi ke-3 (draf), gratis di [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | bab tentang n-gram language model dan bab tentang Transformer dan large language model | menjelaskan asal model unigram dan evaluasi model bahasa dengan loss |
| Jay Alammar, *The Illustrated Transformer* dan *The Illustrated GPT-2*, [jalammar.github.io](https://jalammar.github.io/) | seluruh tulisan | visualisasi query, key, value, multi-head, dan alur GPT-2 |
| Andrej Karpathy, video *Let's build GPT: from scratch, in code, spelled out* (2023) dan repositori [nanoGPT](https://github.com/karpathy/nanoGPT) | seluruh video; file `model.py`, `train.py`, `config/train_shakespeare_char.py` | membangun GPT yang sangat mirip dengan modul ini, baris demi baris |
| Andrej Karpathy, video *Let's reproduce GPT-2 (124M)* (2024) | bagian weight tying, inisialisasi, bf16, flash attention, AdamW, learning rate schedule | menjelaskan setting training di Langkah 4 dan 5 untuk model yang lebih besar |
| Vaswani dkk., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | arsitektur Transformer dan scaled dot-product attention | sumber scaled dot-product attention, MLP 4 kali lebar, dan post-LN |
| Radford dkk., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019 | arsitektur dan inisialisasi | sumber learned position, pre-LN, init 0,02, dan token `<|endoftext|>` |
| Press dan Wolf, *Using the Output Embedding to Improve Language Models*, 2017, [arXiv:1608.05859](https://arxiv.org/abs/1608.05859) | seluruh paper | sumber weight tying |
| Xiong dkk., *On Layer Normalization in the Transformer Architecture*, 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | perbandingan pre-LN dan post-LN | alasan pre-LN lebih stabil |
| Geva dkk., *Transformer Feed-Forward Layers Are Key-Value Memories*, 2021, [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) | seluruh paper | pengetahuan yang tersimpan di MLP |
| Loshchilov dan Hutter, *Decoupled Weight Decay Regularization*, 2019, [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | seluruh paper | sumber AdamW |
| Kaplan dkk., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | bagian perhitungan compute | sumber rumus 6 × N × D |
| Hoffmann dkk., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | hasil utama | sumber aturan sekitar 20 token per parameter |

## Unduh

- [Notebook Modul 2A (.ipynb)](../downloads/modul2a.ipynb), tanpa output.
- Prasyarat: `Dataset/idwiki_part1.parquet` dari [prepare_data.py](../downloads/prepare_data.py) (221.874 artikel), dan `tokenizer/bpe_idwiki_4000.json` hasil [Modul 1](modul1.md).
- Paket: `torch` (dengan CUDA), `numpy`, `pandas`, `pyarrow`, `regex`, `matplotlib`. Modul `gzip` dan `lzma` sudah bawaan Python.
- Hardware: GPU NVIDIA dengan dukungan bf16; peak memory training 1.313 MB (Terukur). Saat encode korpus, RAM terpakai sekitar 3 GB untuk sementara (Perkiraan). File data butuh sekitar 170 MB ruang disk.
- Waktu di RTX 4050 Laptop: encode korpus 68 detik dan training 3,6 menit (Terukur); sel lain selesai dalam hitungan detik.
- Jalankan sel dari atas ke bawah. Kalau kernel di-restart setelah file `data/*.bin` tersimpan, encode tidak perlu diulang: jalankan sel alat ukur dan tokenizer, lalu lanjut dari Langkah 2.
- Notebook menyimpan `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`, `results/modul2.csv`, dan checkpoint `ckpt/modul2_learned.pt`. Semuanya dipakai [Modul 2B](modul2b.md).
- Paragraf "Perbandingan dengan nanoGPT" di notebook merujuk ke file di repositori [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
