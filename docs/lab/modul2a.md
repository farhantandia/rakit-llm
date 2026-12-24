# Modul 2A · GPT mini pertama

## Tujuan & posisi

Di modul ini kita membangun GPT kecil dari nol, lalu melatihnya di Wikipedia Indonesia memakai tokenizer dari [Modul 1](modul1.md). Model ini jadi fondasi semua modul berikutnya. Tiap modul setelah ini hanya menukar satu komponen lewat config, lalu membandingkan hasilnya dengan model ini.

Pertanyaan yang dijawab:

1. Apa saja isi GPT, dan apa tugas tiap bagian?
2. Seberapa bagus model 12 juta parameter setelah dilatih ±3,6 menit di laptop?
3. Kenapa butuh angka *bits per byte*, tidak cukup loss saja?

```mermaid
flowchart LR
  T[teks] --> K[tokenizer<br/>Modul 1] --> E[embedding<br/>token + posisi]
  E --> B["6 × block<br/>(attention + MLP)"] --> L[LayerNorm akhir] --> H[lm_head] --> P[peluang token berikutnya]
  style B fill:#3f51b5,color:#fff
```

Positional encoding (cara model tahu urutan token) dibahas khusus di [Modul 2B](modul2b.md). Di sini kita memakai cara paling sederhana: posisi yang dipelajari (*learned*), seperti GPT-2.

## Teori

### 1. Tugas GPT: tebak token berikutnya

Transformer asli (2017) punya dua bagian: encoder dan decoder. Model bahasa modern hanya memakai salah satunya.

| Jenis | Bagian yang dipakai | Arah attention | Contoh |
|---|---|---|---|
| encoder-only | encoder | dua arah: tiap token melihat kiri dan kanan | BERT |
| encoder-decoder | keduanya | encoder dua arah, decoder satu arah | T5 |
| **decoder-only** | decoder tanpa cross-attention | **satu arah**: tiap token hanya melihat token sebelumnya | seri GPT, Llama, Qwen |

GPT hanya dilatih untuk satu tugas: diberi potongan teks, tebak token berikutnya. Dari 9 token kita mendapat 8 soal sekaligus. Ini contoh dari data lab (Terukur):

| Soal | Konteks yang dilihat | Jawaban |
|---|---|---|
| 1 | `M` | `ag` |
| 2 | `Mag` | `ell` |
| 3 | `Magell` | `an` |
| … | … | … |
| 8 | `Magellan (pesawat` | ` r` |

Input `x` dan target `y` adalah potongan yang sama, digeser satu token. Kedelapan soal dikerjakan dalam satu forward pass, dan itu alasan training GPT efisien. Soal 1 hampir mustahil, soal 8 jauh lebih mudah. Makin panjang konteks, makin mudah tebakannya.

<div class="viz" data-viz="nexttoken"></div>

### 2. Embedding: dari id ke vektor

Id token hanyalah nomor urut kamus. Id 1025 (`Pada`) tidak lebih dekat ke 1026 daripada ke 3. Karena itu tiap id diganti dengan satu baris vektor dari tabel yang dipelajari:

- tabel token `[4.001, 384]` → 4.001 × 384 = 1.536.384 parameter (Rumus);
- tabel posisi `[256, 384]` → 256 × 384 = 98.304 parameter (Rumus).

Vektor token dan vektor posisi dijumlahkan. Tanpa vektor posisi, dua token `\n` berturut-turut punya vektor yang identik, dan model tidak tahu mana yang lebih dulu.

!!! warning "Jebakan umum"
    Tabel posisi learned hanya punya 256 baris. Kalau model diberi potongan 300 token, terjadi error (di GPU: `device-side assert`). Model dengan learned position tidak bisa menerima input lebih panjang dari saat training. Modul 2B menguji cara lain yang tidak punya batas ini.

### 3. Self-attention: tiap token mengambil informasi dari token sebelumnya

Setiap token membuat tiga vektor dari embedding-nya lewat tiga matriks yang dipelajari:

| Vektor | Peran | Analogi perpustakaan |
|---|---|---|
| **q** (query) | apa yang dicari token ini | pertanyaan yang Anda tulis |
| **k** (key) | apa yang ditawarkan token ini | judul di punggung buku |
| **v** (value) | isi yang diberikan kalau dipilih | isi buku |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

1. **Skor**: `q[i] · k[j]` mengukur seberapa cocok pertanyaan token *i* dengan judul token *j*.
2. **Bagi √d<sub>k</sub>**: tanpa pembagi, skor membesar seiring dimensi, softmax jadi terlalu tajam dan gradien mengecil.
3. **Causal mask**: skor ke token masa depan diganti −∞, jadi bobotnya 0.
4. **Softmax per baris**: skor jadi bobot ≥ 0 yang berjumlah 1.
5. **Output**: campuran vektor v sesuai bobot.

Contoh pada 6 token `Pemb angk it ' l' istr ik`, dengan bobot model yang belum dilatih (Terukur):

| bertanya ↓ / dilihat → | Pemb | angk | it | ' l' | istr | ik |
|---|---|---|---|---|---|---|
| Pemb | 1,00 | | | | | |
| angk | 0,80 | 0,20 | | | | |
| it | 0,12 | 0,43 | 0,45 | | | |
| ' l' | 0,20 | 0,35 | 0,23 | 0,22 | | |
| istr | 0,12 | 0,10 | 0,39 | 0,10 | 0,28 | |
| ik | 0,16 | 0,21 | 0,21 | 0,07 | 0,20 | 0,15 |

Segitiga kanan atas kosong karena mask. Baris pertama selalu 1,00: token pertama hanya bisa melihat dirinya sendiri. Contoh hitungan baris `angk`: skor `[0,030, −1,338]` → e<sup>skor</sup> `[1,031, 0,262]`, jumlahnya 1,293 → bobot `[0,80, 0,20]`.

**Multi-head**: perhitungan di atas diulang 6 kali secara paralel, masing-masing dengan q, k, v selebar 64 (6 × 64 = 384). Tiap head bebas mempelajari jenis hubungan sendiri. Hasil keenam head disambung lalu diproyeksikan kembali ke 384. Total parameter attention per block = 4 × 384² = 589.824 (Rumus).

<div class="viz" data-viz="mask"></div>

### 4. MLP, LayerNorm, residual: satu block utuh

```mermaid
flowchart TB
  X0["x (residual stream)"] --> N1[LayerNorm] --> A[attention] --> P1(("+"))
  X0 --> P1
  P1 --> N2[LayerNorm] --> M["MLP 384 → 1536 → 384"] --> P2(("+"))
  P1 --> P2
  P2 --> X1[x ke block berikutnya]
```

| Bagian | Tugas | Parameter per block |
|---|---|---|
| attention | **komunikasi** antar token: memindahkan informasi | 4 × 384² = 589.824 |
| MLP (Linear → GELU → Linear, lebar 4×) | **mengolah** informasi per token, tanpa melihat token lain | 8 × 384² = 1.179.648 |
| LayerNorm | menyeragamkan skala tiap token (rata-rata 0, std 1) | 384 per LayerNorm |
| residual `x + ...` | tiap block hanya **menambahkan** koreksi ke `x` | 0 |

Total per block ≈ 12 × d² (Rumus). Rumus cepat ini berlaku untuk semua GPT dan dipakai untuk memperkirakan ukuran model.

Fungsi residual paling jelas lewat eksperimen. 24 block dengan bobot acak ditumpuk, lalu diukur kemiripan antar token dan kemiripan dengan input (Terukur):

| Setelah block | Tanpa residual: antar token | Tanpa residual: ke input | Dengan residual: antar token | Dengan residual: ke input |
|---|---|---|---|---|
| 1 | 0,672 | 0,010 | 0,010 | 0,990 |
| 6 | 0,958 | 0,000 | 0,028 | 0,940 |
| 24 | **1,000** | −0,006 | 0,115 | **0,795** |

Tanpa residual, setelah 24 block semua token menjadi vektor yang sama (kemiripan 1,000), dan model tidak bisa membedakan satu token dari yang lain. Dengan residual, informasi asli tetap terbawa. Residual juga memberi gradien jalur langsung ke layer awal, sehingga model ratusan layer tetap bisa dilatih.

GPT-2 dan model modern meletakkan LayerNorm **sebelum** attention dan MLP (*pre-norm*), bukan sesudah penjumlahan seperti Transformer asli. Jalur utama `x` tidak pernah dinormalisasi, jadi training lebih stabil.

### 5. Training: loss, learning rate, AdamW

**Loss** = rata-rata −ln(peluang yang diberikan ke jawaban benar). Model yang menebak rata ke 4.001 token mendapat loss ln(4.001) = 8,294 (Rumus). Model kita sebelum dilatih: 8,334 (Terukur), hampir sama, tanda inisialisasinya wajar.

**Learning rate** menentukan seberapa jauh weight digeser tiap langkah:

| Fase | Langkah | Learning rate | Alasan |
|---|---|---|---|
| warmup | 0–199 | naik linear ke 0,001 | weight masih acak, gradien besar; langkah besar bisa merusak model |
| cosine decay | 200–2.999 | turun halus ke 0,0001 | awal melangkah jauh, akhir menyetel halus |

**AdamW** menyimpan dua "ingatan" per parameter: rata-rata gradien (momentum) dan rata-rata kuadratnya (supaya tiap parameter melangkah sesuai skalanya). Setting yang dipakai sama dengan GPT-3 dan nanoGPT: `betas = (0.9, 0.95)`, weight decay 0,1 hanya untuk matriks, gradient clipping 1,0. Biaya memorinya 16 byte per parameter (weight, gradien, dua state Adam, semua fp32).

### 6. Bits per byte: satuan yang adil

Loss per token bergantung pada tokenizer. Token panjang membuat tiap tebakan lebih sulit, tapi jumlah tebakannya lebih sedikit. **Bits per byte (bpb)** membagi dengan jumlah byte teks asli, sehingga model dengan tokenizer berbeda, bahkan kompresor file seperti gzip, bisa dibandingkan:

$$\text{bpb} = \frac{\text{loss} / \ln 2}{\text{byte per token}}$$

Model bahasa adalah kompresor: makin baik ia menebak token berikutnya, makin sedikit bit yang dibutuhkan untuk menyimpan teks.

## Hasil lab

**Data (Terukur)**

| | Artikel | Token | Byte per token |
|---|---|---|---|
| train | 219.656 | 84.984.943 | 3,32 |
| validasi | 2.218 | 872.246 | 3,31 |

Seluruh korpus di-encode sekali (68 detik) dan disimpan sebagai `uint16`, 2 byte per token, sehingga file train hanya 162 MB. Data dibagi per artikel, bukan per token, supaya tidak ada artikel yang separuh di train dan separuh di validasi. Tiap artikel ditutup token khusus `<|eot|>`, jadi ukuran kamus model 4.000 + 1 = 4.001.

**Model (Terukur)**

| Bagian | Parameter |
|---|---|
| embedding token (dipakai juga sebagai `lm_head`) | 1.536.384 |
| embedding posisi | 98.304 |
| 6 block × 1.770.240 | 10.621.440 |
| LayerNorm akhir | 384 |
| **total** | **12.256.512** |

Embedding token dipakai ulang sebagai lapisan output (*weight tying*), sehingga hemat 1,5 juta parameter.

**Eksperimen kecil (Terukur)**

| Eksperimen | Hasil |
|---|---|
| skor attention tanpa / dengan ÷√64 | std skor 8,04 vs 1,01; bobot terbesar rata-rata 0,75 vs 0,04 |
| attention manual vs flash (batch 32 × 256) | 8,14 ms / 156 MB vs 4,70 ms / 60 MB, hasil sama (selisih maks 7,2 × 10⁻⁷) |
| ubah token di posisi 100 | output posisi 0–99 tidak berubah sama sekali: masa depan tidak bocor |
| satu langkah training fp32 vs bf16 | 244,1 ms vs 81,1 ms (3,0× lebih cepat); memori puncak 1.690 MB vs 1.077 MB |

Dengan bf16 model mencapai ±7,4 TFLOPS. Itu ±35% dari kecepatan matmul bf16 di [Modul 0](modul0.md) (21,2 TFLOPS) (Rumus). Sisanya habis di operasi yang bukan perkalian matriks besar: softmax, LayerNorm, GELU, cross-entropy.

**Training: 3.000 langkah × batch 32 × 256 token (Terukur)**

| Langkah | 200 | 500 | 1.000 | 1.500 | 2.000 | 2.500 | 2.999 |
|---|---|---|---|---|---|---|---|
| val loss (20 batch) | 4,826 | 4,341 | 3,832 | 3,421 | 3,209 | 3,089 | 3,030 |

Evaluasi akhir di seluruh data validasi: **val loss 2,993, bpb 1,303**. Kecepatan 114.247 token/detik, memori puncak 1.313 MB, total 3,6 menit. Model baru melihat ±24,6 juta token, ±0,29 epoch (Rumus), jadi belum sempat menghafal: train loss dan val loss masih berdekatan. Val loss juga masih turun di akhir, jadi training lebih lama akan memberi model yang lebih baik.

![Bit per byte: model belum dilatih, unigram, gzip, xz, dan GPT kita](../assets/charts/modul2_bpb.svg)

| Pembanding | val loss | bpb |
|---|---|---|
| belum dilatih | 8,345 | 3,632 |
| unigram (frekuensi token saja, tanpa konteks) | 6,901 | 3,003 |
| gzip -9 | | 2,673 |
| xz -9 | | 2,031 |
| **GPT kita** | **2,993** | **1,303** |

GPT kita ±36% lebih hemat dari xz (Rumus). Loss 2,993 berarti peluang rata-rata ke jawaban benar setara e<sup>−2,993</sup> ≈ 0,05 (Rumus). Dari 4.001 kandidat, model sudah mempersempit pilihan menjadi kira-kira 20 kandidat yang masuk akal di tiap posisi.

**Generate** (temperature 0,8, top-k 50, maksimal 60 token; teks asli tanpa disunting):

```text
Pembangkit listrik tenaga uap, sehingga tidak dapat digunakan untuk menjaga sistem pemedahan pergerakan pembangkit yang diperluas.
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

Ejaan, tata bahasa, dan struktur artikel Wikipedia (bagian Referensi, daftar kategori, `<|eot|>` di akhir) sudah benar. Makna dan fakta belum: tahun saling bertentangan, dan baris kategori terulang. Urutan ini selalu terjadi saat pretraining: bentuk dulu, makna dan fakta belakangan. Makna dan fakta butuh model dan data yang jauh lebih besar.

**Embedding setelah training (Terukur)**

| Pasangan | Kemiripan sebelum | Kemiripan sesudah |
|---|---|---|
| ' Januari' – ' Februari' | +0,036 | **+0,854** |
| ' kota' – ' desa' | −0,064 | +0,456 |
| ' film' – ' kumbang' | −0,028 | +0,078 |

Lima tetangga terdekat `' Januari'` semuanya nama bulan: Februari, Maret, Desember, Agustus, November. Tetangga `' 1945'` adalah tahun lain. Tidak ada yang mengajari model arti kata. Makna muncul sendiri dari tugas menebak token berikutnya.

## Kesimpulan

1. **Isi GPT:** embedding (id → vektor), lalu block yang berulang. Di tiap block, attention memindahkan informasi antar token dan MLP mengolahnya per token. Residual dan LayerNorm menjaga semuanya tetap stabil. Satu block ≈ 12 × d² parameter.
2. **Hasil 12 juta parameter, 3,6 menit:** bpb 1,303, ±36% lebih hemat dari xz. Model menulis bahasa Indonesia dengan bentuk yang benar tapi isi yang belum bermakna.
3. **Kenapa bpb:** loss per token tidak bisa dibandingkan antar tokenizer. bpb bisa, bahkan dengan kompresor file.

Hasil ini (val loss 2,993) jadi patokan untuk Modul 2B, yang menukar cara model mengetahui posisi token.

## Unduh

- [Notebook Modul 2A (.ipynb)](../downloads/modul2a.ipynb), tanpa output.
- Prasyarat: `Dataset/idwiki_part1.parquet` dari [prepare_data.py](../downloads/prepare_data.py), dan `tokenizer/bpe_idwiki_4000.json` hasil Modul 1.
- Paket: `torch` (dengan CUDA), `numpy`, `pandas`, `pyarrow`, `regex`, `matplotlib`. Dijalankan di GPU laptop 6 GB.
- Bagian "Bandingkan dengan nanoGPT" merujuk ke file di folder `nanoGPT/` dan `minGPT/`. Clone [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) dan [karpathy/minGPT](https://github.com/karpathy/minGPT) ke folder yang sama dengan notebook supaya link-nya terbuka.
- Notebook menyimpan `data/*.bin` dan checkpoint `ckpt/modul2_learned.pt`, yang dipakai Modul 2B.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
