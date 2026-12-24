# Modul 3 · Attention

## Tujuan & posisi

[Modul 2B](modul2b.md) memilih RoPE (val loss 2,903). Modul ini membedah attention itu sendiri, dengan model dan setting training yang sama.

Pertanyaan yang dijawab:

1. Seberapa mahal attention saat konteks makin panjang, dan bagaimana FlashAttention serta KV cache mengatasinya?
2. GQA dan MQA (dipakai Llama 3, Qwen3, Mistral) menghemat KV cache berapa banyak, dan kualitasnya turun berapa?
3. Apakah sliding window dan QK-norm layak dipakai?

Ada dua jenis perubahan, dan keduanya perlu dibedakan:

| | Pertanyaan | Di modul ini | Efek ke kualitas |
|---|---|---|---|
| **implementasi** | *bagaimana* attention dihitung | manual vs FlashAttention, KV cache | nol: hasilnya sama persis |
| **mekanisme** | *apa* yang dihitung | MHA/GQA/MQA, sliding window, QK-norm | bisa berubah, harus diukur |

## Teori

### 1. Kenapa konteks panjang mahal

Setiap token memeriksa semua token sebelumnya, jadi T token menghasilkan T × T skor. Kalau dihitung manual, semua skor itu disimpan di VRAM sebagai tensor `[B, h, T, T]`. Untuk batch 8 dan 6 head dalam bf16 (Rumus):

| T | Satu tensor skor, satu layer | Dibanding T = 256 |
|---|---|---|
| 256 | 6 MB | ×1 |
| 1.024 | 96 MB | ×16 |
| 4.096 | 1.536 MB | ×256 |
| 8.192 | 6.144 MB | ×1.024 |

Konteks 32 kali lebih panjang berarti memori 1.024 kali lebih besar. Di T = 8.192, satu tensor skor di satu layer saja sudah melebihi VRAM GPU laptop 6 GB.

### 2. Hambatannya sering di lalu lintas memori, bukan hitungan

GPU punya dua jenis memori: **HBM/VRAM** (besar tapi relatif lambat) dan **SRAM** di dalam chip (kecil tapi sangat cepat). Ukuran pentingnya adalah *arithmetic intensity*: berapa operasi yang dikerjakan per byte yang diambil dari VRAM.

Contoh dengan GPU lab ini: matmul bf16 terukur 21,2 TFLOPS di [Modul 0](modul0.md), dan bandwidth VRAM RTX 4050 Laptop menurut spesifikasi 192 GB/s. Supaya Tensor Core tidak menganggur, tiap byte harus dipakai untuk ±110 operasi (Perkiraan). Saat generate 1 token dengan batch 1, tiap weight bf16 (2 byte) hanya dipakai untuk 2 operasi, yaitu 1 operasi per byte. GPU lebih banyak menunggu data daripada menghitung.

| Fase | Sifat | Yang mempercepat |
|---|---|---|
| training dan prefill (memproses prompt) | banyak token sekaligus, compute-bound | kernel matmul cepat, bf16 |
| decode (membuat token satu per satu) | memory-bound | kurangi data yang dibaca: KV cache kecil (GQA), batch lebih besar |

### 3. FlashAttention: tidak pernah membuat tabel T × T

Softmax butuh max dan jumlah satu baris penuh, itu sebabnya cara manual membuat tabel T × T. FlashAttention memakai tiga trik:

1. **Tiling**: k dan v diproses per blok kecil (misalnya 64 token) yang muat di SRAM.
2. **Online softmax**: cukup simpan tiga nilai sambil jalan, yaitu max sejauh ini (m), jumlah e<sup>skor − m</sup> (l), dan jumlah terbobot v (acc). Kalau muncul skor yang lebih besar, hasil lama dikalikan faktor koreksi e<sup>m lama − m baru</sup>.
3. **Recompute**: saat backward, skor dihitung ulang dari q dan k, bukan disimpan. Menghitung ulang lebih murah daripada membaca dan menulis tabel T × T ke VRAM.

Hasilnya sama persis dengan attention biasa; FlashAttention hanya mengubah *cara* menghitung. Blok yang seluruhnya berada di masa depan (causal) dilewati, jadi kerjanya juga ±setengah.

| | FlashAttention 1 (2022) | FlashAttention 2 (2023) | FlashAttention 3 (2024) |
|---|---|---|---|
| loop luar | blok key/value | blok query, lebih mudah diparalelkan | blok query, plus transfer data asinkron |
| GPU | umum | umum, termasuk RTX seri 40 | khusus Hopper (H100/H200), plus FP8 |
| dipakai di | | PyTorch SDPA, vLLM | vLLM dan training di Hopper |

<div class="viz" data-viz="flash"></div>

### 4. KV cache: jangan hitung ulang token lama

Tanpa cache, setiap token baru membuat model memproses ulang seluruh teks. Padahal k dan v token lama tidak berubah, karena token lama tidak melihat token baru (causal). Jadi k dan v tiap layer disimpan, dan token baru cukup menghitung q, k, v miliknya sendiri.

```text
tanpa cache:  [t0 ... t199] → forward 200 token → t200
              [t0 ... t200] → forward 201 token → t201
pakai cache:  [t199] + cache k,v 0..198 → forward 1 token → t200
              [t200] + cache k,v 0..199 → forward 1 token → t201
```

Ukuran cache per token = 2 (k dan v) × layer × kv_head × head_dim × 2 byte (bf16) (Rumus). Di serving, cache inilah yang menentukan berapa user muat sekaligus, bukan weight model. vLLM mengelolanya per blok (PagedAttention) supaya tidak ada memori yang terbuang.

<div class="viz" data-viz="kvcache"></div>

### 5. MHA, GQA, MQA: berbagi k dan v

```text
MHA   (6 kv head): q0 q1 q2 q3 q4 q5 → k0 k1 k2 k3 k4 k5   (tiap head q punya k/v sendiri)
GQA-2 (2 kv head): q0 q1 q2 | q3 q4 q5 → k0 | k1          (3 head q berbagi 1 k/v)
MQA   (1 kv head): q0 q1 q2 q3 q4 q5 → k0                 (semua berbagi 1 k/v)
```

KV cache mengecil sebanding jumlah head q per kv head. Qwen3-4B memakai 32 head q dan 8 kv head, jadi cache-nya 4 kali lebih kecil daripada MHA.

<div class="viz" data-viz="gqa"></div>

### 6. Sliding window dan QK-norm

**Sliding window**: tiap token hanya melihat W token terakhir. Lewat tumpukan layer, informasi tetap bisa merambat lebih jauh (6 layer × W). KV cache berhenti tumbuh setelah W token. Varian *hybrid* memakai window di sebagian layer dan attention penuh di sisanya, seperti Gemma 3 dan gpt-oss.

**QK-norm**: q dan k tiap head dinormalisasi dengan RMSNorm sebelum skor dihitung, sehingga panjangnya selalu ±√64 = 8 (dikali gamma yang dipelajari). Skor attention tidak bisa membesar tanpa batas, dan softmax tidak jatuh ke satu token saja. Biayanya hanya 6 layer × 2 × 64 = 768 parameter (Rumus). Dipakai OLMo 2, Qwen3, dan Gemma 3.

<div class="viz" data-viz="mask" data-mode="window"></div>

## Hasil lab

**1. Biaya attention, forward + backward, batch 8 × 6 head (Terukur)**

| T | manual (ms) | manual (MB) | flash (ms) | flash (MB) |
|---|---|---|---|---|
| 256 | 2,07 | 66 | 0,71 | 22 |
| 512 | 9,23 | 211 | 1,14 | 43 |
| 1.024 | 28,24 | 805 | 1,90 | 84 |
| 2.048 | 112,44 | 3.149 | 6,53 | 169 |
| 4.096 | 4.085,59 | 12.448 | 21,86 | 338 |
| 8.192 | kehabisan memori | | 75,10 | 675 |

![Waktu attention: manual vs flash](../assets/charts/modul3_biaya_ms.svg)

![Memori puncak attention: manual vs flash](../assets/charts/modul3_biaya_mb.svg)

Memori manual naik ±4 kali setiap T digandakan (∝ T²), memori flash naik tepat 2 kali (∝ T). Di T = 2.048, flash 17 kali lebih cepat dan 19 kali lebih hemat memori (Rumus, dari tabel).

!!! warning "Jebakan umum: kehabisan VRAM tidak selalu error"
    Manual di T = 4.096 butuh 12,4 GB di GPU 6 GB, tapi tidak crash. Hasilnya 4,1 detik, 36 kali lebih lambat dari T = 2.048, padahal seharusnya hanya ±4 kali. Penyebab yang paling mungkin: di Windows/WSL2, driver NVIDIA meminjam RAM sistem lewat PCIe (*sysmem fallback*) saat VRAM penuh. Saat training, gejala ini terlihat sebagai training yang tiba-tiba sangat lambat, bukan error. Di server Linux, melebihi VRAM langsung berarti error kehabisan memori.

Hasil manual dan flash sama sampai batas presisi bf16: selisih maks 1,6 × 10⁻² antara keduanya, 7,7 × 10⁻³ antara flash bf16 dan fp32.

**2. FlashAttention versi mini dalam Python (Terukur)**

| Pengecekan | Hasil |
|---|---|
| selisih dengan attention manual, fp32 | 4,2 × 10⁻⁷ (T = 256), 8,3 × 10⁻⁷ (T = 1.024) |
| selisih yang sama, fp64 | 6,7 × 10⁻¹⁶ |
| tabel skor terbesar yang dibuat | `[64, 64]`, dibanding `[1.024, 1.024]` cara manual (256 kali lebih kecil) |
| blok yang dihitung | 136 dari 256 (53%); sisanya masa depan dan dilewati |
| waktu | 24,94 ms (Python) vs 0,080 ms (FlashAttention asli) |

Selisih turun ratusan juta kali saat presisi dinaikkan dari fp32 ke fp64. Jadi algoritmanya exact, dan sisa selisihnya hanya pembulatan. Versi Python ±300 kali lebih lambat karena tiap blok menjadi panggilan kernel GPU sendiri; versi asli mengerjakan semuanya dalam satu kernel.

**3. KV cache, generate 240 token greedy (Terukur)**

| | Waktu | Token/detik | ms per token, awal → akhir |
|---|---|---|---|
| tanpa cache | 2,49 s | 96,3 | 2,43 → 16,02 |
| pakai cache | 0,82 s | 293,1 | 3,05 → 9,28 |

Dengan cache 3,0 kali lebih cepat, dan 240 token hasilnya sama persis dengan tanpa cache. Waktu per token masih naik sedikit karena cache makin panjang dan disalin ulang setiap token (`torch.cat`). PagedAttention di vLLM menghindari salinan ini.

Ukuran KV cache dalam bf16 (Rumus):

| Model | Layer dengan KV | Head q | KV head | head_dim | Per token | 32.768 token |
|---|---|---|---|---|---|---|
| model lab | 6 | 6 | 6 | 64 | 9 KB | 0,28 GB |
| Qwen3-4B | 36 | 32 | 8 | 128 | 144 KB | 4,50 GB |
| Qwen3-4B seandainya MHA | 36 | 32 | 32 | 128 | 576 KB | 18,00 GB |
| Qwen3.5-4B (hybrid) | 8 | 16 | 4 | 256 | 32 KB | 1,00 GB |

Qwen3-4B di 32 ribu token butuh 4,5 GB cache per user. Delapan user sekaligus berarti 36 GB, jauh lebih besar dari weight model bf16 yang ±8 GB (Rumus). Qwen3.5-4B hanya memakai attention penuh di 8 layer; layer lain memakai linear attention yang cache-nya tidak tumbuh.

**4. MHA vs GQA vs MQA, 3.000 langkah (Terukur, kecuali KV cache per token = Rumus)**

| | KV head | Parameter | val loss | bpb | KV cache per token |
|---|---|---|---|---|---|
| MHA (RoPE, Modul 2B) | 6 | 12.158.208 | 2,9034 | 1,2636 | 9,0 KB |
| GQA-2 | 2 | 10.978.560 | 2,8961 | 1,2604 | 3,0 KB |
| MQA | 1 | 10.683.648 | 2,8944 | 1,2597 | 1,5 KB |

![Val loss: MHA, GQA/MQA, sliding window, dan QK-norm](../assets/charts/modul3_kv.svg)

Selisih −0,007 dan −0,009 lebih kecil dari variasi antar seed (±0,01–0,02), jadi ketiganya **seri**. Yang pasti: KV cache 3–6 kali lebih kecil dan parameter ±10% lebih sedikit, tanpa kehilangan kualitas di skala ini. Di model besar, paper GQA (Ainslie dkk., 2023) melaporkan MQA mulai turun kualitasnya sedangkan GQA hampir menyamai MHA. Karena itu standar sekarang GQA.

**5. Sliding window (Terukur)**

Model RoPE yang dilatih tanpa window, lalu diuji dengan window W:

| W | 8 | 16 | 32 | 64 | 128 | tanpa window |
|---|---|---|---|---|---|---|
| val loss | 3,4648 | 3,2530 | 3,0921 | 2,9770 | 2,9182 | 2,9034 |

Setiap W digandakan, kerugiannya turun kira-kira setengah. Di W = 128 kerugiannya hanya +0,015 (Rumus, dari tabel): hampir semua yang dipakai model untuk menebak ada di 128 token terakhir.

Dilatih dari awal dengan window 64 (3.000 langkah):

| | val loss | Selisih dengan attention penuh |
|---|---|---|
| attention penuh | 2,9034 | |
| window 64 di semua layer | 2,9594 | +0,056 |
| hybrid: 5 layer window 64 + 1 layer penuh | 2,9016 | −0,002 |

Window di semua layer merugikan secara nyata. Cukup satu layer penuh dari enam, kerugiannya hilang. Training dengan window ±7–9% lebih lambat di lab ini karena mask buatan sendiri tidak bisa memakai kernel flash.

KV cache per urutan dalam bf16 (Rumus):

| Konteks | Penuh | Window 64 | Hybrid |
|---|---|---|---|
| model lab, 256 token | 2,25 MB | 0,56 MB | 0,84 MB |
| model lab, 32.768 token | 288 MB | 0,56 MB | 48,5 MB |
| Qwen3-4B, 32.768 token, window 4.096, hybrid 5:1 | 4,5 GB | 0,56 GB | 1,22 GB |

**6. QK-norm: stress test dengan learning rate tinggi, 1.000 langkah (Terukur)**

Learning rate normal di lab ini 0,001. Untuk memancing ketidakstabilan, dinaikkan 10 dan 30 kali:

| Learning rate | QK-norm | val loss akhir | Skor attention maks |
|---|---|---|---|
| 0,01 | tidak | 4,9864 | 5.907,9 |
| 0,01 | ya | **3,7534** | 16,8 |
| 0,03 | tidak | 5,9127 | 44.160,6 |
| 0,03 | ya | **3,7923** | 19,5 |

Patokan model normal (learning rate 0,001, tanpa QK-norm): skor maks per layer 12,3 sampai 39,6. Tanpa QK-norm, skor attention meledak sampai puluhan ribu dan softmax praktis hanya memilih satu token, sehingga model hampir tidak belajar. Dengan QK-norm, skor terkunci di bawah 20 dan training tetap berjalan baik di learning rate 30 kali lipat.

![Stress test learning rate tinggi](../assets/charts/modul3_qknorm.svg)

**7. QK-norm di learning rate normal, 3.000 langkah (Terukur)**

Stress test di atas belum menjawab satu hal: apakah QK-norm menurunkan kualitas saat training berjalan normal? Model yang sama dilatih ulang dengan QK-norm, learning rate 0,001, seed 42:

| | Tanpa QK-norm (Modul 2B) | Dengan QK-norm |
|---|---|---|
| val loss | 2,9034 | **2,8557** (−0,048) |
| bits per byte | 1,2636 | 1,2428 |
| skor attention maks per layer | 12,3 sampai 39,6 | 10,0 sampai 12,4 |
| training token/detik (sesi yang sama, run learning rate tinggi) | ±88.000 | ±79.000 (−10%) |
| peak memory (sesi yang sama, run learning rate tinggi) | 1.394 MB | 1.541 MB (+147 MB) |
| parameter tambahan | | +768 |

Kualitasnya tidak turun; malah lebih baik 0,048, di atas batas noise ±0,02 yang dipakai di lab ini. Karena baru 1 seed, kesimpulan yang aman adalah "tidak lebih buruk, kemungkinan sedikit lebih baik". Untuk menyebutnya lebih baik perlu 2–3 seed tambahan.

Biayanya ±10% speed. Angka training token/detik dibandingkan antar run di sesi yang sama, karena run Modul 2B diukur di hari lain. Penyebabnya, `nn.RMSNorm` dijalankan sebagai kernel terpisah untuk q dan k di tiap layer. Di training besar, operasi ini biasanya digabung (*fused*) dengan operasi lain sehingga biayanya jauh lebih kecil.

<div class="viz" data-viz="qknorm"></div>

## Kesimpulan

1. **FlashAttention dan KV cache adalah implementasi, bukan mekanisme:** hasilnya sama persis, tapi memori attention turun dari ∝ T² ke ∝ T dan generate jadi 3 kali lebih cepat. Keduanya wajib dipakai, dan PyTorch SDPA serta vLLM sudah memakainya secara otomatis.
2. **Di serving, KV cache yang menentukan kapasitas.** Model 4B dengan konteks 32 ribu token butuh cache lebih besar dari weight-nya sendiri begitu melayani beberapa user.
3. **GQA menghemat KV cache 3–6 kali tanpa kehilangan kualitas** di skala lab ini. Literatur menunjukkan hal yang sama untuk GQA di model besar.
4. **Sliding window murni merugikan, hybrid tidak.** Satu layer attention penuh di antara layer window sudah cukup, dan KV cache tetap jauh lebih kecil.
5. **QK-norm mengunci skala skor attention** dengan biaya 768 parameter, dan membuat training tahan learning rate 30 kali lipat. Di learning rate normal kualitasnya tidak turun (2,8557 vs 2,9034, 1 seed), dengan biaya ±10% speed tanpa kernel fused.

## Unduh

- [Notebook Modul 3 (.ipynb)](../downloads/modul3.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 2A](modul2a.md) dan [Modul 2B](modul2b.md) dulu. Notebook ini memakai `data/*.bin`, `tokenizer/bpe_idwiki_4000.json`, dan `ckpt/modul2_rope.pt`.
- Paket: `torch` (dengan CUDA), `numpy`, `pandas`, `regex`, `matplotlib`.
- Tabel ukuran KV cache membaca `config.json` Qwen3-4B dan Qwen3.5-4B dari cache Hugging Face kalau ada; kalau tidak ada, notebook memakai angka resmi yang sudah ditulis di kodenya.
- Langkah 1 sengaja mendorong GPU sampai kehabisan memori. Di Windows/WSL2, langkah ini bisa membuat sistem lambat sementara.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
