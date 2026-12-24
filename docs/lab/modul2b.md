# Modul 2B · Positional encoding

## Tujuan & posisi

Attention sendiri tidak tahu urutan. Tanpa informasi posisi, "anjing menggigit orang" dan "orang menggigit anjing" terlihat sama bagi model. Di [Modul 2A](modul2a.md) kita memakai cara paling sederhana: tabel posisi yang dipelajari (*learned*), dengan hasil val loss 2,993.

Di modul ini kita mencoba tiga cara lain dengan setting yang sama persis: model 12,3 juta parameter, data yang sama, 3.000 langkah, seed 42. Yang berubah hanya `GPTConfig(pos=...)`.

Pertanyaan yang dijawab:

1. Di panjang konteks yang sama (256 token), adakah metode yang jelas lebih baik?
2. Model dilatih dengan 256 token, lalu diberi 512 atau 1.024 token. Metode mana yang tetap bekerja?
3. Kalau tidak rusak, apakah model benar-benar **memakai** konteks yang jauh?

## Teori

### 1. Empat cara memberi tahu posisi

| Metode | Di mana posisi masuk | Dipelajari? | Dipakai di |
|---|---|---|---|
| **learned** | ditambahkan ke embedding token, sekali di awal | ya, tabel `[256, 384]` | GPT-2, BERT |
| **sinusoidal** | ditambahkan ke embedding token, sekali di awal | tidak, rumus sin/cos | Transformer asli (2017) |
| **RoPE** | **memutar** q dan k di setiap layer | tidak, rumus rotasi | Llama, Qwen, Mistral, DeepSeek, hampir semua LLM modern |
| **ALiBi** | **mengurangi** skor attention sesuai jarak, di setiap layer | tidak, slope tetap | BLOOM, MPT |

```mermaid
flowchart LR
  E[embedding token] --> X["x"]
  P1[learned / sinusoidal<br/>ditambahkan ke x] -.-> X
  X --> Q[q, k, v]
  P2[RoPE<br/>memutar q dan k] -.-> Q
  Q --> S["skor = q·k / √d"]
  P3[ALiBi<br/>skor − slope × jarak] -.-> S
  S --> SM[softmax] --> O[output attention]
```

Learned dan sinusoidal disebut **absolut**: tiap posisi punya vektor sendiri. RoPE dan ALiBi disebut **relatif**: yang sampai ke skor attention hanya **jarak** antar token.

### 2. Sinusoidal: jarum jam dengan kecepatan berbeda

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

Tiap pasangan dimensi adalah "jarum jam" yang berputar dengan kecepatan berbeda. Dimensi 0 berulang setiap 6,3 token, dimensi 382 setiap 59.888,9 token (Rumus). Jarum cepat membedakan posisi yang berdekatan, jarum lambat membedakan posisi yang berjauhan.

Sifat penting yang terukur di lab: `pe[p] · pe[p+5]` = 142,116 untuk p = 0, 50, 200, maupun 1.000. Hasil kali dua vektor posisi hanya bergantung pada jarak, bukan letak. Kemiripan posisi 0 dengan posisi k turun perlahan: 0,973 (k = 1), 0,740 (k = 5), 0,512 (k = 50), 0,277 (k = 500).

!!! warning "Jebakan umum: skala"
    Embedding token GPT-2 diinisialisasi kecil (std 0,02), sedangkan sinusoidal bernilai −1 sampai 1 (std 0,638), ±32 kali lebih besar. Kalau dijumlahkan begitu saja, isi vektor input hampir seluruhnya posisi. Di lab, versi rumus asli macet di val loss 6,918 setelah 600 langkah, sama dengan model unigram (6,901) yang tidak memakai konteks sama sekali. Dikalikan 0,031 supaya skalanya sama, val loss-nya 4,054 di langkah yang sama. Tidak ada error yang muncul; satu-satunya tanda adalah kurva loss.

### 3. RoPE: putar q dan k, yang tersisa hanya jarak

Learned dan sinusoidal menambahkan posisi ke `x` sekali di awal. Setelah dikalikan Wq dan Wk, isi dan posisi bercampur di semua suku skor, dan informasi posisi harus "bertahan" melewati semua layer.

RoPE tidak menambahkan apa pun ke `x`. Di **setiap** layer, tepat sebelum skor dihitung, q di posisi m diputar sebesar m × θ dan k di posisi n diputar sebesar n × θ. Dot product dua vektor yang diputar hanya bergantung pada selisih sudutnya:

$$\text{skor}(m, n) = (R_{m\theta}\, q) \cdot (R_{n\theta}\, k) = q \cdot R_{(n-m)\theta}\, k$$

Bukti numerik dari lab (Terukur):

| q di posisi | k di posisi | Jarak | Skor RoPE |
|---|---|---|---|
| 5 | 3 | 2 | +1,3035 |
| 10 | 8 | 2 | +1,3035 |
| 100 | 98 | 2 | +1,3035 |
| 7 | 3 | 4 | −2,8484 |

Di 64 dimensi, dengan jarak 2 di letak 5, 50, 200, dan 1.000, skor RoPE tetap −4,9559. Kalau posisi ditambahkan seperti sinusoidal, skornya berubah-ubah antara 29,5 dan 40,2 walaupun jaraknya sama.

Detail penting:

- Vektor 64 dimensi dibagi menjadi 32 pasangan, masing-masing berputar dengan kecepatan berbeda: pasangan 0 satu putaran setiap 6 token, pasangan 31 setiap 47.117 token (Rumus).
- Hanya q dan k yang diputar, v tidak. Posisi menentukan **siapa yang diperhatikan**, bukan **isi yang dibawa**.
- Uji geser: menjalankan model yang sama dengan posisi 0..255 lalu 100..355 menghasilkan logits yang hanya berbeda 2,9 × 10⁻⁶, sedangkan skala logits sendiri 0,39. Menggeser semua posisi tidak mengubah output.
- RoPE tidak menambah parameter: 12.158.208, sama dengan sinusoidal (learned 12.256.512; selisihnya tabel posisi 98.304).

<div class="viz" data-viz="rope"></div>

### 4. ALiBi: makin jauh, makin dihukum

ALiBi tidak memakai vektor posisi dan tidak memutar apa pun. Skor attention langsung dikurangi sebanding jarak:

$$\text{skor}(i, j) = \frac{q_i \cdot k_j}{\sqrt{64}} - m_h \times (i - j)$$

Slope *m<sub>h</sub>* berbeda untuk tiap head dan tidak dipelajari. Tabel berikut untuk 6 head, dihitung dari bias saja dengan skor isi diandaikan 0, untuk token di posisi 255 (Rumus):

| Head | Slope | Penalti 1 tercapai di jarak | Bobot di 10 token terakhir | Jarak rata-rata yang diperhatikan |
|---|---|---|---|---|
| 4 | 0,5 | 2 token | 99,3% | 1,5 |
| 0 | 0,25 | 4 token | 91,8% | 3,5 |
| 5 | 0,125 | 8 token | 71,3% | 7,5 |
| 1 | 0,0625 | 16 token | 46,5% | 15,5 |
| 2 | 0,01562 | 64 token | 14,7% | 58,7 |
| 3 | 0,00391 | 256 token | 6,1% | 106,5 |

Head dengan slope besar hanya melihat beberapa token terakhir. Head dengan slope kecil masih bisa melihat jauh. Bias ke token dekat sudah ada sejak awal, jadi model tidak perlu mempelajarinya.

### 5. YaRN: memperpanjang RoPE tanpa training ulang

RoPE rusak di luar panjang training karena pasangan yang lambat menghasilkan sudut yang belum pernah dilihat. **YaRN** hanya mengubah rumus sudut, tanpa menyentuh weight. Dengan faktor s = 1.024 / 256 = 4:

| Pasangan | Selama 256 token training | Perlakuan YaRN |
|---|---|---|
| cepat (periode pendek) | berputar puluhan kali, semua sudut sudah dilihat | tidak diubah |
| lambat (periode > 256) | belum sempat satu putaran | frekuensi dibagi 4 |
| tengah | | campuran bertahap |

Skor attention juga dikalikan sedikit (×1,2965 untuk s = 4, Rumus) supaya softmax tidak terlalu rata di konteks panjang. Di model sungguhan, YaRN diaktifkan lewat `rope_scaling` di config dan didukung vLLM.

## Hasil lab

**Empat metode di 256 token (Terukur)**

| | learned | sinusoidal | RoPE | ALiBi |
|---|---|---|---|---|
| val loss | 2,993 | 3,000 | 2,903 | **2,895** |
| bpb | 1,303 | 1,306 | 1,264 | **1,260** |
| val loss di langkah 1.000 (20 batch) | 3,832 | 3,724 | 3,587 | **3,470** |
| parameter | 12.256.512 | 12.158.208 | 12.158.208 | 12.158.208 |
| token/detik saat training | 114.247 | 134.002 | 105.562 | 132.025 |
| memori puncak | 1.313 MB | 1.286 MB | 1.491 MB | 1.483 MB |

![Val loss per metode posisi](../assets/charts/modul2_val_loss.svg)

Ada dua kelompok yang jelas. Absolut (learned, sinusoidal) di ±3,00, relatif (RoPE, ALiBi) di ±2,90. Selisih antar kelompok (±0,09) jauh lebih besar dari selisih di dalam kelompok (0,007 dan 0,008). Karena tiap metode hanya dijalankan dengan satu seed, selisih di dalam kelompok dianggap seri.

Kecepatan diukur ulang berdampingan dalam satu sesi, karena angka token/detik di tabel atas dipengaruhi kondisi GPU saat tiap run (Terukur):

| | ms per langkah | token/detik | memori tambahan puncak |
|---|---|---|---|
| RoPE | 73,0 | 112.221 | 1.178 MB |
| ALiBi | 57,5 | 142.524 | 1.071 MB |

Dugaan awalnya, ALiBi lebih lambat karena tidak bisa memakai kernel flash dengan mask causal bawaan. Hasil ukur membantahnya: di ukuran ini ALiBi justru lebih cepat, sedangkan rotasi RoPE dalam float32 di 6 layer memakan waktu nyata. Tidak punya parameter belum tentu tanpa biaya.

**Diberi konteks lebih panjang dari saat training (Terukur)**

Learned tidak bisa diuji di atas 256: tabel posisinya hanya 256 baris, dan di GPU mengambil baris ke-256 mematikan kernel.

| | T = 256 | T = 512 | T = 1.024 | posisi ≥ 256 di T = 1.024 |
|---|---|---|---|---|
| sinusoidal | 3,000 | 3,828 | 4,458 | 4,955 |
| RoPE | 2,903 | 3,300 | 3,926 | 4,277 |
| ALiBi | 2,895 | **2,828** | **2,790** | **2,766** |

![Val loss saat dievaluasi lebih panjang dari panjang training](../assets/charts/modul2_panjang.svg)

Loss rata-rata per rentang posisi di T = 1.024 (Terukur):

| Rentang posisi | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1.023 |
|---|---|---|---|---|---|---|
| sinusoidal | 3,584 | 2,877 | 4,274 | 4,802 | 5,059 | 5,135 |
| RoPE | 3,534 | 2,779 | 2,934 | 3,924 | 4,478 | 4,677 |
| ALiBi | 3,509 | 2,773 | 2,774 | 2,727 | 2,788 | 2,770 |

Sinusoidal langsung rusak setelah posisi 256. RoPE masih bertahan ±64 token, lalu rusak cepat. ALiBi datar sampai posisi 1.023.

!!! warning "Jebakan umum: val loss turun belum tentu model lebih baik"
    Val loss ALiBi turun dari 2,895 (T = 256) ke 2,790 (T = 1.024), terlihat seperti konteks panjang membantu. Penyebab sebenarnya: token di awal potongan selalu sulit ditebak karena konteksnya sedikit. Porsi posisi 0–15 adalah 6,2% di T = 256 tapi hanya 1,6% di T = 1.024. Kalau posisi 0–15 dibuang, loss-nya hampir sama: 2,852 vs 2,821.

**Apakah konteks panjang dipakai? (Terukur)**

Bandingkan token di posisi 192–255 pada potongan 256 dengan token di posisi 768–1.023 pada potongan 1.024. Kalau model memakai konteks tambahan, kelompok kedua harus lebih rendah.

| | posisi 192–255 (T = 256) | posisi 768–1.023 (T = 1.024) | selisih |
|---|---|---|---|
| sinusoidal | 2,871 | 5,135 | +2,264 |
| RoPE | 2,771 | 4,677 | +1,906 |
| ALiBi | 2,763 | 2,770 | +0,007 |

ALiBi tidak rusak, tapi juga tidak terbantu. Ia stabil karena praktis mengabaikan token yang jauh: di jarak 500, hanya head 3 yang masih punya sisa bobot berarti (0,14 dibanding token terdekat, Rumus).

**RoPE + YaRN, checkpoint yang sama, tanpa training ulang (Terukur)**

| | T = 256 | T = 1.024 | posisi ≥ 256 | posisi 768–1.023 |
|---|---|---|---|---|
| RoPE polos | **2,903** | 3,926 | 4,277 | 4,677 |
| RoPE + YaRN (s = 4) | 2,959 | 2,866 | 2,844 | 2,845 |
| ALiBi | 2,895 | 2,790 | 2,766 | 2,770 |

YaRN memperbaiki posisi ≥ 256 dari 4,277 ke 2,844 tanpa mengubah satu weight pun. Harganya, di T = 256 val loss naik sedikit (2,903 → 2,959), karena sudut pasangan lambat jadi berbeda dari saat training.

**Copy test: bisakah model mengambil informasi sejauh D token? (Terukur)**

Urutan uji: 100 token teks, lalu teks pengisi yang tidak berhubungan, lalu 100 token yang sama diulang. Jarak antara salinan dan aslinya adalah D. Model yang bisa "melihat kembali" sejauh D akan menebak salinan dengan loss jauh di bawah loss teks aslinya.

| | loss teks asli | loss salinan, D = 150 | D = 500 | D = 900 |
|---|---|---|---|---|
| learned | 3,089 | 1,982 | – | – |
| sinusoidal | 3,076 | 2,055 | 5,218 | 5,282 |
| RoPE polos | 2,957 | 1,869 | 4,137 | 4,819 |
| **RoPE + YaRN** | 3,017 | **1,788** | **2,211** | **2,651** |
| ALiBi | 2,953 | 1,799 | 2,694 | 2,955 |

![Copy test: loss salinan vs jarak D](../assets/charts/modul2_copy.svg)

Di D = 150 (masih di dalam 256) semua model bisa menyalin. Di D = 900, loss salinan ALiBi (2,955) sama dengan loss teks aslinya (2,953): ALiBi sama sekali tidak bisa mengambil informasi sejauh itu, walaupun val loss-nya stabil. Hanya RoPE + YaRN yang masih bisa menyalin di D = 500 dan D = 900.

## Kesimpulan

1. **Relatif lebih baik dari absolut** di panjang training: RoPE dan ALiBi ±0,09 val loss lebih rendah (bpb 1,26 vs 1,30) dan belajar lebih cepat. RoPE vs ALiBi seri (satu seed).
2. **Posisi tidak perlu dipelajari.** Rumus sinusoidal sama baiknya dengan tabel learned, asalkan skalanya cocok dengan embedding token.
3. **Tanpa teknik tambahan, tidak ada metode yang memakai konteks lebih panjang dari saat training.** ALiBi tidak rusak karena mengabaikan token jauh. Val loss saja tidak bisa membedakan "stabil" dari "mampu membaca jauh"; perlu tes eksplisit seperti copy test.
4. **Untuk model yang dibangun sendiri, RoPE paling masuk akal:** standar Llama dan Qwen, didukung vLLM dan FlashAttention, dan kelemahannya di luar panjang training sudah ada solusinya (base RoPE lebih besar, training lanjutan dengan dokumen panjang, atau YaRN). [Modul 3](modul3.md) dan modul sesudahnya memakai RoPE.
5. **Tidak punya parameter belum tentu tanpa biaya.** Di implementasi lab, RoPE paling lambat karena rotasi float32 di tiap layer. Selalu ukur, jangan menebak.

Batasan: satu seed per metode, model kecil (12,3 juta parameter, ±0,3 epoch), panjang training 256 token (model sungguhan 2.048–8.192), dan hanya data Wikipedia.

## Unduh

- [Notebook Modul 2B (.ipynb)](../downloads/modul2b.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 2A](modul2a.md) dulu. Notebook ini memakai `data/*.bin`, `tokenizer/bpe_idwiki_4000.json`, dan `ckpt/modul2_learned.pt` dari sana.
- Paket: `torch` (dengan CUDA), `numpy`, `pandas`, `regex`, `matplotlib`. Tiga training penuh, masing-masing ±3–4 menit di GPU laptop 6 GB.
- Notebook menyimpan `ckpt/modul2_rope.pt`, yang dipakai Modul 3.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
