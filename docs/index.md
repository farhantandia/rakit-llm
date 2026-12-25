# Rakit LLM

Banyak orang memakai LLM setiap hari, tapi jarang punya kesempatan melihat langsung apa yang sebenarnya terjadi di balik layar. Situs ini dibuat supaya kamu bisa memahami transformer dan sistem LLM modern dengan cara yang santai tapi tuntas: mulai dari intuisi dan ilustrasi interaktif, lalu mengujinya sendiri lewat eksperimen kecil di laptop.

Di bagian Lab, setiap modul punya tiga bagian yang saling menyambung: penjelasan teori, hasil eksperimen yang benar-benar diukur, dan notebook gratis yang bisa langsung kamu jalankan. Bagian Teori melengkapinya dengan ringkasan utuh kuliah Stanford CME295 Lecture 1 sampai Lecture 8.

## Cara kerja LLM dari nol

Kalau ini pertama kalinya kamu mengintip isi kepala sebuah LLM, cukup bayangkan tiga hal sederhana:

- **Token:** komputer tidak bisa membaca huruf secara langsung, jadi teks harus dipotong dulu menjadi kepingan kecil (bisa satu kata, potongan kata, atau tanda baca) lalu diberi nomor ID. Misalnya `"kucing tidur"` bisa dipecah menjadi `["kucing", " tidur"]` dengan ID `[412, 908]`.
- **Vektor (embedding):** nomor ID saja belum punya arti. Supaya model paham bahwa *kucing* lebih dekat ke *anjing* daripada ke *meja*, setiap ID dipetakan ke daftar angka yang bekerja seperti koordinat di peta makna. Kata yang maknanya mirip akan berkumpul di area peta yang berdekatan.
- **Alur utuh dari prompt sampai jawaban:** setiap kali kamu menekan kirim, model menjalankan 5 langkah ini berulang kali:
  1. **Tokenisasi:** kalimatmu dipecah menjadi urutan token dan diubah ke nomor ID.
  2. **Vektor + posisi:** setiap ID diambil koordinat maknanya (*embedding*) lalu diberi penanda urutan kata.
  3. **Blok Transformer:** lapisan *attention* dan *FFN* membaca konteks kalimat, sehingga setiap kata paham hubungannya dengan kata lain.
  4. **Probabilitas:** vektor token terakhir diubah menjadi peluang untuk seluruh kata yang ada di kamus model.
  5. **Pilih 1 token, lalu ulangi:** model memilih 1 kata lanjutan, menempelkannya ke belakang kalimat, lalu mengulang prosesnya dari awal sampai jawaban selesai.

Di dalam Blok Transformer itulah mekanisme paling menarik di situs ini bekerja: setiap token "melirik" token lain di kalimat yang sama untuk mengambil konteks yang paling relevan. Coba klik salah satu token di bawah untuk melihat ke mana perhatiannya mengarah.

<div class="viz" data-viz="attention"></div>

## Untuk siapa situs ini

- Kamu sudah biasa menulis Python dan mengenal dasar machine learning seperti tensor, loss, gradient, dan training loop.
- Belum pernah menyentuh transformer sama sekali? Tidak masalah. Di Modul 2A kita merakit GPT mini benar-benar dari nol.
- Tidak perlu server mahal. Semua hasil lab di sini diukur di satu GPU laptop, RTX 4050 6 GB.

## Peta belajar

```mermaid
flowchart TB
  subgraph Teori["Teori (CME295 L1–L8)"]
    direction TB
    subgraph TR1[" "]
      direction LR
      T1[Fondasi<br>L1–L2] --> T2[Training bertahap<br>L3] --> T3[RL untuk LLM<br>L4] --> T4[Sistem training & inference<br>L5]
    end
    subgraph TR2[" "]
      direction LR
      T5[RAG & Agents<br>L6] --> T6[Evaluasi<br>L7] --> T7[Diffusion LLM<br>L8]
    end
    T4 --> T5
  end
  subgraph Lab["Lab (Modul 0–9)"]
    direction TB
    subgraph LR1[" "]
      direction LR
      M0[Modul 0<br>GPU] --> M1[Modul 1<br>Tokenizer] --> M2A[Modul 2A<br>GPT mini] --> M2B[Modul 2B<br>Posisi] --> M3[Modul 3<br>Attention]
    end
    subgraph LR2[" "]
      direction LR
      M4[Modul 4<br>Normalisasi] --> M5[Modul 5<br>FFN] --> M6[Modul 6<br>Training] --> M7[Modul 7<br>Penutup] --> M8[Modul 8<br>Evaluasi] --> M9[Modul 9<br>Diffusion]
    end
    M3 --> M4
  end
  T1 -.-> M2A
  T4 -.-> M3
  T6 -.-> M8
  T7 -.-> M9
```

Supaya enak diikuti, jalur praktikumnya dibagi menjadi empat babak:

- **Modul 0–2B:** menyiapkan alat ukur GPU, membangun tokenizer BPE sendiri, merakit GPT mini dari nol, lalu membandingkan positional encoding (RoPE, ALiBi, YaRN).
- **Modul 3–5:** membedah bagian dalam blok transformer, mulai dari biaya attention (FlashAttention, KV cache, GQA, QK-norm), normalisasi (Pre/Post-Norm, RMSNorm), sampai FFN (SwiGLU dan MoE).
- **Modul 6–7:** menyetel resep training (presisi, `torch.compile`, WSD, Chinchilla mini) lalu mengadu resep GPT-2 klasik melawan resep modern.
- **Modul 8–9:** menguji kualitas model dan mini-agent lewat eksperimen evaluasi lokal, lalu membandingkan langsung Masked Diffusion LM dengan AR Modern GPT.

Kalau kamu ingin membaca gambaran besarnya dulu sebelum mengotak-atik kode, mampir ke bagian [Teori](teori/index.md) yang merangkum seluruh kuliah CME295 L1 sampai L8. Daftar pertanyaan tiap praktikum ada di [peta lab](lab/index.md), atau kamu bisa langsung terjun ke [Modul 0](lab/modul0.md).

## Cara memakai lab

1. Baca halaman modul dari atas supaya tujuan, teori, dan hasil ukurnya nyambung dulu di kepala.
2. Unduh notebook di bagian **Unduh**. Isinya sengaja dikosongkan dari output supaya kamu benar-benar menjalankannya sel demi sel.
3. Mulai Modul 1, notebook membutuhkan dataset. Cukup jalankan [prepare_data.py](downloads/prepare_data.py) di folder yang sama; script ini akan mengunduh Wikipedia Indonesia dan Tiny Shakespeare ke folder `Dataset/`.
4. Cocokkan hasilmu dengan tabel di halaman. GPU yang berbeda tentu memberi waktu dan memori berbeda, tapi pola perbandingan antar metodenya seharusnya tetap sama.

## Cara membaca label angka

Supaya jelas mana angka hasil eksperimen dan mana angka hitungan kertas, setiap angka diberi label asalnya:

| Label | Artinya |
|---|---|
| Terukur | keluar langsung dari menjalankan notebook lab |
| Rumus | dihitung di atas kertas dari rumus, tanpa menjalankan model |
| Perkiraan | taksiran kasar; asumsinya selalu ditulis di sebelahnya |
| Literatur | dikutip dari paper atau kuliah; sumbernya dicantumkan di sebelahnya |

## Menu lain

- **[Teori](teori/index.md):** 7 halaman teori lengkap dari fondasi transformer sampai Diffusion LLM, disusun dari kuliah Stanford CME295 Lecture 1 sampai Lecture 8 dan paper rujukannya.
- **[News](news/index.md):** rangkuman santai paper LLM pilihan yang terbit setiap bulan.

## Penulis dan lisensi

Ditulis oleh M Farhan Tandia. Seluruh teks dan notebook berlisensi CC BY 4.0, jadi bebas dipakai dan disesuaikan asal tetap mencantumkan nama penulis. Script pembantu di repositori ini berlisensi MIT.
