# Rakit LLM

Banyak orang memakai AI setiap hari, tapi jarang melihat cara kerjanya di balik layar. Situs ini dibuat supaya kamu paham cara kerja LLM dari nol. Kita mulai dari intuisi dan ilustrasi interaktif, lalu mengujinya sendiri lewat eksperimen kecil di laptop.

Di bagian Lab, tiap modul berisi tiga hal. Ada penjelasan teori, hasil eksperimen sungguhan, dan notebook gratis yang bisa kamu jalankan. Bagian Teori melengkapinya dengan catatan lengkap kuliah Stanford CME295 Lecture 1 sampai Lecture 8.

## Kamus singkat

Baru pertama kali baca tentang AI? Pegang arti 6 istilah ini dulu:

| Istilah | Arti singkat |
|---|---|
| **LLM** (*Large Language Model*) | program AI yang belajar membaca dan menulis teks dari sangat banyak bacaan |
| **Prompt** | pertanyaan atau perintah yang kamu ketik ke AI |
| **Token** | potongan kecil teks (kata atau bagian kata) yang diberi nomor ID |
| **Vektor (embedding)** | daftar angka seperti koordinat di peta yang mewakili arti sebuah token |
| **Attention** | cara model "melirik" kata lain di kalimat agar paham konteksnya |
| **Training & Inference** | *training* = fase belajar dari data; *inference* = fase menjawab pertanyaanmu |

## Cara kerja LLM dari nol

Baru pertama kali melihat isi kepala sebuah LLM? Cukup pahami tiga ide dasar ini dulu:

- **Token:** komputer hanya paham angka, bukan huruf. Jadi teks dipotong dulu menjadi kepingan kecil yang disebut token, lalu diberi nomor ID. Misalnya, `"kucing tidur"` dipecah menjadi `["kucing", " tidur"]` dengan nomor ID `[412, 908]`.
- **Vektor (embedding):** nomor ID saja belum punya arti. Supaya komputer tahu *kucing* mirip *anjing* dan jauh dari *meja*, tiap ID diubah menjadi daftar angka. Angka ini bekerja seperti koordinat di peta: kata yang maknanya mirip letaknya berdekatan.
- **Alur utuh (flow):** setiap kali kamu mengirim pesan, LLM menjalankan 5 langkah ini berulang kali:
  1. **Tokenisasi:** pesanmu dipotong menjadi token, lalu diubah ke nomor ID.
  2. **Vektor + posisi:** tiap ID diambil koordinat maknanya, lalu diberi penanda urutan kata.
  3. **Blok Transformer:** di sinilah model membaca konteks. Tiap kata saling bertukar informasi supaya paham arti kalimat secara utuh.
  4. **Probabilitas:** hasil akhirnya diubah menjadi daftar peluang untuk semua kata di kamus model.
  5. **Pilih 1 kata, lalu ulangi:** model memilih 1 token lanjutan dan menempelkannya di belakang teks. Setelah itu, semua langkah diulang lagi sampai jawaban selesai.

Di dalam Blok Transformer itulah inti situs ini bekerja. Tiap token "melirik" token lain untuk mengambil konteks yang paling nyambung. Coba klik salah satu kata di bawah untuk melihat arah perhatiannya.

<div class="viz" data-viz="attention"></div>

## Untuk siapa situs ini

- **Bagian Teori:** bisa dibaca siapa saja, termasuk pemula yang baru kenal AI. Semua istilah dijelaskan dari nol.
- **Bagian Lab:** cocok kalau kamu sudah biasa memakai Python dan kenal dasar machine learning (tensor, loss, training loop). Belum pernah membuat transformer? Tenang, di Modul 2A kita merakit GPT kecil dari nol.
- **Perangkat:** tidak butuh server mahal. Semua hasil lab di sini diukur di satu GPU laptop, RTX 4050 6 GB.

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

Jalur praktikumnya kita bagi menjadi empat tahap supaya gampang diikuti:

- **Modul 0–2B:** belajar mengukur kecepatan GPU, membuat tokenizer sendiri, merakit GPT mini, lalu mengatur posisi kata (RoPE, ALiBi, YaRN).
- **Modul 3–5:** membedah isi blok transformer. Kita menguji biaya attention, normalisasi, dan lapisan FFN (SwiGLU dan MoE).
- **Modul 6–7:** menyetel resep training (presisi, `torch.compile`, WSD, Chinchilla mini). Di akhir, kita mengadu resep GPT-2 klasik melawan resep modern.
- **Modul 8–9:** menguji kualitas jawaban model dan mini-agent secara lokal. Setelah itu, kita membandingkan Diffusion LLM melawan GPT modern.

Ingin tahu gambaran besarnya dulu sebelum menyentuh kode? Baca bagian [Teori](teori/index.md) yang merangkum kuliah CME295 L1 sampai L8. Kamu juga bisa melihat daftar pertanyaan tiap praktikum di [peta lab](lab/index.md), atau langsung mulai dari [Modul 0](lab/modul0.md).

## Cara memakai lab

1. Baca halaman modul dari atas. Pahami dulu tujuan, teori, dan hasil ukurnya.
2. Unduh notebook di bagian **Unduh**. Output-nya sengaja dikosongkan supaya kamu benar-benar menjalankannya sendiri.
3. Mulai Modul 1, notebook butuh data teks. Jalankan [prepare_data.py](downloads/prepare_data.py) di folder notebook untuk mengunduh Wikipedia Indonesia dan Tiny Shakespeare ke `Dataset/`.
4. Bandingkan hasilmu dengan tabel di halaman ini. GPU lain bisa memberi angka waktu berbeda, tapi pola perbandingannya tetap sama.

## Cara membaca label angka

Setiap angka di situs ini diberi label supaya jelas asal-usulnya:

| Label | Artinya |
|---|---|
| Terukur | hasil langsung dari menjalankan notebook lab |
| Rumus | dihitung di kertas dari rumus, tanpa menjalankan model |
| Perkiraan | taksiran kasar; asumsinya ditulis di sebelahnya |
| Literatur | dikutip dari paper atau kuliah; sumbernya dicantumkan |

## Menu lain

- **[Teori](teori/index.md):** 7 halaman teori lengkap dari fondasi transformer sampai Diffusion LLM, disusun dari kuliah Stanford CME295 Lecture 1 sampai Lecture 8.
- **[News](news/index.md):** ringkasan santai paper LLM pilihan yang terbit tiap bulan.

## Penulis dan lisensi

Ditulis oleh M Farhan Tandia. Teks dan notebook memakai lisensi CC BY 4.0, jadi bebas dipakai asal menyebut penulis. Script pembantu di repo ini memakai lisensi MIT.
