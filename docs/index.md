---
icon: lucide/house
---

# Rakit LLM

Banyak orang menggunakan AI setiap hari, tetapi jarang melihat cara kerjanya di balik layar. Rakit LLM menjelaskan cara kerja LLM dari dasar. Penjelasan dimulai dari intuisi dan ilustrasi interaktif, lalu diuji langsung lewat eksperimen kecil di laptop.

Di bagian Lab, setiap modul terdiri atas tiga bagian. Tersedia penjelasan teori, hasil eksperimen yang diukur langsung, dan notebook gratis yang dapat dijalankan sendiri. Bagian Teori melengkapinya dengan catatan lengkap kuliah Stanford CME295 Lecture 1 sampai Lecture 8.

## Kamus singkat

Bagi pembaca yang baru mengenal AI, enam istilah dasar ini menjadi fondasi:

| Istilah | Arti singkat |
|---|---|
| **LLM** (*Large Language Model*) | program AI yang mempelajari pola bahasa dari korpus teks berukuran besar untuk memahami dan menulis teks |
| **Prompt** | pertanyaan atau instruksi yang diberikan pengguna kepada model |
| **Token** | potongan kecil teks (kata atau bagian kata) yang diberi nomor ID |
| **Vektor (embedding)** | daftar angka seperti koordinat di peta yang mewakili makna sebuah token |
| **Attention** | mekanisme bagi setiap kata untuk merujuk kata lain dalam kalimat guna memahami konteks |
| **Training & Inference** | *training* adalah tahap belajar dari data; *inference* adalah tahap menghasilkan jawaban |

## Cara kerja LLM dari nol

Tiga konsep dasar berikut merangkum alur kerja sebuah LLM:

- **Token:** komputer hanya memproses angka, bukan huruf. Teks dipotong menjadi kepingan kecil bernama token, lalu masing-masing diberi nomor ID. Sebagai contoh, `"kucing tidur"` dapat dipecah menjadi `["kucing", " tidur"]` dengan nomor ID `[412, 908]`.
- **Vektor (embedding):** nomor ID saja belum memuat makna. Agar model mengenali bahwa *kucing* lebih dekat ke *anjing* daripada ke *meja*, setiap ID dipetakan menjadi daftar angka. Daftar angka ini bekerja seperti koordinat peta: kata bermakna mirip berada di area yang berdekatan.
- **Alur utuh (flow):** setiap kali prompt dikirim, LLM menjalankan 5 langkah ini secara berulang:
    1. **Tokenisasi:** teks dipotong menjadi urutan token, lalu diubah menjadi nomor ID.
    2. **Vektor + posisi:** setiap ID diambil vektor maknanya, lalu diberi penanda urutan posisi.
    3. **Blok Transformer:** di tahap ini model membaca konteks. Setiap token bertukar informasi dengan token lain agar maknanya sesuai dengan keseluruhan kalimat.
    4. **Probabilitas:** vektor terakhir diubah menjadi daftar peluang bagi seluruh kata di kamus model.
    5. **Pilih 1 token, lalu ulangi:** model memilih 1 token berikutnya dan menambahkannya di akhir teks. Seluruh langkah kemudian diulang hingga jawaban selesai.

Di dalam Blok Transformer itulah mekanisme inti LLM bekerja. Setiap token merujuk token lain untuk mengambil konteks yang paling relevan. Klik salah satu kata di bawah untuk melihat distribusi bobot attention-nya.

<div class="viz" data-viz="attention"></div>

## Untuk siapa panduan ini

- **Bagian Teori:** dapat dibaca oleh siapa saja, termasuk pemula yang baru mengenal AI. Setiap istilah dijelaskan dari dasar.
- **Bagian Lab:** ditujukan bagi pembaca yang terbiasa dengan Python dan dasar machine learning (tensor, loss, training loop). Pengalaman membangun transformer tidak diperlukan karena GPT mini dirakit dari nol di Modul 2A.
- **Perangkat:** tidak memerlukan server besar. Seluruh hasil lab di sini diukur menggunakan satu GPU laptop, RTX 4050 6 GB.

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

Jalur praktikum dibagi menjadi empat tahap terstruktur:

- **Modul 0–2B:** mengukur kinerja GPU, membangun tokenizer sendiri, merakit GPT mini, dan membandingkan positional encoding (RoPE, ALiBi, YaRN).
- **Modul 3–5:** membedah komponen blok transformer. Eksperimen mencakup biaya attention, normalisasi, dan lapisan FFN (SwiGLU dan MoE).
- **Modul 6–7:** menyetel resep training (presisi, `torch.compile`, WSD, Chinchilla mini). Di akhir tahap, resep GPT-2 klasik dibandingkan langsung dengan resep modern.
- **Modul 8–9:** mengevaluasi kualitas jawaban model dan mini-agent secara lokal. Bagian penutup membandingkan Diffusion LLM melawan GPT modern.

Untuk memahami gambaran utuh sebelum menjalankan kode, baca bagian [Teori](teori/index.md) yang merangkum kuliah Stanford CME295 Lecture 1 sampai Lecture 8. Daftar pertanyaan tiap praktikum tersedia di [peta lab](lab/index.md), atau pembaca dapat langsung memulai dari [Modul 0](lab/modul0.md).

## Cara memakai lab

1. Baca halaman modul dari atas untuk memahami tujuan, teori, dan hasil pengukurannya.
2. Unduh notebook di bagian **Unduh**. Output sengaja dikosongkan agar pembaca menjalankannya sendiri sel demi sel.
3. Mulai Modul 1, notebook memerlukan data teks. Jalankan [prepare_data.py](downloads/prepare_data.py) di folder notebook untuk mengunduh Wikipedia Indonesia dan Tiny Shakespeare ke `Dataset/`.
4. Bandingkan hasil eksekusi dengan tabel di halaman. GPU lain dapat menghasilkan waktu eksekusi berbeda, tetapi pola perbandingan antar metode tetap sama.

## Cara membaca label angka

Setiap angka di panduan ini diberi label agar asal-usulnya transparan:

| Label | Artinya |
|---|---|
| Terukur | hasil langsung dari eksekusi notebook lab |
| Rumus | dihitung secara matematis dari rumus, tanpa menjalankan model |
| Perkiraan | taksiran kasar; asumsinya dicantumkan di sebelahnya |
| Literatur | dikutip dari paper atau kuliah; sumbernya dicantumkan |

## Menu lain

- **[Teori](teori/index.md):** 7 halaman teori lengkap dari fondasi transformer sampai Diffusion LLM, disusun dari kuliah Stanford CME295 Lecture 1 sampai Lecture 8.
- **[News](news/index.md):** ringkasan bulanan paper LLM pilihan.

## Contributor dan lisensi

<div class="contributors">
  <a class="contributor" href="https://github.com/farhantandia" target="_blank" rel="noopener noreferrer" title="M Farhan Tandia di GitHub">
    <img src="https://github.com/farhantandia.png" alt="M Farhan Tandia" loading="lazy">
    <span>M Farhan Tandia</span>
  </a>
</div>

Teks dan notebook menggunakan lisensi CC BY 4.0, sehingga dapat digunakan kembali dengan mencantumkan nama penulis. Script pembantu di repositori ini menggunakan lisensi MIT.
