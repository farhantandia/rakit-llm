# Rakit LLM

Memahami attention, transformer, dan sistem LLM modern lewat teori terstruktur dan eksperimen kecil. Tiap modul lab punya tiga bagian berurutan: teori dengan ilustrasi interaktif, hasil lab yang diukur sungguhan, dan notebook yang bisa diunduh gratis. Bagian Teori melengkapinya dengan cakupan penuh kuliah Stanford CME295 Lecture 1 sampai Lecture 8.

Ide yang dibahas di seluruh situs ini: tiap token "melihat" token lain lalu mengambil informasi dari yang paling relevan. Klik token di bawah untuk melihat bobot attention-nya.

<div class="viz" data-viz="attention"></div>

## Untuk siapa

- Sudah lancar Python dan paham dasar machine learning: tensor, loss, gradient, training loop.
- Pengalaman membangun transformer tidak diperlukan; GPT kecil dirakit dari nol di Modul 2A.
- Cukup satu GPU NVIDIA. Semua hasil lab di situs ini diukur di laptop dengan RTX 4050 6 GB.

## Peta belajar

```mermaid
flowchart LR
  subgraph Lab["Lab (Modul 0–9)"]
    M0[Modul 0<br>GPU] --> M1[Modul 1<br>Tokenizer] --> M2A[Modul 2A<br>GPT mini] --> M2B[Modul 2B<br>Posisi] --> M3[Modul 3<br>Attention] --> M4[Modul 4<br>Normalisasi] --> M5[Modul 5<br>FFN] --> M6[Modul 6<br>Training] --> M7[Modul 7<br>Penutup] --> M8[Modul 8<br>Evaluasi] --> M9[Modul 9<br>Diffusion]
  end
  subgraph Teori["Teori (CME295 L1–L8)"]
    T1[Fondasi<br>L1–L2] --> T2[Training bertahap<br>L3] --> T3[RL untuk LLM<br>L4] --> T4[Sistem training & inference<br>L5] --> T5[RAG & Agents<br>L6] --> T6[Evaluasi<br>L7] --> T7[Diffusion LLM<br>L8]
  end
  T1 -.-> M2A
  T4 -.-> M3
  T6 -.-> M8
  T7 -.-> M9
```

Modul 0 sampai 2B menyiapkan alat ukur, tokenizer, dan GPT mini yang dipakai bersama. Modul 3 mengukur biaya attention, lalu menguji FlashAttention, KV cache, GQA, sliding window, dan QK-norm. Modul 4 dan 5 membahas normalisasi dan feed-forward network (termasuk SwiGLU dan MoE). Modul 6 membahas resep training dan Chinchilla, lalu Modul 7 menggabungkan semua temuan menjadi satu resep modern. Modul 8 dan 9 melanjutkannya dengan eksperimen evaluasi LLM dan agent serta perbandingan langsung Masked Diffusion LM melawan AR Modern GPT. Bagian [Teori](teori/index.md) melengkapi seluruh rangkaian dengan kuliah CME295 L1 sampai L8. Pertanyaan tiap modul ada di [peta lab](lab/index.md). Mulai dari [Modul 0](lab/modul0.md).

## Cara memakai lab

1. Baca halaman modul dari atas: tujuan, teori, lalu hasil lab.
2. Unduh notebook di bagian **Unduh**. Notebook sengaja tanpa output, jadi kamu yang menjalankannya sel demi sel.
3. Mulai Modul 1, notebook butuh data. Jalankan [prepare_data.py](downloads/prepare_data.py) di folder notebook; script ini mengunduh Wikipedia Indonesia dan Tiny Shakespeare ke `Dataset/`.
4. Bandingkan angkamu dengan tabel di halaman. GPU lain memberi waktu dan memori yang berbeda, tapi polanya mestinya sama.

## Cara membaca angka

Setiap angka diberi label asalnya.

| Label | Artinya |
|---|---|
| Terukur | keluar dari menjalankan notebook lab |
| Rumus | dihitung dari rumus, tanpa menjalankan model |
| Perkiraan | taksiran kasar; asumsinya ditulis di sebelahnya |
| Literatur | diambil dari paper atau kuliah; sumbernya ditulis di sebelahnya |

## Menu lain

- **Teori**: 7 halaman teori lengkap dari fondasi transformer sampai Diffusion LLM, disusun dari kuliah Stanford CME295 Lecture 1 sampai Lecture 8 dan paper rujukannya.
- **News**: ringkasan paper LLM pilihan, terbit tiap bulan.

## Penulis dan lisensi

Ditulis oleh M Farhan Tandia. Teks dan notebook berlisensi CC BY 4.0: boleh dipakai dan diubah asal menyebut penulis. Script pembantu di repo berlisensi MIT.
