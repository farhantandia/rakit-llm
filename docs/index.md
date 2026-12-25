# Rakit LLM

Memahami attention dan transformer lewat teori dan eksperimen kecil. Tiap modul punya tiga bagian berurutan: teori dengan ilustrasi interaktif, hasil lab yang diukur sungguhan, dan notebook yang bisa diunduh gratis.

Ide yang dibahas di seluruh situs ini: tiap token "melihat" token lain lalu mengambil informasi dari yang paling relevan. Klik token di bawah untuk melihat bobot attention-nya.

<div class="viz" data-viz="attention"></div>

## Untuk siapa

- Sudah lancar Python dan paham dasar machine learning: tensor, loss, gradient, training loop.
- Pengalaman membangun transformer tidak diperlukan; GPT kecil dirakit dari nol di Modul 2A.
- Cukup satu GPU NVIDIA. Semua hasil lab di situs ini diukur di laptop dengan RTX 4050 6 GB.

## Peta belajar

```mermaid
flowchart LR
  M0[Modul 0<br>GPU] --> M1[Modul 1<br>Tokenizer] --> M2A[Modul 2A<br>GPT mini] --> M2B[Modul 2B<br>Posisi] --> M3[Modul 3<br>Attention] --> M4[Modul 4<br>Normalisasi] --> M5[Modul 5<br>FFN] --> M6[Modul 6<br>Training] --> M7[Modul 7<br>Penutup]
  T1[Teori<br>Fondasi] -.-> M2A
  T2[Teori<br>Attention saat inference] -.-> M3
```

Modul 0 sampai 2B menyiapkan alat ukur, tokenizer, dan GPT mini yang dipakai bersama. Modul 3 adalah tujuan utamanya: mengukur biaya attention, lalu menguji FlashAttention, KV cache, GQA, sliding window, dan QK-norm. Modul 4 dan 5 membahas dua komponen lain di dalam block transformer, yaitu normalisasi dan feed-forward network. Modul 6 membahas resep training, dan Modul 7 menggabungkan semua temuan menjadi satu model. Pertanyaan tiap modul ada di [peta lab](lab/index.md). Mulai dari [Modul 0](lab/modul0.md).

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

- **Teori**: fondasi transformer dan cara attention dijalankan saat inference, disusun dari kuliah Stanford CME295 dan paper rujukannya.
- **News**: ringkasan paper LLM pilihan, terbit tiap bulan.

## Penulis dan lisensi

Ditulis oleh M Farhan Tandia. Teks dan notebook berlisensi CC BY 4.0: boleh dipakai dan diubah asal menyebut penulis. Script pembantu di repo berlisensi MIT.
