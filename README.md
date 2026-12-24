# Belajar LLM

[English](README.en.md)

Situs belajar dua bahasa (Indonesia/Inggris) untuk memahami attention dan transformer lewat teori dan eksperimen kecil. Tiap modul lab berisi teori, hasil lab yang diukur di RTX 4050 6 GB, dan notebook yang bisa diunduh. Ada juga ringkasan paper bulanan di menu News.

Situs: https://farhantandia.github.io/belajar-llm/

Penulis: M Farhan Tandia.

## Menjalankan situs di komputer sendiri

```bash
pip install -r requirements.txt
python -m scripts.build_site --serve
```

Sebelum commit, jalankan pemeriksaan yang sama dengan CI:

```bash
python -m pytest -q
python scripts/check_site.py docs
python -m scripts.build_site
```

## Isi repo

| Folder | Isi |
|---|---|
| `docs/` | halaman situs; `page.md` = Indonesia, `page.en.md` = Inggris |
| `docs/downloads/` | notebook bersih tanpa output, dibuat oleh `scripts/make_download.py` |
| `lab_results/` | CSV hasil lab; grafik dibuat ulang dari sini oleh `python -m scripts.make_charts` |
| `scripts/` | script pembantu: notebook unduhan, grafik, pemeriksaan isi, unduh data. `build_site.py` membangun kedua bahasa dan daftar edisi News |
| `zensical.toml`, `zensical.en.toml` | konfigurasi [Zensical](https://zensical.org/) untuk situs Indonesia dan Inggris; daftar halaman (`nav`) keduanya harus sama |

## Lisensi

Teks dan notebook: CC BY 4.0 ([LICENSE-CONTENT](LICENSE-CONTENT)), boleh dipakai dan diubah asal menyebut penulis. Kode di `scripts/` dan `tests/`: MIT ([LICENSE](LICENSE)).
