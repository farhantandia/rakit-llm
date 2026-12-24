# Belajar LLM

[Bahasa Indonesia](README.md)

A bilingual (Indonesian/English) site for understanding attention and the transformer through theory and small experiments. Each lab module has theory, lab results measured on an RTX 4050 6 GB, and a downloadable notebook. The News section adds a monthly paper digest.

Site: https://farhantandia.github.io/belajar-llm/

Author: M Farhan Tandia.

## Run the site locally

```bash
pip install -r requirements.txt
python -m scripts.build_site --serve
```

Before committing, run the same checks as CI:

```bash
python -m pytest -q
python scripts/check_site.py docs
python -m scripts.build_site
```

## What is in the repo

| Folder | Contents |
|---|---|
| `docs/` | site pages; `page.md` = Indonesian, `page.en.md` = English |
| `docs/downloads/` | clean notebooks without outputs, made by `scripts/make_download.py` |
| `lab_results/` | lab result CSVs; charts are regenerated from them by `python -m scripts.make_charts` |
| `scripts/` | helper scripts: download notebooks, charts, content checks, data download. `build_site.py` builds both languages and the list of News issues |
| `zensical.toml`, `zensical.en.toml` | [Zensical](https://zensical.org/) settings for the Indonesian and English sites; both must list the same pages in `nav` |

## Licence

Text and notebooks: CC BY 4.0 ([LICENSE-CONTENT](LICENSE-CONTENT)); you may use and adapt them as long as you credit the author. Code in `scripts/` and `tests/`: MIT ([LICENSE](LICENSE)).
