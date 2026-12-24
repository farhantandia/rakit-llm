"""Make the downloadable copy of a lab notebook: no outputs, repo-relative paths, author cell first.

Usage: python scripts/make_download.py SRC DST --title "Modul 2B · Posisi" [--lang en] [--site-url URL]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import nbformat

AUTHOR = "M Farhan Tandia"
LAB_ROOT = "/home/farhan/app/llm-basic-training/"
KNOWN_PATHS = {
    LAB_ROOT: "",                       # lab folder -> repo-relative (data/, tokenizer/, ckpt/ ...)
    "/home/farhan/vllm-env/": "<venv>/",  # the lab's Python environment
}

HEADER = {
    "id": (
        "# {title}\n\n"
        "**Penulis:** {author} · **Situs:** {site} · **Lisensi:** CC BY 4.0 (boleh dipakai dan diubah, "
        "wajib mencantumkan nama penulis)\n\n"
        "Notebook ini sengaja tanpa output. Jalankan cell satu per satu, lalu bandingkan hasilmu dengan "
        "halaman modul di situs.\n\n"
        "**Cara mengutip:** {author}, \"{title}\", Belajar LLM, 2026. {site}"
    ),
    "en": (
        "# {title}\n\n"
        "**Author:** {author} · **Site:** {site} · **Licence:** CC BY 4.0 (free to use and adapt, "
        "credit the author)\n\n"
        "This notebook ships without outputs. Run the cells one by one and compare your results with the "
        "module page on the site.\n\n"
        "**How to cite:** {author}, \"{title}\", Belajar LLM, 2026. {site}"
    ),
}

_HOME = re.compile(r"/home/[^\s'\"`)]*")


def _fix_paths(source: str, index: int) -> str:
    for old, new in KNOWN_PATHS.items():
        source = source.replace(old, new)
    left = _HOME.search(source)
    if left:
        raise ValueError(f"cell {index}: unknown local path {left.group(0)!r}")
    return source


def make_download(src: Path, dst: Path, title: str, lang: str = "id", site_url: str = "",
                  replacements: dict[str, str] | None = None) -> None:
    """replacements: exact text edits for the public copy (e.g. office wording); each must match somewhere."""
    nb = nbformat.read(src, as_version=4)
    replacements = replacements or {}
    used = {old: 0 for old in replacements}
    for i, cell in enumerate(nb.cells):
        for old, new in replacements.items():
            used[old] += cell.source.count(old)
            cell.source = cell.source.replace(old, new)
        cell.source = _fix_paths(cell.source, i)
        cell.metadata.pop("execution", None)
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    missing = [old for old, n in used.items() if n == 0]
    if missing:
        raise ValueError(f"replacement text not found in {src}: {missing}")
    nb.metadata.pop("widgets", None)
    nb.metadata["authors"] = [{"name": AUTHOR}]
    head = HEADER[lang].format(title=title, author=AUTHOR, site=site_url or "Belajar LLM")
    header = nbformat.v4.new_markdown_cell(head)
    header.id = "belajar-llm-header"      # fixed id: regenerating gives identical bytes
    nb.cells.insert(0, header)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, dst)


def build_all(lab: Path = Path("/home/farhan/app/llm-basic-training"), out: Path = Path("docs/downloads"),
              site_url: str = "") -> list[Path]:
    """Regenerate every download listed in scripts/download_specs.py from the lab notebooks."""
    from scripts.download_specs import DOWNLOADS, LOCAL_REPLACEMENTS
    if not LOCAL_REPLACEMENTS.exists():
        raise SystemExit(f"{LOCAL_REPLACEMENTS} is missing: without it the downloads would keep private wording")
    paths = []
    for d in DOWNLOADS:
        dst = out / f"{d.name}.ipynb"
        make_download(lab / d.notebook, dst, d.title, "id", site_url, d.replacements)
        paths.append(dst)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, nargs="?")
    ap.add_argument("dst", type=Path, nargs="?")
    ap.add_argument("--title")
    ap.add_argument("--lang", default="id", choices=sorted(HEADER))
    ap.add_argument("--site-url", default="")
    ap.add_argument("--all", action="store_true", help="regenerate every download in download_specs.py")
    a = ap.parse_args()
    if a.all:
        for p in build_all(site_url=a.site_url):
            print("ditulis:", p)
    else:
        make_download(a.src, a.dst, a.title, a.lang, a.site_url)


if __name__ == "__main__":
    main()
