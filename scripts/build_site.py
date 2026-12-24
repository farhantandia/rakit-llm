"""Build the two-language site with Zensical.

Zensical has no built-in i18n yet, so this script prepares one plain docs folder per
language and builds each with its own config:

    docs/ (page.md + page.en.md) → build/id → site/      (zensical.toml)
                                 → build/en → site/en/   (zensical.en.toml)

Usage:  python -m scripts.build_site            build into site/
        python -m scripts.build_site --serve    build, serve on :8000, rebuild on change
"""
from __future__ import annotations

import argparse
import functools
import http.server
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = {"id": "zensical.toml", "en": "zensical.en.toml"}   # order matters: site/ first, then site/en/
SKIP_DIRS = {"superpowers"}
NOTICE = '!!! note "Info"\n    This page is not yet available in English.\n\n'

ISSUE = re.compile(r"^\d{4}-\d{2}\.md$")
MARK = "<!-- news-issues -->"
EMPTY = {"id": "Edisi pertama segera.", "en": "First issue coming soon."}


def split_lang(name: str) -> tuple[str, str | None]:
    """'modul3.en.md' → ('modul3.md', 'en'); 'modul3.md' → ('modul3.md', None)."""
    parts = name.split(".")
    if len(parts) >= 3 and parts[-2] in LANGS:
        return ".".join(parts[:-2] + parts[-1:]), parts[-2]
    return name, None


def title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem


def issue_list(news_dir: Path, lang: str) -> str:
    """Markdown list of news/YYYY-MM.md, newest first; `news_dir` is already one language."""
    pages = sorted((p for p in news_dir.glob("*.md") if ISSUE.match(p.name)), reverse=True)
    return "\n".join(f"- [{title(p)}]({p.name})" for p in pages) or EMPTY[lang]


def stage(docs: Path, out: Path, lang: str) -> None:
    """Copy docs/ to `out` for one language: suffix removed, other languages dropped."""
    shutil.rmtree(out, ignore_errors=True)
    chosen: dict[Path, Path] = {}
    for src in sorted(p for p in docs.rglob("*") if p.is_file()):
        rel = src.relative_to(docs)
        if SKIP_DIRS & set(rel.parts) or src.name.startswith("_template"):
            continue
        name, suffix = split_lang(src.name)
        if suffix not in (None, lang):
            continue
        dst = rel.with_name(name)
        if suffix == lang or dst not in chosen:      # a language-specific file wins over the plain one
            chosen[dst] = src
    for dst, src in chosen.items():
        target = out / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        if lang != "id" and src.suffix == ".md" and split_lang(src.name)[1] is None:
            target.write_text(NOTICE + src.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            shutil.copyfile(src, target)
    index = out / "news" / "index.md"
    if index.exists():
        text = index.read_text(encoding="utf-8")
        index.write_text(text.replace(MARK, issue_list(out / "news", lang)), encoding="utf-8")


def build(root: Path = ROOT) -> None:
    shutil.rmtree(root / "site", ignore_errors=True)
    for lang, config in LANGS.items():
        stage(root / "docs", root / "build" / lang, lang)
        subprocess.run([sys.executable, "-m", "zensical", "build", "--clean", "--strict", "-f", config],
                       cwd=root, check=True)


def _snapshot(root: Path) -> dict[Path, float]:
    files = [root / c for c in LANGS.values()]
    for folder in ("docs", "overrides"):
        files += [p for p in (root / folder).rglob("*") if p.is_file()]
    return {p: p.stat().st_mtime for p in files if p.exists()}


def serve(root: Path, port: int) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root / "site"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{port}/  (EN: /en/), Ctrl+C to stop")
    seen = _snapshot(root)
    try:
        while True:
            time.sleep(1)
            now = _snapshot(root)
            if now != seen:
                seen = now
                try:
                    build(root)
                except subprocess.CalledProcessError:
                    print("Build failed, waiting for the next change.")
    except KeyboardInterrupt:
        server.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    try:
        build(args.root)
    except subprocess.CalledProcessError as err:
        return err.returncode
    if args.serve:
        serve(args.root, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
