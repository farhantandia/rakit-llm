"""Content guards for the site. Usage: python scripts/check_site.py docs  (exit 1 on any problem but missing_en)."""
from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import nbformat

AUTHOR = "M Farhan Tandia"
# Public list in git, plus an optional private list (not in git) for names that must not appear in the repo either.
TERMS_FILES = [Path(__file__).with_name("forbidden_terms.txt"), Path(__file__).with_name("forbidden_terms.local.txt")]
SKIP_DIRS = {"superpowers"}
IMAGE_EXT = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp"}
WARNING_KINDS = {"missing_en"}

_FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)
_INLINE = re.compile(r"`[^`\n]*`")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_DOWNLOAD = re.compile(r"\]\(([^)\s]*downloads/[^)\s]+\.ipynb)\)")


@dataclass(frozen=True)
class Problem:
    kind: str
    path: str
    detail: str


def _terms() -> list[re.Pattern]:
    out = []
    lines = [l for f in TERMS_FILES if f.exists() for l in f.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("case:"):
            out.append(re.compile(line[5:]))
        else:
            out.append(re.compile(line, re.I))
    return out


def _pages(docs: Path) -> list[Path]:
    return sorted(p for p in docs.rglob("*.md")
                  if not SKIP_DIRS & set(p.relative_to(docs).parts)
                  and not p.name.startswith("_template")
                  and p.relative_to(docs).as_posix() != "assets/SOURCES.md")


def _prose(text: str) -> str:
    # LaTeX writes a decimal comma as {,}: 1{,}2 is the number 1,2
    return _INLINE.sub(" ", _FENCE.sub(" ", text)).replace("{,}", ",")


def _numbers(text: str) -> Counter:
    return Counter(_NUMBER.findall(_prose(text)))


def _norm(counter: Counter) -> Counter:
    out = Counter()
    for raw, n in counter.items():
        out[raw.replace(".", "").replace(",", "")] += n
    return out


def _forbidden(rel: str, text: str, terms) -> list[Problem]:
    return [Problem("forbidden", rel, f"{t.pattern!r}: {m.group(0)!r}")
            for t in terms for m in [t.search(text)] if m]


def _number_problem(rel: str, id_text: str, en_text: str) -> list[Problem]:
    id_raw, en_raw = _numbers(id_text), _numbers(en_text)
    if _norm(id_raw) == _norm(en_raw):
        return []
    only_id = _norm(id_raw) - _norm(en_raw)
    only_en = _norm(en_raw) - _norm(id_raw)
    show = lambda raw, keys: sorted(r for r in raw if r.replace(".", "").replace(",", "") in keys)
    return [Problem("numbers", rel, f"only in ID: {show(id_raw, only_id)}; only in EN: {show(en_raw, only_en)}")]


def _sources(docs: Path) -> set[str]:
    src = docs / "assets" / "SOURCES.md"
    if not src.exists():
        return set()
    rows = [l for l in src.read_text(encoding="utf-8").splitlines() if l.startswith("|")]
    return {r.strip("|").split("|")[0].strip() for r in rows}


def _download_problems(docs: Path, page: Path, text: str) -> list[Problem]:
    rel = page.relative_to(docs).as_posix()
    out = []
    for link in _DOWNLOAD.findall(text):
        target = (page.parent / link).resolve()
        if not target.exists():
            out.append(Problem("download", rel, f"missing {link}"))
            continue
        nb = nbformat.read(target, as_version=4)
        if any(c.cell_type == "code" and c.outputs for c in nb.cells):
            out.append(Problem("download", rel, f"{link} has outputs"))
        if not nb.cells or AUTHOR not in nb.cells[0].source:
            out.append(Problem("download", rel, f"{link} cell 0 lacks author"))
    return out


def check(docs: Path) -> list[Problem]:
    docs = Path(docs)
    terms = _terms()
    problems: list[Problem] = []
    for page in _pages(docs):
        rel = page.relative_to(docs).as_posix()
        text = page.read_text(encoding="utf-8")
        problems += _forbidden(rel, text, terms)
        problems += _download_problems(docs, page, text)
        if page.name.endswith(".en.md"):
            continue
        en = page.with_name(page.name[:-3] + ".en.md")
        if not en.exists():
            problems.append(Problem("missing_en", rel, "no English version"))
        else:
            problems += _number_problem(rel, text, en.read_text(encoding="utf-8"))
    for nbp in sorted((docs / "downloads").glob("*.ipynb")) if (docs / "downloads").exists() else []:
        nb = nbformat.read(nbp, as_version=4)
        problems += _forbidden(nbp.relative_to(docs).as_posix(), "\n".join(c.source for c in nb.cells), terms)
    listed = _sources(docs)
    for img in sorted((docs / "assets").rglob("*")) if (docs / "assets").exists() else []:
        if img.suffix.lower() in IMAGE_EXT and img.relative_to(docs).as_posix() not in listed:
            problems.append(Problem("image_source", img.relative_to(docs).as_posix(), "not in assets/SOURCES.md"))
    return problems


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    problems = check(Path(argv[0] if argv else "docs"))
    for p in problems:
        level = "WARN" if p.kind in WARNING_KINDS else "FAIL"
        print(f"{level} {p.kind:13} {p.path}: {p.detail}")
    failing = [p for p in problems if p.kind not in WARNING_KINDS]
    print(f"{len(failing)} problem(s), {len(problems) - len(failing)} warning(s)")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
