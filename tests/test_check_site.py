import nbformat
from pathlib import Path

import pytest

from scripts import check_site
from scripts.check_site import check, main


def make_docs(tmp_path: Path, files: dict[str, str]) -> Path:
    docs = tmp_path / "docs"
    for rel, text in files.items():
        p = docs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    (docs / "assets").mkdir(exist_ok=True)
    src = docs / "assets" / "SOURCES.md"
    if not src.exists():
        src.write_text("| File | Asal | Cara dibuat |\n|---|---|---|\n", encoding="utf-8")
    return docs


def kinds(problems):
    return [p.kind for p in problems]


@pytest.fixture(autouse=True)
def terms(tmp_path, monkeypatch):
    """Tests use their own term list: the real private list is not in git."""
    f = tmp_path / "terms.txt"
    f.write_text("# test terms\nrahasia ?corp\ncase:\\bZETA\\b\nawan pribadi\nlaporan rapat\n", encoding="utf-8")
    monkeypatch.setattr(check_site, "TERMS_FILES", [check_site.TERMS_FILES[0], f])


def test_forbidden_term(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "Kerja di RahasiaCorp.", "a.en.md": "Work."})
    assert kinds(check(docs)).count("forbidden") == 1
    docs2 = make_docs(tmp_path / "2", {"b.md": "Contoh: PLTU, boiler.", "b.en.md": "Example: PLTU, boiler."})
    assert "forbidden" not in kinds(check(docs2))


def test_forbidden_case_sensitive(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "zeta positif", "a.en.md": "ZETA platform"})
    probs = [p for p in check(docs) if p.kind == "forbidden"]
    assert [p.path for p in probs] == ["a.en.md"]


def test_public_terms(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "Data di /home/user/x.", "a.en.md": "Data."})
    assert "forbidden" in kinds(check(docs))


def test_forbidden_in_download(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "x", "a.en.md": "x"})
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell("Penulis: M Farhan Tandia"),
                nbformat.v4.new_markdown_cell("server di awan pribadi")]
    (docs / "downloads").mkdir()
    nbformat.write(nb, docs / "downloads" / "m.ipynb")
    assert "forbidden" in kinds(check(docs))


def test_superpowers_skipped(tmp_path):
    docs = make_docs(tmp_path, {"superpowers/specs/x.md": "ZETA RahasiaCorp /home/user"})
    assert check(docs) == []


def test_missing_en_warning_only(tmp_path, capsys):
    docs = make_docs(tmp_path, {"a.md": "Halo."})
    assert kinds(check(docs)) == ["missing_en"]
    assert main([str(docs)]) == 0


def test_number_parity_locale(tmp_path):
    docs = make_docs(tmp_path, {
        "a.md": "val 2,9034, 1.024 token, 12.256.512 param.\n\n```python\nx = 999\n```\n",
        "a.en.md": "val 2.9034, 1,024 tokens, 12,256,512 params. `y = 7`",
    })
    assert "numbers" not in kinds(check(docs))


def test_number_parity_mismatch(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "val 2,9034", "a.en.md": "val 2.9043"})
    probs = [p for p in check(docs) if p.kind == "numbers"]
    assert len(probs) == 1
    assert "2,9034" in probs[0].detail and "2.9043" in probs[0].detail
    assert main([str(docs)]) == 1


def test_image_needs_source(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "x", "a.en.md": "x"})
    (docs / "assets" / "diagrams").mkdir(parents=True)
    (docs / "assets" / "diagrams" / "rope.svg").write_text("<svg/>")
    assert kinds(check(docs)) == ["image_source"]
    with open(docs / "assets" / "SOURCES.md", "a") as f:
        f.write("| assets/diagrams/rope.svg | own | digambar tangan |\n")
    assert check(docs) == []


def _nb(path: Path, author=True, outputs=False):
    nb = nbformat.v4.new_notebook()
    head = "Penulis: M Farhan Tandia" if author else "Judul"
    code = nbformat.v4.new_code_cell("print(1)")
    if outputs:
        code.outputs = [nbformat.v4.new_output("stream", name="stdout", text="1\n")]
    nb.cells = [nbformat.v4.new_markdown_cell(head), code]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, path)


def test_download_checks(tmp_path):
    page = "Unduh: [notebook](../downloads/m.ipynb)"
    docs = make_docs(tmp_path, {"lab/m.md": page, "lab/m.en.md": page})
    assert kinds(check(docs)).count("download") == 2          # missing file, linked from both pages
    _nb(docs / "downloads" / "m.ipynb", outputs=True)
    assert "download" in kinds(check(docs))
    _nb(docs / "downloads" / "m.ipynb", author=False)
    assert "download" in kinds(check(docs))
    _nb(docs / "downloads" / "m.ipynb")
    assert check(docs) == []


def test_forbidden_private_phrases(tmp_path):
    for i, text in enumerate(["Ringkasan untuk laporan rapat", "Server di awan pribadi."]):
        docs = make_docs(tmp_path / str(i), {"a.md": text, "a.en.md": "Text."})
        assert "forbidden" in kinds(check(docs)), text


def test_latex_decimal_comma(tmp_path):
    docs = make_docs(tmp_path, {"a.md": "Biaya \\(1{,}2 \\times 10^{20}\\) FLOPs.", "a.en.md": "Cost \\(1.2 \\times 10^{20}\\) FLOPs."})
    assert "numbers" not in kinds(check(docs))
