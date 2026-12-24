import nbformat
import pytest
from pathlib import Path

from scripts.make_download import make_download

FIX = Path(__file__).parent / "fixtures" / "lab.ipynb"


def run(tmp_path, lang="id", src=FIX):
    dst = tmp_path / "out.ipynb"
    make_download(src, dst, title="Modul Uji · Contoh", lang=lang, site_url="https://example.org/")
    return nbformat.read(dst, as_version=4)


def test_outputs_removed(tmp_path):
    nb = run(tmp_path)
    for c in nb.cells:
        if c.cell_type == "code":
            assert c.outputs == []
            assert c.execution_count is None


def test_author_cell_first(tmp_path):
    nb = run(tmp_path)
    head = nb.cells[0]
    assert head.cell_type == "markdown"
    for s in ["M Farhan Tandia", "CC BY 4.0", "Modul Uji · Contoh", "Cara mengutip", "https://example.org/"]:
        assert s in head.source, s
    assert nb.metadata["authors"] == [{"name": "M Farhan Tandia"}]
    en = run(tmp_path, lang="en")
    assert "How to cite" in en.cells[0].source


def test_local_paths_relative(tmp_path):
    nb = run(tmp_path)
    code = nb.cells[2].source
    assert "np.memmap('data/idwiki_train.bin'" in code
    assert "/home/" not in "".join(c.source for c in nb.cells)
    assert "`<venv>/bin/python`" in nb.cells[1].source


def test_unknown_home_path_raises(tmp_path):
    nb = nbformat.read(FIX, as_version=4)
    nb.cells[2].source = "open('/home/someone/secret.txt')"
    bad = tmp_path / "bad.ipynb"
    nbformat.write(nb, bad)
    with pytest.raises(ValueError, match="cell 2"):
        make_download(bad, tmp_path / "o.ipynb", title="x")


def test_source_unchanged_otherwise(tmp_path):
    nb = run(tmp_path)
    src = nbformat.read(FIX, as_version=4)
    assert nb.cells[3].source == src.cells[2].source
    assert len(nb.cells) == len(src.cells) + 1


def test_execution_metadata_stripped(tmp_path):
    nb = run(tmp_path)
    assert "widgets" not in nb.metadata
    assert all("execution" not in c.metadata for c in nb.cells)


def test_replacements_applied(tmp_path):
    dst = tmp_path / "o.ipynb"
    make_download(FIX, dst, title="x", replacements={"Modul uji": "Modul contoh"})
    nb = nbformat.read(dst, as_version=4)
    assert "# Modul contoh" in nb.cells[1].source


def test_replacement_not_found_raises(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        make_download(FIX, tmp_path / "o.ipynb", title="x", replacements={"tidak ada di notebook": "y"})


def test_download_specs_cover_pages():
    from scripts.download_specs import DOWNLOADS
    names = [d.name for d in DOWNLOADS]
    assert len(names) == len(set(names))
    assert {"modul0", "modul1"} <= set(names)


def test_output_is_deterministic(tmp_path):
    make_download(FIX, tmp_path / "a.ipynb", "Lab Test")
    make_download(FIX, tmp_path / "b.ipynb", "Lab Test")
    assert (tmp_path / "a.ipynb").read_bytes() == (tmp_path / "b.ipynb").read_bytes()
