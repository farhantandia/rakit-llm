import io

import pytest

import scripts.prepare_data as pd_mod
from scripts.prepare_data import prepare


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_urlopen(data: bytes, status: int = 200, calls=None):
    def _open(url, timeout=None):
        if calls is not None:
            calls.append(url)
        return FakeResp(data, status)
    return _open


SRC = {"a.txt": ("https://example.org/a.txt", 5)}


def test_writes_dest(tmp_path, monkeypatch):
    monkeypatch.setattr(pd_mod, "urlopen", fake_urlopen(b"hello"))
    (p,) = prepare(tmp_path / "Dataset", SRC)
    assert p.read_bytes() == b"hello"


def test_skips_existing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pd_mod, "urlopen", fake_urlopen(b"hello", calls=calls))
    d = tmp_path / "Dataset"
    d.mkdir()
    (d / "a.txt").write_bytes(b"12345")
    prepare(d, SRC)
    assert calls == []


def test_bad_status_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(pd_mod, "urlopen", fake_urlopen(b"", status=404))
    with pytest.raises(RuntimeError, match="404"):
        prepare(tmp_path, SRC)


def test_size_mismatch_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(pd_mod, "urlopen", fake_urlopen(b"hi"))
    with pytest.raises(RuntimeError, match="size"):
        prepare(tmp_path, SRC)
    assert not (tmp_path / "a.txt").exists()
