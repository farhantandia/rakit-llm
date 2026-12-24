"""Download the raw data the lab notebooks read from Dataset/.

Usage (from the folder you run the notebooks in): python prepare_data.py

Sources, checked against the files used in the lab (same byte size):
- idwiki_part1.parquet = Hugging Face dataset wikimedia/wikipedia, config 20231101.id,
  file train-00001-of-00003.parquet (221,874 articles, columns id/url/title/text).
- tinyshakespeare.txt = karpathy/char-rnn data/tinyshakespeare/input.txt.
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

SOURCES: dict[str, tuple[str, int]] = {
    "idwiki_part1.parquet": (
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.id/train-00001-of-00003.parquet",
        146_487_760,
    ),
    "tinyshakespeare.txt": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        1_115_394,
    ),
}


def prepare(dest: Path = Path("Dataset"), sources: dict[str, tuple[str, int]] = SOURCES) -> list[Path]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (url, size) in sources.items():
        path = dest / name
        out.append(path)
        if path.exists() and path.stat().st_size == size:
            print(f"ada: {path}")
            continue
        with urlopen(url, timeout=60) as resp:
            if resp.status != 200:
                raise RuntimeError(f"{url}: HTTP {resp.status}")
            data = resp.read()
        if len(data) != size:
            raise RuntimeError(f"{url}: size {len(data)} != expected {size}")
        path.write_bytes(data)
        print(f"diunduh: {path} ({size:,} byte)")
    return out


if __name__ == "__main__":
    prepare()
