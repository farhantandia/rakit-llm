"""Which lab notebooks become downloads, and their public titles.

Wording edits that turn the private lab notebooks into public downloads live in
scripts/download_replacements.local.json (not in git: the keys quote the private text).
Regenerate all after the lab notebooks change: python -m scripts.make_download --all
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

LOCAL_REPLACEMENTS = Path(__file__).with_name("download_replacements.local.json")


@dataclass(frozen=True)
class Download:
    name: str                      # docs/downloads/<name>.ipynb, also the page slug
    notebook: str                  # file in the lab folder
    title: str
    replacements: dict[str, str] = field(default_factory=dict)


def _local() -> dict[str, dict[str, str]]:
    if LOCAL_REPLACEMENTS.exists():
        return json.loads(LOCAL_REPLACEMENTS.read_text(encoding="utf-8"))
    return {}


_R = _local()
_SPECS = [
    ("modul0", "modul0_gpu_set.ipynb", "Modul 0 · GPU dan alat ukur"),
    ("modul1", "modul1_tokenizer.ipynb", "Modul 1 · Tokenizer"),
    ("modul2a", "modul2_gpt_posisi.ipynb", "Modul 2A · GPT mini pertama"),
    ("modul2b", "modul2b_posisi.ipynb", "Modul 2B · Positional encoding"),
    ("modul3", "modul3_attention.ipynb", "Modul 3 · Attention"),
    ("modul4", "modul4_norm.ipynb", "Modul 4 · Normalisasi"),
    ("modul5", "modul5_ffn.ipynb", "Modul 5 · Feed-forward network"),
    ("modul6", "modul6_training.ipynb", "Modul 6 · Resep training"),
    ("modul7", "modul7_penutup.ipynb", "Modul 7 · Penutup"),
    ("modul8", "modul_eval_l7.ipynb", "Modul 8 · Evaluasi LLM dan agent"),
    ("modul9", "modul8_diffusion.ipynb", "Modul 9 · Diffusion LLM"),
]
DOWNLOADS: list[Download] = [Download(n, nb, t, _R.get(n, {})) for n, nb, t in _SPECS]
