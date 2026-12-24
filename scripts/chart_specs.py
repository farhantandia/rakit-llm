"""Which charts the site has. Data always comes from lab_results/*.csv."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class ChartSpec:
    name: str
    csv: str
    kind: Literal["bar", "line"]
    x: str
    y: str | list[str]                     # a list draws one series per column
    group: str | None = None               # line charts: one series per value of this column
    filter: dict[str, object] = field(default_factory=dict)   # value or list of allowed values
    labels: dict[str, dict[str, str]] = field(default_factory=dict)   # lang -> title, x, y
    category_labels: dict[str, dict[str, str]] = field(default_factory=dict)  # lang -> raw -> shown
    extra: list[tuple[str, dict[str, object]]] = field(default_factory=list)  # rows from other CSVs
    log_y: bool = False
    log_x: bool = False
    decimals: int | None = None          # fixed digits for bar labels


CHARTS: list[ChartSpec] = [
    ChartSpec(
        "modul0_matmul", "modul0.csv", "bar", x="dtype", y="tflops",
        labels={"id": {"title": "Matmul 4096 × 4096 di RTX 4050", "x": "dtype", "y": "TFLOPS"},
                "en": {"title": "Matmul 4096 × 4096 on RTX 4050", "x": "dtype", "y": "TFLOPS"}},
    ),
    ChartSpec(
        "modul1_tokenizer", "modul1.csv", "bar", x="metode", y="token_per_kata",
        filter={"eksperimen": "banding_tokenizer"},
        labels={"id": {"title": "Token per kata (lebih kecil = lebih hemat)", "x": "tokenizer", "y": "token per kata"},
                "en": {"title": "Tokens per word (lower = more compact)", "x": "tokenizer", "y": "tokens per word"}},
        category_labels={"en": {"word-level (1.000)": "word-level (1,000)", "word-level (semua)": "word-level (all)",
                                "BPE kita (1.000)": "our BPE (1,000)"}},
    ),
    ChartSpec(
        "modul1_kamus", "modul1.csv", "line", x="ukuran_kamus", y="token_per_kata",
        filter={"eksperimen": "ukuran_kamus"}, log_x=True,
        labels={"id": {"title": "Ukuran kamus BPE vs token per kata", "x": "ukuran kamus", "y": "token per kata"},
                "en": {"title": "BPE vocabulary size vs tokens per word", "x": "vocabulary size", "y": "tokens per word"}},
        category_labels={"id": {"token_per_kata": "BPE kita"}, "en": {"token_per_kata": "our BPE"}},
    ),
    ChartSpec(
        "modul2_bpb", "modul2_bpb.csv", "bar", x="nama", y="bpb", decimals=3,
        labels={"id": {"title": "Bit per byte di data validasi (makin kecil makin baik)", "x": "", "y": "bit per byte"},
                "en": {"title": "Bits per byte on validation data (lower is better)", "x": "", "y": "bits per byte"}},
        category_labels={"id": {"untrained": "belum dilatih", "gzip": "gzip -9", "xz": "xz -9", "learned": "GPT kita"},
                         "en": {"untrained": "untrained", "gzip": "gzip -9", "xz": "xz -9", "learned": "our GPT"}},
    ),
    ChartSpec(
        "modul2_val_loss", "modul2.csv", "bar", x="nama", y="val_loss", decimals=3,
        labels={"id": {"title": "Val loss per positional encoding (3.000 step)", "x": "posisi", "y": "val loss"},
                "en": {"title": "Val loss per positional encoding (3,000 steps)", "x": "position", "y": "val loss"}},
    ),
    ChartSpec(
        "modul2_panjang", "modul2_panjang.csv", "line", x="T_eval", y="val_loss", group="nama",
        filter={"nama": ["sinusoidal", "rope", "alibi"]}, log_x=True,
        labels={"id": {"title": "Dilatih di T=256, dievaluasi lebih panjang", "x": "panjang evaluasi T", "y": "val loss"},
                "en": {"title": "Trained at T=256, evaluated longer", "x": "evaluation length T", "y": "val loss"}},
    ),
    ChartSpec(
        "modul2_copy", "modul2_copy.csv", "line", x="D", y="loss_salin", group="nama",
        labels={"id": {"title": "Copy test: loss bagian salinan vs jarak D", "x": "jarak D (token)", "y": "loss salinan"},
                "en": {"title": "Copy test: loss on the copied part vs distance D", "x": "distance D (tokens)", "y": "copy loss"}},
        category_labels={"en": {"rope polos": "plain rope"}},
    ),
    ChartSpec(
        "modul3_biaya_ms", "modul3_biaya.csv", "line", x="T", y=["manual_ms", "flash_ms"], log_x=True, log_y=True,
        labels={"id": {"title": "Waktu attention fwd+bwd: manual vs flash", "x": "panjang T", "y": "ms (log)"},
                "en": {"title": "Attention fwd+bwd time: manual vs flash", "x": "length T", "y": "ms (log)"}},
        category_labels={"id": {"manual_ms": "manual", "flash_ms": "flash"},
                         "en": {"manual_ms": "manual", "flash_ms": "flash"}},
    ),
    ChartSpec(
        "modul3_biaya_mb", "modul3_biaya.csv", "line", x="T", y=["manual_mb", "flash_mb"], log_x=True, log_y=True,
        labels={"id": {"title": "Memori puncak attention: manual vs flash", "x": "panjang T", "y": "MB (log)"},
                "en": {"title": "Peak attention memory: manual vs flash", "x": "length T", "y": "MB (log)"}},
        category_labels={"id": {"manual_mb": "manual", "flash_mb": "flash"},
                         "en": {"manual_mb": "manual", "flash_mb": "flash"}},
    ),
    ChartSpec(
        "modul3_kv", "modul3.csv", "bar", x="nama", y="val_loss", decimals=3,
        extra=[("modul2.csv", {"nama": "rope"})],
        labels={"id": {"title": "Val loss: MHA, GQA/MQA, sliding window, dan QK-norm", "x": "varian", "y": "val loss"},
                "en": {"title": "Val loss: MHA, GQA/MQA, sliding window and QK-norm", "x": "variant", "y": "val loss"}},
        category_labels={lang: {"rope": "MHA", "gqa2": "GQA-2", "mqa": "MQA", "window64": "window 64", "hybrid64": "hybrid 64",
                                "qknorm": "QK-norm"}
                         for lang in ("id", "en")},
    ),
    ChartSpec(
        "modul3_qknorm", "modul3_qknorm.csv", "bar", x="nama", y="val_loss", decimals=3,
        labels={"id": {"title": "Stress test learning rate tinggi, 1.000 langkah", "x": "learning rate dan QK-norm", "y": "val loss"},
                "en": {"title": "High learning rate stress test, 1,000 steps", "x": "learning rate and QK-norm", "y": "val loss"}},
        category_labels={"id": {"base_lr0.01": "0,01 tanpa", "qknorm_lr0.01": "0,01 QK-norm",
                                "base_lr0.03": "0,03 tanpa", "qknorm_lr0.03": "0,03 QK-norm"},
                         "en": {"base_lr0.01": "0.01 without", "qknorm_lr0.01": "0.01 QK-norm",
                                "base_lr0.03": "0.03 without", "qknorm_lr0.03": "0.03 QK-norm"}},
    ),
]
