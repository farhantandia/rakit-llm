"""Render every chart in chart_specs.CHARTS as <name>.id.svg and <name>.en.svg from the lab CSVs.

Usage: python scripts/make_charts.py [--results lab_results] [--docs docs]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from scripts.chart_specs import CHARTS, ChartSpec  # noqa: E402

plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "rakit-llm", "font.size": 11})


def fmt(v: float, lang: str, decimals: int | None = None) -> str:
    """2.9932 -> '2,9932' (id) / '2.9932' (en); 1024 -> '1.024' (id) / '1,024' (en).
    decimals fixes the digits after the point (3.0, 3 -> '3,000')."""
    v = float(v)
    if decimals is not None:
        s = f"{v:,.{decimals}f}"
    else:
        s = f"{int(v):,}" if v.is_integer() else f"{v:.4f}".rstrip("0").rstrip(".")
    return s.translate(str.maketrans({",": ".", ".": ","})) if lang == "id" else s


def _num(s: str) -> float | int:
    f = float(s)
    return int(f) if f.is_integer() else f


def _rows(results: Path, name: str, flt: dict[str, object]) -> list[dict[str, str]]:
    with open(results / name, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    def ok(r):
        return all(r.get(k) in (v if isinstance(v, list) else [v]) for k, v in flt.items())
    return [r for r in rows if ok(r)]


def load_series(spec: ChartSpec, results: Path) -> dict[str, list[tuple]]:
    rows = _rows(results, spec.csv, spec.filter)
    for name, flt in spec.extra:
        rows = _rows(results, name, flt) + rows
    ys = spec.y if isinstance(spec.y, list) else [spec.y]
    series: dict[str, list[tuple]] = {}
    for r in rows:
        x = r[spec.x] if spec.kind in ("bar", "dot") else _num(r[spec.x])
        for col in ys:
            if not r.get(col):
                continue
            key = r[spec.group] if spec.group else col
            pt = (x, _num(r[col]))
            if pt not in series.setdefault(key, []):      # drop rows logged twice
                series[key].append(pt)
    return series


def render(spec: ChartSpec, lang: str, out_dir: Path, results: Path = Path("lab_results")) -> Path:
    series = load_series(spec, results)
    lab, names = spec.labels[lang], spec.category_labels.get(lang, {})
    show = lambda raw: names.get(raw, raw)
    fig, ax = plt.subplots(figsize=(7, 4))
    if spec.kind == "bar":
        (pts,) = series.values()
        cats = [show(x) for x, _ in pts]
        bars = ax.bar(cats, [y for _, y in pts], color="#3f51b5")
        for b, (_, y) in zip(bars, pts):
            ax.annotate(fmt(y, lang, spec.decimals), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=9)
        if len(cats) > 4:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    elif spec.kind == "dot":                     # position, not length, shows the value: the axis need not start at 0
        (pts,) = series.values()
        base = dict(pts)[spec.baseline]
        ax.axvspan(base - spec.noise, base + spec.noise, color="#9e9e9e", alpha=0.25, lw=0, label=lab["noise"])
        ax.axvline(base, color="#616161", ls="--", lw=1.2, label=lab["base"])
        ax.scatter([y for _, y in pts], range(len(pts)), s=70, color="#3f51b5", zorder=3)
        for i, (_, y) in enumerate(pts):
            ax.annotate(fmt(y, lang, spec.decimals), (y, i), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=10)
        ax.set_yticks(range(len(pts)), [show(x) for x, _ in pts])
        ax.set_ylim(len(pts) - 0.5, -0.7)        # first row on top
        ax.margins(x=0.12)
        ax.legend(loc="lower right", fontsize=9)
    else:
        for key, pts in series.items():
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", label=show(key))
        if spec.log_x:
            ax.set_xscale("log", base=2)
        xs = sorted({x for pts in series.values() for x, _ in pts})
        ax.set_xticks(xs)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, lang)))
        ax.legend()
    if spec.log_y:
        ax.set_yscale("log")
    elif spec.kind == "dot":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(round(v, 4), lang)))
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(round(v, 4), lang)))
    ax.set_title(lab["title"])
    ax.set_xlabel(lab["y"] if spec.kind == "dot" else lab["x"])
    ax.set_ylabel(lab["x"] if spec.kind == "dot" else lab["y"])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec.name}.{lang}.svg"
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


def _update_sources(sources: Path, rows: list[str]) -> None:
    text = sources.read_text(encoding="utf-8") if sources.exists() else ""
    new = [r for r in rows if r.split("|")[1].strip() not in text]
    if new:
        sources.write_text(text.rstrip("\n") + "\n" + "\n".join(new) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("lab_results"))
    ap.add_argument("--docs", type=Path, default=Path("docs"))
    a = ap.parse_args(argv)
    out = a.docs / "assets" / "charts"
    rows = []
    for spec in CHARTS:
        for lang in ("id", "en"):
            p = render(spec, lang, out, a.results)
            rows.append(f"| assets/charts/{p.name} | own | make_charts.py dari lab_results/{spec.csv} |")
    _update_sources(a.docs / "assets" / "SOURCES.md", rows)


if __name__ == "__main__":
    main()
