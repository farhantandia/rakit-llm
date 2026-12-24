import re
from collections import Counter
from pathlib import Path

from scripts.chart_specs import CHARTS
from scripts.make_charts import load_series, main, render

RESULTS = Path(__file__).resolve().parents[1] / "lab_results"
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def texts(svg: Path) -> list[str]:
    return [re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text[^>]*>.*?</text>", svg.read_text(), re.S)]


def numbers(svg: Path) -> Counter:
    return Counter(n.replace(".", "").replace(",", "") for t in texts(svg) for n in NUM.findall(t))


def test_both_languages_written(tmp_path):
    for spec in CHARTS:
        for lang in ("id", "en"):
            p = render(spec, lang, tmp_path, RESULTS)
            assert p == tmp_path / f"{spec.name}.{lang}.svg" and p.exists()


def test_same_data_both_languages(tmp_path):
    for spec in CHARTS:
        a = render(spec, "id", tmp_path, RESULTS)
        b = render(spec, "en", tmp_path, RESULTS)
        assert numbers(a) == numbers(b), spec.name


def test_labels_differ(tmp_path):
    for spec in CHARTS:
        assert spec.labels["id"]["title"] != spec.labels["en"]["title"], spec.name
        assert spec.labels["id"]["title"] in "".join(texts(render(spec, "id", tmp_path, RESULTS)))


def test_id_uses_decimal_comma(tmp_path):
    spec = next(s for s in CHARTS if s.name == "modul2_val_loss")
    t = "".join(texts(render(spec, "id", tmp_path, RESULTS)))
    assert "2,993" in t and "2.993" not in t
    assert "2.993" in "".join(texts(render(spec, "en", tmp_path, RESULTS)))


def test_series_values_from_csv():
    spec = next(s for s in CHARTS if s.name == "modul2_val_loss")
    s = load_series(spec, RESULTS)
    assert dict(s[spec.y if isinstance(spec.y, str) else spec.y[0]]) == {
        "learned": 2.9932, "sinusoidal": 3.0, "rope": 2.9034, "alibi": 2.8949}


def test_duplicate_rows_dropped():
    spec = next(s for s in CHARTS if s.name == "modul1_kamus")
    (_, pts), = load_series(spec, RESULTS).items()
    assert [x for x, _ in pts] == [500, 1000, 2000, 4000]


def test_sources_updated(tmp_path):
    docs = tmp_path / "docs"
    (docs / "assets").mkdir(parents=True)
    src = docs / "assets" / "SOURCES.md"
    src.write_text("| File | Asal | Cara dibuat |\n|---|---|---|\n")
    argv = ["--results", str(RESULTS), "--docs", str(docs)]
    main(argv)
    main(argv)
    rows = [l for l in src.read_text().splitlines() if l.startswith("| assets/charts/")]
    assert len(rows) == 2 * len(CHARTS)
    assert all("make_charts.py" in r for r in rows)


def test_fmt_fixed_decimals():
    from scripts.make_charts import fmt
    assert fmt(3.0, "id", decimals=3) == "3,000"
    assert fmt(2.9932, "en", decimals=3) == "2.993"
    assert fmt(1024, "id", decimals=0) == "1.024"


def test_val_loss_bar_labels_same_decimals(tmp_path):
    from scripts.chart_specs import CHARTS
    from scripts.make_charts import render
    spec = next(c for c in CHARTS if c.name == "modul2_val_loss")
    svg = render(spec, "id", tmp_path).read_text(encoding="utf-8")
    for label in ("2,993", "3,000", "2,903", "2,895"):
        assert label in svg
