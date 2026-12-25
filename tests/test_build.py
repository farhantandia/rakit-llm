"""Build the site once and check i18n, navigation, footer, notice, news and mermaid."""
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

NOTICE_EN = "This page is not yet available in English."
AUTHOR = "M Farhan Tandia"


def copy_repo(work: Path) -> Path:
    """Copy what the build needs, so tests never touch the site/ and build/ of the repo."""
    for name in ("zensical.toml", "zensical.en.toml"):
        shutil.copy(ROOT / name, work / name)
    shutil.copytree(ROOT / "overrides", work / "overrides")
    shutil.copytree(ROOT / "docs", work / "docs")
    return work


def build(work: Path) -> Path:
    """Strict build of both languages; returns the site folder."""
    res = subprocess.run([sys.executable, "-m", "scripts.build_site", "--root", str(work)],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    return work / "site"


@pytest.fixture(scope="session")
def site(tmp_path_factory) -> Path:
    return build(copy_repo(tmp_path_factory.mktemp("repo")))


def read(site: Path, rel: str) -> str:
    return (site / rel).read_text(encoding="utf-8")


def test_switch_same_page(site):
    """The language button leads to the same page in the other language, from every page."""
    for page in site.rglob("index.html"):
        links = dict(re.findall(r'<a href="([^"]*)" hreflang="(id|en)"', page.read_text(encoding="utf-8")))
        links = {lang: (page.parent / href / "index.html").resolve() for href, lang in links.items()}
        rel = page.relative_to(site)
        base = rel.relative_to("en") if rel.parts[0] == "en" else rel
        assert links == {"id": (site / base).resolve(), "en": (site / "en" / base).resolve()}, rel
        assert all(p.exists() for p in links.values()), rel


def test_both_configs_same_pages():
    """zensical.toml and zensical.en.toml list the same pages in the same order."""
    def paths(item):
        if isinstance(item, str):
            return [item]
        if isinstance(item, dict):
            item = list(item.values())
        return [p for x in item for p in paths(x)]
    id_cfg, en_cfg = (tomllib.loads((ROOT / f).read_text(encoding="utf-8"))["project"]
                      for f in ("zensical.toml", "zensical.en.toml"))
    assert paths(id_cfg["nav"]) == paths(en_cfg["nav"])
    assert id_cfg["theme"]["features"] == en_cfg["theme"]["features"]
    assert id_cfg["markdown_extensions"] == en_cfg["markdown_extensions"]


def test_sidebar_sections(site):
    id_html = read(site, "index.html")
    en_html = read(site, "en/index.html")
    for title in ["Beranda", "Teori", "Lab", "News"]:
        assert title in id_html, title
    for title in ["Home", "Theory", "Lab", "News"]:
        assert title in en_html, title
    assert 'href="pipeline/' not in id_html and 'href="pipeline/' not in en_html


def test_untranslated_notice(site):
    html = read(site, "en/assets/SOURCES/index.html")   # SOURCES.md exists only in Indonesian
    assert "Sumber gambar" in html
    assert NOTICE_EN in html
    # a translated page must not show the notice
    assert NOTICE_EN not in read(site, "en/lab/index.html")


def test_footer_author(site):
    pages = [p for p in site.rglob("*.html") if p.name != "404.html" or True]
    assert pages
    for p in pages:
        assert AUTHOR in p.read_text(encoding="utf-8"), p


def test_news_index_empty(site):
    assert "Edisi pertama segera" in read(site, "news/index.html")
    assert "First issue coming soon" in read(site, "en/news/index.html")


def test_mermaid_both_languages(site):
    for rel in ["index.html", "en/index.html"]:
        assert '<pre class="mermaid">' in read(site, rel), rel


def test_specs_not_published(site):
    assert not (site / "superpowers").exists()
    assert not list(site.rglob("*design*"))


def test_downloadable_prepare_data_matches_script():
    assert (ROOT / "docs/downloads/prepare_data.py").read_bytes() == (ROOT / "scripts/prepare_data.py").read_bytes()


@pytest.mark.parametrize("page,id_title,en_title", [
    ("modul0", "Modul 0 · GPU dan alat ukur", "Module 0 · GPU and measuring tools"),
    ("modul1", "Modul 1 · Tokenizer", "Module 1 · Tokenizer"),
    ("modul2a", "Modul 2A · GPT mini pertama", "Module 2A · A first mini GPT"),
    ("modul2b", "Modul 2B · Positional encoding", "Module 2B · Positional encoding"),
    ("modul3", "Modul 3 · Attention", "Module 3 · Attention"),
    ("modul4", "Modul 4 · Normalisasi", "Module 4 · Normalization"),
    ("modul5", "Modul 5 · Feed-forward network", "Module 5 · Feed-forward network"),
    ("modul6", "Modul 6 · Resep training", "Module 6 · Training recipe"),
    ("modul7", "Modul 7 · Penutup", "Module 7 · Wrap-up"),
    ("modul8", "Modul 8 · Evaluasi LLM dan agent", "Module 8 · Evaluating LLMs and agents"),
    ("modul9", "Modul 9 · Diffusion LLM", "Module 9 · Diffusion LLMs"),
])
def test_lab_page_in_nav_both_languages(site, page, id_title, en_title):
    assert id_title in read(site, "lab/index.html")
    assert en_title in read(site, "en/lab/index.html")
    assert (site / "lab" / page / "index.html").exists()
    assert (site / "en" / "lab" / page / "index.html").exists()


def test_chart_language_per_build(site):
    assert "di RTX 4050" in read(site, "assets/charts/modul0_matmul.svg")
    assert "on RTX 4050" in read(site, "en/assets/charts/modul0_matmul.svg")


def test_news_issue_listed(tmp_path):
    """Issue pages news/YYYY-MM.md(.en) appear on the News index, newest first, without editing nav."""
    work = copy_repo(tmp_path)
    news = work / "docs" / "news"
    for stem, id_title, en_title in [("2098-12", "News · Desember 2098", "News · December 2098"),
                                     ("2099-01", "News · Januari 2099", "News · January 2099")]:
        (news / f"{stem}.md").write_text(f"# {id_title}\n\nIsi.\n", encoding="utf-8")
        (news / f"{stem}.en.md").write_text(f"# {en_title}\n\nBody.\n", encoding="utf-8")
    out = build(work)
    id_html = (out / "news/index.html").read_text(encoding="utf-8")
    en_html = (out / "en/news/index.html").read_text(encoding="utf-8")
    assert 0 < id_html.index("Januari 2099") < id_html.index("Desember 2098")
    assert 0 < en_html.index("January 2099") < en_html.index("December 2098")
    assert "Edisi pertama segera" not in id_html and "First issue coming soon" not in en_html
    assert 'href="2099-01/"' in id_html and 'href="2099-01/"' in en_html
    assert (out / "news/2099-01/index.html").exists() and (out / "en/news/2099-01/index.html").exists()


LIVE = ["modul0", "modul1", "modul2a", "modul2b", "modul3", "modul4", "modul5", "modul6", "modul7", "modul8", "modul9"]


def test_home_learning_map(site):
    """Home maps Modul 0 → 9, links theory pages, the lab map and Modul 0, in both languages."""
    for rel, m in [("index.html", "Modul"), ("en/index.html", "Module")]:
        html = read(site, rel)
        assert f"{m} 3" in html and f"{m} 7" in html and f"{m} 9" in html and "Rakit LLM" in html
        assert "Pipeline" not in html
        assert 'href="lab/modul0/"' in html and 'href="lab/"' in html
        assert AUTHOR in html


def test_lab_index_lists_every_module(site):
    """Lab map links every published module."""
    for rel, m in [("lab/index.html", "Modul"), ("en/lab/index.html", "Module")]:
        html = read(site, rel)
        for page in LIVE:
            assert f'href="{page}/"' in html, (rel, page)


def test_readme_both_languages():
    for name, other in [("README.md", "README.en.md"), ("README.en.md", "README.md")]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert AUTHOR in text and "CC BY 4.0" in text and "MIT" in text
        assert f"]({other})" in text
        assert "scripts.build_site --serve" in text


TEORI = [
    ("fondasi", "Fondasi transformer & LLM", "Transformer & LLM foundations"),
    ("training", "Training bertahap", "Staged training"),
    ("rl", "Reinforcement learning untuk LLM", "Reinforcement learning for LLMs"),
    ("sistem", "Sistem training dan inference LLM", "LLM training and inference systems"),
    ("agents", "RAG, tool calling, dan AI agents", "RAG, tool calling, and AI agents"),
    ("evaluasi", "Evaluasi LLM dan agent", "Evaluating LLMs and agents"),
    ("diffusion", "Diffusion LLM", "Diffusion LLMs"),
]
TEORI_DONE = ["fondasi", "training", "rl", "sistem", "agents", "evaluasi", "diffusion"]   # pages whose content is written


def test_teori_in_sidebar_before_lab(site):
    for rel, title in [("index.html", "Teori"), ("en/index.html", "Theory")]:
        html = read(site, rel)
        assert title in html
        assert re.search(r'href="(\./)?teori/"', html).start() < re.search(r'href="(\./)?lab/"', html).start(), rel


@pytest.mark.parametrize("page,id_title,en_title", TEORI)
def test_teori_page_in_nav_both_languages(site, page, id_title, en_title):
    from html import escape
    assert escape(id_title) in read(site, "teori/index.html")
    assert escape(en_title) in read(site, "en/teori/index.html")
    assert (site / "teori" / page / "index.html").exists()
    assert (site / "en" / "teori" / page / "index.html").exists()


@pytest.mark.parametrize("page", TEORI_DONE)
def test_teori_page_credits_cme295(site, page):
    for rel in [f"teori/{page}/index.html", f"en/teori/{page}/index.html"]:
        html = read(site, rel)
        assert "CME295" in html and 'href="https://cme295.stanford.edu' in html, rel
        assert "<details" in html, rel   # self-check questions
        refs = html[html.index('id="referensi"' if not rel.startswith("en/") else 'id="references"'):]
        assert "arxiv.org/abs/" in refs, rel   # paper references with links


def test_home_lists_literature_label(site):
    assert "Literatur" in read(site, "index.html")
    assert "Literature" in read(site, "en/index.html")


def test_math_renders_both_languages(site):
    """Pages with formulas load MathJax and its config, so $$…$$ is typeset instead of shown raw."""
    for rel in ["lab/modul2b/index.html", "en/lab/modul2b/index.html"]:
        html = read(site, rel)
        assert 'class="arithmatex"' in html, rel
        assert "mathjax.js" in html and "tex-mml-chtml.js" in html, rel
    assert (site / "javascripts" / "mathjax.js").exists()


def test_illustrations_exist_and_load(site):
    """Every data-viz placeholder names an illustration defined in viz.js, and pages load viz.js and viz.css."""
    js = (ROOT / "docs/javascripts/viz.js").read_text(encoding="utf-8")
    defined = set(re.findall(r"^  (\w+): function", js, re.M)) | set(re.findall(r"^  VIZ\.(\w+) =", js, re.M))
    used = set()
    for md in (ROOT / "docs").rglob("*.md"):
        used |= set(re.findall(r'data-viz="(\w+)"', md.read_text(encoding="utf-8")))
    assert used, "no illustrations placed"
    assert used <= defined, used - defined
    for rel in ["index.html", "en/index.html", "lab/modul3/index.html", "en/teori/sistem/index.html"]:
        html = read(site, rel)
        assert "viz.js" in html and "viz.css" in html and 'class="viz"' in html, rel
    assert (site / "javascripts" / "viz.js").exists() and (site / "stylesheets" / "viz.css").exists()


def test_site_name(site):
    for rel in ["index.html", "en/index.html"]:
        assert "<title>Rakit LLM" in read(site, rel) or "Rakit LLM</title>" in read(site, rel), rel
