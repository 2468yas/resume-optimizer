"""Tests for the Plotly chart data (charts.py): skill categories, keywords, sections,
the figures themselves (checked with the real plotly package), the API block and CLI --charts."""

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import pytest
from fastapi.testclient import TestClient

from backend.app import cli
from backend.app.analyzer import analyze
from backend.app.charts import (
    CATEGORY_LABELS,
    MAX_KEYWORD_BARS,
    chart_report,
    charts_html,
    keyword_coverage,
    section_breakdown,
    skill_category_coverage,
)
from backend.app.main import app
from backend.app.roles import PRESETS
from backend.app.sections import split_sections
from backend.app.skills_db import SKILLS

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
client = TestClient(app)


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


def _skill(name, category, job_mentions):
    return {"skill": name, "category": category, "job_mentions": job_mentions}


# ---------- skill coverage by category ----------

def test_category_coverage_is_weighted_by_mentions():
    matched = [_skill("Python", "language", 3), _skill("PyTorch", "ml", 1)]
    missing = [_skill("Go", "language", 1), _skill("CUDA", "systems", 2), _skill("TensorFlow", "ml", 3)]
    rows = {r["category"]: r for r in skill_category_coverage(matched, missing)}

    assert rows["language"]["coverage"] == 75  # 3 of 4 mentions
    assert rows["ml"]["coverage"] == 25  # 1 of 4
    assert rows["systems"]["coverage"] == 0
    assert rows["ml"]["matched"] == ["PyTorch"] and rows["ml"]["missing"] == ["TensorFlow"]
    assert rows["ml"]["label"] == "ML / AI" and rows["systems"]["label"] == "Systems / HPC"


def test_biggest_category_first():
    rows = skill_category_coverage([_skill("React", "frontend", 1)],
                                   [_skill("Kafka", "backend", 2), _skill("gRPC", "backend", 2)])
    assert [r["category"] for r in rows] == ["backend", "frontend"]


def test_every_taxonomy_category_has_a_label():
    categories = {cat for cat, _ in SKILLS.values()}
    assert categories <= set(CATEGORY_LABELS)


def test_no_skills_no_categories():
    assert skill_category_coverage([], []) == []


# ---------- keyword coverage ----------

def test_keywords_sorted_by_importance_and_capped():
    matched = [{"keyword": f"have{i}", "importance": i / 100, "resume_mentions": 1} for i in range(10)]
    missing = [{"keyword": f"miss{i}", "importance": i / 50, "resume_mentions": 0} for i in range(10)]
    rows = keyword_coverage(matched, missing)
    assert len(rows) == MAX_KEYWORD_BARS
    assert rows[0]["keyword"] == "miss9" and rows[0]["on_resume"] is False
    importances = [r["importance"] for r in rows]
    assert importances == sorted(importances, reverse=True)


# ---------- section by section ----------

def test_section_breakdown_finds_skills_and_keywords_per_section():
    text = """Jane Doe
jane@example.com

SKILLS
Python, Kubernetes, React

EXPERIENCE
Backend Intern, Acme
- Built payment APIs in Python handling 2k requests per second
- Cut p99 latency by 40% with Redis caching
"""
    sections = split_sections(text)
    bullets = [{"section": "experience", "score": 90}, {"section": "experience", "score": 70}]
    rows = {r["section"]: r for r in section_breakdown(
        sections, ["Python", "Kubernetes", "Redis", "Java"], ["payment", "latency", "fintech"], bullets)}

    assert "header" not in rows  # name + contact isn't charted
    assert rows["skills"]["skills"] == ["Kubernetes", "Python"]  # React isn't in the posting
    assert rows["experience"]["skills"] == ["Python", "Redis"]  # Kubernetes is only in the skills list
    assert rows["experience"]["keywords"] == ["payment", "latency"]
    assert rows["experience"]["bullets"] == 2 and rows["experience"]["bullet_score"] == 80
    assert rows["skills"]["bullets"] == 0 and rows["skills"]["bullet_score"] is None


def test_sections_keep_resume_order(resume):
    report = analyze(resume, (SAMPLES / "sample_job.txt").read_text())
    assert [r["section"] for r in report["charts"]["sections"]] == report["sections"]["found"]


# ---------- figures ----------

@pytest.mark.parametrize("role", list(PRESETS))
def test_figures_are_valid_plotly_for_every_role(resume, role):
    # go.Figure() raises on any property plotly.js doesn't know, so this catches typos in the specs
    job = (SAMPLES / "jobs" / f"{role}.txt").read_text()
    charts = analyze(resume, job)["charts"]
    assert [f["id"] for f in charts["figures"]] == ["skill_categories", "keywords", "sections"]
    for fig in charts["figures"]:
        go.Figure(fig["figure"])
        assert fig["title"] and fig["description"]
        json.dumps(fig["figure"])  # has to survive the trip to the frontend


def test_category_figure_bars_add_up(resume):
    charts = analyze(resume, (SAMPLES / "jobs" / "backend.txt").read_text())["charts"]
    fig = charts["figures"][0]["figure"]
    have, miss = fig["data"]
    for i, row in enumerate(charts["skill_categories"]):
        assert have["y"][i] == f"{row['label']}  {row['coverage']}%"
        assert have["x"][i] + miss["x"][i] == row["job_mentions"]


def test_empty_charts_are_left_out():
    # a posting with no known skills and no keywords -> nothing to chart, but no crash either
    charts = chart_report({"header": "Jane"}, [], [], [], [], [])
    assert charts == {"skill_categories": [], "keywords": [], "sections": [], "figures": []}
    assert "Nothing to chart" in charts_html(charts)


# ---------- API + CLI ----------

def test_api_report_has_charts(resume):
    job = (SAMPLES / "jobs" / "ml.txt").read_text()
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job})
    assert r.status_code == 200
    charts = r.json()["charts"]
    assert charts["skill_categories"][0]["category"] == "ml"  # an ML posting is mostly ML skills
    assert {f["id"] for f in charts["figures"]} == {"skill_categories", "keywords", "sections"}
    assert all("data" in f["figure"] and "layout" in f["figure"] for f in charts["figures"])


def test_cli_saves_charts_html(tmp_path, capsys):
    out = tmp_path / "charts.html"
    code = cli.main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "jobs" / "systems.txt"),
                     "--charts", str(out)])
    assert code == 0
    html = out.read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("cdn.plot.ly") == 1  # plotly.js loaded once, not once per chart
    for title in ("Skill coverage by category", "Keyword coverage", "Section by section"):
        assert title in html
    captured = capsys.readouterr()
    assert "coverage by skill category" in captured.out  # text version in the normal report
    assert "Systems / HPC" in captured.out
    assert "charts saved to" in captured.err


def test_cli_json_output_stays_valid_with_charts(tmp_path, capsys):
    out = tmp_path / "c.html"
    cli.main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "sample_job.txt"), "--json",
              "--charts", str(out)])
    report = json.loads(capsys.readouterr().out)  # the "saved to" note went to stderr
    assert report["charts"]["figures"] and out.exists()


def test_html_export_says_what_to_install_without_plotly(monkeypatch):
    monkeypatch.setitem(sys.modules, "plotly", None)  # makes `import plotly...` fail
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    monkeypatch.setitem(sys.modules, "plotly.io", None)
    with pytest.raises(RuntimeError, match="pip install plotly"):
        charts_html({"figures": []})
