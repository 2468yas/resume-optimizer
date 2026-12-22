"""Tests for semantic scoring (matcher.py plugged into the main report).

None of these load the real model: the fake_model / broken_model fixtures in
conftest.py swap it out.
"""

import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import matcher
from backend.app.analyzer import SEMANTIC_WEIGHT, analyze
from backend.app.cli import main as cli_main
from backend.app.main import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "eval" / "samples"
client = TestClient(app)

RESUME = """EXPERIENCE
- Wrote unit tests with pytest for the billing service
- Built REST APIs in Flask backed by PostgreSQL
"""

JOB = """Requirements
- Experience writing unit tests with pytest
- Build REST APIs on top of PostgreSQL
- Experience with Kafka streaming pipelines
"""


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


@pytest.fixture
def job():
    return (SAMPLES / "sample_job.txt").read_text()


# ---------- matcher ----------

def test_importing_matcher_doesnt_load_torch():
    # the whole point of the lazy load: the API and CLI start fast when semantic is off.
    # fresh python process so other tests can't pollute sys.modules
    code = (
        "import sys, backend.app.matcher, backend.app.main; "
        "print('sentence_transformers' in sys.modules or 'torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_get_model_loads_once(monkeypatch):
    # fake sentence_transformers module that counts how many models get built
    built = []
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = lambda name: built.append(name) or f"model:{name}"
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    matcher.get_model.cache_clear()
    try:
        assert matcher.get_model() == "model:all-MiniLM-L6-v2"
        assert matcher.get_model() == "model:all-MiniLM-L6-v2"
        assert built == ["all-MiniLM-L6-v2"]  # second call reused the cached one
    finally:
        matcher.get_model.cache_clear()  # don't leave the fake cached for anyone else


def test_split_lines_skips_headers_and_junk():
    lines = matcher.split_lines("EXPERIENCE\n- Built REST APIs in Flask\n\nshort line\nTechnical Skills\n")
    assert lines == ["Built REST APIs in Flask"]


def test_to_percent_is_clamped():
    assert matcher.to_percent(0.0) == 0
    assert matcher.to_percent(1.0) == 100
    assert matcher.to_percent((matcher.SCORE_FLOOR + matcher.SCORE_CEIL) / 2) == 50


def test_match_pairs_requirements_with_closest_bullet(fake_model):
    res = matcher.match(RESUME, JOB)
    by_req = {m["requirement"]: m for m in res["matches"]}

    assert res["total"] == 3
    assert "pytest" in by_req["Experience writing unit tests with pytest"]["best_bullet"]
    assert "Flask" in by_req["Build REST APIs on top of PostgreSQL"]["best_bullet"]
    # nothing on the resume talks about kafka -> weak spot
    assert [m["requirement"] for m in res["weak_spots"]] == ["Experience with Kafka streaming pipelines"]
    assert res["covered"] == 2
    assert 0 <= res["percent"] <= 100


def test_match_with_nothing_to_compare_skips_the_model(broken_model):
    # broken_model raises if anyone tries to load it, so this also proves no load happened
    res = matcher.match("", JOB)
    assert res["percent"] is None and res["matches"] == []


# ---------- analyzer ----------

def test_semantic_off_by_default_and_never_loads_model(broken_model, resume, job):
    report = analyze(resume, job)
    assert report["semantic"] is None
    assert report["scores"]["semantic_match"] is None
    assert report["scores"]["overall"] == report["scores"]["keyword_overall"]


def test_semantic_on_blends_into_overall(fake_model, resume, job):
    report = analyze(resume, job, semantic=True)
    s, sem = report["scores"], report["semantic"]

    assert sem["error"] is None
    assert sem["total"] > 0 and len(sem["matches"]) == sem["total"]
    assert s["semantic_match"] == sem["score"]
    expected = (1 - SEMANTIC_WEIGHT) * s["keyword_overall"] + SEMANTIC_WEIGHT * s["semantic_match"]
    assert abs(s["overall"] - expected) <= 1  # each part is rounded separately
    # keyword half of the report is untouched by semantic scoring
    plain = analyze(resume, job)
    assert plain["skills"] == report["skills"] and plain["keywords"] == report["keywords"]


def test_weak_spots_become_suggestions(fake_model):
    report = analyze(RESUME, JOB, semantic=True)
    assert any("Kafka streaming pipelines" in tip and "Nothing on your resume" in tip
               for tip in report["suggestions"])


def test_model_failure_falls_back_to_keyword_report(broken_model, resume, job):
    report = analyze(resume, job, semantic=True)
    assert report["semantic"]["score"] is None
    assert "ImportError" in report["semantic"]["error"]
    assert report["scores"]["overall"] == report["scores"]["keyword_overall"]
    assert report["skills"]["matched"]  # the rest of the report still works


# ---------- API ----------

def test_api_text_endpoint_semantic(fake_model, resume, job):
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job, "semantic": True})
    assert r.status_code == 200
    body = r.json()
    assert body["semantic"]["total"] > 0
    assert body["scores"]["semantic_match"] is not None


def test_api_form_endpoint_semantic(fake_model, resume, job):
    r = client.post(
        "/analyze",
        data={"job_text": job, "semantic": "true"},
        files={"resume": ("resume.txt", resume.encode(), "text/plain")},
    )
    assert r.status_code == 200
    assert r.json()["semantic"]["matches"]


def test_api_semantic_off_by_default(broken_model, resume, job):
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job})
    assert r.status_code == 200
    assert r.json()["semantic"] is None


def test_api_model_failure_is_not_a_500(broken_model, resume, job):
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job, "semantic": True})
    assert r.status_code == 200
    assert r.json()["semantic"]["error"]


# ---------- CLI ----------

def test_cli_semantic_flag(fake_model, capsys):
    cli_main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "sample_job.txt"), "--semantic"])
    out = capsys.readouterr().out
    assert "semantic match" in out
    assert "requirements your bullets cover" in out


def test_cli_semantic_failure_message(broken_model, capsys):
    cli_main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "sample_job.txt"), "--semantic"])
    assert "semantic scoring skipped" in capsys.readouterr().out
