from pathlib import Path

import pytest

from backend.app.analyzer import analyze
from backend.app.keywords import normalize, top_keywords
from backend.app.parsing import UnsupportedFileError, extract_text
from backend.app.sections import split_sections
from backend.app.skills import extract_skills

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


@pytest.fixture
def job():
    return (SAMPLES / "sample_job.txt").read_text()


# ---------- skills ----------

def test_java_doesnt_match_javascript():
    hits = extract_skills("I write JavaScript every day")
    assert "JavaScript" in hits and "Java" not in hits


def test_synonyms_map_to_same_skill():
    hits = extract_skills("Used Postgres, k8s and JS")
    assert {"PostgreSQL", "Kubernetes", "JavaScript"} <= set(hits)


def test_symbols_in_skill_names():
    hits = extract_skills("C/C++, C#, Node.js and .NET")
    assert {"C", "C++", "C#", "Node.js", ".NET"} <= set(hits)


def test_ambiguous_words_need_right_case():
    hits = extract_skills("ready to go and do R&D on the rest of it")
    assert "Go" not in hits and "R" not in hits and "REST APIs" not in hits
    assert "Go" in extract_skills("services written in Go")


def test_longer_skill_wins_overlap():
    hits = extract_skills("Built apps in React Native")
    assert "React Native" in hits and "React" not in hits


# ---------- keywords ----------

def test_normalize_plurals():
    assert normalize("apis") == "api"
    assert normalize("services") == "service"
    assert normalize("access") == "access"
    assert normalize("latencies") == "latency"


def test_repeated_terms_rank_high(job):
    terms = [t for t, _ in top_keywords(job, k=10)]
    assert "payment" in terms


def test_empty_job_doesnt_crash():
    assert top_keywords("") == []


# ---------- sections ----------

def test_sections_found(resume):
    secs = split_sections(resume)
    assert {"education", "skills", "experience", "projects"} <= set(secs)
    assert "Alex Rivera" in secs["header"]


# ---------- full analysis ----------

def test_full_report(resume, job):
    report = analyze(resume, job)
    matched = {r["skill"] for r in report["skills"]["matched"]}
    missing = {r["skill"] for r in report["skills"]["missing"]}

    assert {"Python", "Docker", "AWS", "PostgreSQL"} <= matched
    assert {"Kubernetes", "Kafka", "Go"} <= missing
    # resume says Postgres, posting says PostgreSQL -> flagged as a wording mismatch
    pg = next(r for r in report["skills"]["matched"] if r["skill"] == "PostgreSQL")
    assert pg["synonym"] is True

    missing_kw = {r["keyword"] for r in report["keywords"]["missing"]}
    assert "payment" in missing_kw
    assert 0 < report["scores"]["overall"] < 100
    assert report["suggestions"]


def test_parsing_txt_and_bad_type(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("hello   world\u00a0\n\n\n\nbye")
    assert extract_text(f) == "hello world \n\nbye"
    with pytest.raises(UnsupportedFileError):
        extract_text(b"abc", filename="resume.pages")


def test_parsing_docx(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("EXPERIENCE")
    d.add_paragraph("Built REST APIs in Flask")
    path = tmp_path / "r.docx"
    d.save(path)
    text = extract_text(path)
    assert "Flask" in extract_skills(text)


def test_contractions_dont_make_junk_tokens():
    from backend.app.keywords import tokenize

    assert "ll" not in tokenize("You'll build things we're proud of")
