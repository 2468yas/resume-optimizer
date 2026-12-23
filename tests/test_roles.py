"""Tests for role presets: new skills, role detection, the role block in the report, API + CLI."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import cli
from backend.app.analyzer import analyze
from backend.app.main import app
from backend.app.roles import PRESETS, ROLE_IDS, detect_role, role_report
from backend.app.skills import extract_skills
from backend.app.skills_db import SKILLS

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
JOBS = SAMPLES / "jobs"
ROLES = ["backend", "frontend", "fullstack", "ml", "data", "systems"]
client = TestClient(app)


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


# ---------- presets + new skills ----------

def test_all_six_roles_exist():
    assert list(PRESETS) == ROLES
    assert ROLE_IDS == ["auto", *ROLES]


@pytest.mark.parametrize("role", ROLES)
def test_preset_skills_are_in_the_taxonomy(role):
    # a typo here would silently never match anything
    unknown = [s for s in PRESETS[role].skills if s not in SKILLS]
    assert unknown == []


@pytest.mark.parametrize("text, skill", [
    ("Dashboards in Grafana and alerts in Prometheus", "Observability"),
    ("Components meet WCAG 2.1 AA", "Accessibility"),
    ("Transform tables with dbt in Snowflake", "dbt"),
    ("Built a retrieval augmented generation demo", "RAG"),
    ("Vectorized loops with AVX-512", "SIMD"),
    ("Ported kernels to HIP", "OpenCL"),
    ("Scheduled jobs on SLURM", "SLURM"),
    ("Wrote firmware for a microcontroller", "Embedded Systems"),
    ("Tracked runs in MLflow", "MLOps"),
])
def test_new_role_skills_are_found(text, skill):
    assert skill in extract_skills(text)


def test_new_ambiguous_words_need_right_case():
    # "hip" and "rag" are normal words, only the all-caps versions are skills
    hits = extract_skills("hurt my hip, grabbed a rag, then went embedded in the sales team")
    assert {"OpenCL", "RAG", "Embedded Systems"}.isdisjoint(hits)


# ---------- detection ----------

@pytest.mark.parametrize("role", ROLES)
def test_sample_postings_detect_their_role(role):
    guess = detect_role((JOBS / f"{role}.txt").read_text())
    assert guess["id"] == role
    assert guess["confidence"] >= 50


def test_original_sample_job_is_backend():
    assert detect_role((SAMPLES / "sample_job.txt").read_text())["id"] == "backend"


@pytest.mark.parametrize("text", ["", "hello world", "Software Engineer\nWe use Python and Git."])
def test_vague_postings_fall_back_to_general(text):
    guess = detect_role(text)
    assert guess["id"] == "general"
    assert guess["confidence"] == 0


def test_frontend_plus_backend_means_fullstack():
    text = (
        "Software Engineer\n"
        "Build features with React on the frontend and Django + PostgreSQL REST APIs on the backend"
    )
    assert detect_role(text)["id"] == "fullstack"


def test_title_outweighs_body():
    # body leans backend-ish, but the title says what the job is
    text = "Frontend Engineer\nYou'll work with our Python and PostgreSQL folks, writing React + CSS."
    assert detect_role(text)["id"] == "frontend"


def test_candidates_cover_every_role_and_add_up():
    guess = detect_role((JOBS / "ml.txt").read_text())
    assert sorted(c["id"] for c in guess["candidates"]) == sorted(ROLES)
    assert 98 <= sum(c["score"] for c in guess["candidates"]) <= 102  # rounding
    assert guess["candidates"][0]["id"] == "ml"


# ---------- role block in the report ----------

def test_role_report_auto(resume):
    job = (JOBS / "data.txt").read_text()
    rep = role_report(job, resume)
    assert rep["id"] == "data" and rep["auto_detected"] is True
    assert rep["confidence"] > 50
    # "usually expected" never repeats what the posting already asked for or what you have
    posting, mine = extract_skills(job), extract_skills(resume)
    assert rep["common_skills_missing"]
    assert all(s not in posting and s not in mine for s in rep["common_skills_missing"])
    assert set(rep["core_skills_on_resume"]) <= set(mine)


def test_role_report_forced(resume):
    rep = role_report((JOBS / "data.txt").read_text(), resume, role="systems")
    assert rep["id"] == "systems"
    assert rep["auto_detected"] is False and rep["confidence"] is None


def test_analyze_has_role_and_tip(resume):
    report = analyze(resume, (JOBS / "frontend.txt").read_text())
    assert report["role"]["id"] == "frontend"
    assert any(t.startswith("Frontend roles usually also want") for t in report["suggestions"])


def test_role_doesnt_change_scores(resume):
    job = (JOBS / "backend.txt").read_text()
    assert analyze(resume, job)["scores"] == analyze(resume, job, role="ml")["scores"]


# ---------- API ----------

def test_get_roles():
    r = client.get("/roles")
    assert r.status_code == 200
    roles = r.json()
    assert [p["id"] for p in roles] == ROLES
    for p in roles:
        assert p["skills"] and p["description"]
        assert (JOBS / p["sample_job"]).exists()


def test_detect_endpoint():
    r = client.post("/roles/detect", json={"job_text": (JOBS / "systems.txt").read_text()})
    assert r.status_code == 200
    assert r.json()["id"] == "systems"


def test_detect_endpoint_blank_is_422():
    assert client.post("/roles/detect", json={"job_text": "   "}).status_code == 422


def test_analyze_text_with_role(resume):
    body = {"resume_text": resume, "job_text": (JOBS / "ml.txt").read_text(), "role": "data"}
    r = client.post("/analyze/text", json=body)
    assert r.status_code == 200
    assert r.json()["role"]["id"] == "data"
    assert r.json()["role"]["auto_detected"] is False


def test_analyze_form_with_role(resume):
    form = {"job_text": "Build APIs in Go", "resume_text": resume, "role": "backend"}
    r = client.post("/analyze", data=form)
    assert r.status_code == 200
    assert r.json()["role"]["id"] == "backend"


def test_bad_role_is_422(resume):
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": "Go", "role": "wizard"})
    assert r.status_code == 422
    assert "unknown role" in r.json()["detail"]
    r = client.post("/analyze", data={"job_text": "Go", "resume_text": resume, "role": "wizard"})
    assert r.status_code == 422


# ---------- CLI ----------

def test_cli_list_roles(capsys):
    assert cli.main(["--list-roles"]) == 0
    out = capsys.readouterr().out
    for role in ROLES:
        assert role in out


def test_cli_role_flag(capsys):
    cli.main([str(SAMPLES / "sample_resume.txt"), str(JOBS / "ml.txt"), "--role", "systems"])
    assert "Systems / HPC (picked by you)" in capsys.readouterr().out


# ---------- sample data hygiene ----------

@pytest.mark.parametrize("path", sorted(JOBS.glob("*.txt")), ids=lambda p: p.name)
def test_sample_postings_have_no_contact_info(path):
    # samples are fake and should stay that way: no emails or phone numbers
    text = path.read_text()
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)
    assert not re.search(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}", text)
