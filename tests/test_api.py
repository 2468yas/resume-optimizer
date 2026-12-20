"""Tests for the FastAPI backend (uses FastAPI's TestClient, no server needed)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import MAX_UPLOAD_BYTES, app

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
client = TestClient(app)


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


@pytest.fixture
def job():
    return (SAMPLES / "sample_job.txt").read_text()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_analyze_with_txt_upload(resume, job):
    r = client.post(
        "/analyze",
        data={"job_text": job},
        files={"resume": ("resume.txt", resume.encode(), "text/plain")},
    )
    assert r.status_code == 200
    body = r.json()
    matched = {row["skill"] for row in body["skills"]["matched"]}
    missing = {row["skill"] for row in body["skills"]["missing"]}
    assert {"Python", "PostgreSQL"} <= matched
    assert "Kubernetes" in missing
    assert 0 < body["scores"]["overall"] < 100
    assert body["suggestions"]


def test_analyze_with_docx_upload(tmp_path, job):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("SKILLS")
    d.add_paragraph("Python, Postgres, Docker, AWS")
    path = tmp_path / "r.docx"
    d.save(path)
    r = client.post(
        "/analyze",
        data={"job_text": job},
        files={"resume": ("r.docx", path.read_bytes(), "application/octet-stream")},
    )
    assert r.status_code == 200
    assert "Docker" in {row["skill"] for row in r.json()["skills"]["matched"]}


def test_analyze_with_pasted_resume_text(resume, job):
    r = client.post("/analyze", data={"job_text": job, "resume_text": resume})
    assert r.status_code == 200
    assert r.json()["sections"]["missing_expected"] == []


def test_upload_and_text_give_same_report(resume, job):
    a = client.post("/analyze", data={"job_text": job, "resume_text": resume}).json()
    b = client.post("/analyze/text", json={"resume_text": resume, "job_text": job}).json()
    assert a == b


def test_top_k_limits_keywords(resume, job):
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job, "top_k": 5})
    kw = r.json()["keywords"]
    assert len(kw["matched"]) + len(kw["missing"]) <= 5


def test_missing_resume_is_422(job):
    r = client.post("/analyze", data={"job_text": job})
    assert r.status_code == 422


def test_missing_job_is_422(resume):
    r = client.post("/analyze", data={"resume_text": resume})
    assert r.status_code == 422


def test_blank_text_is_422(job):
    r = client.post("/analyze/text", json={"resume_text": "   \n ", "job_text": job})
    assert r.status_code == 422
    assert "empty" in r.json()["detail"]


def test_unsupported_file_is_415(job):
    r = client.post(
        "/analyze",
        data={"job_text": job},
        files={"resume": ("resume.pages", b"whatever", "application/octet-stream")},
    )
    assert r.status_code == 415


def test_corrupt_pdf_is_422_not_500(job):
    pytest.importorskip("pdfplumber")
    r = client.post(
        "/analyze",
        data={"job_text": job},
        files={"resume": ("resume.pdf", b"definitely not a pdf", "application/pdf")},
    )
    assert r.status_code == 422


def test_huge_file_is_413(job):
    big = b"a " * (MAX_UPLOAD_BYTES // 2 + 10)
    r = client.post(
        "/analyze",
        data={"job_text": job},
        files={"resume": ("resume.txt", big, "text/plain")},
    )
    assert r.status_code == 413


def test_cors_allows_vite_dev_server():
    r = client.options(
        "/analyze",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
