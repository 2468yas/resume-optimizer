"""Tests for the bullet quality checker (bullets.py) + how it shows up in the report, API and CLI."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import cli
from backend.app.analyzer import analyze
from backend.app.bullets import (
    METRIC_IDEAS,
    bullet_report,
    check_bullet,
    classify_verb,
    extract_bullets,
    has_metric,
)
from backend.app.main import app

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
client = TestClient(app)


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


@pytest.fixture
def weak_resume():
    return (SAMPLES / "weak_bullets_resume.txt").read_text()


def codes(bullet):
    return {i["code"] for i in bullet["issues"]}


# ---------- verbs ----------

@pytest.mark.parametrize("word", [
    # one or two from each kind of SWE role
    "Built", "Designed", "Deployed",  # backend / general
    "Rendered", "Animated", "Redesigned",  # frontend
    "Fine-tuned", "Trained", "Evaluated",  # ML/AI
    "Ingested", "Visualized", "Forecasted",  # data
    "Parallelized", "Vectorized", "Profiled", "Benchmarked",  # systems/HPC
    "Shipped", "Debugged", "Embedded", "Led", "Wrote", "Sped",  # irregular / doubled letters
])
def test_strong_past_verbs(word):
    base, strength, tense = classify_verb(word)
    assert strength == "strong" and tense == "past"


@pytest.mark.parametrize("word,base", [
    ("Builds", "build"), ("Building", "build"), ("Optimizing", "optimize"), ("Shipping", "ship"),
    ("Fixes", "fix"), ("Trains", "train"), ("Apply", "apply"), ("Applies", "apply"),
])
def test_present_tense_forms(word, base):
    assert classify_verb(word)[0] == base
    assert classify_verb(word)[2] == "present"


def test_weak_ok_and_unknown_verbs():
    assert classify_verb("Helped")[1] == "weak"
    assert classify_verb("Utilized")[1] == "weak"
    assert classify_verb("Worked")[1] == "weak"
    assert classify_verb("Maintained")[1] == "ok"
    assert classify_verb("Shortened") == ("shortened", "ok", "past")  # unknown -ed word = probably a verb
    assert classify_verb("Python")[1] == "none"


def test_same_word_both_tenses_is_unknown_tense():
    # "Cut" could be "I cut it" (past) or "cut it" (present), so don't guess
    assert classify_verb("Cut")[2] is None


# ---------- metrics ----------

@pytest.mark.parametrize("text", [
    "served 2k daily users", "cut costs by 30%", "saved $12k a year", "reached a 3.2x speedup",
    "doubled throughput", "trained on millions of rows", "scaled to 64 nodes", "p99 under 120 ms",
])
def test_has_metric(text):
    assert has_metric(text)


@pytest.mark.parametrize("text", [
    "stored files in S3 and ran jobs on EC2", "wrote x86 assembly", "built a GPT-4 chatbot",
    "rewrote the frontend in 2024", "deployed it to production",
])
def test_no_metric(text):
    assert not has_metric(text)


# ---------- single bullet checks ----------

def test_strong_bullet_has_no_issues():
    b = check_bullet("Parallelized a matrix multiply with OpenMP, reaching a 6.1x speedup on 8 cores")
    assert b["issues"] == [] and b["verb_strength"] == "strong" and b["has_metric"]


def test_weak_phrase_at_start_isnt_flagged_twice():
    b = check_bullet("Helped with the migration of 40 services to Kubernetes clusters")
    assert "weak_phrase" in codes(b) and "weak_verb" not in codes(b)


def test_weak_verb_without_phrase():
    b = check_bullet("Used Redis to cache 10k product pages for the storefront team")
    assert "weak_verb" in codes(b)


def test_responsible_for():
    b = check_bullet("Responsible for the CI pipeline that runs 300 builds per day")
    assert "weak_phrase" in codes(b)
    assert "no_verb" not in codes(b)  # the weak phrase message already covers the opener


def test_vague_words():
    assert "weak_phrase" in codes(check_bullet("Built various internal tools for 3 different teams at work"))
    assert "weak_phrase" in codes(check_bullet("Wrote Python, SQL, Bash, etc. for 5 data pipelines in prod"))


def test_no_verb():
    b = check_bullet("Docker-based pipeline for nightly model retraining on 2 GPUs")
    assert "no_verb" in codes(b)


def test_length_checks():
    assert "too_short" in codes(check_bullet("Built a 2 page site"))
    long = "Built " + " ".join(["a really long bullet that keeps going"] * 6) + " for 10 users"
    assert "too_long" in codes(check_bullet(long))


def test_pronouns_but_not_io():
    assert "pronoun" in codes(check_bullet("Built my own key-value store in Rust handling 50k ops/sec"))
    io = check_bullet("Reduced disk I/O by 35% by batching writes in the storage layer")
    assert "pronoun" not in codes(io)


def test_metric_tip_depends_on_role():
    ml = check_bullet("Trained a sentiment model on product reviews for the support team", role="ml")
    hpc = check_bullet("Trained a sentiment model on product reviews for the support team", role="systems")
    ml_msg = next(i["message"] for i in ml["issues"] if i["code"] == "no_metric")
    hpc_msg = next(i["message"] for i in hpc["issues"] if i["code"] == "no_metric")
    assert "F1" in ml_msg and "GFLOPS" in hpc_msg


# ---------- finding bullets ----------

def test_extract_bullets_from_sample(resume):
    bullets = extract_bullets(resume)
    assert len(bullets) == 5
    assert {b["section"] for b in bullets} == {"experience", "projects"}
    assert bullets[0]["entry"].startswith("Software Engineering Intern")
    assert not any(b["current"] for b in bullets)
    # education / skills lines aren't bullets
    assert not any("Coursework" in b["text"] or "Languages" in b["text"] for b in bullets)


def test_wrapped_line_joins_previous_bullet(weak_resume):
    bullets = extract_bullets(weak_resume)
    profiled = next(b for b in bullets if b["text"].startswith("Profiled"))
    assert profiled["text"].endswith("over a whole semester")


def test_current_role_detected(weak_resume):
    bullets = extract_bullets(weak_resume)
    assert next(b for b in bullets if b["text"].startswith("Builds Airflow"))["current"]
    assert not next(b for b in bullets if b["text"].startswith("Trains PyTorch"))["current"]


def test_bullets_without_symbols():
    # PDF exports sometimes lose the bullet symbols
    text = "EXPERIENCE\nBackend Intern - Acme (2025)\nBuilt a REST API in Go serving 3k users\n" \
           "Responsible for the on-call rotation\nAcme is a fake company\n"
    bullets = extract_bullets(text)
    assert [b["text"][:5] for b in bullets] == ["Built", "Respo"]
    assert bullets[0]["entry"] == "Backend Intern - Acme (2025)"


def test_no_section_headers_still_finds_bullets():
    bullets = extract_bullets("Some Person\n- Built a thing for 20 people\n- Fixed 12 bugs in the parser\n")
    assert len(bullets) == 2


# ---------- tense ----------

def test_present_tense_in_past_role_flagged():
    text = "EXPERIENCE\nIntern - Acme (2024 - 2025)\n- Builds dashboards in React for 200 internal users\n"
    b = bullet_report(text)["bullets"][0]
    tense_issue = next(i for i in b["issues"] if i["code"] == "tense")
    assert "Built" in tense_issue["message"]


def test_current_role_can_be_present_tense():
    text = ("EXPERIENCE\nEngineer - Acme (2025 - Present)\n"
            "- Builds dashboards in React for 200 internal users\n"
            "- Maintains 3 Go services handling 1k req/s\n")
    assert all("tense" not in codes(b) for b in bullet_report(text)["bullets"])


def test_current_role_mixed_tense_flags_minority(weak_resume):
    report = bullet_report(weak_resume)
    by_start = {b["text"].split()[0]: b for b in report["bullets"]}
    assert "tense" in codes(by_start["Optimized"])  # the one past-tense bullet in a present-tense role
    assert "tense" not in codes(by_start["Builds"])
    assert report["tense"] == "mixed"


# ---------- full report ----------

def test_report_on_good_sample(resume):
    r = bullet_report(resume, role="backend")
    assert r["total"] == 5 and r["strong_starts"] == 5 and r["with_metrics"] == 2
    assert r["tense"] == "past"
    assert r["score"] >= 80
    assert r["metric_ideas"] == METRIC_IDEAS["backend"]
    assert r["tips"][0].startswith("3 of 5 bullets have no numbers")


def test_weak_sample_scores_lower(resume, weak_resume):
    weak = bullet_report(weak_resume)
    assert weak["score"] < bullet_report(resume)["score"]
    worst = min(weak["bullets"], key=lambda b: b["score"])
    assert worst["text"].startswith("I was involved")
    assert any("weak or vague wording" in t for t in weak["tips"])
    assert any('using "I"' in t for t in weak["tips"])


def test_overused_verb():
    text = "PROJECTS\n" + "".join(f"- Built tool number {i} for 10 users at the lab\n" for i in range(4))
    r = bullet_report(text)
    assert r["overused_verbs"] == [{"verb": "Built", "count": 4}]
    assert any('start with "Built"' in t for t in r["tips"])


def test_singular_tip_grammar():
    r = bullet_report("EXPERIENCE\nIntern (2024)\n- I built 3 dashboards for the 12 person sales team\n")
    assert '1 bullet using "I"' in " ".join(r["tips"])


def test_no_bullets():
    r = bullet_report("SKILLS\nPython, SQL\n")
    assert r["score"] is None and r["total"] == 0 and r["tips"]


def test_unknown_role_falls_back_to_general(resume):
    assert bullet_report(resume, role="astronaut")["metric_ideas"] == METRIC_IDEAS["general"]


# ---------- analyzer / API / CLI ----------

def test_analyze_includes_bullets(weak_resume):
    job = (SAMPLES / "jobs" / "data.txt").read_text()
    report = analyze(weak_resume, job)
    assert report["bullets"]["total"] == 14
    # role was detected as data, so the metric ideas follow it
    assert report["role"]["id"] == "data"
    assert report["bullets"]["metric_ideas"] == METRIC_IDEAS["data"]
    assert report["bullets"]["tips"][0] in report["suggestions"]


def test_api_bullets_endpoint(weak_resume):
    r = client.post("/bullets", json={"resume_text": weak_resume, "role": "ml"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 14 and 0 < body["score"] < 100
    assert body["metric_ideas"] == METRIC_IDEAS["ml"]
    assert all({"code", "message"} <= set(i) for b in body["bullets"] for i in b["issues"])


def test_api_bullets_auto_role_means_general(resume):
    r = client.post("/bullets", json={"resume_text": resume, "role": "auto"})
    assert r.status_code == 200 and r.json()["metric_ideas"] == METRIC_IDEAS["general"]


def test_api_bullets_bad_input():
    assert client.post("/bullets", json={"resume_text": "x", "role": "astronaut"}).status_code == 422
    assert client.post("/bullets", json={"resume_text": "   "}).status_code == 422


def test_api_analyze_text_has_bullets(resume):
    job = (SAMPLES / "sample_job.txt").read_text()
    r = client.post("/analyze/text", json={"resume_text": resume, "job_text": job})
    assert r.status_code == 200 and r.json()["bullets"]["total"] == 5


def test_cli_bullets_mode(capsys):
    assert cli.main([str(SAMPLES / "weak_bullets_resume.txt"), "--bullets", "--role", "systems"]) == 0
    out = capsys.readouterr().out
    assert "bullet quality" in out and "I was involved" in out and "GFLOPS" in out


def test_cli_bullets_json(capsys):
    cli.main([str(SAMPLES / "sample_resume.txt"), "--bullets", "--json"])
    assert json.loads(capsys.readouterr().out)["total"] == 5


def test_cli_full_report_shows_bullets(capsys):
    cli.main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "sample_job.txt")])
    assert "bullet quality" in capsys.readouterr().out
