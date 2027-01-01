"""Tests for the bullet rewrite suggestions (rewrite.py) + how they show up in the report, API and CLI.

The LLM hook never talks to a real model here: tests pass in a fake function, and the
OpenAI-compatible client from llm_from_env() gets a fake urlopen.
"""

import io
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import cli, rewrite
from backend.app.analyzer import analyze
from backend.app.bullets import STRONG_VERBS, _score, check_bullet
from backend.app.classifier import load_dataset
from backend.app.main import app
from backend.app.rewrite import (
    ROLE_METRIC,
    ROLE_VERBS,
    build_prompt,
    clean_llm_output,
    conjugate,
    llm_from_env,
    rewrite_bullet,
    rewrite_report,
)

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
ROLES = ["backend", "frontend", "fullstack", "ml", "data", "systems"]
client = TestClient(app)
PLACEHOLDER = re.compile(r"\[[^\[\]]+\]")
STRONG = "Cut p99 latency by 40% by adding a Redis cache in front of Postgres"  # no issues at all
NUMBER = re.compile(r"(?<![A-Za-z\d.\-])\d[\d,.]*")


@pytest.fixture
def weak_resume():
    return (SAMPLES / "weak_bullets_resume.txt").read_text()


@pytest.fixture
def resume():
    return (SAMPLES / "sample_resume.txt").read_text()


def numbers(text):
    # numbers outside the [placeholders]
    return {n.rstrip(".,") for n in NUMBER.findall(PLACEHOLDER.sub("", text))}


# ---------- verbs ----------

@pytest.mark.parametrize("base,tense,expected", [
    ("build", "past", "Built"), ("optimize", "past", "Optimized"), ("ship", "past", "Shipped"),
    ("fine-tune", "past", "Fine-tuned"), ("build", "present", "Builds"), ("fix", "present", "Fixes"),
    ("apply", "present", "Applies"), ("deploy", "present", "Deploys"),
])
def test_conjugate(base, tense, expected):
    assert conjugate(base, tense) == expected


def test_role_verbs_are_all_strong_verbs():
    # "or start with..." should never suggest a verb the checker itself calls weak
    for role, verbs in ROLE_VERBS.items():
        assert set(verbs) <= set(STRONG_VERBS), role


# ---------- the templates ----------

@pytest.mark.parametrize("before,starts_with", [
    ("Responsible for the development of a REST API for orders", "Developed a REST API for orders"),
    ("Helped with training models", "Trained models"),
    ("Helped build the CI pipeline", "Built the CI pipeline"),
    ("Used Python to build a scraper for job postings", "Built a scraper for job postings with Python"),
    ("I was involved in a website redesign", "Redesigned the website"),
    ("Worked on data cleaning for the survey team", "Cleaned the data for the survey team"),
    ("Dashboard for the sales team in Tableau", "Built a dashboard for the sales team in Tableau"),
    ("Responsible for 3 interns", "Mentored 3 interns"),
    ("In charge of the platform team", "Led the platform team"),
    ("Duties included writing REST endpoints and attending standups",
     "Wrote REST endpoints and attended standups"),
    ("Successfully migrated the service to Kubernetes", "Migrated the service to Kubernetes"),
    ("Utilized TypeScript and Tailwind", "Built [what] with TypeScript and Tailwind"),
    ("Familiar with MPI", "Built [what] with MPI"),
])
def test_weak_openers_become_verbs(before, starts_with):
    after = rewrite_bullet(before)["text"]
    assert after.startswith(starts_with), after


def test_vague_words_become_number_slots():
    rw = rewrite_bullet("Fixed various bugs in the checkout flow, etc.")
    assert rw["text"].startswith("Fixed [N] bugs in the checkout flow")
    assert "etc" not in rw["text"] and "[N]" in rw["placeholders"]


def test_pronouns_dropped():
    rw = rewrite_bullet("My team and I migrated our service to Kubernetes")
    assert rw["text"].startswith("Migrated the service to Kubernetes")
    # "my team and I" hides what you did yourself, so it says so
    assert any("YOUR part" in c for c in rw["changes"])


def test_helper_openers_get_an_honesty_note():
    rw = rewrite_bullet("Worked on the data labeling tool")
    assert rw["text"].startswith("Built the data labeling tool")
    assert any("matches your part" in c for c in rw["changes"])


def test_vague_helper_phrase_does_not_overclaim():
    # no idea what you did at a hackathon, so don't claim you "Built" or "Led" it
    assert rewrite_bullet("Participated in a hackathon")["text"].startswith("Contributed to a hackathon")


def test_long_bullet_loses_its_trailing_clause():
    text = ("Profiled cache misses with perf and reorganized loops to improve memory access patterns, "
            "which took a lot of experimentation across many different block sizes and compiler flags "
            "over a whole semester of late nights")
    rw = rewrite_bullet(text, role="systems")
    assert "which" not in rw["text"]
    assert check_bullet(rw["text"])["words"] <= 32


def test_short_bullet_asks_how():
    assert "[how / with what]" in rewrite_bullet("Fixed CSS bugs")["placeholders"]


def test_strong_bullet_with_a_number_is_left_alone():
    text = "Cut p99 latency from 180 ms to 95 ms by adding a Redis cache in front of Postgres"
    rw = rewrite_bullet(text, role="backend")
    assert rw["text"] is None and rw["score_after"] is None


def test_weak_verb_without_a_template_still_gets_a_note_and_verbs():
    rw = rewrite_bullet("Learned React by reading the docs", role="frontend")
    assert any("still weak" in c for c in rw["changes"])
    assert rw["alt_verbs"] and "Built" in rw["alt_verbs"]


# ---------- result placeholders per role ----------

@pytest.mark.parametrize("role", ROLES + ["general"])
def test_no_keyword_falls_back_to_the_role_metric(role):
    # nothing in the bullet says what kind of work it is, so the role decides the result idea
    rw = rewrite_bullet("Owned the quarterly planning doc for the whole group of engineers", role=role)
    assert rw["text"].endswith(ROLE_METRIC[role])


@pytest.mark.parametrize("bullet,role,metric", [
    # what the bullet is about wins over the role, across every SWE flavor
    ("Built a REST API for the billing service", "general", "p99 latency"),
    ("Redesigned the React settings page for the admin console", "general", "page load time"),
    ("Fine-tuned a BERT classifier on support tickets", "general", "[accuracy / F1]"),
    ("Built Airflow pipelines that load clickstream data into Snowflake", "general", "GB a day"),
    ("Built Tableau dashboards for the marketing team", "backend", "people each week"),
    ("Parallelized the stencil code with OpenMP", "general", "speedup"),
    ("Wrote unit tests for the payments module", "frontend", "test coverage"),
    ("Set up GitHub Actions to deploy the app on every merge", "general", "build / deploy time"),
])
def test_metric_placeholder_follows_the_bullet(bullet, role, metric):
    assert metric in rewrite_bullet(bullet, role=role)["text"]


def test_alt_verbs_follow_the_role_and_skip_the_current_verb():
    rw = rewrite_bullet("Built a thing", role="systems")
    assert rw["alt_verbs"] == ["Parallelized", "Profiled", "Optimized"]
    rw = rewrite_bullet("Trained a model", role="ml")
    assert "Trained" not in rw["alt_verbs"] and rw["alt_verbs"][0] == "Fine-tuned"


# ---------- the safety property: templates never make things up ----------

def test_templates_never_invent_numbers_or_lower_the_score():
    # every weak bullet in the labeled set (all six SWE roles + general)
    rewritten = 0
    for row in load_dataset():
        role = row["role"] if row["role"] in ROLE_METRIC else "general"
        original = check_bullet(row["text"], role=role)
        rw = rewrite_bullet(row["text"], role=role)
        if not rw["text"]:
            continue
        rewritten += 1
        assert numbers(rw["text"]) <= numbers(row["text"]), (row["text"], rw["text"])
        assert rw["score_after"] >= _score(original), (row["text"], rw["text"])
    assert rewritten > 50


def test_rewrites_help_on_average():
    rows = [r for r in load_dataset() if r["label"] == "weak"]
    before = after = 0
    for row in rows:
        original = _score(check_bullet(row["text"]))
        rw = rewrite_bullet(row["text"])
        before += original
        after += rw["score_after"] if rw["text"] else original
    assert after / len(rows) >= before / len(rows) + 20


# ---------- tense ----------

def test_tense_follows_the_role(weak_resume):
    report = rewrite_report(weak_resume, role="data")
    by_text = {b["text"]: b for b in report["bullets"]}
    # current role, mostly present tense ("Builds", "Writes") -> present
    rw = by_text["Responsible for various dashboards"]["rewrite"]
    assert rw["text"].startswith("Builds [N] dashboards")
    # and a past-tense verb there gets switched, the verb after "and" too
    rw = by_text["Optimized dbt models and cut nightly runtime from 3 hours to 45 minutes"]["rewrite"]
    assert rw["text"].startswith("Optimizes dbt models and cuts nightly runtime")
    # old role -> past tense
    rw = by_text["Trains PyTorch models on the lab GPU cluster"]["rewrite"]
    assert rw["text"].startswith("Trained PyTorch models")


def test_and_verbs_leave_nouns_alone():
    # "model" and "tests" are nouns here, not verbs to conjugate
    assert rewrite._and_verbs(" APIs and model serving", "past") == " APIs and model serving"
    assert rewrite._and_verbs(" X and cut Y", "present") == " X and cuts Y"


# ---------- the report ----------

def test_rewrite_report_shape(weak_resume):
    r = rewrite_report(weak_resume, role="general")
    assert r["total"] == 14 and r["rewritten"] >= 9
    assert r["llm"] == {"requested": False, "used": 0, "error": None}
    for b in r["bullets"]:
        if b["issues"]:
            assert b["rewrite"] is not None and "_issues" not in b["rewrite"]
        else:
            assert b["rewrite"] is None


def test_loose_bullets():
    r = rewrite_report(bullets=["Responsible for various dashboards", STRONG],
                       role="data")
    assert r["total"] == 2 and r["bullets"][0]["section"] is None
    assert r["bullets"][0]["rewrite"]["text"].startswith("Built [N] dashboards")  # loose = past tense
    assert r["bullets"][1]["rewrite"] is None


def test_overused_verb_note():
    text = "EXPERIENCE\nDev - Co (2024 - 2025)\n" + "\n".join(
        f"• Built thing number {i} for the team" for i in range(4))
    r = rewrite_report(text)
    assert any("starts 4 of your bullets" in c for c in r["bullets"][0]["rewrite"]["changes"])


def test_full_report_has_rewrites(resume, weak_resume):
    job = (SAMPLES / "jobs" / "data.txt").read_text()
    report = analyze(weak_resume, job, classify=False)
    bullets = report["bullets"]["bullets"]
    assert any(b["rewrite"] and b["rewrite"]["text"] for b in bullets)
    for b in bullets:
        assert (b["rewrite"] is None) == (not b["issues"])


# ---------- LLM hook ----------

def test_prompt_has_the_rules():
    p = build_prompt("Helped with training models", "Trained models", "ml", "past", ["weak_phrase"])
    assert "ML/AI" in p and "past tense" in p and "never make up numbers" in p
    assert "Original: Helped with training models" in p and "weak_phrase" in p


@pytest.mark.parametrize("output,expected", [
    ("Trained [N] PyTorch models, improving F1 from [X] to [Y]",
     "Trained [N] PyTorch models, improving F1 from [X] to [Y]"),
    ('- "Trained models for the lab"\nSome extra chatter', "Trained models for the lab"),  # cleaned up
    ("Trained models, improving F1 by 12%", None),  # made-up number
    ("", None),
    ("word " * 60, None),  # way too long
])
def test_clean_llm_output(output, expected):
    assert clean_llm_output("Helped with training models", output) == expected


def test_clean_llm_output_keeps_numbers_that_were_already_there():
    assert clean_llm_output("Wrote 40 tests", "Wrote 40 Jest tests, raising coverage to [X]%")


def test_llm_rewrites_replace_templates():
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return "Trained [N] models on the lab cluster, improving F1 from [X] to [Y]"

    r = rewrite_report(bullets=["Helped with training models", STRONG],
                       role="ml", llm=fake_llm, use_llm=True)
    assert len(prompts) == 1  # the strong bullet isn't sent
    rw = r["bullets"][0]["rewrite"]
    assert rw["source"] == "llm" and rw["text"].startswith("Trained [N] models")
    assert "[N]" in rw["placeholders"] and rw["score_after"] >= 80
    assert r["llm"] == {"requested": True, "used": 1, "error": None}


def test_llm_made_up_numbers_fall_back_to_template():
    r = rewrite_report(bullets=["Helped with training models"], role="ml",
                       llm=lambda p: "Trained 12 models, improving F1 by 30%", use_llm=True)
    assert r["bullets"][0]["rewrite"]["source"] == "template"
    assert r["llm"]["used"] == 0 and "checks" in r["llm"]["error"]


def test_llm_errors_fall_back_to_template():
    def broken(prompt):
        raise TimeoutError("took too long")

    r = rewrite_report(bullets=["Helped with training models"], llm=broken, use_llm=True)
    assert r["bullets"][0]["rewrite"]["source"] == "template"
    assert "TimeoutError" in r["llm"]["error"]


def test_llm_not_called_unless_asked():
    def should_not_run(prompt):
        raise AssertionError("LLM called without use_llm")

    rewrite_report(bullets=["Helped with training models"], llm=should_not_run)


def test_llm_calls_are_capped(monkeypatch):
    monkeypatch.setattr(rewrite, "MAX_LLM_BULLETS", 2)
    calls = []
    rewrite_report(bullets=["Helped with training models"] * 5,
                   llm=lambda p: calls.append(p) or "Trained models", use_llm=True)
    assert len(calls) == 2


def test_no_llm_configured(monkeypatch):
    monkeypatch.delenv("RESUME_OPTIMIZER_LLM_URL", raising=False)
    assert llm_from_env() is None
    r = rewrite_report(bullets=["Helped with training models"], use_llm=True)
    assert "RESUME_OPTIMIZER_LLM_URL" in r["llm"]["error"]
    assert r["bullets"][0]["rewrite"]["source"] == "template"


def test_llm_from_env_calls_an_openai_compatible_api(monkeypatch):
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_MODEL", "tiny-model")
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_KEY", "test-key")
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["auth"], seen["timeout"] = req.full_url, req.get_header("Authorization"), timeout
        seen["body"] = json.loads(req.data)
        reply = {"choices": [{"message": {"content": "Trained models"}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert llm_from_env()("hello") == "Trained models"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "tiny-model"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hello"}]


# ---------- API ----------

def test_api_rewrite_resume(weak_resume):
    r = client.post("/bullets/rewrite", json={"resume_text": weak_resume, "role": "frontend"})
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == "frontend" and body["rewritten"] >= 9


def test_api_rewrite_bullets():
    r = client.post("/bullets/rewrite", json={"bullets": ["Responsible for various dashboards", " "]})
    assert r.status_code == 200
    assert r.json()["total"] == 1


@pytest.mark.parametrize("body,status", [
    ({"bullets": ["x"], "role": "astronaut"}, 422),
    ({"bullets": ["  "]}, 422),
    ({"resume_text": "   "}, 422),
    ({}, 422),
])
def test_api_rewrite_bad_requests(body, status):
    assert client.post("/bullets/rewrite", json=body).status_code == status


def test_api_rewrite_llm_without_config(monkeypatch):
    monkeypatch.delenv("RESUME_OPTIMIZER_LLM_URL", raising=False)
    r = client.post("/bullets/rewrite", json={"bullets": ["Helped with training models"], "use_llm": True})
    assert r.status_code == 200  # still works, just templates
    assert r.json()["llm"]["used"] == 0 and r.json()["llm"]["error"]


def test_api_bullets_and_analyze_include_rewrites(weak_resume):
    r = client.post("/bullets", json={"resume_text": weak_resume, "classify": False}).json()
    assert any(b["rewrite"] and b["rewrite"]["text"] for b in r["bullets"])
    job = (SAMPLES / "jobs" / "ml.txt").read_text()
    body = {"resume_text": weak_resume, "job_text": job, "classify": False}
    r = client.post("/analyze/text", json=body).json()
    assert any(b["rewrite"] and b["rewrite"]["text"] for b in r["bullets"]["bullets"])


# ---------- CLI ----------

def test_cli_rewrite(capsys):
    assert cli.main([str(SAMPLES / "weak_bullets_resume.txt"), "--rewrite", "--role", "ml"]) == 0
    out = capsys.readouterr().out
    assert "bullet rewrites (ml)" in out and "-> Trained models" in out and "or start with:" in out


def test_cli_rewrite_json(capsys):
    assert cli.main([str(SAMPLES / "weak_bullets_resume.txt"), "--rewrite", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rewritten"] >= 9


def test_cli_bullets_shows_try_lines(capsys):
    assert cli.main([str(SAMPLES / "weak_bullets_resume.txt"), "--bullets", "--no-classify"]) == 0
    assert "try: " in capsys.readouterr().out
