"""Tests for the "ask the LLM" flow (compare_rewrite, GET /llm, POST /bullets/rewrite/llm)
and the LLM vs template eval (rewrite_eval.py).

Same as test_rewrite.py: nothing here talks to a real LLM, every test passes in a fake one.
"""

import re

import pytest
from fastapi.testclient import TestClient

from backend.app import rewrite, rewrite_eval
from backend.app.classifier import load_dataset
from backend.app.main import app
from backend.app.rewrite import GUARD_REASONS, check_llm_output, compare_rewrite, llm_status, rewrite_bullet

client = TestClient(app)
ROLES = ["backend", "frontend", "fullstack", "ml", "data", "systems"]


def template_echo(prompt: str) -> str:
    # a "good" fake LLM: hands back the template rewrite from the prompt with a different verb
    template = re.search(r"improve on it if you can: (.*)", prompt).group(1)
    return template.replace("Built", "Shipped", 1)


def with_llm(monkeypatch, fn):
    # pretend the server has an LLM set up, and that it's fn
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_URL", "http://llm.invalid/v1")
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_MODEL", "fake-model")
    monkeypatch.setattr(rewrite, "llm_from_env", lambda: fn)


@pytest.fixture
def no_llm(monkeypatch):
    monkeypatch.delenv("RESUME_OPTIMIZER_LLM_URL", raising=False)


# ---------- the guard, now with reasons ----------

@pytest.mark.parametrize("output,reason", [
    ("", "empty"),
    ("  \n ", "empty"),
    ('""', "empty"),
    ("Trained " + "really " * 40 + "big models", "too_long"),
    ("Trained 12 models", "made_up_number"),
])
def test_guard_reasons(output, reason):
    assert check_llm_output("Helped with training models", output) == (None, reason)
    assert reason in GUARD_REASONS


def test_guard_passes_a_clean_answer():
    out = check_llm_output("Helped with training models", "- Trained [N] models")
    assert out == ("Trained [N] models", None)


# ---------- rewrites know their tense ----------

@pytest.mark.parametrize("tense", ["past", "present"])
def test_rewrite_bullet_reports_its_tense(tense):
    rw = rewrite_bullet("Responsible for the migration of the billing service", tense=tense)
    assert rw["tense"] == tense


def test_api_bullets_rewrites_carry_tense():
    body = {"resume_text": "EXPERIENCE\nAcme, Engineer, 2020-2022\n- Responsible for various dashboards\n",
            "classify": False}
    bullets = client.post("/bullets", json=body).json()["bullets"]
    assert bullets[0]["rewrite"]["tense"] == "past"


# ---------- llm_status ----------

def test_llm_status_off(no_llm):
    assert llm_status() == {"enabled": False, "model": None}


def test_llm_status_on_never_leaks_the_url_or_key(monkeypatch):
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_URL", "http://secret-host:11434/v1")
    monkeypatch.setenv("RESUME_OPTIMIZER_LLM_KEY", "sk-very-secret")
    monkeypatch.delenv("RESUME_OPTIMIZER_LLM_MODEL", raising=False)
    status = llm_status()
    assert status == {"enabled": True, "model": "llama3.2"}
    assert "secret" not in str(status)


# ---------- compare_rewrite: one bullet, both versions ----------

def test_compare_side_by_side():
    c = compare_rewrite("Helped with building dashboards for the sales team", role="data", llm=template_echo)
    assert c["template"]["source"] == "template" and c["template"]["text"].startswith("Built")
    assert c["llm"]["source"] == "llm" and c["llm"]["text"].startswith("Shipped")
    assert c["error"] is None
    assert c["llm"]["score_after"] is not None and c["llm"]["tense"] == "past"
    assert "Shipped" not in c["llm"]["alt_verbs"]  # don't suggest the verb it already starts with
    assert c["score"] < c["template"]["score_after"]
    assert "weak_phrase" in c["issues"]


def test_compare_prompt_uses_role_and_tense():
    seen = []
    compare_rewrite("Helped with training models", role="ml", tense="present",
                    llm=lambda p: seen.append(p) or "Trains [N] models")
    assert "ML/AI" in seen[0] and "present tense" in seen[0]


def test_compare_guard_rejects_made_up_numbers():
    c = compare_rewrite("Helped with training models", llm=lambda p: "Trained 12 models, improving F1 by 30%")
    assert c["llm"] is None and c["error"] == GUARD_REASONS["made_up_number"]
    assert c["template"]["text"]  # the template is still there to use


def test_compare_llm_crash_keeps_template():
    def broken(prompt):
        raise ConnectionError("refused")

    c = compare_rewrite("Helped with training models", llm=broken)
    assert c["llm"] is None and "ConnectionError" in c["error"]
    assert c["template"]["text"]


def test_compare_without_llm(no_llm):
    c = compare_rewrite("Helped with training models")
    assert c["llm"] is None and "RESUME_OPTIMIZER_LLM_URL" in c["error"]


def test_compare_unknown_role_is_general():
    c = compare_rewrite("Helped with training models", role="astronaut", llm=template_echo)
    assert c["role"] == "general"


def test_rewrite_report_llm_path_still_works():
    # the old whole-resume LLM path goes through the same llm_rewrite() now
    r = rewrite.rewrite_report(bullets=["Helped with training models"], llm=template_echo, use_llm=True)
    rw = r["bullets"][0]["rewrite"]
    assert rw["source"] == "llm" and r["llm"]["used"] == 1
    assert rw["alt_verbs"]  # keeps the template's verb ideas


# ---------- API ----------

def test_api_llm_off(no_llm):
    assert client.get("/llm").json() == {"enabled": False, "model": None}
    r = client.post("/bullets/rewrite/llm", json={"bullet": "Helped with training models"})
    assert r.status_code == 503


def test_api_llm_compare(monkeypatch):
    with_llm(monkeypatch, template_echo)
    assert client.get("/llm").json() == {"enabled": True, "model": "fake-model"}
    r = client.post("/bullets/rewrite/llm",
                    json={"bullet": "Helped with building a React component library", "role": "frontend"})
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == "frontend"
    assert body["template"]["text"] and body["llm"]["text"].startswith("Shipped")


def test_api_llm_compare_present_tense(monkeypatch):
    with_llm(monkeypatch, lambda p: "Trains [N] models")
    body = {"bullet": "Helped with training models", "tense": "present"}
    r = client.post("/bullets/rewrite/llm", json=body)
    assert r.json()["template"]["tense"] == "present"


def test_api_llm_compare_failure_is_still_200(monkeypatch):
    def broken(prompt):
        raise TimeoutError("too slow")

    with_llm(monkeypatch, broken)
    r = client.post("/bullets/rewrite/llm", json={"bullet": "Helped with training models"})
    assert r.status_code == 200
    assert r.json()["llm"] is None and "TimeoutError" in r.json()["error"]


@pytest.mark.parametrize("body", [
    {"bullet": "Helped with training models", "role": "astronaut"},
    {"bullet": "   "},
    {"bullet": "Helped with training models", "tense": "future"},
    {},
])
def test_api_llm_compare_bad_requests(monkeypatch, body):
    with_llm(monkeypatch, template_echo)
    assert client.post("/bullets/rewrite/llm", json=body).status_code == 422


# ---------- the eval ----------

def test_eval_template_baseline_without_llm(no_llm):
    r = rewrite_eval.run_eval(limit=14, classify=False)
    assert r["llm"] is False and r["total"] == 14
    s = r["summary"]
    assert s["llm"] is None and s["head_to_head"] is None
    # the templates should lift weak bullets on the rule checks, that's their whole job
    assert s["template"]["rule_score_after"] > s["rule_score_before"]
    assert s["template"]["added_skills"] == 0  # templates never invent tools
    assert "template baseline only" in rewrite_eval.to_markdown(r)


def test_eval_limit_mixes_roles(no_llm):
    r = rewrite_eval.run_eval(limit=12, classify=False)
    assert set(ROLES) <= set(r["summary"]["by_role"])


def test_eval_role_filter(no_llm):
    r = rewrite_eval.run_eval(role="systems", classify=False)
    assert set(r["summary"]["by_role"]) == {"systems"}
    weak_systems = [x for x in load_dataset() if x["role"] == "systems" and x["label"] == "weak"]
    assert r["total"] == len(weak_systems)


def test_eval_with_fake_llm_counts_everything():
    rows = [
        {"text": "Helped with building dashboards in Tableau", "label": "weak", "role": "data"},
        {"text": "Responsible for the migration of the billing API", "label": "weak", "role": "backend"},
        {"text": "Worked on training models in PyTorch", "label": "weak", "role": "ml"},
        {"text": "Helped with the profiling of a solver", "label": "weak", "role": "systems"},
    ]
    answers = iter([
        "Built [N] Tableau dashboards for the sales team, used by [N] people each week",  # fine
        "Migrated the billing API to Kubernetes, cutting p99 latency by [X]%",  # adds a tool it made up
        "Trained 3 models in PyTorch",  # made-up number -> guard
    ])

    def fake(prompt):
        try:
            return next(answers)
        except StopIteration:
            raise TimeoutError("out of answers") from None

    r = rewrite_eval.run_eval(llm=fake, rows=rows, classify=False)
    s = r["summary"]
    assert s["llm"]["rewritten"] == 2
    assert s["llm"]["added_skills"] == 1  # Kubernetes wasn't in the original
    assert s["rejected"] == {"made_up_number": 1, "error": 1}
    h = s["head_to_head"]["rule_score"]
    assert h["llm"] + h["template"] + h["tie"] == 4
    md = rewrite_eval.to_markdown(r)
    assert "| added a skill (made up) | - | 0 | 1 |" in md
    assert "isn't in your bullet (1)" in md and "the LLM call failed (1)" in md


def test_eval_no_rewrite_means_you_keep_the_original():
    rows = [{"text": "Helped with training models", "label": "weak", "role": "ml"}]
    r = rewrite_eval.run_eval(llm=lambda p: "Trained 12 models", rows=rows, classify=False)
    b = r["bullets"][0]
    assert b["llm"] is None and b["llm_score"] == b["score_before"]


def test_eval_classifier_column():
    pytest.importorskip("torch")
    rows = [{"text": "Helped with training models", "label": "weak", "role": "ml"},
            {"text": "Responsible for various dashboards", "label": "weak", "role": "data"}]
    r = rewrite_eval.run_eval(llm=template_echo, rows=rows)
    b = r["bullets"][0]
    assert 0 <= b["prob_before"] <= 1 and 0 <= b["template_prob"] <= 1 and 0 <= b["llm_prob"] <= 1
    assert r["summary"]["strong_prob_before"] is not None
    assert r["summary"]["head_to_head"]["strong_prob"] is not None


def test_eval_cli_writes_markdown(no_llm, tmp_path, capsys):
    out = tmp_path / "eval.md"
    assert rewrite_eval.main(["--limit", "6", "--no-classify", "--out", str(out)]) == 0
    assert "LLM vs template rewrites (6 weak bullets)" in out.read_text()
    assert "rule score after" in capsys.readouterr().out


def test_eval_cli_no_llm_flag_ignores_a_configured_llm(monkeypatch, capsys):
    def should_not_run(prompt):
        raise AssertionError("LLM called with --no-llm")

    with_llm(monkeypatch, should_not_run)
    monkeypatch.setattr(rewrite_eval, "llm_from_env", lambda: should_not_run)
    assert rewrite_eval.main(["--limit", "3", "--no-classify", "--no-llm", "--json"]) == 0
    assert '"llm": false' in capsys.readouterr().out
