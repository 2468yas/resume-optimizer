"""Tests for your own skill list (custom_skills.json) + spaCy being the main skill extractor.

conftest.py points RESUME_OPTIMIZER_CUSTOM_SKILLS at a fresh temp file for every test,
so nothing here ever touches a real custom_skills.json.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import cli, ner, skills, skills_db
from backend.app.analyzer import analyze
from backend.app.main import app
from backend.app.skills_db import SkillExistsError, SkillListError, add_custom_skill, remove_custom_skill

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "eval" / "samples"
client = TestClient(app)

# the tools each role's sample posting names that the built-in taxonomy doesn't know (see test_ner.py),
# with the category you'd file them under. covers every role type
ROLE_TOOLS = {
    "backend": [("Temporal", "backend"), ("ClickHouse", "database"), ("Envoy", "backend"), ("jq", "tools")],
    "frontend": [("Storybook", "frontend"), ("Zustand", "frontend"), ("pnpm", "tools")],
    "fullstack": [("tRPC", "backend"), ("Prisma", "database"), ("npm", "tools")],
    "ml": [("vLLM", "ml"), ("ONNX Runtime", "ml"), ("Ray", "ml"), ("wandb", "ml")],
    "data": [("Dagster", "data"), ("DuckDB", "database"), ("Looker", "data"), ("awk", "tools")],
    "systems": [("eBPF", "systems"), ("Intel VTune", "systems"), ("gdb", "systems"), ("perf", "systems")],
}


def job(role):
    return (SAMPLES / "jobs" / f"{role}.txt").read_text()


# ---------- adding / removing ----------

def test_starts_empty(custom_skills_file):
    assert not custom_skills_file.exists()
    assert skills_db.list_custom_skills() == []
    assert skills_db.all_skills() is skills_db.SKILLS


def test_add_saves_to_the_json_file(custom_skills_file):
    added = add_custom_skill("  Temporal ", "backend", ["temporal.io", "temporal.io", "", "Temporal"])
    # name trimmed, duplicate / blank / same-as-name aliases dropped
    assert added == {"skill": "Temporal", "category": "backend", "aliases": ["temporal.io"]}
    saved = json.loads(custom_skills_file.read_text())
    assert saved == {"Temporal": {"category": "backend", "aliases": ["temporal.io"]}}
    assert skills_db.all_skills()["Temporal"] == ("backend", ["temporal.io"])


def test_remove(custom_skills_file):
    add_custom_skill("Temporal", "backend")
    add_custom_skill("gdb", "systems")
    assert remove_custom_skill("temporal")  # any casing
    assert [s["skill"] for s in skills_db.list_custom_skills()] == ["gdb"]
    assert not remove_custom_skill("Temporal")  # already gone
    assert not remove_custom_skill("Python")  # built-in skills can't be removed


@pytest.mark.parametrize("name, aliases", [
    ("Python", []),  # built-in name
    ("postgres", []),  # built-in alias, different casing
    ("Temporal", ["k8s"]),  # alias clashes with a built-in alias
])
def test_cant_add_what_we_already_know(name, aliases):
    with pytest.raises(SkillExistsError):
        add_custom_skill(name, "backend", aliases)


def test_cant_add_the_same_custom_skill_twice():
    add_custom_skill("Temporal", "backend")
    with pytest.raises(SkillExistsError):
        add_custom_skill("TEMPORAL", "data")


@pytest.mark.parametrize("name, category, aliases", [
    ("", "backend", []),
    ("   ", "backend", []),
    ("x" * 41, "backend", []),
    ("Temporal", "not-a-category", []),
    ("Temporal", "backend", [f"alias{i}" for i in range(11)]),
    ("Temporal", "backend", ["y" * 41]),
])
def test_bad_input_is_rejected(name, category, aliases):
    with pytest.raises(SkillListError):
        add_custom_skill(name, category, aliases)


def test_broken_or_hand_edited_file_doesnt_crash(custom_skills_file):
    custom_skills_file.write_text("{not json")
    assert skills_db.custom_skills() == {}
    custom_skills_file.write_text(json.dumps({
        "Temporal": {"category": "backend"},  # fine, aliases are optional
        "Bogus": {"category": "nope"},  # unknown category -> skipped
        "Python": {"category": "ml"},  # can't override a built-in skill
        "Weird": "not a dict",
    }))
    assert skills_db.custom_skills() == {"Temporal": ("backend", [])}


def test_categories_match_the_chart_labels():
    from backend.app.charts import CATEGORY_LABELS

    assert set(skills_db.CATEGORIES) == set(CATEGORY_LABELS)


def test_custom_file_is_gitignored():
    assert "custom_skills.json" in (ROOT / ".gitignore").read_text()


# ---------- the extractors pick them up ----------

@pytest.mark.parametrize("extract", [ner.extract_skills, skills.extract_skills_regex], ids=["spacy", "regex"])
def test_added_skill_gets_extracted(extract):
    text = "Ran Temporal workers and Temporal.io schedules, debugged with GDB and gdb"
    assert "Temporal" not in extract(text)
    add_custom_skill("Temporal", "backend", ["Temporal.io"])
    add_custom_skill("gdb", "systems")
    hits = extract(text)
    assert hits["Temporal"].count == 2 and hits["Temporal"].category == "backend"
    assert hits["gdb"].count == 2  # lowercase name -> any casing counts


@pytest.mark.parametrize("extract", [ner.extract_skills, skills.extract_skills_regex], ids=["spacy", "regex"])
def test_plain_word_names_need_the_capital_letter(extract):
    # "Temporal" / "Ray" are normal English words too, so lowercase ones aren't the tool
    add_custom_skill("Temporal", "backend")
    add_custom_skill("Ray", "ml")
    add_custom_skill("ClickHouse", "database")
    hits = extract("temporal data, a ray of light, Ray Serve, clickhouse and ClickHouse")
    assert "Temporal" not in hits
    assert hits["Ray"].count == 1
    assert hits["ClickHouse"].count == 2  # CamelCase isn't an English word, any casing is fine


@pytest.mark.parametrize("role", ROLE_TOOLS)
def test_both_extractors_still_agree_with_custom_skills(role):
    for name, category in ROLE_TOOLS[role]:
        add_custom_skill(name, category)
    text = job(role)
    spacy_hits, regex_hits = ner.extract_skills(text), skills.extract_skills_regex(text)
    assert set(spacy_hits) == set(regex_hits)
    assert {n for n, _ in ROLE_TOOLS[role]} <= set(spacy_hits)
    for name, hit in regex_hits.items():
        assert spacy_hits[name].count == hit.count, name


def test_pipeline_is_rebuilt_only_when_the_list_changes():
    first = ner.get_nlp()
    assert ner.get_nlp() is first  # cached
    add_custom_skill("Temporal", "backend")
    second = ner.get_nlp()
    assert second is not first
    assert ner.get_nlp() is second


def test_spacy_is_the_main_extractor():
    assert skills.skill_engine() == "spacy"
    report = analyze("SKILLS\nPython", "Experience with Python")
    assert report["skills"]["engine"] == "spacy"


def test_falls_back_to_regex_without_spacy(monkeypatch):
    def boom():
        raise ImportError("No module named 'spacy'")

    monkeypatch.setattr(ner, "get_nlp", boom)
    assert skills.skill_engine() == "regex"
    assert set(skills.extract_skills("Postgres, k8s and Go")) == {"PostgreSQL", "Kubernetes", "Go"}
    report = analyze("SKILLS\nPython, Go", "Experience with Python, Go, and Kafka")
    assert report["skills"]["engine"] == "regex"
    assert report["scores"]["skills_coverage"] is not None


# ---------- in the full report ----------

@pytest.mark.parametrize("role", ROLE_TOOLS)
def test_adding_a_discovered_tool_makes_it_count(role):
    resume = (SAMPLES / "sample_resume.txt").read_text()
    before = analyze(resume, job(role))
    name, category = ROLE_TOOLS[role][0]
    assert name in before["discovered"]["missing"]

    add_custom_skill(name, category)
    after = analyze(resume, job(role))
    # it moved from "discovered" (not scored) to a real missing skill (scored)
    assert name not in {d["term"] for d in after["discovered"]["job"]}
    row = next(r for r in after["skills"]["missing"] if r["skill"] == name)
    assert row["category"] == category
    assert after["scores"]["skills_coverage"] <= before["scores"]["skills_coverage"]

    # and if the resume has it, it's matched and the coverage goes up
    with_it = analyze(resume + f"\nAlso used {name} a lot\n", job(role))
    assert name in {r["skill"] for r in with_it["skills"]["matched"]}
    assert with_it["scores"]["skills_coverage"] > after["scores"]["skills_coverage"]


def test_custom_alias_gives_the_reword_tip():
    add_custom_skill("Temporal", "backend", ["Temporal.io"])
    report = analyze("SKILLS\nTemporal.io", "Experience with Temporal")
    row = report["skills"]["matched"][0]
    assert row["skill"] == "Temporal" and row["synonym"]


# ---------- API ----------

def test_api_list():
    body = client.get("/skills/custom").json()
    assert body["skills"] == [] and body["editable"] is True
    ids = [c["id"] for c in body["categories"]]
    assert ids == skills_db.CATEGORIES
    assert {"id": "systems", "label": "Systems / HPC"} in body["categories"]


def test_api_add_then_remove():
    r = client.post("/skills/custom", json={"skill": "eBPF", "category": "systems", "aliases": ["bpf"]})
    assert r.status_code == 201
    assert r.json() == {"skill": "eBPF", "category": "systems", "aliases": ["bpf"]}
    assert [s["skill"] for s in client.get("/skills/custom").json()["skills"]] == ["eBPF"]

    # shows up in /skills/extract right away
    found = client.post("/skills/extract", json={"text": "Tracing with eBPF"}).json()
    assert [s["skill"] for s in found["skills"]] == ["eBPF"] and found["discovered"] == []

    assert client.delete("/skills/custom/ebpf").status_code == 204
    assert client.delete("/skills/custom/eBPF").status_code == 404
    assert client.get("/skills/custom").json()["skills"] == []


def test_api_name_with_a_slash():
    r = client.post("/skills/custom", json={"skill": "Cloud Pub/Sub", "category": "cloud"})
    assert r.status_code == 201
    # the web app sends it URL-encoded (encodeURIComponent turns "/" into %2F)
    assert client.delete("/skills/custom/Cloud%20Pub%2FSub").status_code == 204


@pytest.mark.parametrize("body, status", [
    ({"skill": "Kafka", "category": "data"}, 409),  # already built in
    ({"skill": "Temporal", "category": "nope"}, 422),
    ({"skill": "", "category": "backend"}, 422),
    ({"skill": "   ", "category": "backend"}, 422),
    ({"category": "backend"}, 422),
])
def test_api_add_errors(body, status):
    assert client.post("/skills/custom", json=body).status_code == status


def test_api_edits_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("RESUME_OPTIMIZER_SKILL_EDITS", "off")
    assert client.get("/skills/custom").json()["editable"] is False
    assert client.post("/skills/custom", json={"skill": "Temporal", "category": "backend"}).status_code == 403
    assert client.delete("/skills/custom/Temporal").status_code == 403


def test_api_analyze_scores_an_added_skill():
    client.post("/skills/custom", json={"skill": "DuckDB", "category": "database"})
    r = client.post("/analyze/text", json={"resume_text": "SKILLS\nPython, DuckDB", "job_text": job("data")})
    body = r.json()
    assert "DuckDB" in {m["skill"] for m in body["skills"]["matched"]}
    assert "DuckDB" not in body["discovered"]["missing"]


def test_cors_allows_delete():
    r = client.options("/skills/custom/x", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "DELETE",
    })
    assert r.status_code == 200 and "DELETE" in r.headers["access-control-allow-methods"]


# ---------- CLI ----------

def test_cli_add_list_remove(capsys, custom_skills_file):
    assert cli.main(["--add-skill", "Valgrind", "--category", "systems", "--alias", "memcheck"]) == 0
    assert "added Valgrind [systems] (also: memcheck)" in capsys.readouterr().out
    assert cli.main(["--my-skills"]) == 0
    assert "+ Valgrind [systems]  also: memcheck" in capsys.readouterr().out
    assert cli.main(["--my-skills", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"skill": "Valgrind", "category": "systems", "aliases": ["memcheck"]},
    ]
    assert cli.main(["--remove-skill", "valgrind"]) == 0
    assert json.loads(custom_skills_file.read_text()) == {}


def test_cli_errors(capsys):
    assert cli.main(["--add-skill", "Python", "--category", "language"]) == 1
    assert "already in the skill list" in capsys.readouterr().err
    assert cli.main(["--remove-skill", "Nope"]) == 1
    with pytest.raises(SystemExit):
        cli.main(["--add-skill", "Temporal"])  # no --category


def test_cli_report_counts_the_added_skill(capsys):
    cli.main(["--add-skill", "Prisma", "--category", "database"])
    capsys.readouterr()
    cli.main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "jobs" / "fullstack.txt")])
    out = capsys.readouterr().out
    assert "- Prisma (job 1x)" in out
    assert "--add-skill" in out  # hint under the "other tools" list
