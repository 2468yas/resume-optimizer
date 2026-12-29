"""Tests for the spaCy skill NER (EntityRuler) + discovering skills that aren't in the taxonomy.

Everything runs on spacy.blank("en") (see the blank_spacy fixture in conftest.py), except
the noun-chunk tests, which build an already-parsed Doc by hand, and one optional test
that only runs if en_core_web_sm is installed.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from spacy.tokens import Doc

from backend.app import cli, ner
from backend.app.analyzer import analyze
from backend.app.main import app
from backend.app.skills import extract_skills_regex as regex_extract

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
SAMPLE_FILES = sorted(SAMPLES.rglob("*.txt"))
client = TestClient(app)

# the made-up tools planted in each role's sample posting (none of them are in skills_db.py).
# each posting also has a lowercase one or two (gdb, jq, pnpm...), the hardest kind to spot
PLANTED = {
    "backend": {"Temporal", "ClickHouse", "Envoy", "curl", "jq"},
    "frontend": {"Storybook", "Zustand", "Playwright", "pnpm", "eslint"},
    "fullstack": {"tRPC", "Prisma", "Supabase", "npm"},
    "ml": {"vLLM", "ONNX Runtime", "Ray", "wandb"},
    "data": {"Dagster", "DuckDB", "Looker", "awk"},
    "systems": {"eBPF", "Intel VTune", "Valgrind", "gdb", "perf"},
}

# fake resume with lots of stuff that *isn't* a skill: a name, a city, a school, a lab, dates, a GPA
MESSY_RESUME = """Jordan Lee
Austin, TX | (555) 010-2000 | jordan@example.com | linkedin.com/in/example

EDUCATION
Texas State University, B.S. Computer Science, GPA 3.8, May 2027
Dean's List, ACM Club President

SKILLS
Languages: Python, TypeScript, Go, Elixir
Tools: Docker, Terraform, Pulumi, Grafana, PagerDuty

EXPERIENCE
Software Engineer Intern, Acme Payments (Austin, TX)   June 2026 - August 2026
- Built a fraud scoring service in Go and Elixir handling 1.2M events/day
- Migrated alerting from Nagios to Grafana and PagerDuty, cutting pages by 40%
Research Assistant, NLP Lab, Texas State University   Jan 2025 - May 2026
- Fine-tuned Llama3 models with LoRA on 4 GPUs using PyTorch and DeepSpeed
"""


def terms(found):
    return {d["term"] for d in found}


# ---------- part 1: the EntityRuler agrees with the regex extractor ----------

@pytest.mark.parametrize("path", SAMPLE_FILES, ids=lambda p: p.name)
def test_ruler_matches_regex_extractor_on_every_sample(path):
    text = path.read_text()
    regex, spacy_hits = regex_extract(text), ner.extract_skills(text)
    assert set(spacy_hits) == set(regex)
    for name, hit in regex.items():
        assert spacy_hits[name].count == hit.count, name
        assert spacy_hits[name].variants == hit.variants, name
        assert spacy_hits[name].category == hit.category


@pytest.mark.parametrize("text, expected", [
    ("Wrote JavaScript and some Java", {"JavaScript", "Java"}),
    ("Built it in Go", {"Go"}),
    ("ready to go live next week", set()),  # lowercase "go" is just a word
    ("set up ci-cd for the team", {"CI/CD"}),  # space in the alias, hyphen in the text
    ("Shipped C# and C++ services", {"C#", "C++"}),  # no stray "C" match
    ("Postgres, k8s, and React.js", {"PostgreSQL", "Kubernetes", "React"}),
    ("Ran A/B tests on the HTML/CSS landing page", {"A/B Testing", "HTML", "CSS"}),
])
def test_ruler_tricky_cases(text, expected):
    assert set(ner.extract_skills(text)) == expected


def test_entities_carry_the_canonical_name():
    doc = ner.parse("We use k8s and Postgres")
    ents = {(e.text, e.label_, e.ent_id_) for e in doc.ents}
    assert ents == {("k8s", "SKILL", "Kubernetes"), ("Postgres", "SKILL", "PostgreSQL")}


# ---------- part 2: discovering unknown skills ----------

@pytest.mark.parametrize("role", PLANTED)
def test_discovers_the_planted_tools_in_every_role_posting(role):
    found = ner.discover((SAMPLES / "jobs" / f"{role}.txt").read_text())
    # finds all of them, and nothing else (precision + recall both 100% on the samples)
    assert terms(found) == PLANTED[role]


@pytest.mark.parametrize("name", ["sample_resume.txt", "sample_job.txt", "weak_bullets_resume.txt"])
def test_no_false_positives_on_plain_samples(name):
    # these only use skills the taxonomy already knows
    assert ner.discover((SAMPLES / name).read_text()) == []


def test_messy_resume_finds_tools_but_not_people_places_or_schools():
    found = terms(ner.discover(MESSY_RESUME))
    assert {"Elixir", "Pulumi", "PagerDuty", "Nagios", "Llama3", "LoRA", "DeepSpeed"} <= found
    junk = {"Jordan Lee", "Austin", "TX", "Texas", "Texas State University", "NLP Lab", "Lab",
            "Acme Payments", "ACM", "Dean's List", "Research Assistant", "GPA", "June", "May", "LinkedIn",
            "Built", "Migrated"}
    assert found & junk == set()


def test_known_skills_are_never_discovered():
    found = ner.discover("Experience with Python, Kafka, Kubernetes, and PostgreSQL. Using React and Redux.")
    assert found == []


@pytest.mark.parametrize("text, term, reason", [
    ("Tools: Docker, Helm, Kubernetes", "Helm", "list"),  # next to known skills in a list
    ("Experience with Temporal workflows", "Temporal", "cue"),  # after "experience with"
    ("We moved the analytics store to ClickHouse last year", "ClickHouse", "shape"),  # CamelCase
    ("Realtime updates over Socket.IO", "Socket.IO", "shape"),  # dotted name
    ("Trained a YOLOv8 detector", "YOLOv8", "shape"),  # version number stuck on
])
def test_evidence(text, term, reason):
    found = {d["term"]: d for d in ner.discover(text)}
    assert term in found
    assert reason in found[term]["evidence"]
    assert found[term]["context"] in text


# ---------- lowercase tool names (gdb, perf, jq...) ----------

@pytest.mark.parametrize("text, expected", [
    ("Comfortable with debugging tools like gdb and perf", {"gdb", "perf"}),  # systems
    ("Experience with jq, awk, and Bash scripting", {"jq", "awk"}),  # data / backend
    ("Package management with npm or pnpm and Vite", {"pnpm"}),  # frontend ("with" isn't a cue)
    ("Track experiments using wandb and PyTorch", {"wandb"}),  # ml
    ("Load test with k6, Docker, and Grafana", {"k6"}),  # digit in it
    ("Tools: Git, tmux, vim, and Linux", {"tmux", "vim"}),  # list next to known skills
])
def test_lowercase_tools(text, expected):
    assert terms(ner.discover(text)) == expected


@pytest.mark.parametrize("text", [
    "- Design, build, and own backend services in Java and Go",
    "- Experience with metrics, logs, and traces in Grafana",
    "- Familiarity with testing, debugging, and profiling in Python",
    "- Knowledge of caching, sharding, and replication with Redis",
    "- Experience with hooks, context, and state in React",
    "- Experience with batch and streaming jobs on Spark",
    "- Exposure to linear algebra, calculus, and probability using NumPy",
    "- Experience in fintech, healthcare, or ecommerce using Java",
    "- Skills: Python, Docker, teamwork, communication, leadership",
    "- Experience with firmware, middleware, and Linux",
    "- Comfortable with Python, Go, or whatever fits the job",
    "- Worked on auth, billing, and search using Django",
    "- used gdb to fix a crash",  # a lowercase tool in a plain sentence has no list / cue around it
])
def test_lowercase_english_words_arent_tools(text):
    assert ner.discover(text) == []


@pytest.mark.parametrize("word, tool", [
    ("gdb", True), ("npm", True), ("k6", True), ("h5py", True), ("perf", True), ("wandb", True),
    ("build", False), ("metrics", False), ("testing", False), ("deployed", False), ("teamwork", False),
    ("clang-tidy", False), ("Temporal", False), ("x", False),
])
def test_lower_tool_like(word, tool):
    assert ner._lower_tool_like(word) is tool


def test_plain_capitalized_word_without_evidence_is_ignored():
    # "Orders" / "Platform" have no list, cue or tech-looking shape -> not skills
    assert ner.discover("The Orders Platform team handles checkout.") == []


def test_bullet_starting_verb_is_not_a_skill():
    found = terms(ner.discover("- Deploy services with Docker, Helm, and Kubernetes"))
    assert found == {"Helm"}


def test_contact_lines_are_skipped():
    text = "Sam Doe | sam@example.com | LinkedIn: linkedin.com/in/example | GitHub, Python"
    assert ner.discover(text) == []


def test_mentions_are_counted_across_the_whole_text():
    text = "Experience with Temporal.\n- Ran Temporal workers in Go\n- Wrote Temporal workflows"
    found = {d["term"]: d for d in ner.discover(text)}
    assert found["Temporal"]["mentions"] == 3


def test_short_names_need_matching_case():
    # "Ray" the tool vs "ray" the word: only the capitalized one counts
    text = "Experience with Ray, PyTorch, and JAX. A ray of sunshine."
    found = {d["term"]: d for d in ner.discover(text)}
    assert found["Ray"]["mentions"] == 1


def test_limit():
    text = "Tools: Python, " + ", ".join(f"Tool{c}x" for c in "ABCDEFGHIJKLMNOPQRST")
    assert len(ner.discover(text)) == ner.MAX_DISCOVERED
    assert len(ner.discover(text, limit=3)) == 3


# ---------- the noun-chunk path (what happens when en_core_web_sm is installed) ----------

def _parsed_doc(words, pos, deps, heads, ents=()):
    """A Doc that looks like the real parser ran on it, without needing the model.
    heads are absolute token indexes. Then our EntityRuler runs on top, like in the real pipeline."""
    nlp = ner.get_nlp()
    doc = Doc(nlp.vocab, words=words, pos=pos, deps=deps, heads=heads, ents=list(ents))
    return nlp.get_pipe("entity_ruler")(doc)


def test_noun_chunks_add_evidence_and_dates_are_dropped():
    # "Python, Temporal, and Q3 planning" with Q3 tagged as a DATE by the (fake) model
    words = ["Python", ",", "Temporal", ",", "and", "Q3", "planning"]
    pos = ["PROPN", "PUNCT", "PROPN", "PUNCT", "CCONJ", "PROPN", "NOUN"]
    deps = ["ROOT", "punct", "conj", "punct", "cc", "compound", "conj"]
    heads = [0, 0, 0, 2, 2, 6, 2]
    doc = _parsed_doc(words, pos, deps, heads, ents=["O", "O", "O", "O", "O", "B-DATE", "O"])
    assert doc.has_annotation("DEP") and list(doc.noun_chunks)

    found = {d["term"]: d for d in ner.discover(doc.text, doc=doc)}
    assert set(found) == {"Temporal"}
    assert found["Temporal"]["evidence"] == ["list", "noun_phrase"]


def test_without_the_parser_the_same_text_has_no_noun_phrase_evidence():
    found = {d["term"]: d for d in ner.discover("Python, Temporal, and Q3 planning")}
    assert "noun_phrase" not in found["Temporal"]["evidence"]
    assert "Q3" in found  # nothing tells the rule-based path that Q3 is a date


def test_engine_name_says_which_pipeline():
    assert "rule-based" in ner.engine_name()


def test_real_small_model_if_installed(monkeypatch):
    pytest.importorskip("en_core_web_sm")
    monkeypatch.setattr(ner, "MODEL_NAME", "en_core_web_sm")
    nlp = ner.get_nlp()
    assert "parser" in nlp.pipe_names and "noun chunks" in ner.engine_name(nlp)
    for role, planted in PLANTED.items():
        text = (SAMPLES / "jobs" / f"{role}.txt").read_text()
        assert set(ner.extract_skills(text)) == set(regex_extract(text))
        assert terms(ner.discover(text)) == planted


# ---------- in the report / API / CLI ----------

def test_discovery_report_checks_the_resume():
    job = (SAMPLES / "jobs" / "backend.txt").read_text()
    resume = "SKILLS\nPython, Go, Temporal, Pulumi\n"
    rep = ner.discovery_report(resume, job)
    rows = {r["term"]: r for r in rep["job"]}
    assert rows["Temporal"]["on_resume"] and rows["Temporal"]["resume_mentions"] == 1
    assert not rows["ClickHouse"]["on_resume"]
    assert set(rep["missing"]) == {"ClickHouse", "Envoy", "curl", "jq"}
    assert terms(rep["resume"]) == {"Pulumi"}  # Temporal is already in the posting's list
    assert rep["error"] is None and rep["engine"]


def test_analyze_has_discovered_block_and_a_tip():
    job = (SAMPLES / "jobs" / "data.txt").read_text()
    resume = (SAMPLES / "sample_resume.txt").read_text()
    report = analyze(resume, job)
    assert set(report["discovered"]["missing"]) == PLANTED["data"]
    tip = next(s for s in report["suggestions"] if s.startswith("Posting also mentions"))
    assert all(t in tip for t in PLANTED["data"])


def test_discovery_doesnt_change_the_score():
    resume = (SAMPLES / "sample_resume.txt").read_text()
    job = (SAMPLES / "jobs" / "backend.txt").read_text()
    with_tools = analyze(resume + "\nAlso: Temporal, ClickHouse, Envoy, curl, jq\n", job)
    without = analyze(resume, job)
    assert with_tools["discovered"]["missing"] == [] and without["discovered"]["missing"]
    assert with_tools["scores"]["skills_coverage"] == without["scores"]["skills_coverage"]


def test_broken_spacy_doesnt_break_the_report(monkeypatch):
    def boom():
        raise ImportError("No module named 'spacy'")

    monkeypatch.setattr(ner, "get_nlp", boom)
    report = analyze("SKILLS\nPython", "Experience with Python and Temporal")
    assert report["discovered"]["job"] == [] and "spacy" in report["discovered"]["error"]
    assert report["scores"]["overall"] is not None


def test_api_analyze_returns_discovered():
    job = (SAMPLES / "jobs" / "ml.txt").read_text()
    r = client.post("/analyze/text", json={"resume_text": "SKILLS\nPython, Ray", "job_text": job})
    assert r.status_code == 200
    rows = {d["term"]: d for d in r.json()["discovered"]["job"]}
    assert set(rows) == PLANTED["ml"] and rows["Ray"]["on_resume"]


def test_api_skills_extract():
    r = client.post("/skills/extract", json={"text": "Experience with Postgres, k8s, and Temporal"})
    assert r.status_code == 200
    body = r.json()
    skills = {s["skill"]: s for s in body["skills"]}
    assert set(skills) == {"PostgreSQL", "Kubernetes"}
    assert skills["PostgreSQL"]["variants"] == ["Postgres"]
    assert terms(body["discovered"]) == {"Temporal"}
    assert body["engine"].startswith("spacy")


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "   "}, {}])
def test_api_skills_extract_rejects_empty(body):
    assert client.post("/skills/extract", json=body).status_code == 422


def test_cli_skills(capsys):
    assert cli.main([str(SAMPLES / "jobs" / "systems.txt"), "--skills"]) == 0
    out = capsys.readouterr().out
    assert "MPI" in out and "eBPF" in out and "not in our list" in out


def test_cli_skills_json(capsys):
    assert cli.main([str(SAMPLES / "jobs" / "frontend.txt"), "--skills", "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert terms(body["discovered"]) == PLANTED["frontend"]


def test_cli_full_report_lists_unknown_tools(capsys):
    cli.main([str(SAMPLES / "sample_resume.txt"), str(SAMPLES / "jobs" / "fullstack.txt")])
    out = capsys.readouterr().out
    assert "other tools the posting mentions" in out and "tRPC" in out
