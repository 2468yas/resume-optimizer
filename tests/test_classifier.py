"""Tests for the PyTorch bullet classifier (classifier.py), its training script, the API and the CLI.

The net is tiny (trains in about a second on CPU), so most tests train the real thing.
Those skip themselves if torch isn't installed. The API / CLI plumbing tests use a
fake classifier instead, and one test pretends torch is missing to check the error path.
"""

import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import classifier, cli, train_classifier
from backend.app.classifier import (
    DATA_PATH,
    classifier_report,
    classify_texts,
    cross_validate,
    featurize,
    folds,
    load_dataset,
    metrics,
    rule_label,
    tokens,
    train,
)
from backend.app.main import app

SAMPLES = Path(__file__).resolve().parents[1] / "eval" / "samples"
ROLES = {"backend", "frontend", "fullstack", "ml", "data", "systems"}
client = TestClient(app)


@pytest.fixture(scope="session")
def no_model_path(tmp_path_factory):
    # a path with no saved model on it, the same one for the whole run so the
    # trained-on-the-fly model gets cached once instead of retrained in every test
    return tmp_path_factory.mktemp("models") / "bullet_classifier.pt"


@pytest.fixture(autouse=True)
def isolated_model(monkeypatch, no_model_path):
    # never pick up a models/bullet_classifier.pt you trained yourself
    monkeypatch.setenv("RESUME_OPTIMIZER_BULLET_MODEL", str(no_model_path))


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


@pytest.fixture(scope="module")
def trained(dataset):
    pytest.importorskip("torch")
    return train(dataset)


class FakeClassifier:
    """Stands in for the net in the plumbing tests: 'strong' if the bullet has a number."""

    meta = {"source": "fake", "examples": 3}

    def predict_proba(self, texts):
        return [0.9 if re.search(r"\d", t) else 0.1 for t in texts]


@pytest.fixture
def fake_clf(monkeypatch):
    clf = FakeClassifier()
    monkeypatch.setattr(classifier, "get_classifier", lambda: clf)
    return clf


# ---------- the labeled dataset ----------

def test_dataset_covers_every_role_both_labels(dataset):
    assert len(dataset) >= 250
    roles = {e["role"] for e in dataset}
    assert ROLES <= roles  # every SWE flavor, not just backend
    for role in ROLES:
        labels = [e["label"] for e in dataset if e["role"] == role]
        # roughly balanced per role so the model can't just learn "ML bullets are strong"
        assert labels.count("strong") >= 12 and labels.count("weak") >= 12, role


def test_dataset_has_no_duplicates_and_is_fake(dataset):
    texts = [e["text"].lower() for e in dataset]
    assert len(texts) == len(set(texts))
    raw = DATA_PATH.read_text()
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", raw)  # no emails
    assert not re.search(r"\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}", raw)  # no phone numbers


def test_dataset_has_hard_cases_the_rules_miss(dataset):
    # the whole point of a learned model: weak bullets with a strong verb + a number
    # ("Built 4 microservices...") that the rule checker scores as fine
    fooled = [e for e in dataset if e["label"] == "weak" and rule_label(e["text"]) == "strong"]
    assert len(fooled) >= 30


def test_load_dataset_rejects_bad_labels(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text('label,role,text\nmeh,backend,"Built a thing"\n')
    with pytest.raises(ValueError, match="strong / weak"):
        load_dataset(bad)


def test_load_dataset_role_is_optional(tmp_path):
    f = tmp_path / "mine.csv"
    f.write_text('label,text\nStrong,"Cut build time from 20 to 4 minutes"\n')
    assert load_dataset(f) == [{"text": "Cut build time from 20 to 4 minutes", "label": "strong",
                                "role": "general"}]


# ---------- features ----------

def test_numbers_are_squashed():
    # "40%" and "70%" should look the same to the model, it's THAT there's a number that matters
    a, b = tokens("Cut latency by 40%"), tokens("Cut latency by 70%")
    assert a == b
    assert "<num>" in a and "<pct>" in a and "<metric>" in a


def test_word_pairs_and_hints():
    t = tokens("Responsible for maintaining backend services")
    assert "responsible for" in t
    assert "<weak_phrase>" in t and "<no_metric>" in t and "<len:short>" in t
    assert "<verb:none>" in t
    assert "<verb:strong>" in tokens("Parallelized a solver with MPI across 512 cores for a 3x speedup")
    assert "<pronoun>" in tokens("I built the API")
    assert "<pronoun>" not in tokens("Cut disk I/O by half")


def test_featurize_is_stable():
    # crc32, not hash(), so the same bullet hashes the same on every machine / run
    ids = featurize("Built a Kafka pipeline", buckets=4096)
    assert ids == featurize("Built a Kafka pipeline", buckets=4096)
    assert all(0 <= i < 4096 for i in ids)
    assert len(ids) == len(tokens("Built a Kafka pipeline"))


def test_folds_spread_roles_and_labels(dataset):
    parts = folds(dataset, k=5)
    assert sorted(i for p in parts for i in p) == list(range(len(dataset)))  # every row exactly once
    for p in parts:
        # every fold gets some weak + strong bullets from every role
        seen = {(dataset[i]["role"], dataset[i]["label"]) for i in p}
        assert {(r, label) for r in ROLES for label in ("weak", "strong")} <= seen


def test_metrics():
    m = metrics(["weak", "weak", "strong", "strong"], ["weak", "strong", "strong", "weak"])
    assert m == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5, "n": 4}
    assert metrics([], [])["accuracy"] == 0.0


# ---------- the real net ----------

def test_learns_the_training_data(trained, dataset):
    pred = trained.predict([e["text"] for e in dataset])
    assert metrics([e["label"] for e in dataset], pred)["accuracy"] >= 0.97


# bullets that are NOT in the dataset, one strong + one weak for every kind of role
UNSEEN = [
    ("strong", "Cut checkout API error rate from 2% to 0.1% by adding circuit breakers around tax calls"),
    ("weak", "Responsible for writing backend code and fixing bugs"),
    ("strong", "Reduced the React bundle by 55% with route-based code splitting, cutting load time by 1.8 s"),
    ("weak", "Worked on the website frontend with various frameworks"),
    ("strong", "Launched a team scheduling app with Next.js and Postgres that 3,000 nurses use every week"),
    ("weak", "Helped with both frontend and backend tasks"),
    ("strong", "Trained a gradient boosting model that raised lead conversion by 14% across 90K accounts"),
    ("weak", "Familiar with deep learning and computer vision"),
    ("strong", "Rewrote the Spark aggregation job to cut daily runtime from 4 hours to 35 minutes"),
    ("weak", "Assisted the data team with SQL queries"),
    ("strong", "Vectorized the stencil kernel with AVX2 for a 2.7x speedup on 64 cores"),
    ("weak", "Participated in a parallel computing research project"),
]


@pytest.mark.parametrize("label,text", UNSEEN, ids=[t[:30] for _, t in UNSEEN])
def test_gets_unseen_bullets_right(trained, label, text):
    assert trained.predict([text]) == [label]


def test_cross_validation_beats_the_rules(dataset):
    pytest.importorskip("torch")
    cv = cross_validate(dataset, k=5)
    rules = metrics([e["label"] for e in dataset], [rule_label(e["text"]) for e in dataset])
    assert cv["overall"]["accuracy"] >= 0.88
    assert cv["overall"]["accuracy"] > rules["accuracy"]  # otherwise why train a model
    assert set(cv["by_role"]) >= ROLES
    assert len(cv["mistakes"]) == round((1 - cv["overall"]["accuracy"]) * len(dataset))


def test_same_seed_same_model(dataset, trained):
    again = train(dataset)
    texts = [t for _, t in UNSEEN]
    assert again.predict_proba(texts) == trained.predict_proba(texts)


def test_save_and_load(trained, tmp_path):
    path = trained.save(tmp_path / "sub" / "clf.pt")
    loaded = classifier.BulletClassifier.load(path)
    texts = [t for _, t in UNSEEN]
    assert loaded.predict_proba(texts) == pytest.approx(trained.predict_proba(texts))
    assert loaded.meta["source"] == "saved model"


def test_get_classifier_prefers_a_saved_model(trained, tmp_path, monkeypatch):
    path = trained.save(tmp_path / "mine.pt")
    monkeypatch.setenv("RESUME_OPTIMIZER_BULLET_MODEL", str(path))
    assert classifier.get_classifier().meta["source"] == "saved model"


def test_get_classifier_trains_when_theres_no_model():
    pytest.importorskip("torch")
    clf = classifier.get_classifier()
    assert clf.meta["source"] == "trained on the fly"
    assert classifier.get_classifier() is clf  # trained once, then cached


def test_empty_input(trained):
    assert trained.predict_proba([]) == []


# ---------- report ----------

def test_report_on_weak_resume():
    pytest.importorskip("torch")
    r = classifier_report((SAMPLES / "weak_bullets_resume.txt").read_text())
    assert r["total"] == 14
    assert r["weak"] > r["strong"]
    probs = [b["strong_prob"] for b in r["bullets"]]
    assert probs == sorted(probs)  # weakest first
    responsible = next(b for b in r["bullets"] if b["text"].startswith("Responsible for"))
    assert responsible["label"] == "weak" and responsible["section"] == "experience"


def test_report_flags_disagreements_with_the_rules():
    pytest.importorskip("torch")
    # strong verb + a number, so the rules are happy, but it says nothing about what it changed
    [row] = classify_texts(["Built 4 microservices in Go with gRPC and deployed them to Kubernetes"])
    assert row["rule_score"] >= 70
    assert row["label"] == "weak"
    assert row["agrees_with_rules"] is False


def test_report_with_loose_bullets(fake_clf):
    r = classifier_report(bullets=["Cut costs by 30%", "  ", "Worked on things"])
    assert r["total"] == 2 and r["strong"] == 1 and r["weak"] == 1
    assert r["model"] == {"source": "fake", "examples": 3}
    assert r["bullets"][0]["text"] == "Worked on things"  # weakest first
    assert r["bullets"][0]["section"] is None
    assert r["bullets"][0]["confidence"] == "sure"


def test_report_with_no_bullets(fake_clf):
    r = classifier_report("just a name and an email, no sections")
    assert r["total"] == 0 and r["bullets"] == []


def test_no_torch_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail
    classifier._load_or_train.cache_clear()
    try:
        with pytest.raises(ImportError, match="pip install torch"):
            classifier.get_classifier()
    finally:
        classifier._load_or_train.cache_clear()


# ---------- API ----------

def test_api_classify_resume(fake_clf):
    r = client.post("/bullets/classify", json={"resume_text": (SAMPLES / "sample_resume.txt").read_text()})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 5
    assert body["model"]["source"] == "fake"
    assert {"text", "label", "strong_prob", "confidence", "rule_score", "agrees_with_rules",
            "section", "entry"} <= set(body["bullets"][0])


def test_api_classify_bullet_list(fake_clf):
    r = client.post("/bullets/classify", json={"bullets": ["Cut p99 latency by 60%", "Helped with stuff"]})
    assert r.status_code == 200
    assert [b["label"] for b in r.json()["bullets"]] == ["weak", "strong"]


def test_api_classify_real_model():
    pytest.importorskip("torch")
    r = client.post("/bullets/classify", json={"bullets": [
        "Responsible for the data pipelines",
        "Cut the nightly ETL from 5 hours to 40 minutes by partitioning tables by date"]})
    assert r.status_code == 200
    assert [b["label"] for b in r.json()["bullets"]] == ["weak", "strong"]


def test_api_classify_bad_input(fake_clf):
    assert client.post("/bullets/classify", json={}).status_code == 422
    assert client.post("/bullets/classify", json={"resume_text": "   "}).status_code == 422
    assert client.post("/bullets/classify", json={"bullets": ["", "  "]}).status_code == 422
    assert client.post("/bullets/classify", json={"bullets": ["x"] * 201}).status_code == 422


def test_api_classify_without_torch(monkeypatch):
    def boom():
        raise ImportError("PyTorch isn't installed (pip install torch)")

    monkeypatch.setattr(classifier, "get_classifier", boom)
    r = client.post("/bullets/classify", json={"bullets": ["Built a thing"]})
    assert r.status_code == 503
    assert "torch" in r.json()["detail"]


# ---------- CLI + training script ----------

def test_cli_classify(fake_clf, capsys):
    assert cli.main([str(SAMPLES / "weak_bullets_resume.txt"), "--classify"]) == 0
    out = capsys.readouterr().out
    assert "bullet classifier (fake, learned from 3 labeled bullets)" in out
    assert "Responsible for various dashboards" in out


def test_cli_classify_json(fake_clf, capsys):
    assert cli.main([str(SAMPLES / "sample_resume.txt"), "--classify", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 5


def test_cli_classify_without_torch(monkeypatch, capsys):
    def boom():
        raise ImportError("PyTorch isn't installed (pip install torch)")

    monkeypatch.setattr(classifier, "get_classifier", boom)
    assert cli.main([str(SAMPLES / "sample_resume.txt"), "--classify"]) == 1
    assert "pip install torch" in capsys.readouterr().err


def test_train_script_saves_a_model(tmp_path, capsys):
    pytest.importorskip("torch")
    out = tmp_path / "clf.pt"
    assert train_classifier.main(["--folds", "2", "--epochs", "40", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "2-fold cross-validation" in printed and "rules" in printed
    loaded = classifier.BulletClassifier.load(out)
    assert loaded.meta["examples"] == len(load_dataset())
    assert loaded.config["epochs"] == 40


def test_train_script_json_and_extra_data(tmp_path, capsys):
    pytest.importorskip("torch")
    extra = tmp_path / "mine.csv"
    extra.write_text('label,role,text\nweak,data,"Did dashboards"\n'
                     'strong,data,"Cut dashboard load time from 9 s to 1 s with pre-aggregated tables"\n')
    args = ["--data", str(DATA_PATH), "--data", str(extra),
            "--folds", "2", "--epochs", "20", "--no-save", "--json"]
    assert train_classifier.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["examples"] == len(load_dataset()) + 2
    assert result["saved_to"] is None
    assert result["config"]["epochs"] == 20


def test_train_script_needs_both_labels(tmp_path):
    one = tmp_path / "one.csv"
    one.write_text('label,role,text\nweak,data,"Did dashboards"\n')
    with pytest.raises(SystemExit):
        train_classifier.main(["--data", str(one), "--no-save"])
