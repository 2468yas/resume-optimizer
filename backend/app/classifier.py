"""PyTorch bullet classifier: is this resume bullet strong or weak?

bullets.py grades bullets with hand-written rules (verb lists, "has a number",
weak phrases...). This is the learned version: a tiny neural net trained on
eval/samples/bullets_labeled.csv, ~200 fake bullets labeled strong / weak by
hand, covering every SWE flavor (backend, frontend, full-stack, ML/AI, data,
systems/HPC) plus general stuff like clubs and tutoring.

How it works:
- every bullet becomes a bag of tokens: its words, word pairs ("cut p99"),
  numbers squashed into <num> / <pct> / <money> so "40%" and "70%" look the same,
  plus a few hint tokens from the rule checker (how strong the opening verb is,
  has a metric, length bucket, any weak phrase / pronoun)
- each token is hashed into one of 4096 buckets (crc32, so it's the same on every
  machine) -> no vocabulary file to keep around
- the net: EmbeddingBag (average of the token vectors) -> Linear -> ReLU -> Linear
  -> one number, squashed with a sigmoid into P(strong)

It's small on purpose: it trains in about a second on a laptop CPU, so if there's
no saved model (models/bullet_classifier.pt, made by train_classifier.py) it just
trains one on the spot the first time it's needed and keeps it in memory.

torch is imported lazily (only when the classifier actually runs), same as the
embedding matcher, so importing this file, the API, or the tests stays fast.
"""

from __future__ import annotations

import csv
import os
import re
import zlib
from functools import lru_cache
from pathlib import Path

from .bullets import (
    _WEAK_PHRASE_RES,
    MAX_WORDS,
    MIN_WORDS,
    PRONOUN_RE,
    _first_word,
    _score,
    check_bullet,
    classify_verb,
    extract_bullets,
    has_metric,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "eval" / "samples" / "bullets_labeled.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "bullet_classifier.pt"
LABELS = ("weak", "strong")  # index 1 = strong, that's what the net predicts

# net + training settings. small data -> small net, lots of epochs, a bit of weight decay
CONFIG = {
    "buckets": 4096,  # hash buckets for the tokens
    "dim": 32,  # size of each token vector
    "hidden": 16,
    "dropout": 0.2,
    "epochs": 120,
    "lr": 0.02,
    "weight_decay": 1e-4,
    "seed": 0,
}

# the rule checker calls a bullet "fine" at 70+ (e.g. only missing a number = 80).
# used to compare the two and flag bullets where they disagree
RULE_STRONG_AT = 70


# ---------- data ----------

def load_dataset(path: Path | str = DATA_PATH) -> list[dict]:
    """CSV with label,role,text columns -> list of {text, label, role}."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{"text": r["text"].strip(), "label": r["label"].strip().lower(),
                 "role": (r.get("role") or "general").strip().lower()} for r in csv.DictReader(f)]
    bad = [r for r in rows if r["label"] not in LABELS or not r["text"]]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows with an empty text or a label that isn't strong / weak")
    return rows


# ---------- turning a bullet into token ids ----------

_WORD_RE = re.compile(r"\$|%|\d[\d,.]*[kmb]?|[a-z][a-z0-9+#'\-]*(?:\.[a-z]+)*")


def _norm(word: str) -> str:
    # numbers all look alike to the model: what matters is THAT there's a number
    if word == "%":
        return "<pct>"
    if word == "$":
        return "<money>"
    if word[0].isdigit():
        return "<num>"
    return word


def tokens(text: str) -> list[str]:
    """The bag of tokens the net sees for one bullet (before hashing)."""
    words = [_norm(w) for w in _WORD_RE.findall(text.lower())]
    out = list(words)
    out += [f"{a} {b}" for a, b in zip(words, words[1:])]  # word pairs: "cut p99", "responsible for"

    # hints from the rule checker. the net decides how much to trust each one
    first = _first_word(text)
    _, strength, _ = classify_verb(first) if first else (None, "none", None)
    out.append(f"<first:{first.lower()}>")
    out.append(f"<verb:{strength}>")
    n = len(text.split())
    out.append("<len:short>" if n < MIN_WORDS else "<len:long>" if n > MAX_WORDS else "<len:ok>")
    out.append("<metric>" if has_metric(text) else "<no_metric>")
    if PRONOUN_RE.search(text):
        out.append("<pronoun>")
    if any(r.search(text) for r, _ in _WEAK_PHRASE_RES):
        out.append("<weak_phrase>")
    return out


def featurize(text: str, buckets: int = CONFIG["buckets"]) -> list[int]:
    # crc32 instead of hash() because hash() changes between python runs
    return [zlib.crc32(t.encode()) % buckets for t in tokens(text)]


# ---------- torch bits (all lazy) ----------

def _torch():
    try:
        import torch
    except ImportError as e:
        msg = "PyTorch isn't installed (pip install torch) - the bullet classifier needs it"
        raise ImportError(msg) from e
    return torch


def _make_net(cfg: dict):
    torch = _torch()
    nn = torch.nn

    class BulletNet(nn.Module):
        def __init__(self):
            super().__init__()
            # EmbeddingBag = look up every token's vector and average them, in one step
            self.embed = nn.EmbeddingBag(cfg["buckets"], cfg["dim"], mode="mean")
            self.head = nn.Sequential(
                nn.Linear(cfg["dim"], cfg["hidden"]),
                nn.ReLU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(cfg["hidden"], 1),
            )

        def forward(self, ids, offsets):
            return self.head(self.embed(ids, offsets)).squeeze(-1)  # raw score, > 0 = strong

    return BulletNet()


def _batch(texts: list[str], buckets: int):
    """EmbeddingBag wants every bullet's ids glued into one flat list + where each one starts."""
    torch = _torch()
    ids, offsets = [], []
    for text in texts:
        offsets.append(len(ids))
        ids += featurize(text, buckets)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class BulletClassifier:
    """A trained net + the settings it was built with. predict_proba() is the main thing."""

    def __init__(self, net, config: dict, meta: dict | None = None):
        self.net = net
        self.config = config
        self.meta = meta or {}  # where it came from, how many examples, metrics...

    def predict_proba(self, texts: list[str]) -> list[float]:
        """P(strong) for each bullet, 0..1."""
        if not texts:
            return []
        torch = _torch()
        self.net.eval()  # turns dropout off
        with torch.no_grad():
            ids, offsets = _batch(texts, self.config["buckets"])
            return torch.sigmoid(self.net(ids, offsets)).tolist()

    def predict(self, texts: list[str]) -> list[str]:
        return [LABELS[p >= 0.5] for p in self.predict_proba(texts)]

    def save(self, path: Path | str) -> Path:
        torch = _torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "config": self.config, "meta": self.meta}, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> BulletClassifier:
        torch = _torch()
        # weights_only=True: only load tensors + plain dicts, never run code from the file
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = _make_net(saved["config"])
        net.load_state_dict(saved["state_dict"])
        meta = {**saved.get("meta", {}), "source": "saved model", "path": str(path)}
        return cls(net, saved["config"], meta)


def train(examples: list[dict], **overrides) -> BulletClassifier:
    """Train a fresh classifier on [{text, label}, ...]. Same data + seed = same model."""
    torch = _torch()
    cfg = {**CONFIG, **overrides}
    torch.manual_seed(cfg["seed"])
    net = _make_net(cfg)

    ids, offsets = _batch([e["text"] for e in examples], cfg["buckets"])
    y = torch.tensor([float(e["label"] == "strong") for e in examples])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy in one (more stable)

    # the whole dataset fits in one batch, so every epoch = one step over everything
    net.train()
    for _ in range(cfg["epochs"]):
        opt.zero_grad()
        loss = loss_fn(net(ids, offsets), y)
        loss.backward()
        opt.step()

    meta = {"source": "trained", "examples": len(examples), "final_loss": round(loss.item(), 4)}
    return BulletClassifier(net, cfg, meta)


# ---------- scoring how good it is ----------

def metrics(true: list[str], pred: list[str]) -> dict:
    """Accuracy + precision / recall / F1 for catching WEAK bullets (that's what the tool flags)."""
    tp = sum(t == "weak" and p == "weak" for t, p in zip(true, pred))
    fp = sum(t == "strong" and p == "weak" for t, p in zip(true, pred))
    fn = sum(t == "weak" and p == "strong" for t, p in zip(true, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(t == p for t, p in zip(true, pred)) / len(true) if true else 0.0
    return {"accuracy": round(accuracy, 3), "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3), "n": len(true)}


def rule_label(text: str) -> str:
    """What the rule-based checker in bullets.py would say (tense skipped, it needs the whole resume)."""
    return "strong" if _score(check_bullet(text)) >= RULE_STRONG_AT else "weak"


def folds(examples: list[dict], k: int = 5) -> list[list[int]]:
    """Split row numbers into k folds, spreading every (role, label) pair evenly over them
    so no fold ends up with, say, zero weak ML bullets."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i, e in enumerate(examples):
        groups.setdefault((e["role"], e["label"]), []).append(i)
    out: list[list[int]] = [[] for _ in range(k)]
    n = 0
    for key in sorted(groups):
        for i in groups[key]:
            out[n % k].append(i)
            n += 1
    return out


def cross_validate(examples: list[dict], k: int = 5, **overrides) -> dict:
    """Train on k-1 folds, test on the one left out, k times. Every bullet gets predicted
    exactly once by a model that never saw it -> an honest accuracy number."""
    pred = [""] * len(examples)
    for test_idx in folds(examples, k):
        held_out = set(test_idx)
        clf = train([e for i, e in enumerate(examples) if i not in held_out], **overrides)
        for i, label in zip(test_idx, clf.predict([examples[i]["text"] for i in test_idx])):
            pred[i] = label
    true = [e["label"] for e in examples]
    by_role = {}
    for role in sorted({e["role"] for e in examples}):
        idx = [i for i, e in enumerate(examples) if e["role"] == role]
        by_role[role] = metrics([true[i] for i in idx], [pred[i] for i in idx])
    return {"overall": metrics(true, pred), "by_role": by_role, "folds": k,
            "mistakes": [{"text": examples[i]["text"], "label": true[i], "predicted": pred[i]}
                         for i in range(len(examples)) if pred[i] != true[i]]}


# ---------- getting a model to use ----------

def model_path() -> Path:
    # env var so you can keep a model trained on your own private data somewhere else
    return Path(os.environ.get("RESUME_OPTIMIZER_BULLET_MODEL") or DEFAULT_MODEL_PATH)


@lru_cache(maxsize=4)
def _load_or_train(path: str, mtime: float | None) -> BulletClassifier:
    # mtime is part of the cache key, so re-running train_classifier.py gets picked up
    if mtime is not None:
        return BulletClassifier.load(path)
    clf = train(load_dataset())
    clf.meta["source"] = "trained on the fly"  # no saved model, so it learned from the sample data just now
    return clf


def get_classifier() -> BulletClassifier:
    """The saved model if there is one, otherwise train one from the sample data (~1 s, once)."""
    path = model_path()
    return _load_or_train(str(path), path.stat().st_mtime if path.exists() else None)


# ---------- what the API / CLI call ----------

def _verdict(p: float) -> str:
    # how sure, in words. 0.5 = coin flip
    sure = abs(p - 0.5) * 2
    return "sure" if sure >= 0.6 else "leaning" if sure >= 0.2 else "unsure"


def classify_texts(texts: list[str], clf: BulletClassifier | None = None) -> list[dict]:
    """Classify loose bullets (no resume around them)."""
    clf = clf or get_classifier()
    out = []
    for text, p in zip(texts, clf.predict_proba(texts)):
        rule_score = _score(check_bullet(text))
        label = LABELS[p >= 0.5]
        out.append({
            "text": text,
            "label": label,
            "strong_prob": round(p, 3),
            "confidence": _verdict(p),
            "rule_score": rule_score,
            # the rules and the net disagree -> worth a second look
            "agrees_with_rules": label == ("strong" if rule_score >= RULE_STRONG_AT else "weak"),
        })
    return out


# ---------- plugging it into the bullet report (bullets.py) ----------

# blended bullet score = 60% rules + 40% the net's P(strong) * 100.
# the net gets a real say because it beats the rules in cross-validation (it catches
# "Built 4 microservices..." bullets that tick every rule box but say nothing about the result),
# but the rules still lead because their issues come with a concrete "here's what to fix"
CLASSIFIER_WEIGHT = 0.4


def blend(rule_score: int, strong_prob: float) -> int:
    return round((1 - CLASSIFIER_WEIGHT) * rule_score + CLASSIFIER_WEIGHT * strong_prob * 100)


def add_classifier(report: dict, clf: BulletClassifier | None = None) -> dict:
    """Adds the net's verdict to a bullet_report() result (changes it in place + returns it).

    Every bullet gets a `classifier` verdict (strong / weak, P(strong), does it agree with
    the rules) and its score becomes the 60/40 blend. The rules-only numbers stay around
    as `rule_score`. If torch is missing (or anything else goes wrong) the report is left
    rules-only with an error saying why, same idea as semantic scoring in analyzer.py.
    """
    summary = {"strong": 0, "weak": 0, "disagreements": 0, "weight": CLASSIFIER_WEIGHT,
               "model": None, "error": None}
    report["classifier"] = summary
    bullets = report["bullets"]
    if not bullets:
        return report  # nothing to classify, don't bother loading / training the model

    try:
        clf = clf or get_classifier()
        probs = clf.predict_proba([b["text"] for b in bullets])
    except Exception as e:
        summary["error"] = f"bullet classifier unavailable ({type(e).__name__}: {e})"
        return report

    fooled = 0  # bullets the rules are happy with but the net thinks are weak
    for b, p in zip(bullets, probs):
        label = LABELS[p >= 0.5]
        rules_label = "strong" if b["rule_score"] >= RULE_STRONG_AT else "weak"
        b["classifier"] = {"label": label, "strong_prob": round(p, 3), "confidence": _verdict(p),
                           "agrees_with_rules": label == rules_label}
        b["score"] = blend(b["rule_score"], p)
        summary[label] += 1
        summary["disagreements"] += label != rules_label
        fooled += label == "weak" and rules_label == "strong"

    report["score"] = round(sum(b["score"] for b in bullets) / len(bullets))
    summary["model"] = {"source": str(clf.meta.get("source", "unknown")),
                        "examples": int(clf.meta.get("examples", 0))}
    if fooled:
        # the classic: strong verb + a number + tech names, but no result. the rules can't see that
        what = "bullet passes the rule checks but still reads" if fooled == 1 else \
            "bullets pass the rule checks but still read"
        report["tips"].append(f"{fooled} {what} weak to the classifier "
                              "(usually a verb + a number, but no result) - say what changed because of it")
    return report


def classifier_report(resume_text: str | None = None, bullets: list[str] | None = None,
                      clf: BulletClassifier | None = None) -> dict:
    """The `/bullets/classify` response: every bullet on the resume (or the bullets
    you passed in) with P(strong), weakest first."""
    if bullets is None:
        found = extract_bullets(resume_text or "")
    else:
        found = [{"text": b.strip(), "section": None, "entry": None} for b in bullets if b.strip()]
    clf = clf or get_classifier()
    rows = classify_texts([b["text"] for b in found], clf)
    for row, b in zip(rows, found):
        row.update(section=b["section"], entry=b["entry"])
    rows.sort(key=lambda r: r["strong_prob"])  # worst first, that's what you'd fix first

    meta = clf.meta
    return {
        "total": len(rows),
        "strong": sum(r["label"] == "strong" for r in rows),
        "weak": sum(r["label"] == "weak" for r in rows),
        "disagreements": sum(not r["agrees_with_rules"] for r in rows),
        "model": {"source": str(meta.get("source", "unknown")), "examples": int(meta.get("examples", 0))},
        "bullets": rows,
    }
