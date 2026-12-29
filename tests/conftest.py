"""Shared test helpers.

The real embedding model needs torch + a ~90 MB download, which is way too slow
(and flaky) for unit tests. FakeModel stands in for it: it turns each sentence
into a bag-of-words vector, so sentences that share words come out "similar".
Good enough to check that all the plumbing around the model works.

Same idea for spaCy: tests always use the blank English pipeline + our EntityRuler,
even if en_core_web_sm happens to be installed, so results are the same on every
machine and in CI. (test_ner.py fakes a parsed doc to cover the noun-chunk path.)

And every test gets its own empty custom skill list in a temp folder, so tests never read
(or write to) the custom_skills.json you made by clicking "add to skill list".
"""

import re
import zlib

import numpy as np
import pytest

from backend.app import matcher, ner


class FakeModel:
    dims = 256

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        vecs = np.zeros((len(texts), self.dims))
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                # crc32 instead of hash() because hash() changes between python runs
                vecs[i, zlib.crc32(word.encode()) % self.dims] += 1
        return vecs


@pytest.fixture(autouse=True)
def blank_spacy(monkeypatch):
    # None = don't try to load en_core_web_sm, just spacy.blank("en") + the skill EntityRuler
    monkeypatch.setattr(ner, "MODEL_NAME", None)


@pytest.fixture(autouse=True)
def custom_skills_file(monkeypatch, tmp_path):
    path = tmp_path / "custom_skills.json"
    monkeypatch.setenv("RESUME_OPTIMIZER_CUSTOM_SKILLS", str(path))
    return path


@pytest.fixture
def fake_model(monkeypatch):
    # anything that asks matcher for the model gets the fake one instead
    model = FakeModel()
    monkeypatch.setattr(matcher, "get_model", lambda name=matcher.MODEL_NAME: model)
    return model


@pytest.fixture
def broken_model(monkeypatch):
    # pretend sentence-transformers isn't installed
    def boom(name=matcher.MODEL_NAME):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(matcher, "get_model", boom)
