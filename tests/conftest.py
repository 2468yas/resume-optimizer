"""Shared test helpers.

The real embedding model needs torch + a ~90 MB download, which is way too slow
(and flaky) for unit tests. FakeModel stands in for it: it turns each sentence
into a bag-of-words vector, so sentences that share words come out "similar".
Good enough to check that all the plumbing around the model works.
"""

import re
import zlib

import numpy as np
import pytest

from backend.app import matcher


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
