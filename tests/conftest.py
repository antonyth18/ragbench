"""Fake models, so dense / hybrid / reranker code is tested without downloading anything."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np
import pytest

from ragbench import models

DIM = 64
_WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def bag_of_words_vector(text: str) -> np.ndarray:
    """Each word adds 1 to dimension crc32(word) % 64; the vector is L2-normalised."""
    v = np.zeros(DIM, dtype=np.float32)
    for w in words(text):
        v[zlib.crc32(w.encode()) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeEmbedder:
    max_seq_length = 128

    def __init__(self, name: str, device: str):
        self.name, self.device = name, device
        self.encoded: list[int] = []  # number of texts per encode() call

    def encode(self, texts, batch_size=32):
        self.encoded.append(len(texts))
        return np.stack([bag_of_words_vector(t) for t in texts]).astype(np.float32)


class FakeCrossEncoder:
    def __init__(self, name: str, device: str):
        self.name, self.device = name, device
        self.calls = 0

    def score(self, query, texts, batch_size=32):
        """Number of distinct query words that occur in the text."""
        self.calls += 1
        q = set(words(query))
        return np.array([len(q & set(words(t))) for t in texts], dtype=np.float32)


@dataclass
class FakeModels:
    embedders: dict = field(default_factory=dict)
    cross_encoders: dict = field(default_factory=dict)

    def load_embedder(self, name, device="cpu"):
        return self.embedders.setdefault((name, device), FakeEmbedder(name, device))

    def load_cross_encoder(self, name, device="cpu"):
        return self.cross_encoders.setdefault((name, device), FakeCrossEncoder(name, device))

    def chunks_embedded(self) -> int:
        """Texts embedded in batches of more than one (chunks, not single queries)."""
        return sum(n for e in self.embedders.values() for n in e.encoded if n > 1)


@pytest.fixture
def fake_models(monkeypatch) -> FakeModels:
    fakes = FakeModels()
    monkeypatch.setattr(models, "load_embedder", fakes.load_embedder)
    monkeypatch.setattr(models, "load_cross_encoder", fakes.load_cross_encoder)
    return fakes
