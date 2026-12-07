"""BM25 keyword retrieval, using the rank-bm25 library (Okapi BM25)."""

from __future__ import annotations

import pickle
import re

import numpy as np
from rank_bm25 import BM25Okapi

from ..chunking import Chunk
from .base import Retriever, top_k

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. No stemming or stop-word removal yet."""
    return _TOKEN.findall(text.lower())


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk], k1: float, b: float):
        if not chunks:
            raise ValueError("Cannot build a BM25 index with no chunks")
        self._index = BM25Okapi([tokenize(c.text) for c in chunks], k1=k1, b=b)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = np.asarray(self._index.get_scores(tokenize(query)), dtype=float)
        return top_k(scores, k)

    def index_size_bytes(self) -> int:
        return len(pickle.dumps(self._index))
