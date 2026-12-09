"""BM25 keyword retrieval, using the rank-bm25 library (Okapi BM25)."""

from __future__ import annotations

import pickle
import re
from importlib import metadata

import numpy as np
from rank_bm25 import BM25Okapi

from ..cache import Cache
from ..chunking import Chunk, fingerprint
from .base import Retriever

_TOKEN = re.compile(r"\w+")
# Bump when tokenize() changes, so cached BM25 indexes are rebuilt.
TOKENIZER_VERSION = 1


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. No stemming or stop-word removal yet."""
    return _TOKEN.findall(text.lower())


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


class BM25Retriever(Retriever):
    def __init__(self, chunks: list[Chunk], k1: float, b: float, cache: Cache | None = None):
        if not chunks:
            raise ValueError("Cannot build a BM25 index with no chunks")
        cache = cache or Cache(enabled=False)
        key = {
            "chunks": fingerprint(chunks),
            "k1": k1,
            "b": b,
            "tokenizer": TOKENIZER_VERSION,
            "rank_bm25": _version("rank-bm25"),
        }
        self._index = cache.obj("bm25", key, lambda: BM25Okapi([tokenize(c.text) for c in chunks], k1=k1, b=b))

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self._index.get_scores(tokenize(query)), dtype=float)

    def index_size_bytes(self) -> int:
        return len(pickle.dumps(self._index))
