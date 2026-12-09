"""Hybrid retrieval: BM25 and dense scores for every chunk, fused into one score.

rrf       reciprocal rank fusion: sum over retrievers of 1 / (rrf_k + rank).
          Uses ranks only, so the two score scales never need to agree.
weighted  dense_weight * minmax(dense) + (1 - dense_weight) * minmax(bm25).
          Uses score sizes, so it is sensitive to outliers in either list.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..cache import Cache
from ..chunking import Chunk
from ..config import HybridConfig
from .base import Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever


def ranks(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """1-based rank of every item (highest score = 1); ties go to the lower index first."""
    s = np.asarray(scores, dtype=float)
    order = np.lexsort((np.arange(len(s)), -s))
    out = np.empty(len(s), dtype=np.int64)
    out[order] = np.arange(1, len(s) + 1)
    return out


def rrf_fuse(score_lists: Sequence[Sequence[float] | np.ndarray], rrf_k: int = 60) -> np.ndarray:
    return sum(1.0 / (rrf_k + ranks(s)) for s in score_lists)


def min_max(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    lo, hi = s.min(), s.max()
    if hi == lo:
        return np.zeros_like(s)
    return (s - lo) / (hi - lo)


def weighted_fuse(bm25: Sequence[float] | np.ndarray, dense: Sequence[float] | np.ndarray, dense_weight: float) -> np.ndarray:
    return dense_weight * min_max(dense) + (1 - dense_weight) * min_max(bm25)


class HybridRetriever(Retriever):
    def __init__(self, chunks: list[Chunk], cfg: HybridConfig, cache: Cache | None = None):
        self.cfg = cfg
        self.bm25 = BM25Retriever(chunks, k1=cfg.bm25.k1, b=cfg.bm25.b, cache=cache)
        self.dense = DenseRetriever(chunks, cfg.dense, cache=cache)

    def scores(self, query: str) -> np.ndarray:
        b, d = self.bm25.scores(query), self.dense.scores(query)
        if self.cfg.fusion == "rrf":
            return rrf_fuse([b, d], self.cfg.rrf_k)
        return weighted_fuse(b, d, self.cfg.dense_weight)

    def warmup(self) -> None:
        self.bm25.warmup()
        self.dense.warmup()

    def index_size_bytes(self) -> int:
        return self.bm25.index_size_bytes() + self.dense.index_size_bytes()
