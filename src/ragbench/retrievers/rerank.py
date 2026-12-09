"""Second stage: re-score the first stage's top candidates with a cross-encoder.

A reranker can only reorder what the first stage found, so its ceiling is the
first stage's recall@candidates.
"""

from __future__ import annotations

import numpy as np

from .. import models
from ..cache import Cache
from ..chunking import Chunk
from ..config import RerankerConfig, RetrieverConfig, RunConfig
from .base import Retriever
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever


class Reranker:
    def __init__(self, chunks: list[Chunk], cfg: RerankerConfig):
        self.chunks = chunks
        self.cfg = cfg
        self.model = models.load_cross_encoder(cfg.model, cfg.device)

    def rerank(self, query: str, candidates: list[tuple[int, float]]) -> list[tuple[int, float]]:
        """Candidates sorted by cross-encoder score; equal scores keep the first-stage order."""
        if not candidates:
            return []
        texts = [self.chunks[i].text for i, _ in candidates]
        scores = np.asarray(self.model.score(query, texts, batch_size=self.cfg.batch_size), dtype=float)
        order = np.lexsort((np.arange(len(scores)), -scores))
        return [(candidates[j][0], float(scores[j])) for j in order]

    def warmup(self) -> None:
        self.model.score("warm-up query", [self.chunks[0].text], batch_size=1)


class Pipeline:
    """First-stage retriever, optionally followed by a reranker."""

    def __init__(self, retriever: Retriever, reranker: Reranker | None = None):
        self.retriever = retriever
        self.reranker = reranker

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.reranker is None:
            return self.retriever.search(query, k)
        candidates = self.retriever.search(query, max(k, self.reranker.cfg.candidates))
        return self.reranker.rerank(query, candidates)[:k]

    def warmup(self) -> None:
        self.retriever.warmup()
        if self.reranker is not None:
            self.reranker.warmup()

    def index_size_bytes(self) -> int:
        return self.retriever.index_size_bytes()


def build_retriever(cfg: RetrieverConfig, chunks: list[Chunk], cache: Cache | None = None) -> Retriever:
    if cfg.type == "bm25":
        return BM25Retriever(chunks, k1=cfg.k1, b=cfg.b, cache=cache)
    if cfg.type == "dense":
        return DenseRetriever(chunks, cfg, cache=cache)
    if cfg.type == "hybrid":
        return HybridRetriever(chunks, cfg, cache=cache)
    raise ValueError(f"Unknown retriever type: {cfg.type}")  # pragma: no cover


def build_pipeline(cfg: RunConfig, chunks: list[Chunk], cache: Cache | None = None) -> Pipeline:
    retriever = build_retriever(cfg.retriever, chunks, cache)
    reranker = Reranker(chunks, cfg.reranker) if cfg.reranker is not None else None
    return Pipeline(retriever, reranker)
