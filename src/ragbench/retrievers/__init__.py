"""Retrievers: build an index over chunks and return ranked chunk indices for a query."""

from __future__ import annotations

from ..chunking import Chunk
from ..config import RetrieverConfig
from .base import Retriever
from .bm25 import BM25Retriever


def build_retriever(cfg: RetrieverConfig, chunks: list[Chunk]) -> Retriever:
    if cfg.type == "bm25":
        return BM25Retriever(chunks, k1=cfg.k1, b=cfg.b)
    raise ValueError(f"Unknown retriever type: {cfg.type}")  # pragma: no cover


__all__ = ["Retriever", "BM25Retriever", "build_retriever"]
