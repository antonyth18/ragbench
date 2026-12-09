"""Retrievers: build an index over chunks and return ranked chunk indices for a query.

First stage: bm25, dense, hybrid. Optional second stage: a cross-encoder reranker.
Pipeline wraps both; build_pipeline builds it from a RunConfig.
"""

from __future__ import annotations

from .base import Retriever, top_k
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever, min_max, ranks, rrf_fuse, weighted_fuse
from .rerank import Pipeline, Reranker, build_pipeline, build_retriever

__all__ = [
    "Retriever", "top_k", "BM25Retriever", "DenseRetriever", "HybridRetriever",
    "ranks", "rrf_fuse", "min_max", "weighted_fuse",
    "Reranker", "Pipeline", "build_retriever", "build_pipeline",
]
