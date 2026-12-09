from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Retriever(ABC):
    """A first-stage retriever: one score per chunk for a query.

    `search` returns (chunk_index, score) pairs, best first, ties broken by lower
    chunk index so results are deterministic.
    """

    @abstractmethod
    def scores(self, query: str) -> np.ndarray:
        """One score per chunk, aligned with the chunk list the retriever was built on."""

    @abstractmethod
    def index_size_bytes(self) -> int:
        """Approximate size of the index, for the cost comparison."""

    def warmup(self) -> None:
        """Called once before queries are timed (load lazy pieces, first-call overheads)."""

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return top_k(self.scores(query), k)


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Indices of the k highest scores. Ties are broken by lower index, so results are deterministic."""
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return [(int(i), float(scores[i])) for i in order]
