from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Retriever(ABC):
    """Common interface. `search` returns (chunk_index, score) pairs, best first."""

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...

    @abstractmethod
    def index_size_bytes(self) -> int:
        """Approximate size of the index, for the cost comparison."""


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Indices of the k highest scores. Ties are broken by lower index, so results are deterministic."""
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return [(int(i), float(scores[i])) for i in order]
