"""Dense retrieval: cosine similarity between a query embedding and chunk embeddings.

Exact search: every chunk is scored with one matrix-vector product. The corpora
here have a few thousand chunks at most, where this takes well under a
millisecond, so an approximate index (FAISS) would only add a source of error.
"""

from __future__ import annotations

import logging
from importlib import metadata

import numpy as np

from .. import models
from ..cache import Cache
from ..chunking import Chunk, fingerprint
from ..config import DenseSettings
from .base import Retriever

log = logging.getLogger(__name__)
CHARS_PER_TOKEN = 4  # rough estimate for English legal text


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


class DenseRetriever(Retriever):
    def __init__(self, chunks: list[Chunk], cfg: DenseSettings, cache: Cache | None = None):
        if not chunks:
            raise ValueError("Cannot build a dense index with no chunks")
        cache = cache or Cache(enabled=False)
        self.cfg = cfg
        self.embedder = models.load_embedder(cfg.model, cfg.device)
        texts = [cfg.doc_prefix + c.text for c in chunks]
        self._warn_long_chunks(texts)
        key = {
            "chunks": fingerprint(chunks),
            "model": cfg.model,
            "doc_prefix": cfg.doc_prefix,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "sentence_transformers": _version("sentence-transformers"),
        }
        emb = cache.array("embeddings", key, lambda: self.embedder.encode(texts, batch_size=cfg.batch_size))
        self.embeddings = np.ascontiguousarray(emb, dtype=np.float32)

    def _warn_long_chunks(self, texts: list[str]) -> None:
        limit = self.embedder.max_seq_length
        count_tokens = getattr(self.embedder, "count_tokens", None)
        if count_tokens is not None:
            long = sum(1 for n in count_tokens(texts) if n > limit)
            how = "counted with the model's tokenizer"
        else:
            long = sum(1 for t in texts if len(t) / CHARS_PER_TOKEN > limit)
            how = f"estimated as characters / {CHARS_PER_TOKEN}"
        if long:
            log.warning(
                "%d of %d chunks (%.1f%%) are longer than %s's limit of %d tokens (%s); "
                "the model reads only the first %d tokens of those chunks",
                long, len(texts), 100 * long / len(texts), self.cfg.model, limit, how, limit,
            )

    def encode_query(self, query: str) -> np.ndarray:
        return self.embedder.encode([self.cfg.query_prefix + query], batch_size=1)[0]

    def scores(self, query: str) -> np.ndarray:
        # rows are L2-normalised, so the dot product is the cosine similarity
        return (self.embeddings @ self.encode_query(query)).astype(float)

    def warmup(self) -> None:
        self.encode_query("warm-up query")

    def index_size_bytes(self) -> int:
        return int(self.embeddings.nbytes)
