"""Splitting documents into chunks.

Every chunk keeps the character offsets it came from, so relevance can be
decided by comparing offsets with gold spans, independently of the chunker.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ChunkerConfig
from .corpus import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str


def chunk_documents(documents: dict[str, Document], cfg: ChunkerConfig) -> list[Chunk]:
    """Chunk all documents in doc_id order, so the chunk list is the same on every run."""
    chunks: list[Chunk] = []
    for doc_id in sorted(documents):
        if cfg.type == "fixed":
            chunks.extend(fixed_chunks(documents[doc_id], cfg.size, cfg.overlap))
        else:  # pragma: no cover - config validation makes this unreachable
            raise ValueError(f"Unknown chunker type: {cfg.type}")
    return chunks


def fixed_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Fixed windows of `size` characters; each window starts `size - overlap` after the last.

    Windows may cut through words. That is the point of this baseline: it ignores
    the document's structure entirely.
    """
    step = size - overlap
    text = doc.text
    chunks: list[Chunk] = []
    start = 0
    while True:
        end = min(start + size, len(text))
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, start, end, text[start:end]))
        if end == len(text):
            return chunks
        start += step
