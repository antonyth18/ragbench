"""Thin wrappers over sentence-transformers models (embedders and cross-encoders).

sentence-transformers (and with it torch) is imported only when a model is
loaded, so BM25-only runs never import torch. Written against
sentence-transformers 5.x: SentenceTransformer.encode and CrossEncoder.predict.
"""

from __future__ import annotations

import functools
import importlib
import logging

import numpy as np

log = logging.getLogger(__name__)


class ModelError(Exception):
    """Raised when a model cannot be loaded or gives unusable output. The message is shown to the user."""


def realign_parameters(module, alignment: int = 64) -> int:
    """Copy any parameter or buffer whose memory is not `alignment`-byte aligned; return how many.

    Some safetensors files are memory-mapped so that a weight starts at an odd
    address. On at least macOS arm64 with torch 2.10, a float32 matrix multiply
    on such a weight returns garbage (values near 3e38, then NaN), with no error.
    cross-encoder/ms-marco-MiniLM-L-6-v2 is one such file. A copy is aligned.
    """
    if not (hasattr(module, "parameters") and hasattr(module, "buffers")):
        return 0
    moved = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        if tensor.numel() and tensor.data_ptr() % alignment:
            tensor.data = tensor.data.clone()
            moved += 1
    return moved


def _load(class_name: str, name: str, device: str):
    try:
        st = importlib.import_module("sentence_transformers")
    except ImportError as exc:
        raise ModelError(
            "sentence-transformers is not installed; it is needed for dense, hybrid and reranker "
            "configs (pip install 'sentence-transformers>=3.0')"
        ) from exc
    try:
        model = getattr(st, class_name)(name, device=device)
    except Exception as exc:  # noqa: BLE001 - any loading failure becomes one readable message
        raise ModelError(
            f"Could not load model '{name}' on device '{device}': {exc}. "
            "The first use of a model downloads it from Hugging Face; check the model name and "
            "your internet connection, or give the path of a local model folder instead."
        ) from exc
    moved = realign_parameters(model)
    if moved:
        log.debug("Copied %d misaligned tensors of %s", moved, name)
    return model


def _check_finite(values: np.ndarray, name: str, what: str) -> np.ndarray:
    if not np.isfinite(values).all():
        bad = int((~np.isfinite(values)).sum())
        raise ModelError(
            f"Model '{name}' returned {bad} non-finite {what} (NaN or infinity); its output cannot be used. "
            "Try another device, or another version of torch."
        )
    return values


class SentenceTransformerEmbedder:
    def __init__(self, name: str, device: str = "cpu"):
        self.name = name
        self.device = device
        self._model = _load("SentenceTransformer", name, device)

    @property
    def max_seq_length(self) -> int:
        return int(self._model.max_seq_length)

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Tokens per text as the model sees them (special tokens included, before truncation)."""
        ids = self._model.tokenizer(list(texts), add_special_tokens=True, verbose=False)["input_ids"]
        return [len(x) for x in ids]

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """float32 array of shape (len(texts), dim), every row L2-normalised."""
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return _check_finite(np.asarray(vectors, dtype=np.float32), self.name, "embedding values")


class SentenceTransformerCrossEncoder:
    def __init__(self, name: str, device: str = "cpu"):
        self.name = name
        self.device = device
        self._model = _load("CrossEncoder", name, device)

    def score(self, query: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """One relevance score per text, as a 1-D float array."""
        if not texts:
            return np.zeros(0, dtype=np.float32)
        scores = self._model.predict(
            [(query, t) for t in texts],
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _check_finite(np.asarray(scores, dtype=np.float32).reshape(-1), self.name, "scores")


@functools.lru_cache(maxsize=None)
def load_embedder(name: str, device: str = "cpu") -> SentenceTransformerEmbedder:
    """One embedder per (name, device) per process."""
    log.info("Loading embedding model %s on %s", name, device)
    return SentenceTransformerEmbedder(name, device)


@functools.lru_cache(maxsize=None)
def load_cross_encoder(name: str, device: str = "cpu") -> SentenceTransformerCrossEncoder:
    """One cross-encoder per (name, device) per process."""
    log.info("Loading cross-encoder %s on %s", name, device)
    return SentenceTransformerCrossEncoder(name, device)


def seed_models(seed: int) -> None:
    """Seed torch, if it is installed (models are used in eval mode, so this is a safeguard)."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return
    torch.manual_seed(seed)
