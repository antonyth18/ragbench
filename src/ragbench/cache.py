"""On-disk cache for expensive, deterministic index pieces (BM25 indexes, chunk embeddings).

    cache/<kind>/<key>.npy|.pkl   the cached value
    cache/<kind>/<key>.json       the key parts it was built from, and when

<key> is the first 24 hex digits of the SHA-256 of the key parts as sorted JSON,
so the order of the key parts does not matter. The key parts must name
everything the value depends on (chunk fingerprint, settings, library versions).
Writes are atomic: a temporary file in the same folder, then os.replace.
An entry that cannot be read is logged and rebuilt.

Query embeddings are never cached: encoding the query is part of the measured
search latency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import shutil
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("cache")


def cache_key(key_parts: dict) -> str:
    blob = json.dumps(key_parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


class Cache:
    def __init__(self, root: Path | str = DEFAULT_CACHE_DIR, enabled: bool = True):
        self.root = Path(root)
        self.enabled = enabled
        self.events: dict[str, str] = {}  # kind -> "hit" | "miss" | "disabled"

    def array(self, kind: str, key_parts: dict, compute: Callable[[], np.ndarray]) -> np.ndarray:
        """A numpy array, stored as .npy without pickle."""

        def save(f, value):
            np.save(f, np.asarray(value), allow_pickle=False)

        def load(path):
            return np.load(path, allow_pickle=False)

        return self._get(kind, key_parts, compute, "npy", save, load)

    def obj(self, kind: str, key_parts: dict, compute: Callable[[], Any]) -> Any:
        """Any picklable object. Only load cache folders you created yourself."""

        def save(f, value):
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)

        def load(path):
            with open(path, "rb") as f:
                return pickle.load(f)

        return self._get(kind, key_parts, compute, "pkl", save, load)

    def path(self, kind: str, key_parts: dict, ext: str) -> Path:
        return self.root / kind / f"{cache_key(key_parts)}.{ext}"

    def _get(self, kind, key_parts, compute, ext, save, load):
        if not self.enabled:
            self.events[kind] = "disabled"
            return compute()
        path = self.path(kind, key_parts, ext)
        if path.is_file():
            try:
                value = load(path)
            except Exception as exc:  # noqa: BLE001 - any unreadable entry is rebuilt
                log.warning("Cache entry %s could not be read (%s); rebuilding it", path, exc)
            else:
                self.events[kind] = "hit"
                log.info("Cache hit: %s %s", kind, path.stem)
                return value
        self.events[kind] = "miss"
        value = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, lambda f: save(f, value))
        meta = {"kind": kind, "key_parts": key_parts, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _atomic_write(path.with_suffix(".json"), lambda f: f.write(json.dumps(meta, indent=2, sort_keys=True).encode()))
        log.info("Cache miss: %s %s (stored)", kind, path.stem)
        return value


def _atomic_write(path: Path, write: Callable) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cache_summary(root: Path | str = DEFAULT_CACHE_DIR) -> dict[str, dict[str, int]]:
    """Entries and bytes on disk per kind."""
    root = Path(root)
    out: dict[str, dict[str, int]] = {}
    if not root.is_dir():
        return out
    for kind_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [p for p in kind_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
        out[kind_dir.name] = {
            "entries": sum(1 for p in files if p.suffix != ".json"),
            "bytes": sum(p.stat().st_size for p in files),
        }
    return out


def clear_cache(root: Path | str = DEFAULT_CACHE_DIR) -> int:
    """Delete every cache entry. Returns the number of entries removed."""
    root = Path(root)
    n = sum(s["entries"] for s in cache_summary(root).values())
    if root.is_dir():
        shutil.rmtree(root)
    return n
