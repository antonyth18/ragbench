"""The experiment runner: config + corpus -> stored run.

Pipeline for one run:
    load corpus -> chunk -> build index -> search every question -> judge relevance
    -> compute metrics -> write runs/<run_id>/
"""

from __future__ import annotations

import logging
import platform
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from . import __version__
from .cache import DEFAULT_CACHE_DIR, Cache
from .chunking import chunk_documents
from .config import RunConfig
from .corpus import Corpus, load_corpus
from .metrics import judge, mean_by_group, mean_metrics, percentile, question_metrics
from .retrievers import build_pipeline
from .store import DEFAULT_RUNS_DIR, load_run, new_run_id, write_run

log = logging.getLogger(__name__)

# Keys of metrics.json that must be identical when the same config is re-run on
# the same data. Latency and build time are measurements of the machine, not of
# the pipeline, so they are excluded.
DETERMINISTIC_KEYS = ("overall", "by_type", "index")


@dataclass
class Evaluation:
    metrics: dict
    per_question: list[dict]


def evaluate(cfg: RunConfig, corpus: Corpus, cache: Cache | None = None) -> Evaluation:
    """Run the pipeline in memory and return metrics and per-question results.

    build_seconds covers chunking and building the pipeline (including model
    loading and cache reads). The pipeline is warmed up before any query is timed.
    """
    cache = cache or Cache(enabled=False)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.uses_models:
        from .models import seed_models

        seed_models(cfg.seed)

    t0 = time.perf_counter()
    chunks = chunk_documents(corpus.documents, cfg.chunker)
    retriever = build_pipeline(cfg, chunks, cache)
    build_seconds = time.perf_counter() - t0
    log.info("Indexed %d chunks from %d documents in %.2fs", len(chunks), len(corpus.documents), build_seconds)
    retriever.warmup()

    rows, groups, per_question, latencies = [], [], [], []
    for q in corpus.questions:
        t = time.perf_counter()
        results = retriever.search(q.text, cfg.max_k)
        latency_ms = (time.perf_counter() - t) * 1000
        latencies.append(latency_ms)

        ranked = [chunks[i] for i, _ in results]
        hits = judge(ranked, q.gold, cfg.relevance.min_overlap)
        m = question_metrics(hits, len(q.gold), cfg.k_values)
        rows.append(m)
        groups.append(q.qtype)
        per_question.append(
            {
                "id": q.qid,
                "question": q.text,
                "type": q.qtype,
                "gold": [
                    {
                        "doc_id": g.doc_id,
                        "start": g.start,
                        "end": g.end,
                        "text": corpus.documents[g.doc_id].text[g.start : g.end],
                    }
                    for g in q.gold
                ],
                "retrieved": [
                    {
                        "rank": rank,
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "start": c.start,
                        "end": c.end,
                        "label": c.label,
                        "score": round(score, 6),
                        "gold_hits": sorted(h),
                        "text": c.text,
                    }
                    for rank, (c, (_, score), h) in enumerate(zip(ranked, results, hits), start=1)
                ],
                "metrics": m,
                "latency_ms": round(latency_ms, 3),
            }
        )

    metrics = {
        "overall": {"n_questions": len(rows), **mean_metrics(rows)},
        "by_type": mean_by_group(rows, groups),
        "index": {"n_chunks": len(chunks), "index_bytes": retriever.index_size_bytes()},
        "latency_ms": {
            "mean": sum(latencies) / len(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "build_seconds": build_seconds,
    }
    return Evaluation(metrics=metrics, per_question=per_question)


def run_experiment(
    cfg: RunConfig,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> Path:
    """Evaluate a config and store the run. Returns the run folder."""
    corpus = load_corpus(cfg.corpus)
    log.info(
        "Corpus '%s': %d documents, %d questions (data hash %s)",
        corpus.name, len(corpus.documents), len(corpus.questions), corpus.data_hash,
    )
    started = datetime.now(timezone.utc)
    cache = Cache(cache_dir, enabled=use_cache)
    result = evaluate(cfg, corpus, cache)
    run_id = new_run_id(cfg, runs_dir)
    meta = {
        "run_id": run_id,
        "name": cfg.name,
        "config_hash": cfg.config_hash(),
        "corpus_name": corpus.name,
        "corpus_path": cfg.corpus,
        "data_hash": corpus.data_hash,
        "started_at": started.isoformat(timespec="seconds"),
        "cache": dict(cache.events),
        "environment": environment(),
    }
    path = write_run(runs_dir, run_id, cfg, meta, result.metrics, result.per_question)
    log.info("Stored run %s in %s", run_id, path)
    return path


@dataclass
class VerifyReport:
    run_id: str
    identical: bool
    differences: list[str]


def verify_run(
    run_id: str,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = False,
) -> VerifyReport:
    """Re-run a stored config on the current corpus data and compare with the stored results.

    By default everything is rebuilt without the cache, so the check covers the
    whole pipeline (a stale cache entry cannot hide a difference).
    """
    stored = load_run(run_id, runs_dir)
    cfg: RunConfig = stored["config"]
    corpus = load_corpus(cfg.corpus)
    diffs: list[str] = []
    if corpus.data_hash != stored["meta"]["data_hash"]:
        diffs.append(
            f"corpus data changed since the run (hash {stored['meta']['data_hash']} -> {corpus.data_hash}); "
            "results are not expected to match"
        )
    fresh = evaluate(cfg, corpus, Cache(cache_dir, enabled=use_cache))
    for key in DETERMINISTIC_KEYS:
        if fresh.metrics[key] != stored["metrics"][key]:
            diffs.append(f"metrics.{key} differs: stored {stored['metrics'][key]} vs now {fresh.metrics[key]}")
    if len(stored["per_question"]) != len(fresh.per_question):
        diffs.append(
            f"number of questions differs: stored {len(stored['per_question'])} vs now {len(fresh.per_question)}"
        )
    else:
        for old, new in zip(stored["per_question"], fresh.per_question):
            old_ids = [r["chunk_id"] for r in old["retrieved"]]
            new_ids = [r["chunk_id"] for r in new["retrieved"]]
            if old["id"] != new["id"] or old_ids != new_ids:
                diffs.append(f"question {old['id']}: ranking differs")
    return VerifyReport(run_id=run_id, identical=not diffs, differences=diffs)


def environment() -> dict:
    def version(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "not installed"

    return {
        "ragbench": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            p: version(p)
            for p in ("numpy", "rank-bm25", "pydantic", "PyYAML", "sentence-transformers", "transformers", "torch")
        },
    }
