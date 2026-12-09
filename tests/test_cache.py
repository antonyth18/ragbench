import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ragbench.cache import Cache, cache_key, cache_summary, clear_cache
from ragbench.cli import main
from ragbench.config import parse_config
from ragbench.runner import DETERMINISTIC_KEYS, run_experiment, verify_run
from ragbench.store import load_run

FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


class Counter:
    def __init__(self, value):
        self.value, self.n = value, 0

    def __call__(self):
        self.n += 1
        return self.value


# --- Cache ---------------------------------------------------------------------------

def test_hit_miss_and_files(tmp_path):
    cache = Cache(tmp_path)
    compute = Counter(np.arange(5, dtype=np.float32))
    a = cache.array("embeddings", {"model": "m", "chunks": "abc"}, compute)
    assert cache.events == {"embeddings": "miss"}
    b = cache.array("embeddings", {"model": "m", "chunks": "abc"}, compute)
    assert cache.events == {"embeddings": "hit"} and compute.n == 1
    assert np.array_equal(a, b)
    key = cache_key({"model": "m", "chunks": "abc"})
    assert len(key) == 24
    meta = json.loads((tmp_path / "embeddings" / f"{key}.json").read_text())
    assert meta["key_parts"] == {"chunks": "abc", "model": "m"} and meta["created_at"]
    assert not list((tmp_path / "embeddings").glob(".*"))  # no temporary files left


def test_key_order_does_not_matter(tmp_path):
    cache = Cache(tmp_path)
    compute = Counter({"x": 1})
    cache.obj("bm25", {"a": 1, "b": [1, 2]}, compute)
    cache.obj("bm25", {"b": [1, 2], "a": 1}, compute)
    assert compute.n == 1 and cache.events["bm25"] == "hit"


def test_different_keys_are_different_entries(tmp_path):
    cache = Cache(tmp_path)
    compute = Counter([1])
    cache.obj("bm25", {"k1": 1.5}, compute)
    cache.obj("bm25", {"k1": 1.2}, compute)
    assert compute.n == 2


def test_corrupt_entry_is_rebuilt(tmp_path, caplog):
    cache = Cache(tmp_path)
    compute = Counter(np.ones(3))
    cache.array("embeddings", {"k": 1}, compute)
    path = cache.path("embeddings", {"k": 1}, "npy")
    path.write_bytes(b"not a numpy file")
    again = cache.array("embeddings", {"k": 1}, compute)
    assert compute.n == 2 and cache.events["embeddings"] == "miss"
    assert np.array_equal(again, np.ones(3)) and "could not be read" in caplog.text
    assert np.array_equal(np.load(path), np.ones(3))  # rewritten


def test_disabled_cache_writes_nothing(tmp_path):
    cache = Cache(tmp_path / "c", enabled=False)
    compute = Counter([1])
    cache.obj("bm25", {"k": 1}, compute)
    cache.obj("bm25", {"k": 1}, compute)
    assert compute.n == 2 and cache.events == {"bm25": "disabled"}
    assert not (tmp_path / "c").exists()


def test_summary_and_clear(tmp_path):
    cache = Cache(tmp_path)
    cache.obj("bm25", {"k": 1}, lambda: [1])
    cache.array("embeddings", {"k": 1}, lambda: np.zeros(10))
    cache.array("embeddings", {"k": 2}, lambda: np.zeros(10))
    s = cache_summary(tmp_path)
    assert s["bm25"]["entries"] == 1 and s["embeddings"]["entries"] == 2
    assert s["embeddings"]["bytes"] > 160
    assert clear_cache(tmp_path) == 3
    assert cache_summary(tmp_path) == {}


def test_cli_cache_command(tmp_path, capsys):
    Cache(tmp_path / "c").obj("bm25", {"k": 1}, lambda: [1])
    assert main(["--cache-dir", str(tmp_path / "c"), "cache"]) == 0
    assert "bm25" in capsys.readouterr().out
    assert main(["--cache-dir", str(tmp_path / "c"), "cache", "--clear"]) == 0
    assert "Removed 1" in capsys.readouterr().out


# --- runs with the cache and fake models ----------------------------------------------------

def _config(**over):
    raw = {
        "name": "t",
        "corpus": str(FIXTURE),
        "chunker": {"type": "section", "max_size": 300},
        "k_values": [1, 3, 5],
        **over,
    }
    return parse_config(raw)


def test_second_dense_run_hits_the_cache(tmp_path, fake_models):
    cfg = _config(retriever={"type": "dense"})
    first = load_run(run_experiment(cfg, tmp_path / "runs", tmp_path / "cache").name, tmp_path / "runs")
    embedded = fake_models.chunks_embedded()
    assert first["meta"]["cache"] == {"embeddings": "miss"} and embedded > 0
    second = load_run(run_experiment(cfg, tmp_path / "runs", tmp_path / "cache").name, tmp_path / "runs")
    assert second["meta"]["cache"] == {"embeddings": "hit"}
    assert fake_models.chunks_embedded() == embedded  # no chunk embedded again
    for key in DETERMINISTIC_KEYS:
        assert first["metrics"][key] == second["metrics"][key]


def test_no_cache_run_records_disabled(tmp_path):
    cfg = _config()
    run = load_run(run_experiment(cfg, tmp_path / "runs", tmp_path / "cache", use_cache=False).name, tmp_path / "runs")
    assert run["meta"]["cache"] == {"bm25": "disabled"}
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "retriever,reranker",
    [
        ({"type": "hybrid", "fusion": "rrf", "rrf_k": 60}, None),
        ({"type": "hybrid", "fusion": "weighted", "dense_weight": 0.3}, None),
        ({"type": "hybrid", "fusion": "rrf"}, {"candidates": 8}),
        ({"type": "bm25"}, {"candidates": 5}),
    ],
)
def test_model_pipelines_end_to_end_and_reproducible(tmp_path, fake_models, retriever, reranker):
    over = {"retriever": retriever}
    if reranker:
        over["reranker"] = reranker
    cfg = _config(**over)
    runs, cache = tmp_path / "runs", tmp_path / "cache"
    a = load_run(run_experiment(cfg, runs, cache).name, runs)
    b = load_run(run_experiment(cfg, runs, cache).name, runs)
    for key in DETERMINISTIC_KEYS:
        assert a["metrics"][key] == b["metrics"][key]
    assert a["metrics"]["overall"]["n_questions"] == 6
    assert "hit@1" in a["metrics"]["overall"]
    first = a["per_question"][0]["retrieved"][0]
    assert "label" in first and first["label"]
    report = verify_run(a["meta"]["run_id"], runs, cache)
    assert report.identical, report.differences


def test_verify_ignores_the_cache_by_default(tmp_path, fake_models):
    cfg = _config(retriever={"type": "dense"})
    runs, cache = tmp_path / "runs", tmp_path / "cache"
    run_id = run_experiment(cfg, runs, cache).name
    # poison the cached embeddings: a cache-using verify would now see different rankings
    for f in (cache / "embeddings").glob("*.npy"):
        emb = np.load(f)
        np.save(f, emb[::-1].copy(), allow_pickle=False)
    assert verify_run(run_id, runs, cache).identical
    assert not verify_run(run_id, runs, cache, use_cache=True).identical


def test_cli_reports_model_error_without_traceback(tmp_path, capsys, monkeypatch):
    from ragbench import models

    def broken(name, device="cpu"):
        raise models.ModelError(f"Could not load model '{name}'")

    monkeypatch.setattr(models, "load_embedder", broken)
    cfg_path = tmp_path / "dense.yaml"
    cfg_path.write_text(
        f"name: d\ncorpus: {FIXTURE}\nchunker: {{type: section}}\nretriever: {{type: dense, model: nope/model}}\n"
    )
    assert main(["--runs-dir", str(tmp_path / "runs"), "--cache-dir", str(tmp_path / "c"), "run", str(cfg_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("Error: Could not load model 'nope/model'") and "Traceback" not in err
