import json

import numpy as np
import pandas as pd
import pytest

from ragbench.analysis import (
    RUNS_COLUMNS,
    DataMismatch,
    by_type_table,
    compare_runs,
    comparison_markdown,
    paired_bootstrap,
    per_question_csv,
    per_question_table,
    question_diff,
    run_json,
    runs_csv,
    runs_table,
    scan_runs,
    short_label,
)
from ragbench.config import parse_config
from ragbench.store import load_run, write_run


def make_run(runs_dir, run_id, mrr_values, data_hash="data1", retriever=None, reranker=None, chunker=None):
    """A hand-built run: one question per value; the value is the question's mrr (and hit@1)."""
    raw = {"name": run_id, "corpus": "c", "k_values": [1, 5]}
    if retriever:
        raw["retriever"] = retriever
    if reranker:
        raw["reranker"] = reranker
    if chunker:
        raw["chunker"] = chunker
    cfg = parse_config(raw)
    per_q = []
    for i, v in enumerate(mrr_values):
        rank = None if v == 0 else round(1 / v)
        retrieved = [
            {"rank": r, "chunk_id": f"d#{r}", "doc_id": "d", "start": 0, "end": 10, "label": "",
             "score": 1.0 / r, "gold_hits": [0] if r == rank else [], "text": "x"}
            for r in range(1, 6)
        ]
        per_q.append({
            "id": f"q{i + 1:02d}",
            "question": f"question {i + 1}",
            "type": "lexical" if i % 2 == 0 else "paraphrase",
            "gold": [{"doc_id": "d", "start": 0, "end": 5, "text": "abcde"}],
            "retrieved": retrieved,
            "metrics": {"mrr": v, "hit@1": float(v == 1), "recall@1": float(v == 1), "ndcg@1": float(v == 1),
                        "hit@5": float(v > 0), "recall@5": float(v > 0), "ndcg@5": v},
            "latency_ms": 1.0 + i,
        })
    mean = float(np.mean(mrr_values))
    overall = {"n_questions": len(mrr_values), "mrr": mean, "hit@1": 0.5, "recall@1": 0.5, "ndcg@1": 0.5,
               "hit@5": 1.0, "recall@5": 1.0, "ndcg@5": 0.7}
    metrics = {
        "overall": overall,
        "by_type": {"lexical": {"n": 1, **{k: v for k, v in overall.items() if k != "n_questions"}}},
        "index": {"n_chunks": 10, "index_bytes": 2 * 1024 * 1024},
        "latency_ms": {"mean": 2.0, "p50": 1.5, "p95": 4.0},
        "build_seconds": 0.1,
    }
    meta = {"run_id": run_id, "name": run_id, "config_hash": cfg.config_hash(), "corpus_name": "c",
            "corpus_path": "c", "data_hash": data_hash, "started_at": "2026-12-09T10:00:00+00:00"}
    write_run(runs_dir, run_id, cfg, meta, metrics, per_q)
    return load_run(run_id, runs_dir)


# --- bootstrap ------------------------------------------------------------------------

def test_bootstrap_constant_difference():
    mean, lo, hi = paired_bootstrap([0.25] * 20, n_boot=2000, seed=0)
    assert (mean, lo, hi) == (0.25, 0.25, 0.25)


def test_bootstrap_symmetric_difference_is_no_clear_difference(tmp_path):
    a = make_run(tmp_path, "a", [0.0, 0.5, 0.5, 1.0])
    b = make_run(tmp_path, "b", [1.0, 0.5, 0.5, 0.0])  # differences [1, 0, 0, -1]
    c = compare_runs(a, b, "mrr", n_boot=5000, seed=0)
    assert c.mean_diff == 0.0
    assert c.ci_low < 0 < c.ci_high
    assert c.verdict == "no clear difference"


def test_bootstrap_same_seed_same_ci():
    diffs = [0.1, -0.3, 0.5, 0.0, 0.2, 1.0, -1.0]
    assert paired_bootstrap(diffs, seed=7) == paired_bootstrap(diffs, seed=7)
    assert paired_bootstrap(diffs, seed=7) != paired_bootstrap(diffs, seed=8)


def test_compare_counts_and_verdict_by_hand(tmp_path):
    # A: [1, 0.5, 0, 0.25, 1]   B: [1, 1, 0.5, 0, 1]   B - A: [0, 0.5, 0.5, -0.25, 0]
    a = make_run(tmp_path, "a", [1.0, 0.5, 0.0, 0.25, 1.0])
    b = make_run(tmp_path, "b", [1.0, 1.0, 0.5, 0.0, 1.0])
    c = compare_runs(a, b, "mrr", n_boot=2000)
    assert (c.b_better, c.a_better, c.tied) == (2, 1, 2)
    assert c.mean_a == pytest.approx(0.55) and c.mean_b == pytest.approx(0.7)
    assert c.mean_diff == pytest.approx(0.15)
    assert c.n_questions == 5 and c.run_a == "a" and c.run_b == "b"


def test_clear_improvement_verdicts(tmp_path):
    a = make_run(tmp_path, "a", [0.0] * 10)
    b = make_run(tmp_path, "b", [1.0] * 10)
    assert compare_runs(a, b, "mrr").verdict == "B is better"
    assert compare_runs(b, a, "mrr").verdict == "A is better"


def test_different_data_hash_is_refused(tmp_path):
    a = make_run(tmp_path, "a", [1.0, 0.5], data_hash="aaa111")
    b = make_run(tmp_path, "b", [1.0, 0.5], data_hash="bbb222")
    with pytest.raises(DataMismatch, match="aaa111") as exc:
        compare_runs(a, b, "mrr")
    assert "bbb222" in str(exc.value)
    with pytest.raises(DataMismatch):
        question_diff(a, b, "mrr")


def test_unknown_metric_is_refused(tmp_path):
    a = make_run(tmp_path, "a", [1.0])
    b = make_run(tmp_path, "b", [0.5])
    with pytest.raises(ValueError, match="recall@10"):
        compare_runs(a, b, "recall@10")


def test_question_diff_sorted(tmp_path):
    a = make_run(tmp_path, "a", [1.0, 0.5, 0.0, 0.25, 1.0])
    b = make_run(tmp_path, "b", [1.0, 1.0, 0.5, 0.0, 1.0])
    df = question_diff(a, b, "mrr")
    assert df["id"].tolist() == ["q04", "q01", "q05", "q02", "q03"]
    assert df["diff"].tolist() == [-0.25, 0.0, 0.0, 0.5, 0.5]
    assert list(df.columns) == ["id", "type", "question", "a", "b", "diff"]


# --- tables ---------------------------------------------------------------------------

def test_runs_table_empty_or_missing_folder(tmp_path):
    for folder in (tmp_path / "missing", tmp_path):
        df = runs_table(folder)
        assert df.empty and list(df.columns) == RUNS_COLUMNS


def test_runs_table_rows_and_labels(tmp_path):
    make_run(tmp_path, "20261209-100000-aaaaaa", [1.0, 0.5])
    make_run(
        tmp_path, "20261209-110000-bbbbbb", [0.5, 0.5],
        chunker={"type": "section", "max_size": 1000},
        retriever={"type": "hybrid", "fusion": "rrf"},
        reranker={"candidates": 10},
    )
    df = runs_table(tmp_path)
    assert df["run_id"].tolist() == ["20261209-110000-bbbbbb", "20261209-100000-aaaaaa"]  # newest first
    assert df["short_label"].tolist() == ["section-1000 · hybrid rrf · rerank", "fixed-512 · bm25"]
    top = df.iloc[0]
    assert top["retriever_model"] == "sentence-transformers/all-MiniLM-L6-v2" and top["fusion"] == "rrf"
    assert top["reranker"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert df.iloc[1]["reranker"] == "none" and df.iloc[1]["chunk_size"] == 512
    assert top["index_mib"] == 2.0 and top["latency_p95_ms"] == 4.0
    for col in ["mrr", "hit@1", "recall@5", "ndcg@5", "n_chunks", "build_seconds", "data_hash", "started_at"]:
        assert col in df.columns
    assert list(df.columns).index("mrr") < list(df.columns).index("hit@1") < list(df.columns).index("recall@1")


def test_dense_label(tmp_path):
    run = make_run(tmp_path, "d", [1.0], retriever={"type": "dense", "model": "BAAI/bge-small-en-v1.5"})
    assert short_label(run) == "fixed-512 · dense bge-small-en-v1.5"


def test_per_question_and_by_type(tmp_path):
    run = make_run(tmp_path, "a", [1.0, 0.0, 0.5])
    df = per_question_table(run)
    assert df["first_relevant_rank"].tolist() == [1, pd.NA, 2]
    assert df["id"].tolist() == ["q01", "q02", "q03"] and "recall@5" in df and "latency_ms" in df
    bt = by_type_table([run])
    assert bt.iloc[0]["type"] == "lexical" and bt.iloc[0]["n"] == 1 and "mrr" in bt


def test_broken_run_folders_are_reported_not_raised(tmp_path):
    make_run(tmp_path, "good", [1.0])
    make_run(tmp_path, "badjson", [1.0])
    (tmp_path / "badjson" / "metrics.json").write_text("{ not json")
    make_run(tmp_path, "missing", [1.0])
    (tmp_path / "missing" / "per_question.jsonl").unlink()
    scan = scan_runs(tmp_path)
    assert [r["meta"]["run_id"] for r in scan.runs] == ["good"]
    msgs = sorted(e.message() for e in scan.errors)
    assert msgs[0].startswith("Run badjson could not be read: metrics.json is not valid JSON")
    assert msgs[1] == "Run missing could not be read: per_question.jsonl is missing."
    assert runs_table(tmp_path)["run_id"].tolist() == ["good"]


# --- exports --------------------------------------------------------------------------

def test_exports(tmp_path):
    a = make_run(tmp_path, "a", [1.0, 0.5])
    b = make_run(tmp_path, "b", [0.5, 0.5], retriever={"type": "dense"})
    assert runs_csv(runs_table(tmp_path)).decode().startswith("run_id,name,corpus,short_label")
    assert per_question_csv(a).decode().splitlines()[0].startswith("id,type,question,mrr")
    data = json.loads(run_json(a))
    assert set(data) == {"config", "meta", "metrics", "per_question"} and len(data["per_question"]) == 2
    md = comparison_markdown([a, b]).decode()
    lines = md.splitlines()
    assert lines[0].startswith("| Pipeline | Run | MRR |")
    assert "| fixed-512 · bm25 | a | 0.750 | 0.500 | 1.000 | – |" in md  # no recall@10 in these runs
    assert "Corpus: c." in md
