import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ragbench.chunking import fixed_chunks
from ragbench.config import ConfigError, parse_config
from ragbench.corpus import CorpusError, Document, find_quote, load_corpus
from ragbench.retrievers.base import top_k

FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


# --- chunking -------------------------------------------------------------

def test_fixed_chunks_offsets():
    # size 10, overlap 3 -> step 7 over 25 characters: 0-10, 7-17, 14-24, 21-25
    doc = Document("d", "abcdefghijklmnopqrstuvwxy")
    chunks = fixed_chunks(doc, size=10, overlap=3)
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17), (14, 24), (21, 25)]
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)
    assert [c.chunk_id for c in chunks] == ["d#0", "d#1", "d#2", "d#3"]


def test_fixed_chunks_short_document_is_one_chunk():
    chunks = fixed_chunks(Document("d", "short"), size=10, overlap=2)
    assert [(c.start, c.end) for c in chunks] == [(0, 5)]


# --- quotes and corpus loading -------------------------------------------

def test_find_quote_ignores_whitespace_differences():
    text = "Section 6.\nA borrower who keeps an\n   overdue item shall pay"
    start, end = find_quote(text, "who keeps an overdue item", "d")
    assert text[start:end] == "who keeps an\n   overdue item"


def test_find_quote_rejects_missing_and_ambiguous():
    with pytest.raises(ValueError, match="not found"):
        find_quote("abc def", "xyz")
    with pytest.raises(ValueError, match="2 times"):
        find_quote("the fee. the fee.", "the fee")


def test_load_fixture_corpus():
    corpus = load_corpus(FIXTURE)
    assert corpus.name == "mini_corpus"
    assert sorted(corpus.documents) == ["library_act", "parks_act"]
    assert len(corpus.questions) == 6
    q5 = next(q for q in corpus.questions if q.qid == "q05")
    assert len(q5.gold) == 2
    g = q5.gold[0]
    assert corpus.documents[g.doc_id].text[g.start : g.end].startswith("The State Government shall appoint")


def _copy_fixture(tmp_path: Path) -> Path:
    dst = tmp_path / "corpus"
    shutil.copytree(FIXTURE, dst)
    return dst


def test_question_errors_are_reported_together(tmp_path):
    root = _copy_fixture(tmp_path)
    lines = [
        "{not json",
        json.dumps({"id": "a", "question": "x", "gold": [{"doc_id": "missing_doc", "quote": "x"}]}),
        json.dumps({"id": "b", "question": "x", "gold": [{"doc_id": "parks_act", "quote": "no such words here"}]}),
        json.dumps({"id": "c", "question": "x", "gold": [{"doc_id": "parks_act", "start": 0, "end": 10}]}),
        json.dumps({"id": "c", "question": "y", "gold": [{"doc_id": "parks_act", "start": 0, "end": 10}]}),
        json.dumps({"id": "d", "question": "x", "gold": [{"doc_id": "parks_act", "start": 0, "end": 10**9}]}),
    ]
    (root / "questions.jsonl").write_text("\n".join(lines))
    with pytest.raises(CorpusError) as exc:
        load_corpus(root)
    msg = str(exc.value)
    assert "line 1: not valid JSON" in msg
    assert "unknown doc_id 'missing_doc'" in msg
    assert "quote not found" in msg
    assert "duplicate question id 'c'" in msg
    assert "outside 'parks_act'" in msg


def test_missing_docs_folder(tmp_path):
    root = _copy_fixture(tmp_path)
    shutil.rmtree(root / "docs")
    with pytest.raises(CorpusError, match="No documents found"):
        load_corpus(root)


def test_data_hash_changes_when_questions_change(tmp_path):
    root = _copy_fixture(tmp_path)
    before = load_corpus(root).data_hash
    with (root / "questions.jsonl").open("a") as f:
        f.write(json.dumps({"id": "new", "question": "x", "gold": [{"doc_id": "parks_act", "start": 0, "end": 5}]}) + "\n")
    assert load_corpus(root).data_hash != before


# --- config -----------------------------------------------------------------

def test_config_defaults_and_k_values_sorted():
    cfg = parse_config({"name": "n", "corpus": "c", "k_values": [10, 1, 5, 5]})
    assert cfg.k_values == [1, 5, 10]
    assert cfg.chunker.size == 512 and cfg.retriever.type == "bm25"


def test_config_errors_are_readable():
    with pytest.raises(ConfigError, match="chunker: Value error, overlap"):
        parse_config({"name": "n", "corpus": "c", "chunker": {"type": "fixed", "size": 100, "overlap": 100}})
    with pytest.raises(ConfigError, match="overlab"):
        parse_config({"name": "n", "corpus": "c", "chunker": {"type": "fixed", "overlab": 10}})


def test_config_hash_ignores_key_order():
    a = parse_config({"name": "n", "corpus": "c", "seed": 1, "k_values": [1, 5]})
    b = parse_config({"k_values": [5, 1], "seed": 1, "corpus": "c", "name": "n"})
    assert a.config_hash() == b.config_hash()


# --- retrieval tie-breaking ---------------------------------------------------

def test_top_k_breaks_ties_by_index():
    scores = np.array([1.0, 3.0, 3.0, 0.5, 3.0])
    assert [i for i, _ in top_k(scores, 4)] == [1, 2, 4, 0]


def test_config_with_a_repeated_key_is_rejected(tmp_path):
    # Plain YAML keeps the last of two equal keys without a word; a config must not.
    from ragbench.config import ConfigError, load_config

    path = tmp_path / "dup.yaml"
    path.write_text(
        "name: dup\ncorpus: corpora/x\nchunker: {type: fixed}\n"
        "retriever:\n  type: dense\n  batch_size: 8\n  batch_size: 32\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="'batch_size' is given more than once"):
        load_config(path)
