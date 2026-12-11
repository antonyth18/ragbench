from pathlib import Path

import numpy as np
import pytest
from conftest import bag_of_words_vector

from ragbench.chunking import chunk_documents
from ragbench.config import parse_config
from ragbench.corpus import load_corpus
from ragbench.retrievers import (
    DenseRetriever,
    Pipeline,
    Reranker,
    build_pipeline,
    build_retriever,
    min_max,
    ranks,
    rrf_fuse,
    weighted_fuse,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


@pytest.fixture(scope="module")
def chunks():
    corpus = load_corpus(FIXTURE)
    cfg = parse_config({"name": "n", "corpus": "c", "chunker": {"type": "section", "max_size": 300}})
    return chunk_documents(corpus.documents, cfg.chunker)


def _cfg(**over):
    return parse_config({"name": "n", "corpus": "c", "k_values": [1, 3, 5], **over})


# --- fusion, by hand ----------------------------------------------------------------

def test_ranks_ties_go_to_lower_index():
    assert ranks([0.2, 0.9, 0.2, 0.5]).tolist() == [3, 1, 4, 2]


def test_rrf_by_hand():
    fused = rrf_fuse([[3, 2, 1], [0.1, 0.9, 0.5]], rrf_k=60)
    expected = [1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62]
    assert fused == pytest.approx(expected, abs=1e-12)


def test_weighted_by_hand():
    fused = weighted_fuse([0, 5, 10], [0.2, 0.6, 0.4], dense_weight=0.25)
    assert fused == pytest.approx([0.0, 0.625, 0.875], abs=1e-12)


def test_min_max_constant_scores_are_zero():
    assert min_max([3, 3, 3]).tolist() == [0.0, 0.0, 0.0]


# --- dense ----------------------------------------------------------------------------

def test_dense_equals_independent_cosine_ranking(fake_models, chunks):
    cfg = _cfg(retriever={"type": "dense", "query_prefix": "q: ", "doc_prefix": "d: "})
    retriever = build_retriever(cfg.retriever, chunks)
    assert isinstance(retriever, DenseRetriever)
    query = "late fee for an overdue book"

    def cosine(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    qv = bag_of_words_vector("q: " + query)
    expected = sorted(
        range(len(chunks)),
        key=lambda i: (-round(cosine(qv, bag_of_words_vector("d: " + chunks[i].text)), 6), i),
    )
    got = [i for i, _ in retriever.search(query, len(chunks))]
    assert got == expected
    assert retriever.index_size_bytes() == len(chunks) * 64 * 4


def test_dense_warns_about_long_chunks(fake_models, chunks, caplog):
    long = parse_config({"name": "n", "corpus": "c", "chunker": {"type": "fixed", "size": 600, "overlap": 0}})
    corpus = load_corpus(FIXTURE)
    build_retriever(_cfg(retriever={"type": "dense"}).retriever, chunk_documents(corpus.documents, long.chunker))
    assert "longer than" in caplog.text and "128 tokens" in caplog.text
    assert "estimated as characters / 4" in caplog.text


# --- hybrid and reranker ------------------------------------------------------------------

@pytest.mark.parametrize("fusion", ["rrf", "weighted"])
def test_hybrid_scores_are_fused_component_scores(fake_models, chunks, fusion):
    r = build_retriever(_cfg(retriever={"type": "hybrid", "fusion": fusion}).retriever, chunks)
    q = "who appoints the librarian"
    b, d = r.bm25.scores(q), r.dense.scores(q)
    expected = rrf_fuse([b, d], 60) if fusion == "rrf" else weighted_fuse(b, d, 0.5)
    assert r.scores(q) == pytest.approx(expected)
    assert r.index_size_bytes() == r.bm25.index_size_bytes() + r.dense.index_size_bytes()


def test_reranker_reorders_the_same_candidates(fake_models, chunks):
    cfg = _cfg(reranker={"candidates": 6})
    pipe = build_pipeline(cfg, chunks)
    q = "how many items may a borrower hold at one time"
    first = pipe.retriever.search(q, 6)
    reranked = pipe.reranker.rerank(q, first)
    assert sorted(i for i, _ in reranked) == sorted(i for i, _ in first)
    scores = [s for _, s in reranked]
    assert scores == sorted(scores, reverse=True)
    # equal cross-encoder scores keep first-stage order
    pos = {i: n for n, (i, _) in enumerate(first)}
    for (a, sa), (b, sb) in zip(reranked, reranked[1:]):
        if sa == sb:
            assert pos[a] < pos[b]
    assert pipe.search(q, 3) == reranked[:3]


def test_pipeline_without_reranker_is_the_retriever(chunks):
    retriever = build_retriever(_cfg().retriever, chunks)
    pipe = Pipeline(retriever)
    assert pipe.search("late fee", 4) == retriever.search("late fee", 4)
    pipe.warmup()  # bm25 warmup is a no-op


def test_reranker_ties_keep_first_stage_order(fake_models, chunks):
    reranker = Reranker(chunks, _cfg(reranker={"candidates": 5}).reranker)
    candidates = [(4, 9.0), (2, 8.0), (0, 7.0)]
    # a query sharing no words with any chunk: every cross-encoder score is 0
    assert reranker.rerank("zzzz qqqq", candidates) == [(4, 0.0), (2, 0.0), (0, 0.0)]


def test_dense_counts_long_chunks_with_the_tokenizer_when_it_can(fake_models, chunks, caplog, monkeypatch):
    from conftest import FakeEmbedder

    # one "token" per word: no fixture chunk has more than 128 words, except the ones we lengthen
    monkeypatch.setattr(FakeEmbedder, "count_tokens", lambda self, texts: [len(t.split()) * 100 for t in texts],
                        raising=False)
    build_retriever(_cfg(retriever={"type": "dense"}).retriever, chunks)
    n = len(chunks)
    assert f"{n} of {n} chunks (100.0%) are longer than" in caplog.text
    assert "counted with the model's tokenizer" in caplog.text
