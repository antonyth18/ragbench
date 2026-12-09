from pathlib import Path

import pytest

from ragbench.chunking import chunk_documents, fingerprint, pack_spans, section_chunks, sentence_spans
from ragbench.config import ConfigError, parse_config
from ragbench.corpus import Document, load_corpus

FIXTURE = Path(__file__).parent / "fixtures" / "mini_corpus"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(FIXTURE)


# --- section chunker -------------------------------------------------------------

def test_section_labels_and_title_joins_first_section(corpus):
    doc = corpus.documents["library_act"]
    chunks = section_chunks(doc, max_size=1500)
    assert [c.label for c in chunks] == [
        "1. Short title and commencement.",
        "2. Definitions.",
        "3. Appointment of librarian.",
        "4. Membership.",
        "5. Borrowing limits.",
        "6. Late fees.",
    ]
    assert chunks[0].start == 0
    assert chunks[0].text.startswith("THE PUBLIC LIBRARIES (FICTIONAL) ACT")
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"library_act#{i}" for i in range(6)]


def test_long_section_is_split_and_later_parts_get_the_heading(corpus):
    doc = corpus.documents["library_act"]
    parts = [c for c in section_chunks(doc, max_size=120) if c.label == "6. Late fees."]
    assert len(parts) == 3
    assert parts[0].text.startswith("6. Late fees.\n(1)")
    assert parts[1].text.startswith("6. Late fees.\n(2)")
    assert doc.text[parts[1].start : parts[1].end].startswith("(2)")
    assert all(c.end - c.start <= 120 for c in section_chunks(doc, max_size=120))


def test_without_include_heading_text_equals_span(corpus):
    doc = corpus.documents["library_act"]
    chunks = section_chunks(doc, max_size=120, include_heading=False)
    assert all(c.text == doc.text[c.start : c.end] for c in chunks)


def test_indented_footnote_stays_with_its_section():
    text = (
        "1. First section.\nSome rule here.\n    1. Subs. by Act 4 of 1938.\n\n"
        "2. Second section.\nAnother rule."
    )
    chunks = section_chunks(Document("d", text), max_size=1500)
    assert [c.label for c in chunks] == ["1. First section.", "2. Second section."]
    assert "    1. Subs. by Act 4 of 1938." in chunks[0].text
    assert "Subs." not in chunks[1].text


def test_chapter_title_joins_next_section_and_repealed_range_is_a_section():
    text = (
        "1. First.\nRule one.\n\nCHAPTER II\nOF OTHER THINGS\n\n"
        "2. Second.\nRule two.\n\n76-123. [Repealed.]\n"
    )
    chunks = section_chunks(Document("d", text), max_size=1500)
    assert [c.label for c in chunks] == ["1. First.", "2. Second.", "76-123. [Repealed.]"]
    assert chunks[1].text.startswith("CHAPTER II\nOF OTHER THINGS\n\n2. Second.")


# --- sentences and packing ---------------------------------------------------------

def test_pack_spans_greedy():
    spans = [(0, 10), (11, 20), (21, 30), (31, 40)]
    assert pack_spans(spans, 20) == [(0, 20), (21, 40)]


def test_pack_spans_overlap():
    spans = [(0, 10), (11, 20), (21, 30), (31, 40)]
    assert pack_spans(spans, 20, overlap=1) == [(0, 20), (11, 30), (21, 40)]


def test_pack_spans_cuts_long_sentence_into_equal_parts():
    assert pack_spans([(0, 25)], 10) == [(0, 8), (8, 16), (16, 25)]


def test_pack_spans_large_overlap_still_advances():
    spans = [(0, 5), (6, 10), (11, 15)]
    assert pack_spans(spans, 10, overlap=5) == [(0, 10), (6, 15)]


def test_sentence_spans_respect_legal_abbreviations():
    text = "As provided in s. 7 and No. 3 of 2005, i.e. The Act. See section 66A. Then more."
    spans = sentence_spans(text)
    assert [text[s:e] for s, e in spans] == [
        "As provided in s. 7 and No. 3 of 2005, i.e. The Act.",
        "See section 66A. Then more.",
    ]


def test_sentence_spans_split_on_line_breaks_and_quotes():
    text = "First line\n  Second one ends. “Quoted” start? (a) not capital. B. Smith said. 2 more."
    got = [text[s:e] for s, e in sentence_spans(text)]
    assert got == ["First line", "Second one ends.", "“Quoted” start? (a) not capital.", "B. Smith said.", "2 more."]


# --- every chunker -----------------------------------------------------------------

@pytest.mark.parametrize(
    "chunker",
    [
        {"type": "fixed", "size": 200, "overlap": 40},
        {"type": "sentence", "max_size": 150, "overlap_sentences": 1},
        {"type": "section", "max_size": 120},
    ],
)
def test_chunkers_are_deterministic_and_spans_are_real(corpus, chunker):
    cfg = parse_config({"name": "n", "corpus": "c", "chunker": chunker})
    a = chunk_documents(corpus.documents, cfg.chunker)
    b = chunk_documents(corpus.documents, cfg.chunker)
    assert fingerprint(a) == fingerprint(b)
    assert [c.doc_id for c in a] == sorted(c.doc_id for c in a)
    for c in a:
        text = corpus.documents[c.doc_id].text
        assert 0 <= c.start < c.end <= len(text)
        assert text[c.start : c.end] in c.text


def test_fingerprint_changes_with_settings(corpus):
    a = section_chunks(corpus.documents["library_act"], 1500)
    b = section_chunks(corpus.documents["library_act"], 120)
    assert fingerprint(a) != fingerprint(b)


# --- config unions -------------------------------------------------------------------

def test_missing_and_unknown_type_messages():
    with pytest.raises(ConfigError, match=r"chunker: Value error, missing 'type' \(one of: fixed, sentence or section\)"):
        parse_config({"name": "n", "corpus": "c", "chunker": {"size": 10}})
    with pytest.raises(ConfigError, match=r"retriever: Value error, unknown type 'x' \(one of: bm25, dense or hybrid\)"):
        parse_config({"name": "n", "corpus": "c", "retriever": {"type": "x"}})


def test_settings_of_another_type_are_rejected():
    with pytest.raises(ConfigError, match="chunker.size"):
        parse_config({"name": "n", "corpus": "c", "chunker": {"type": "section", "size": 10}})


def test_hybrid_and_reranker_config():
    cfg = parse_config({
        "name": "n", "corpus": "c",
        "retriever": {"type": "hybrid", "bm25": {"k1": 1.2}, "fusion": "weighted", "dense_weight": 0.3},
        "reranker": {"candidates": 20},
    })
    assert cfg.retriever.bm25.k1 == 1.2 and cfg.retriever.dense.model.endswith("all-MiniLM-L6-v2")
    assert cfg.uses_models
    assert not parse_config({"name": "n", "corpus": "c"}).uses_models
    with pytest.raises(ConfigError, match=r"reranker.candidates \(5\) must be at least max\(k_values\) \(10\)"):
        parse_config({"name": "n", "corpus": "c", "reranker": {"candidates": 5}})
    with pytest.raises(ConfigError, match="rrf_k"):
        parse_config({"name": "n", "corpus": "c", "retriever": {"type": "hybrid", "rrf_k": 0}})
