# ragbench design

ragbench measures the **retrieval** half of RAG: given a question, does a pipeline
(chunker + retriever) return the passage that answers it, how high does it rank it,
how fast, and at what index cost. Answer generation is out of scope.

## Entities

| Entity | Where it lives | What it holds |
|---|---|---|
| Corpus | `corpora/<name>/` | `corpus.yaml` (name, description, source), `docs/*.txt`, `questions.jsonl` |
| Document | `docs/<doc_id>.txt` | UTF-8 text. The file stem is the `doc_id`. |
| Question | one line of `questions.jsonl` | `id`, `question`, `type` (tag), `gold` (one or more gold spans) |
| Gold span | inside a question | `doc_id` plus a `quote`, or `doc_id` plus `start`/`end` character offsets |
| Config | `configs/*.yaml` | corpus path, chunker, retriever, relevance rule, k values, seed |
| Run | `runs/<run_id>/` | full config, metadata, metrics, per-question results |

## Decision 1: gold passages are character spans, not chunk IDs

Chunk IDs change whenever the chunker changes, so a gold set written as chunk IDs
would only work for one configuration. Gold passages are stored as positions in
the source document instead, which makes every configuration comparable on the
same gold set.

Writing offsets by hand is error-prone, so a gold passage may be given as a
`quote` copied from the document. The loader finds it and converts it to offsets.
Whitespace differences are ignored (PDF text wraps lines unpredictably). The quote
must occur exactly once, otherwise loading fails with a message saying so.

```json
{"id": "q01", "question": "What is the late fee per day?", "type": "lexical",
 "gold": [{"doc_id": "library_act", "quote": "pay a late fee of two rupees for each day of delay"}]}
```

## Decision 2: the relevance rule

A retrieved chunk is relevant to a gold span when they are in the same document
and their shared characters cover at least `min_overlap` (default 0.5) of the
gold span **or** of the chunk.

- "of the gold span" covers small gold passages inside bigger chunks.
- "of the chunk" covers small chunks inside a big gold passage (a whole section).
  Without it, a 300-character chunk could never count for a 2,000-character
  section, which would unfairly punish small chunk sizes.

`min_overlap` is part of the config, so it is recorded with every run.

## Decision 3: metric definitions

Defined in `src/ragbench/metrics.py` and tested against hand-computed values in
`tests/test_metrics.py`.

- **recall@k**: fraction of a question's gold spans hit by at least one of the top k results.
- **MRR**: mean over questions of 1 / rank of the first relevant result (0 if none in the top max(k)).
- **nDCG@k**: binary gains; a result earns gain only for a gold span not already hit
  higher up, so returning overlapping chunks of the same passage is not rewarded twice.
- **Latency**: wall-clock time per query search (mean, p50, p95). Index build time is reported separately.
- **Index size**: size of the serialised index in bytes.

All metrics are also reported per question `type`, so the study can say *where*
one setup beats another (for example on paraphrased questions).

## Decision 4: reproducibility

- **Run ID** = UTC timestamp + first 6 characters of the config hash, e.g.
  `20261207-190340-4fd167`. Every execution gets its own folder; runs of the same
  config share the hash suffix.
- **Config hash** = SHA-256 of the config as canonical JSON (keys sorted, all
  defaults filled in). Key order in the YAML does not matter.
- **Data hash** = SHA-256 of `corpus.yaml`, `questions.jsonl` and every document.
  Stored with the run so a changed corpus is detected.
- **Determinism**: chunks are produced in `doc_id` order, BM25 ties are broken by
  chunk position, and seeds are set for Python and NumPy (unused by BM25, there
  for later components).
- **`ragbench verify RUN_ID`** re-runs a stored config and compares every metric
  except latency, plus the ranking of every question. Latency measures the
  machine, not the pipeline, so it is excluded.
- Each run also records Python, platform and library versions.

## Run folder

```
runs/<run_id>/
  config.json         full validated config
  meta.json           run_id, name, config_hash, data_hash, corpus, start time, environment
  metrics.json        overall, by_type, index, latency_ms, build_seconds
  per_question.jsonl  gold spans with text, retrieved chunks with scores, hits and text, metrics
```

Runs are written to a hidden `.partial` folder and renamed when complete.
`per_question.jsonl` keeps chunk text so the dashboard's drill-down can show
retrieved versus gold passages without re-running anything.

## Code layout

```
src/ragbench/
  config.py       config schema (pydantic) and loading with readable errors
  corpus.py       corpus folder loading and validation, quote resolution, data hash
  chunking.py     chunkers; every chunk keeps its character offsets
  retrievers/     retriever interface and BM25
  metrics.py      relevance rule and metrics (pure functions)
  runner.py       evaluate a config, store a run, verify a run
  store.py        run folder read/write
  cli.py          command-line interface
```

## Not built yet

Sentence and section-aware chunkers, embedding and hybrid retrievers, reranker,
caching of chunks and embeddings, the web dashboard and export.
