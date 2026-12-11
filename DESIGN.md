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
- **hit@k**: 1 if any gold span is hit in the top k, else 0. Same as recall@k for
  single-passage questions; for multi-section questions it shows whether the top k
  held anything useful at all.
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
- **Determinism**: chunks are produced in `doc_id` order, score ties (BM25, dense,
  fusion, reranker) are broken by chunk position, and seeds are set for Python and
  NumPy, and for torch when the config uses a model (`uses_models`). Models run in
  inference mode, so the seed is a safeguard rather than a requirement.
- **`ragbench verify RUN_ID`** re-runs a stored config and compares every metric
  except latency, plus the ranking of every question. Latency measures the
  machine, not the pipeline, so it is excluded.
- Each run also records Python, platform and library versions.

## Decision 5: pipelines

A pipeline is a chunker, a first-stage retriever and an optional reranker. In the
config, `chunker` and `retriever` are discriminated unions on `type`, so each type
has its own settings and a setting of another type is an error.

| Chunker | Unit | Splits at | Settings |
|---|---|---|---|
| `fixed` | characters | every `size - overlap` characters, mid-word | `size`, `overlap` |
| `sentence` | sentences | sentence boundaries, packed greedily | `max_size`, `overlap_sentences` |
| `section` | sections of an Act | section headings; long sections at sentences | `max_size`, `include_heading` |

Every chunk keeps a span `[start, end)` that points at real document text; `text`
is what gets indexed. Relevance is judged on the span only.

**Sentence splitter.** A boundary is any line break, or `.` `?` `!` followed by
spaces, an optional opening quote or bracket, and a capital letter or digit. The
stop does not end a sentence when the word before it is a legal abbreviation
(`s.`, `ss.`, `sec.`, `No.`, `cl.`, `art.`, `sub-s.`, `i.e.`, `e.g.`, `viz.`,
`Rs.`, `Govt.`, `ibid.`, `Sch.`, `illus.` and a few others), a section number
(`7.`, `66A.`) or a single letter (initials). Packing groups consecutive sentences
up to `max_size` characters; a sentence longer than that is first cut into the
fewest equal parts that fit. With `overlap_sentences` n, the next chunk starts with
the previous chunk's last n sentences but always advances by at least one.

**Section detection.** A section starts at an unindented line like `7. Title`,
`66A. Title`, `3.Title` or `76-123. [Repealed.]`. Indented lines are footnotes and
stay with the section above them. Unindented, heading-free text just before a
heading (Act title, chapter title, a Contract Act group heading such as "Void
agreements") joins that section when it is under 300 characters; any other text
outside a section, such as a long preamble, becomes a chunk with an empty label.
Every non-space character of every document ends up in some chunk.

**`include_heading`** prepends `heading + "\n"` to the indexed text of each part
of a split section that does not already contain the heading. The span is left
unchanged, so the heading helps retrieval without changing what counts as a hit.

**Dense search is exact**: one matrix-vector product over L2-normalised chunk
embeddings. A few thousand chunks take well under a millisecond, so an
approximate index (FAISS) would save nothing measurable and would add its own
recall loss to the numbers being studied.

**Fusion.** `rrf` sums `1 / (rrf_k + rank)` over BM25 and dense; it uses only
ranks, so the two score scales never need to agree, and is the default.
`weighted` uses `dense_weight * minmax(dense) + (1 - dense_weight) * minmax(bm25)`;
it keeps the size of score gaps, but a single outlier score compresses all others.
Ties are broken by lower chunk index everywhere.

**Reranker.** A cross-encoder re-scores the first stage's top `candidates`
(at least `max(k_values)`); equal scores keep the first-stage order. It can only
reorder what the first stage found, so its ceiling is the first stage's
recall@candidates.

**Token limits.** Embedding models read a limited number of tokens and silently
ignore the rest: all-MiniLM-L6-v2 reads 256, about 1000 characters of English
legal text at roughly 4 characters per token. That is why the dense and hybrid
configs use section chunks of at most 1000 characters. The dense retriever logs a
warning with the estimated number of chunks over the model's limit.

## Decision 6: caching

BM25 indexes and chunk embeddings are cached on disk (`cache/<kind>/<key>`), since
embedding a corpus on a CPU takes minutes and is deterministic.

- **Key** = first 24 hex digits of the SHA-256 of the key parts as sorted JSON.
  BM25: chunk fingerprint, `k1`, `b`, tokenizer version, rank-bm25 version.
  Embeddings: chunk fingerprint, model, `doc_prefix`, `batch_size`, `device`,
  sentence-transformers version. The chunk fingerprint is a SHA-256 over every
  chunk's id, span and indexed text, so any chunker change gives a new key.
  A `.json` file next to each entry records its key parts and creation time.
- **Atomic writes**: a temporary file in the same folder, then `os.replace`, so an
  interrupted run never leaves a half-written entry. An entry that cannot be read
  is logged and rebuilt.
- **No query-embedding cache**: encoding the question is part of search latency,
  so it is measured on every run.
- **Recorded**: `meta.json` stores `hit`, `miss` or `disabled` per kind.
- **`verify` ignores the cache** by default and rebuilds everything, so a stale or
  corrupted entry cannot make a run look reproducible (`--use-cache` to reuse).

## Decision 7: the dashboard

The dashboard (`ragbench ui`) is a Streamlit multipage app. It only arranges
data; every number it shows comes from `analysis.py`.

- **Why the analysis lives outside the UI.** `analysis.py` turns run folders
  into pandas tables, paired comparisons and export files with no Streamlit code,
  so it is unit-tested with hand-built runs (`tests/test_analysis.py`) and can be
  used from a notebook or a script for the written study. The UI tests
  (`tests/test_ui.py`, Streamlit's AppTest) then only check that pages render and
  react to input.
- **Paired comparison.** Two runs are compared question by question on the same
  corpus data (equal data hash; otherwise the comparison is refused). The 95%
  interval is a percentile bootstrap over questions (10,000 resamples,
  `numpy.default_rng(seed)`, so it is reproducible). The verdict is "B is better"
  or "A is better" only when the interval excludes 0.
- **Loading.** `scan_runs` reads every run folder and turns a missing or invalid
  file into an error naming the run and file instead of an exception, so one broken
  folder never hides the others. Pages cache the scan with `st.cache_data`, keyed
  on the modification times of the run files, so new runs appear on the next page
  load without a restart.
- **Structure.** `ui/app.py` declares the pages with `st.navigation`;
  `ui/pages/*.py` are the pages; `ui/common.py` holds settings, cached loading,
  labels and gold-span highlighting (from stored spans, never recomputed);
  `ui/forms.py` builds the config form from the pydantic models, so a new
  setting appears in the form without UI changes. Charts use Altair; no custom
  JavaScript.
- **Running from the UI** calls the same `run_experiment` as the CLI, with a
  logging handler that streams log lines into `st.status`. Errors are shown in
  plain words; tracebacks go to the terminal log only.

## Decision 8: distribution

A reviewer should get from a clean computer to results with one command, so the
wheel carries everything that command needs: the sample corpus text (not the
PDFs) and the configs, as package data. `ragbench init` copies them into a
workspace folder whose layout matches the repository (corpora/, configs/, runs/,
cache/), so the same relative config paths work in both. The repository copies
stay the source of truth; a test compares them byte for byte with the packaged
copies. `smoke_test.yaml` is not bundled because it points at the test fixtures.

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
  chunking.py     fixed, sentence and section chunkers; every chunk keeps its character offsets
  cache.py        on-disk cache for BM25 indexes and chunk embeddings
  models.py       lazy sentence-transformers wrappers (embedder, cross-encoder); weights
                  realigned after loading, NaN output is an error
  retrievers/     base interface, bm25, dense, hybrid (fusion), rerank (reranker, pipeline)
  metrics.py      relevance rule and metrics (pure functions)
  runner.py       evaluate a config, store a run, verify a run
  store.py        run folder read/write
  analysis.py     run tables, paired bootstrap comparison, exports (no UI code)
  cli.py          command-line interface (run, verify-all, init, demo, ui, ...)
  workspace.py    bundled sample data and `ragbench init`
  verify_all.py   reproducibility report over many runs
  data/           bundled corpus and configs (copies; see scripts/sync_package_data.py)
  ui/             Streamlit dashboard: app.py, pages/, common.py, forms.py
```

```
scripts/
  pdf_to_text.py, check_corpus.py   build and check the sample corpus from the PDFs
  sync_package_data.py              copy corpora/indian_acts and configs/ into src/ragbench/data
  record_environment.py             study/environment.md
  make_study_results.py             study/results.md, comparisons.md, figures/ from the stored runs
  make_release.py                   the wheel and dist/ragbench-<version>.zip
study/                              STUDY.md, the generated files and the 14 runs (study/runs/)
```

## Not built yet

Nothing from the original plan. Possible next steps: more corpora, query-side
features (query rewriting), and approximate search for much larger corpora.
