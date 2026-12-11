# Changelog

## 1.0.0 (2026-12-11)

First release. Installs from a wheel, runs on the bundled corpus with one
command, and ships the study that compares 14 retrieval setups.

### Added
- Packaging: the sample corpus (`indian_acts`, without the PDFs) and the
  configs are bundled in the package (`src/ragbench/data/`); a test keeps them
  identical to the repository copies (`scripts/sync_package_data.py` updates them).
- `ragbench init [FOLDER]`: creates a workspace with corpora/, configs/, runs/
  and cache/; refuses to overwrite changed files unless `--force`.
- `ragbench demo [FOLDER] [--no-ui]`: init, run a BM25 and a dense config on the
  sample corpus, then start the dashboard.
- `ragbench verify-all [RUN_ID...]`: re-runs many runs with the cache disabled
  and writes a reproducibility report (`study/reproducibility.md` by default).
- The study: configs `configs/study/s01`–`s14`; `scripts/record_environment.py`;
  `scripts/make_study_results.py` (tables, paired comparisons, figures, all from
  the stored runs); `study/` with STUDY.md, the generated files and the 14 runs.
- `scripts/make_release.py`: builds the wheel and the source zip.
- Dev extra: `build`, `matplotlib`.

### Changed
- `ragbench run` takes several config files and runs them one after another; a
  failing config is reported and the others still run (exit code 2 if any failed).
- Without `-v`, only ragbench's own INFO lines are logged; libraries (such as the
  Hugging Face download client) show warnings and errors only.
- The dashboard listens on this computer only (`localhost`); `ragbench ui --host
  0.0.0.0` (also `demo --host`) makes it reachable from the network.
- `ragbench ui` and `ragbench demo` check the port first: a port in use is a plain
  error that names another port to try, and `demo` says so before running anything.
- A config that gives the same key twice is rejected (YAML would silently keep the
  last value).
- The warning about chunks longer than an embedding model's input limit counts
  tokens with the model's tokenizer instead of estimating them from characters.

### Fixed
- Reranking had no effect on some machines: the cross-encoder
  `cross-encoder/ms-marco-MiniLM-L-6-v2` returned NaN for every score (weights
  memory-mapped at a misaligned address give garbage in float32 matrix
  multiplication on macOS arm64 with torch 2.10), and sorting NaN scores kept
  the first-stage order. Models are now copied to aligned memory after loading,
  and a model that returns NaN or infinite values stops the run with an error.

### Removed
- `Comparison.as_dict()` (unused).

## 0.3.0 (Day 3)

### Added
- `analysis.py`: runs table (with a short pipeline label), per-question and
  per-type tables, paired comparison of two runs (mean difference, paired
  bootstrap 95% CI with a fixed seed, better / worse / tied counts, verdict),
  per-question differences, and exports (runs CSV, per-question CSV, run JSON,
  Markdown comparison table). Broken run folders are reported, not raised.
- Web dashboard, `ragbench ui [--port]`: Runs, Compare, Questions, New run and
  Status pages (Streamlit, Altair charts). It starts headless (no first-run
  prompt) and logs its URL. Download buttons for every export, named with the
  run id or "comparison" and the date.
- Dependencies: `pandas>=2.0`, `streamlit>=1.45`.

## 0.2.0 (Day 2)

### Added
- Chunkers: `sentence` (whole sentences packed up to `max_size`, optional sentence
  overlap, legal-abbreviation-aware splitter) and `section` (one chunk per section
  of an Act, long sections split at sentences, optional heading on later parts).
- `Chunk.label` (section heading) and `fingerprint(chunks)`.
- Retrievers: `dense` (sentence-transformers embeddings, exact cosine search) and
  `hybrid` (BM25 + dense, fused by `rrf` or `weighted`).
- Optional cross-encoder `reranker` over the first stage's top `candidates`.
- `models.py`: lazy sentence-transformers wrappers; BM25-only runs never import torch.
  Model loading failures are reported as a plain `Error:` without a traceback.
- On-disk cache for BM25 indexes and chunk embeddings (`cache/`), with atomic
  writes; cache events (`hit` / `miss` / `disabled`) recorded in `meta.json`.
- CLI: global `--cache-dir`, `run --no-cache`, `verify --use-cache`, and a
  `cache` command (`--clear` to delete).
- Metric: `hit@k`.
- `label` of every retrieved chunk in `per_question.jsonl`; sentence-transformers,
  transformers and torch versions in the run environment.
- Configs for `indian_acts`: `bm25_sentence_800`, `bm25_section_1000`,
  `dense_minilm_section_1000`, `dense_bge_small_section_1000`,
  `hybrid_rrf_section_1000`, `hybrid_rrf_section_1000_rerank`.
- Dependency: `sentence-transformers>=3.0`.

### Changed
- **`chunker` and `retriever` `type` is now required** whenever the section is
  given. A missing or unknown type gives a message listing the valid types.
  (Leaving out the whole section still means `fixed` / `bm25` with defaults.)
- **`ragbench verify` now rebuilds without the cache** by default, so it checks
  the whole pipeline; pass `--use-cache` to reuse cached pieces.
- The pipeline is warmed up (one dummy query) before queries are timed.
- Config hashes of configs without a reranker are unchanged from 0.1.0.

## 0.1.0 (Day 1)

- Corpus folder format (`corpus.yaml`, `docs/*.txt`, `questions.jsonl`) with gold
  passages as quotes resolved to character spans; `ragbench validate` lists all
  problems at once.
- Fixed-size character chunker and BM25 retriever (rank-bm25).
- Relevance rule (`min_overlap` of the gold span or of the chunk) and metrics:
  recall@k, MRR, nDCG@k, per question type; latency and index size.
- Reproducible runs: run ID from timestamp + config hash, data hash, stored
  config / meta / metrics / per-question results, `ragbench runs` and
  `ragbench verify`.
- `indian_acts` sample corpus (RTI Act 2005, Consumer Protection Act 2019,
  IT Act 2000, Indian Contract Act 1872) built from India Code PDFs, with
  `scripts/pdf_to_text.py` and `scripts/check_corpus.py`.
