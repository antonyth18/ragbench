# ragbench

A benchmark workbench for the retrieval half of document RAG. Point it at a folder
of documents and a set of questions with known answer passages, describe a
retrieval pipeline in a config file, and it measures how well that pipeline finds
the answers.

> Status: v0.3.0. Three chunkers (fixed, sentence, section), three retrievers
> (BM25, dense, hybrid), an optional cross-encoder reranker, an on-disk cache and
> a web dashboard for running configs and studying the results.
> See [DESIGN.md](DESIGN.md) for the data model and the design decisions, and
> [CHANGELOG.md](CHANGELOG.md) for what changed.

## Try it in 15 minutes

Requires Python 3.10 or newer and an internet connection (for the packages and,
on first use, a 90 MB embedding model).

```bash
python -m venv ragbench-env
source ragbench-env/bin/activate     # Windows: ragbench-env\Scripts\activate
pip install ragbench-0.3.0-py3-none-any.whl     # or, from a clone: pip install .
ragbench demo
```

`ragbench demo` creates `./ragbench-workspace` with the bundled sample corpus
(four Indian Acts, 48 questions with gold passages) and the configs, runs a BM25
config and a dense (all-MiniLM-L6-v2) config on it, and starts the dashboard at
http://localhost:8501. Stop it with Ctrl+C; later, `cd ragbench-workspace` and
run `ragbench ui` again. `ragbench demo --no-ui` stops after the two runs.

On a laptop the install takes a few minutes (most of it is PyTorch) and the
demo about two minutes the first time.

**Linux without a GPU:** install the CPU build of PyTorch first, otherwise pip
pulls the CUDA build, which is several gigabytes:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

To set up a workspace without running anything: `ragbench init [FOLDER]`. It
never overwrites files you changed unless you pass `--force`.

## Install for development

```bash
git clone <repository> && cd ragbench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                               # uses fake models; downloads nothing
python -m build                      # builds dist/ragbench-*.whl
```

The sample corpus and configs are bundled in the package (`src/ragbench/data/`)
as copies of `corpora/indian_acts` and `configs/`, which are the source of truth.
After changing those, run `python scripts/sync_package_data.py`; a test fails
until the copies match.

Dense, hybrid and reranker configs download their models from Hugging Face the
first time they run. BM25-only runs never import torch.

## Quick check (development)

```bash
ragbench validate tests/fixtures/mini_corpus
ragbench run configs/smoke_test.yaml
ragbench runs
ragbench verify <run_id from the previous command>
```

`tests/fixtures/mini_corpus` is a tiny invented corpus for testing only.

## Commands

```
ragbench validate CORPUS_DIR      check a corpus folder and its gold questions
ragbench run CONFIG.yaml...       run one or more configs one after another; a failing
                                  config is reported, the rest still run (exit code 2 if any failed)
         [--no-cache]             build everything from scratch and store nothing in the cache
ragbench runs                     list stored runs
ragbench verify RUN_ID            re-run a stored run (without the cache) and compare
         [--use-cache]            reuse cached index pieces instead
ragbench cache [--clear]          show (or delete) cached BM25 indexes and embeddings
ragbench ui [--port 8501]         start the web dashboard
ragbench verify-all [RUN_ID...]   re-run runs without the cache, write study/reproducibility.md
         [--study-dir DIR]        default runs: those of the configs in configs/study (else all)
ragbench init [FOLDER]            create a workspace (default ./ragbench-workspace)
         [--force]                replace files that differ from the bundled ones
ragbench demo [FOLDER] [--no-ui]  init, run a BM25 and a dense config, start the dashboard

global options: --runs-dir DIR (default runs)  --cache-dir DIR (default cache)  -v
```

## Dashboard

```bash
ragbench ui                        # then open http://localhost:8501
```

Start it from the project folder: it reads `runs/`, `cache/`, `configs/` and
`corpora/` there (`--runs-dir` and `--cache-dir` work as for the other commands).
New runs appear without restarting. Pages:

| Page | What it does |
|---|---|
| **Runs** | Every stored run with its pipeline, metrics, latency and index size; filter by corpus; tick runs to compare; download the table as CSV. |
| **Compare** | For 2 to 12 runs on the same corpus data: the chosen metric per run, recall@k curves, quality against latency and index size, metrics per question type, and a paired comparison of two runs (difference, 95% bootstrap confidence interval, questions won / lost / tied, verdict, per-question differences). Download a Markdown table of headline metrics for a write-up. |
| **Questions** | One run question by question: filter by type and outcome, search the text, step through with Previous / Next. Shows the gold passages and the retrieved chunks in rank order, marks relevant chunks (✓ / ✗) and highlights the characters that overlap a gold passage. Puts a second run's top results next to the first for the same question. Download per-question results (CSV) or the whole run (JSON). |
| **New run** | Pick a corpus (validated on selection), fill in a config form built from the config schema, see the YAML and any errors, save it to `configs/`, and run it with a live log. Also runs several existing config files one after another. |
| **Status** | Package versions, devices torch can use (cpu / cuda / mps), the runs folder, cache size per kind with a Clear cache button, and whether each corpus validates. |

A run folder with a missing or unreadable file is reported on every page by run
id and file name; the other runs keep working.

## Using your own corpus

1. Create a folder with this shape:

   ```
   corpora/my_corpus/
     corpus.yaml        name, description, source
     docs/*.txt         one UTF-8 text file per document
     questions.jsonl    one question per line
   ```

2. Write questions. Each gold passage is a quote copied from a document; line
   breaks and extra spaces in the quote do not matter, but it must appear exactly
   once in that document.

   ```json
   {"id": "q01", "question": "Within how many days must a reply be given?", "type": "paraphrase",
    "gold": [{"doc_id": "rti_act_2005", "quote": "within thirty days of the receipt of the request"}]}
   ```

3. Check it: `ragbench validate corpora/my_corpus`. All problems are listed at once.

4. Copy a config, set `corpus:` to your folder, and run it with `ragbench run`,
   or open the dashboard's **New run** page: every folder under `corpora/` with
   `docs/` and `questions.jsonl` is listed there and validated when selected, so a
   new corpus needs no code changes.

## Config reference

Every key with its default. `chunker` and `retriever` need a `type`; the other
keys of a section depend on that type. Unknown keys are rejected, so a typo is
reported instead of silently ignored.

```yaml
name: my-run                   # required: label shown in listings
corpus: corpora/indian_acts    # required: relative to the folder you run ragbench from

chunker:                       # pick one type
  type: fixed                  # windows of characters, ignoring structure
  size: 512                    #   characters per chunk
  overlap: 64                  #   characters shared by neighbouring chunks (< size)
# type: sentence               # whole sentences, packed greedily
# max_size: 800                #   most characters per chunk
# overlap_sentences: 0         #   sentences repeated at the start of the next chunk
# type: section                # one chunk per section of an Act
# max_size: 1500               #   longer sections are split at sentence boundaries
# include_heading: true        #   later parts of a split section are indexed with its heading

retriever:                     # pick one type
  type: bm25                   # keyword retrieval (Okapi BM25)
  k1: 1.5
  b: 0.75
# type: dense                  # embedding retrieval, exact cosine search
# model: sentence-transformers/all-MiniLM-L6-v2   # Hugging Face name or local folder
# query_prefix: ""             #   put before every question (e.g. BGE's instruction)
# doc_prefix: ""               #   put before every chunk (e.g. "passage: " for E5)
# batch_size: 32
# device: cpu                  #   or cuda, mps
# type: hybrid                 # BM25 and dense, fused
# bm25: {k1: 1.5, b: 0.75}
# dense: {model: sentence-transformers/all-MiniLM-L6-v2, query_prefix: "", doc_prefix: "", batch_size: 32, device: cpu}
# fusion: rrf                  #   rrf (ranks) or weighted (min-max normalised scores)
# rrf_k: 60                    #   rrf only
# dense_weight: 0.5            #   weighted only: dense share, 0..1

reranker:                      # optional; leave out (or null) for no reranking
  model: cross-encoder/ms-marco-MiniLM-L-6-v2
  candidates: 50               # first-stage results re-scored; at least max(k_values)
  batch_size: 32
  device: cpu

relevance:
  min_overlap: 0.5             # see DESIGN.md, "the relevance rule"
k_values: [1, 3, 5, 10]
seed: 0
```

Ready-made configs for the bundled `indian_acts` corpus are in `configs/`.

## Cache

Building a BM25 index is quick, but embedding every chunk can take minutes on a
CPU. Both are stored in `cache/` (change it with `--cache-dir`) and reused when a
later run has exactly the same inputs:

- **BM25 index**: keyed by the chunks (a fingerprint of every chunk's id, span
  and text), `k1`, `b`, the tokenizer version and the rank-bm25 version.
- **Chunk embeddings**: keyed by the chunks, model, `doc_prefix`, `batch_size`,
  `device` and the sentence-transformers version.

Change anything in the key and a new entry is built; the old one stays until you
clear it. Question embeddings are never cached, because encoding the question is
part of the measured search time.

Each run records in `meta.json` whether each piece was a cache `hit`, a `miss`
or `disabled`. `ragbench verify` rebuilds everything without the cache by default,
so it checks the whole pipeline. `ragbench cache` shows the size of the cache and
`ragbench cache --clear` deletes it.
