# ragbench

ragbench measures the retrieval half of retrieval-augmented generation (RAG): given documents, questions
and the passages that answer them, it tells you how well a chunker + retriever (+ reranker) setup
finds those passages. It ships with a sample corpus of four Indian Acts and a study of 14 setups on it.

**The study:** [study/STUDY.md](study/STUDY.md): which retrieval setup finds the answers in Indian Acts,
with every number traceable to the stored runs.

Design and data model: [DESIGN.md](DESIGN.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## Requirements

- Python 3.10 to 3.13 (check with `python3 --version`).
- About 2 GB of free disk space: 1.4 GB (macOS) to 1.7 GB (Linux with CPU PyTorch) for the virtual
  environment with the installed packages, most of it PyTorch, and about 300 MB for the three models
  the configs use.
- Internet access to install the packages and, the first time a model is used, to download it from
  Hugging Face. After that, everything runs offline.
- No GPU needed: everything runs on the CPU.

## Install

Unzip the release and open a terminal in its folder, which contains the wheel
`ragbench-1.0.0-py3-none-any.whl`:

```bash
unzip ragbench-1.0.0.zip
cd ragbench-1.0.0
```

(Without `unzip`, use `python3 -m zipfile -e ragbench-1.0.0.zip .`; on Windows, right-click the zip and
choose Extract All.)

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv ragbench-env
   source ragbench-env/bin/activate
   ```

   On Windows (PowerShell): `py -m venv ragbench-env`, then `ragbench-env\Scripts\Activate.ps1`.
   Your prompt now starts with `(ragbench-env)`; run every later command in this terminal.

2. **Linux only:** install the CPU build of PyTorch first. Otherwise pip downloads the CUDA build,
   which is several gigabytes:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. Install ragbench from the wheel:

   ```bash
   pip install ragbench-1.0.0-py3-none-any.whl
   ```

   (or from the source in the same folder: `pip install .`). This takes a few minutes the first time.
   Check it:

   ```bash
   ragbench --version
   ```

   It prints `ragbench 1.0.0`.

## Quick start

```bash
ragbench demo
```

What you will see:

1. `Created in ragbench-workspace:` and the folders it made. The workspace is a new folder
   `ragbench-workspace/` in the current folder, with the sample corpus (`corpora/indian_acts`: four
   Acts, 48 questions), the configs (`configs/`), and empty `runs/` and `cache/` folders.
2. A note that the second config downloads a model (about 90 MB) the first time.
3. `[1/2] configs/bm25_section_1000.yaml`: a BM25 run that takes a few seconds, then its summary:

   ```
   Run 20261211-172605-e40b8b  (bm25-section-1000)
     questions:   48
     MRR:         0.488
     ...
   ```

4. `[2/2] configs/dense_minilm_section_1000.yaml`: the model download and the embedding of 833 chunks,
   then its summary (MRR 0.627) and `2 of 2 configs ran.`
5. `Starting the dashboard on http://localhost:8501`. Open that address in a browser. Stop the
   dashboard with Ctrl+C.

The first `ragbench demo` takes one to two minutes, most of it the model download. The run id differs
every time; the metrics do not.

`ragbench demo --no-ui` stops after the two runs. To open the dashboard again later:

```bash
cd ragbench-workspace
ragbench ui
```

Every ragbench command works on the folder you run it from: run them inside `ragbench-workspace/`
(or any folder with the same layout).

## Using ragbench

### The dashboard

`ragbench ui` (then open http://localhost:8501) reads `runs/`, `cache/`, `configs/` and `corpora/` in
the current folder. New runs appear without restarting. The pages:

| Page | What it does |
|---|---|
| **Runs** | Every stored run with its pipeline, metrics, latency and index size; filter by corpus; tick runs to compare; download the table as CSV. |
| **Compare** | For 2 to 12 runs on the same corpus data: the chosen metric per run, recall@k curves, quality against latency and index size, metrics per question type, and a paired comparison of two runs (difference, 95% bootstrap confidence interval, questions won / lost / tied, verdict, per-question differences). Download a Markdown table for a write-up. |
| **Questions** | One run question by question: filter by type and outcome, search the text, step through with Previous / Next. Shows the gold passages and the retrieved chunks in rank order, marks relevant chunks (✓ / ✗) and highlights the characters that overlap a gold passage. Puts a second run's top results next to the first. Download per-question results (CSV) or the whole run (JSON). |
| **New run** | Pick a corpus (validated on selection), fill in a config form, see the YAML and any errors, save it to `configs/`, and run it with a live log. Also runs several existing config files one after another. |
| **Status** | Package versions, devices torch can use (cpu / cuda / mps), the runs folder, cache size per kind with a Clear cache button, and whether each corpus validates. |

A run folder with a missing or unreadable file is reported by run id and file name; the other runs
keep working. The dashboard listens on this computer only; `ragbench ui --host 0.0.0.0` makes it
reachable from your network.

### Your own corpus and questions

1. Create a folder under `corpora/` with this layout:

   ```
   corpora/my_corpus/
     corpus.yaml        name, description, source
     docs/*.txt         one UTF-8 text file per document; the file name without .txt is its doc_id
     questions.jsonl    one question per line
   ```

   `corpus.yaml`:

   ```yaml
   name: my_corpus
   description: What the documents are.
   source: Where they came from and how they were converted to text.
   ```

2. Write the questions, one JSON object per line. Each gold passage is a quote copied from a document.
   Line breaks and extra spaces in the quote do not matter, but the quote must occur exactly once in
   that document. `type` is any label you choose; results are broken down by it.

   ```json
   {"id": "q01", "question": "Within how many days must a reply be given?", "type": "paraphrase", "gold": [{"doc_id": "rti_act_2005", "quote": "within thirty days of the receipt of the request"}]}
   ```

   A question can have several gold passages: `"gold": [{...}, {...}]`.

3. Check the folder; every problem is listed at once:

   ```bash
   ragbench validate corpora/my_corpus
   ```

4. Copy a config from `configs/`, set `corpus: corpora/my_corpus` and a new `name`, and run it with
   `ragbench run`; or use the dashboard's **New run** page, which lists every folder under `corpora/`.

### Writing configs

A config is a YAML file. Below is every key with its default. `name`, `corpus`, `chunker` and
`retriever` are required; `chunker` and `retriever` need a `type`, and their other keys depend on that
type. Unknown keys and keys given twice are rejected, so a typo is reported instead of silently
ignored.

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
# batch_size: 32               #   lower it if you run out of memory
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
  min_overlap: 0.5             # a chunk finds a gold passage if they share at least this share
                               # of the passage or of the chunk (see DESIGN.md)
k_values: [1, 3, 5, 10]
seed: 0
```

The configs in `configs/` are ready to run on the sample corpus; `configs/study/` (in the source
release) holds the 14 configs of the study.

### Commands

```
ragbench validate CORPUS_DIR      check a corpus folder and its gold questions
ragbench run CONFIG.yaml...       run one or more configs one after another; a failing config is
                                  reported and the rest still run (exit code 2 if any failed)
         [--no-cache]             build everything from scratch and store nothing in the cache
ragbench runs                     list stored runs
ragbench verify RUN_ID            re-run a stored run without the cache and compare
         [--use-cache]            reuse cached index pieces instead
ragbench verify-all [RUN_ID...]   re-run many runs without the cache and write a report
         [--study-dir DIR]        default runs: those of the configs in DIR (configs/study), else all
         [--report FILE]          default study/reproducibility.md
ragbench cache [--clear]          show (or delete) cached BM25 indexes and embeddings
ragbench ui [--port 8501] [--host localhost]
                                  start the dashboard
ragbench init [FOLDER] [--force]  create a workspace (default ./ragbench-workspace); --force
                                  replaces files that differ from the bundled ones
ragbench demo [FOLDER] [--no-ui] [--port 8501]
                                  init, run a BM25 and a dense config, start the dashboard

options for every command (before the command name): --runs-dir DIR (default runs)
  --cache-dir DIR (default cache)  -v (debug logging)  --version
```

### Reproducing a run

Each run is stored in `runs/<run id>/`: `config.json` (every setting, defaults included),
`meta.json` (the corpus data hash, the config hash, package versions, cache use),
`metrics.json`, and `per_question.jsonl` (the ranking for every question).

```bash
ragbench runs                     # find the run id
ragbench verify 20261211-172605-e40b8b
```

`verify` rebuilds the run from its stored config with the cache disabled and reports whether every
metric and every ranking is identical (latency and build time are expected to differ). It stops if the
corpus changed since the run, because `meta.json` records the corpus data hash. `ragbench verify-all`
does the same for many runs and writes a Markdown report.

To repeat the whole study from the source release, see section 7 of [study/STUDY.md](study/STUDY.md).

### The cache

Building a BM25 index is quick, but embedding every chunk can take minutes on a CPU. Both are stored
in `cache/` and reused when a later run has exactly the same inputs:

- **BM25 index**: keyed by the chunks (a fingerprint of every chunk's id, span and text), `k1`, `b`,
  the tokenizer version and the rank-bm25 version.
- **Chunk embeddings**: keyed by the chunks, model, `doc_prefix`, `batch_size`, `device` and the
  sentence-transformers version.

Change anything in the key and a new entry is built. Question embeddings are never cached, because
encoding the question is part of the measured search time. Each run records in `meta.json` whether
each piece was a cache `hit`, a `miss` or `disabled`. `ragbench cache` shows the size of the cache;
`ragbench cache --clear` deletes it (or use Clear cache on the **Status** page).

## Troubleshooting

**`Error: port 8501 is already in use`.** Another program, often an earlier `ragbench ui`, uses the
port. Stop it, or use another port: `ragbench ui --port 8502` (or `ragbench demo --port 8502`).

**A model download fails or is blocked.** The error starts with `Error: Could not load model '...'`.
Check the model name and your internet connection. If your network blocks huggingface.co, save the
model as a folder on a computer that can reach it (in a ragbench environment):

```bash
python3 -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2').save('models/all-MiniLM-L6-v2')"
```

Copy the `models/` folder into your workspace and name the folder in the config:
`model: models/all-MiniLM-L6-v2`. Models already downloaded are used without a connection;
`HF_HUB_OFFLINE=1 ragbench run ...` makes sure nothing is downloaded.

**The PyTorch install is too large (Linux).** pip installed the CUDA build. Remove it and install the
CPU build: `pip uninstall -y torch`, then
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

**`quote not found in '...'`** (from `ragbench validate` or `ragbench run`). The quote is not in that
document. Copy it again from `docs/<doc_id>.txt`, and check the `doc_id`.

**`quote occurs 2 times in '...'; make it longer so it is unique`.** The quote appears more than once in
the document, so ragbench cannot tell which one you mean. Add a few words before or after it.

**`'batch_size' is given more than once`** (or another key). The config has the same key twice; delete
one.

**Windows: the activate command fails.** In PowerShell use `ragbench-env\Scripts\Activate.ps1`; in
Command Prompt use `ragbench-env\Scripts\activate.bat`. If PowerShell refuses to run scripts, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Out of memory while embedding.** Lower `batch_size` in the config: for example `batch_size: 8` under
`retriever:`, or under `dense:` in a hybrid config. On the sample corpus, `batch_size: 8` gave the same
results as 32. BM25 configs need no model and very little memory.

**A `LOAD REPORT` table listing `position_ids` as `UNEXPECTED`** appears when a model loads. It comes
from the transformers library and can be ignored.

**`Warning: You are sending unauthenticated requests to the HF Hub`** appears when a model is
downloaded. It can be ignored: the models are public. A Hugging Face token (`HF_TOKEN`) only raises the
download rate limit.

## Uninstall

```bash
pip uninstall -y ragbench
rm -rf ragbench-workspace
rm -rf ~/.cache/huggingface
deactivate
rm -rf ragbench-env
```

In order: remove the package; delete the workspace (your runs, configs, corpora and its cache in
`ragbench-workspace/cache`); delete the downloaded models (this removes every Hugging Face model on the
computer, not only ragbench's; on Windows the folder is `%USERPROFILE%\.cache\huggingface`); leave and
delete the virtual environment, which removes PyTorch and the other packages.

## Development

From the source release (or a clone), in a virtual environment:

```bash
pip install -e ".[dev]"
pytest
```

The tests use small fake models and download nothing. Other tasks:

```bash
python scripts/make_release.py        # wheel and dist/ragbench-<version>.zip
python scripts/sync_package_data.py   # after changing corpora/indian_acts or configs/
```

The sample corpus and configs are bundled in the package (`src/ragbench/data/`) as copies of
`corpora/indian_acts` and `configs/`, which are the source of truth; a test fails until the copies
match.
