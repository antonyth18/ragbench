# ragbench

A benchmark workbench for the retrieval half of document RAG. Point it at a folder
of documents and a set of questions with known answer passages, describe a
retrieval pipeline in a config file, and it measures how well that pipeline finds
the answers.

> Status: early development (v0.1.0). BM25 over fixed-size chunks works end to end
> from the command line. The other chunkers, embedding retrievers and the web
> dashboard are not built yet. See [DESIGN.md](DESIGN.md) for the data model.

## Install (development)

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick check

```bash
ragbench validate tests/fixtures/mini_corpus
ragbench run configs/smoke_test.yaml
ragbench runs
ragbench verify <run_id from the previous command>
pytest
```

`tests/fixtures/mini_corpus` is a tiny invented corpus for testing only.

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

4. Copy a config, set `corpus:` to your folder, and run it with `ragbench run`.

## Config reference

```yaml
name: bm25-fixed-512           # label shown in listings
corpus: corpora/indian_acts    # relative to the folder you run ragbench from
chunker:
  type: fixed                  # only "fixed" for now
  size: 512                    # characters per chunk
  overlap: 64                  # characters shared by neighbouring chunks
retriever:
  type: bm25
  k1: 1.5
  b: 0.75
relevance:
  min_overlap: 0.5             # see DESIGN.md, "the relevance rule"
k_values: [1, 3, 5, 10]
seed: 0
```

Unknown keys are rejected, so a typo is reported instead of silently ignored.
