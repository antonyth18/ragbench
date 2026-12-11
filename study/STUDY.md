# Which retrieval setup finds the answers in Indian Acts: a study on four Acts

This study compares 14 retrieval setups on four Indian Acts and recommends one for retrieving the
passages that answer questions about them. It measures
retrieval only: whether the passage that answers a question is among the chunks a setup returns.
It does not measure the answers a language model writes from those chunks.

All numbers come from four generated files: [results.md](results.md), [comparisons.md](comparisons.md),
[reproducibility.md](reproducibility.md) and [environment.md](environment.md).

## 1. Summary

Use hybrid retrieval with reciprocal rank fusion (RRF) of BM25 and all-MiniLM-L6-v2 embeddings over
section chunks of up to 1000 characters (config s07). Compared with BM25 on the same section chunks
(s04), it raised MRR from 0.488 to 0.665 (difference +0.177, 95% CI [+0.102, +0.253]) and recall@5
from 0.646 to 0.802 (+0.156, [+0.062, +0.260]); on MRR it ranked the gold passage higher on 23
questions and lower on 2. The runner-up is dense retrieval with all-MiniLM-L6-v2 alone (s05): MRR
0.627 against s07's 0.665, a difference the study cannot separate from zero (+0.038,
[-0.073, +0.144]), with a smaller index (1.22 MiB against 1.72 MiB) and a similar search latency
(9.50 ms against 11.74 ms). The evidence that s07 beats BM25 on the same chunks is clear. The evidence
for choosing s07 over s05, over weighted fusion (s08) or over s07 with a reranker (s12) is not: those
intervals include zero, and s07 was not compared with BM25 plus a reranker (s11) at all.

## 2. The question and the corpus

The question: for a question about an Indian Act, which combination of chunking, retriever and
optional reranker most often puts the passage that answers it at or near the top of the results?

The corpus has four central Acts, converted from the official India Code PDFs:

| Act | Document | Characters | Words | Questions with a gold passage in it |
|---|---|---:|---:|---:|
| Consumer Protection Act, 2019 | consumer_protection_2019 | 125,589 | 20,826 | 12 |
| Indian Contract Act, 1872 | contract_act_1872 | 153,602 | 27,701 | 12 |
| Information Technology Act, 2000 | it_act_2000 | 122,539 | 19,432 | 12 |
| Right to Information Act, 2005 | rti_act_2005 | 65,808 | 10,504 | 12 |
| All four | | 467,538 | 78,463 | |

There are 48 questions in four types:

| Type | Questions | What it tests |
|---|---:|---|
| paraphrase | 20 | the question uses different words from the Act |
| lexical | 12 | the question shares key words with the Act |
| definition | 8 | the question asks what a defined term means |
| multi_section | 8 | the answer is spread over more than one section |

39 questions have one gold passage and 9 have two, 57 gold passages in all. A gold passage is a
quotation from the Act, located by its character position.

The questions were drafted with AI assistance and reviewed and edited by the author. They were written
before any retrieval results were looked at.

## 3. Method

**Pipelines.** Each setup is a chunker, a retriever and an optional reranker. The full settings of
every setup are in the Configs table of [results.md](results.md).

- Chunkers: fixed-size windows of 512 characters (overlap 64) or 1000 characters (overlap 100);
  sentence packing up to 800 characters with one sentence of overlap; and section chunks, one per
  section of the Act, split at sentence boundaries above 1000 characters, with the section heading
  included.
- Retrievers: BM25 (k1=1.5, b=0.75); dense retrieval with sentence-transformers/all-MiniLM-L6-v2 or
  BAAI/bge-small-en-v1.5 (with its recommended query prefix); and hybrid retrieval that fuses BM25 and
  all-MiniLM-L6-v2, either by reciprocal rank fusion (rrf_k=60) or by a weighted sum of scores
  (dense_weight=0.5).
- Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 re-scores the first stage's top 50 candidates.

**Metrics.** For each question the retrieved chunks are judged relevant or not, then averaged over the
48 questions: MRR (reciprocal rank of the first relevant chunk), hit@k (a relevant chunk in the top k),
recall@k (share of the question's gold passages found in the top k) and nDCG@10. Cost is measured as
mean and 95th-percentile search latency per question, index size and build time.

**Relevance rule.** A retrieved chunk counts as finding a gold passage when the characters they share
cover at least min_overlap of the gold passage or at least min_overlap of the chunk. The study uses
min_overlap=0.5; s13 and s14 repeat s07 with 0.3 and 0.7 to test how much the rule matters.

**Comparisons.** Each planned comparison pairs two setups on the same 48 questions. The 95% confidence
interval of the mean difference comes from a paired bootstrap over questions (10,000 resamples,
seed 0). A comparison is called a difference only when its interval excludes 0; otherwise the verdict
is "no clear difference". The study reports intervals for MRR and recall@5.

**Hardware.** One machine: Apple M2 (8 logical cores), 8 GiB RAM, macOS-14.5-arm64-arm-64bit-Mach-O,
Python 3.13.2, torch 2.10.0, sentence-transformers 5.3.0. All models ran on the CPU. Latency was
measured one question at a time, after one warm-up query. See [environment.md](environment.md).

**Reproducibility.** Every run was rebuilt from its stored config with the cache disabled (chunking,
indexes and embeddings recomputed) and compared with the stored run, every metric except latency and
build time and the ranking of every question: 14 of 14 runs reproduced identically
([reproducibility.md](reproducibility.md)). The runs were recorded with ragbench 0.3.0 and are shipped
in study/runs/.

A first pass of the study was discarded. In it the cross-encoder returned NaN for every score, because
of misaligned model weights in memory, so the reranked setups silently kept the first-stage order.
ragbench now copies such weights before use and stops a run if a model returns NaN. All 14 runs
reported here were made after that fix, from an empty cache.

## 4. Results

![recall@k for each group of setups](figures/recall_at_k.png)

![MRR of every setup with its 95% bootstrap interval](figures/mrr_ci.png)

| Config | Pipeline | MRR | hit@1 | recall@5 | recall@10 | nDCG@10 | Latency mean (ms) | Index (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s01 | fixed-512 · bm25 | 0.464 | 0.333 | 0.625 | 0.688 | 0.511 | 2.73 | 0.60 |
| s02 | fixed-1000 · bm25 | 0.516 | 0.375 | 0.677 | 0.781 | 0.568 | 1.57 | 0.50 |
| s03 | sentence-800 · bm25 | 0.507 | 0.354 | 0.708 | 0.802 | 0.564 | 2.19 | 0.58 |
| s04 | section-1000 · bm25 | 0.488 | 0.354 | 0.646 | 0.750 | 0.551 | 2.39 | 0.50 |
| s05 | section-1000 · dense all-MiniLM-L6-v2 | 0.627 | 0.500 | 0.781 | 0.854 | 0.669 | 9.50 | 1.22 |
| s06 | section-1000 · dense bge-small-en-v1.5 | 0.575 | 0.458 | 0.698 | 0.771 | 0.615 | 15.97 | 1.22 |
| s07 | section-1000 · hybrid rrf | 0.665 | 0.542 | 0.802 | 0.844 | 0.701 | 11.74 | 1.72 |
| s08 | section-1000 · hybrid weighted | 0.652 | 0.521 | 0.802 | 0.865 | 0.700 | 11.02 | 1.72 |
| s09 | fixed-512 · dense all-MiniLM-L6-v2 | 0.475 | 0.292 | 0.688 | 0.771 | 0.542 | 9.62 | 1.53 |
| s10 | sentence-800 · dense all-MiniLM-L6-v2 | 0.616 | 0.458 | 0.771 | 0.875 | 0.657 | 9.82 | 1.21 |
| s11 | section-1000 · bm25 · rerank | 0.663 | 0.562 | 0.781 | 0.812 | 0.700 | 1129.50 | 0.50 |
| s12 | section-1000 · hybrid rrf · rerank | 0.670 | 0.562 | 0.781 | 0.854 | 0.714 | 1362.46 | 1.72 |

s13 and s14 are omitted from this table; they score the same as s07 (section 4.8).

### 4.1 Chunking with BM25

Compared: fixed 512 (s01) against fixed 1000 (s02), sentence 800 (s03) and section 1000 (s04).

| B against s01 | MRR difference [95% CI] | recall@5 difference [95% CI] |
|---|---|---|
| s02 fixed 1000 | +0.052 [-0.032, +0.139] | +0.052 [-0.062, +0.156] |
| s03 sentence 800 | +0.043 [-0.032, +0.125] | +0.083 [+0.000, +0.177] |
| s04 section 1000 | +0.024 [-0.060, +0.106] | +0.021 [-0.083, +0.125] |

Every interval includes zero. Conclusion: with BM25, no clear difference between these chunkers. The
s03 recall@5 interval starts at +0.000, so it does not exclude zero either.

### 4.2 Chunking with dense retrieval

Compared: section 1000 (s05) against fixed 512 (s09) and sentence 800 (s10), all with
all-MiniLM-L6-v2.

| B against s05 | MRR difference [95% CI] | recall@5 difference [95% CI] |
|---|---|---|
| s09 fixed 512 | -0.152 [-0.271, -0.034] | -0.094 [-0.219, +0.031] |
| s10 sentence 800 | -0.011 [-0.110, +0.092] | -0.010 [-0.146, +0.125] |

Conclusion: with dense retrieval, section chunks gave a higher MRR than fixed 512-character windows
(0.627 against 0.475; s09 ranked lower on 21 questions and higher on 12). On recall@5 the difference
is not clear. Between section and sentence chunks there is no clear difference on either metric.

### 4.3 BM25, dense and hybrid retrieval

Compared on section 1000 chunks: BM25 (s04), dense all-MiniLM-L6-v2 (s05), dense bge-small-en-v1.5
(s06) and hybrid RRF (s07).

| Comparison | MRR difference [95% CI] | recall@5 difference [95% CI] |
|---|---|---|
| s04 BM25 → s05 dense MiniLM | +0.139 [+0.012, +0.265] | +0.135 [+0.000, +0.271] |
| s04 BM25 → s07 hybrid RRF | +0.177 [+0.102, +0.253] | +0.156 [+0.062, +0.260] |
| s05 dense MiniLM → s07 hybrid RRF | +0.038 [-0.073, +0.144] | +0.021 [-0.083, +0.125] |
| s05 dense MiniLM → s06 dense BGE-small | -0.052 [-0.147, +0.039] | -0.083 [-0.208, +0.042] |

Conclusions:

- Hybrid RRF is better than BM25 on both metrics. It ranked higher on 23 questions and lower on 2 for
  MRR, and found more gold passages in the top 5 on 8 questions and fewer on none.
- Dense MiniLM is better than BM25 on MRR, but the lower end of that interval (+0.012) is close to zero.
  On recall@5 the interval starts at +0.000, so the difference is not clear.
- Between dense MiniLM and hybrid RRF there is no clear difference.
- Between the two embedding models there is no clear difference. all-MiniLM-L6-v2 scored higher on
  both metrics, but within the interval.

### 4.4 RRF against weighted fusion

Compared: hybrid with reciprocal rank fusion (s07) against a weighted sum of scores with
dense_weight=0.5 (s08).

| s07 → s08 | Difference [95% CI] | B better / A better / tie |
|---|---|---|
| MRR | -0.013 [-0.067, +0.037] | 6 / 7 / 35 |
| recall@5 | +0.000 [+0.000, +0.000] | 0 / 0 / 48 |

Conclusion: no clear difference. Both had the same recall@5 on every one of the 48 questions; on MRR,
s08 ranked higher on 6 questions and lower on 7.

### 4.5 Reranking

Compared: each first stage with and without cross-encoder reranking of its top 50 candidates.

| Comparison | MRR difference [95% CI] | recall@5 difference [95% CI] |
|---|---|---|
| s04 BM25 → s11 BM25 + reranker | +0.175 [+0.098, +0.256] | +0.135 [+0.042, +0.250] |
| s07 hybrid RRF → s12 hybrid RRF + reranker | +0.005 [-0.057, +0.068] | -0.021 [-0.073, +0.021] |

Conclusions:

- Reranking improves BM25 on both metrics; s11 ranked higher on 20 questions and lower on 1 for MRR.
  With reranking, BM25 reached an MRR of 0.663, close to hybrid RRF's 0.665; this pair was not a
  planned comparison, so the study gives no interval for it.
- Reranking hybrid RRF made no clear difference.

### 4.6 Cost: latency, index size and build time

![MRR against mean search latency](figures/mrr_vs_latency.png)

| Pipeline | Configs | Latency mean (ms) | Index (MiB) | Build (s) |
|---|---|---|---|---|
| BM25 | s01–s04 | 1.57 to 2.73 | 0.50 to 0.60 | 0.1 |
| Dense | s05, s06, s09, s10 | 9.50 to 15.97 | 1.21 to 1.53 | 12.0 to 24.7 |
| Hybrid | s07, s08 | 11.02 to 11.74 | 1.72 | 0.0 (cache) |
| With reranker | s11, s12 | 1129.50 and 1362.46 | 0.50 and 1.72 | 4.1 and 0.0 (cache) |

- Search latency: BM25 is the fastest (1.57 to 2.73 ms). Dense and hybrid retrieval took 9.50 to
  15.97 ms per question, bge-small-en-v1.5 more than all-MiniLM-L6-v2 (15.97 against 9.50 ms).
  Reranking 50 candidates on the CPU took more than a second per question (mean 1129.50 ms for s11,
  p95 1410.16 ms). Latency also varies between runs of one pipeline: s07, s13 and s14 run the same
  search and measured 11.74, 13.58 and 12.39 ms.
- Index size: 0.50 to 0.60 MiB for BM25, 1.21 to 1.53 MiB for dense and 1.72 MiB for hybrid, which
  stores both.
- Build time: BM25 builds in 0.1 s. Dense runs took 12.0 to 24.7 s, which includes loading the model
  and embedding every chunk on the CPU. The hybrid and reranked runs reused the BM25 index and
  embeddings from the cache, so their build times (0.0 s, and 4.1 s for s11, which also loads the
  cross-encoder) do not show the cost of building them from scratch.

Conclusion: hybrid RRF needs a larger index than dense alone (1.72 against 1.22 MiB). Its search
latency (11.74 against 9.50 ms) differs from dense by about as much as repeated runs of the same
pipeline differ from each other, so the study shows no clear latency difference between the two.
Reranking raised the mean search time from 11.74 ms (s07) to 1362.46 ms (s12) without a clear gain.

### 4.7 Results by question type

![MRR by question type](figures/mrr_by_type.png)

MRR by type for the main setups (from the full table in [results.md](results.md)):

| Config | definition (n=8) | lexical (n=12) | multi_section (n=8) | paraphrase (n=20) |
|---|---:|---:|---:|---:|
| s04 section-1000 · bm25 | 0.350 | 0.830 | 0.546 | 0.315 |
| s05 section-1000 · dense all-MiniLM-L6-v2 | 0.617 | 0.729 | 0.854 | 0.478 |
| s07 section-1000 · hybrid rrf | 0.469 | 0.938 | 0.792 | 0.529 |
| s11 section-1000 · bm25 · rerank | 0.567 | 0.944 | 0.708 | 0.514 |

What the table shows, without confidence intervals (the study computed none per type, and the groups
have 8 to 20 questions):

- BM25 does well on lexical questions (0.829 to 0.861 MRR across chunkers) and poorly on paraphrases
  (0.280 to 0.315).
- Dense and hybrid retrieval score higher on paraphrases (0.478 for s05, 0.529 for s07).
- Hybrid RRF scores higher than BM25 on lexical questions (0.938 against 0.830) and on paraphrases
  (0.529 against 0.315).
- On definition questions the order differs from the overall one: s07 (0.469) is below s05 (0.617),
  s09 (0.606), s10 (0.671), s11 (0.567) and s12 (0.560). On multi_section questions s05 (0.854) is
  above s07 (0.792).
- Fixed 512-character chunks lowered dense retrieval's MRR on multi_section questions (0.479 for s09,
  against 0.854 for s05) and on lexical questions (0.440 against 0.729).

Conclusion: the per-type pattern is only partly consistent with the overall results; on definition
questions the order differs. The groups are too small to support conclusions about any single type.

### 4.8 Sensitivity to the relevance rule

Compared: s07 with min_overlap 0.5 against the same pipeline with 0.3 (s13) and 0.7 (s14).

| Comparison | MRR difference [95% CI] | recall@5 difference [95% CI] | B better / A better / tie |
|---|---|---|---|
| s07 → s13 (0.3) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 / 0 / 48 |
| s07 → s14 (0.7) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 / 0 / 48 |

Every question scored the same under all three thresholds. Conclusion: for these runs the results do
not depend on the choice of min_overlap between 0.3 and 0.7. The rule was tested on s07 only.

## 5. Recommendation

**Use hybrid RRF over section chunks (s07)** to retrieve passages for questions about Acts like these.
It is clearly better than BM25 on the same section chunks (MRR 0.665 against 0.488, recall@5 0.802
against 0.646). Among the setups without a reranker it had the highest MRR, but its lead over s05
(+0.038, [-0.073, +0.144]) and over s08 (s08 − s07: -0.013, [-0.067, +0.037]) cannot be told apart
from zero, and s10 (0.875), s08 (0.865) and s05 (0.854) found more gold passages in the top 10
(s07: 0.844; the study gives no intervals for recall@10). The reason to prefer s07 over s05 is the
comparison with BM25: s07's advantage is clear on both MRR and recall@5, s05's on MRR only, and on MRR
s07 ranked lower than BM25 on 2 questions where s05 ranked lower on 9. This is a judgement on the
evidence, not a measured difference between s07 and s05. Its cost on the test machine: 11.74 ms mean
search latency, a 1.72 MiB index for this corpus, and a one-off embedding pass over every chunk with
all-MiniLM-L6-v2 on the CPU.

**Choose dense retrieval alone (s05) instead** if keeping a BM25 index next to the embeddings is not
worth it: no clear difference from s07 in the study (MRR 0.627 against 0.665), a smaller index
(1.22 MiB) and a similar search latency (9.50 ms).

**Choose BM25 with reranking (s11)** only if no embedding index can be kept: it reached an MRR of
0.663 with a 0.50 MiB BM25 index, but took 1129.50 ms per question on the CPU. It was not compared
with s07 by a confidence interval.

**Do not add a reranker to hybrid RRF** on this evidence: no clear difference (+0.005, [-0.057,
+0.068]) for a mean latency of 1362.46 ms against 11.74 ms.

## 6. Limits

- **48 questions.** The intervals are wide. The widest in the planned comparisons are
  [+0.000, +0.271] (s04 → s05, recall@5) and [-0.146, +0.125] (s05 → s10, recall@5); the widest for
  MRR is [+0.012, +0.265] (s04 → s05). Differences of a few hundredths, such as s07 against s05
  (+0.038), cannot be told apart from zero.
- **Few questions decide many verdicts.** Most questions tie between two setups, so a verdict often
  rests on a handful of questions: s04 → s07 on recall@5 is 8 / 0 / 40 (B better / A better / tie) and
  s04 → s11 on recall@5 is 7 / 1 / 40. Intervals built from so few differing questions are coarse,
  which is why several have a bound at exactly +0.000.
- **Intervals for two metrics only.** Only MRR and recall@5 have confidence intervals; hit@1,
  recall@10 and nDCG@10 are descriptive.
- **Many comparisons, no correction.** The study reports one interval per planned comparison and
  metric, without correcting for multiple comparisons. Some of the "clear" verdicts could be due to
  chance; the weakest is s04 → s05 on MRR, whose interval starts at +0.012.
- **Small groups by question type.** 8 definition, 12 lexical, 8 multi_section and 20 paraphrase
  questions, with no per-type intervals (section 4.7).
- **The mix of question types.** Paraphrases are 20 of the 48 questions and weigh most in the overall
  means. Setups rank differently by type (on definition questions s05 is above s07), so a different
  mix, for example more definition questions, could change the order of s07 and s05.
- **One author.** The questions were drafted with AI assistance and reviewed and edited by one person,
  and the gold passages were chosen by the same person. Another author would likely write different
  questions and might choose different gold passages.
- **Four Acts, English only.** The results may not hold for other Acts, for rules, notifications or
  judgments, or for Acts in other languages.
- **No questions on Schedules.** Schedules contain tables that do not convert cleanly, so no question
  is written on a Schedule and retrieval of Schedule content was not tested. The Schedules stay in the
  indexed text, where they can be retrieved in place of a section. The PDF conversion removed page
  numbers, the India Code watermark, the cover, the list of amending Acts, the list of abbreviations,
  the arrangement of sections, the Statement of Objects and Reasons, footnotes without amendment text
  and footnote markers (corpora/indian_acts/corpus.yaml).
- **Versions of the Acts.** Each Act is the consolidated text "as on" the date printed on its PDF; the
  dates differ between Acts, and the Contract Act PDF gives none. Later amendments are not included.
- **One CPU machine.** Latencies were measured on one Apple M2 CPU; they show how the setups
  compare with each other, not how fast they will run elsewhere. Even the same pipeline measured at
  different times varied: s07, s13 and s14 run the same search, with mean latencies of 11.74, 13.58
  and 12.39 ms. GPU speed was not measured.
- **Build times from the cache.** The build times of the hybrid and reranked runs (0.0 s, 4.1 s) do not
  include building their indexes, because those were read from the cache.
- **Model truncation.** all-MiniLM-L6-v2 reads at most 256 tokens. 13 of 833 section chunks (1.6%) and
  3 of 826 sentence chunks (0.4%) are longer, so the model ignores their ends; this affects s05, s07,
  s08, s10, s12, s13 and s14. No chunk exceeded bge-small-en-v1.5's 512-token limit, and no chunk alone
  exceeded the cross-encoder's 512 tokens, although the question shares that input.
- **Default parameters.** BM25 (k1=1.5, b=0.75), RRF (rrf_k=60) and the weighted fusion
  (dense_weight=0.5) were not tuned; only two small embedding models and one cross-encoder were tried.
- **Hybrid and reranking on section chunks only.** Hybrid retrieval and reranking were tested only on
  section chunks, and hybrid only with all-MiniLM-L6-v2. Hybrid over sentence chunks was not tried,
  although dense retrieval over sentence chunks (s10) had the highest recall@10 (0.875).
- **Retrieval only.** The study does not measure the quality of answers generated from the retrieved
  chunks.
- **Relevance rule tested on one pipeline.** Insensitivity to min_overlap was shown for s07 only.

## 7. How to reproduce

From the root of the ragbench source folder, in a virtual environment:

```bash
pip install -e ".[dev]"
python scripts/record_environment.py
ragbench run configs/study/*.yaml
ragbench verify-all
python scripts/make_study_results.py --copy-runs
```

`ragbench run` downloads the three models on first use. `ragbench verify-all` re-runs every study run
with the cache disabled and writes study/reproducibility.md. `make_study_results.py` writes
study/results.md, study/comparisons.md and study/figures/, and with `--copy-runs` copies the runs to
study/runs/.

To regenerate the tables and figures from the shipped runs without running the retrieval again (the
script still loads the three models' tokenizers, downloading them if needed, to count the chunks
longer than each model's input limit):

```bash
python scripts/make_study_results.py --runs-dir study/runs
```

Latency and build times will differ on another machine; every other metric and every ranking should
be identical, which `ragbench verify-all` checks.
