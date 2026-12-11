# Paired comparisons

Generated 2026-12-11T17:46:27+00:00 by scripts/make_study_results.py.

Each row compares run B with run A (the baseline) question by question on the same 48 questions. The 95% confidence interval of the mean difference B − A comes from a paired bootstrap over questions (10,000 resamples, seed 0). The verdict is "B is better" or "A is better" only when the interval excludes 0; otherwise "no clear difference". Better / worse / tie count questions where B scored higher than, lower than, or the same as A.

## Planned comparisons

| Comparison | A | B | Metric | A mean | B mean | B − A | 95% CI | B better / A better / tie | Verdict |
|---|---|---|---|---:|---:|---:|---|---|---|
| Chunking, BM25: fixed 512 → fixed 1000 | s01 | s02 | mrr | 0.464 | 0.516 | +0.052 | [-0.032, +0.139] | 15 / 9 / 24 | no clear difference |
| Chunking, BM25: fixed 512 → fixed 1000 | s01 | s02 | recall@5 | 0.625 | 0.677 | +0.052 | [-0.062, +0.156] | 8 / 3 / 37 | no clear difference |
| Chunking, BM25: fixed 512 → sentence 800 | s01 | s03 | mrr | 0.464 | 0.507 | +0.043 | [-0.032, +0.125] | 12 / 11 / 25 | no clear difference |
| Chunking, BM25: fixed 512 → sentence 800 | s01 | s03 | recall@5 | 0.625 | 0.708 | +0.083 | [+0.000, +0.177] | 6 / 1 / 41 | no clear difference |
| Chunking, BM25: fixed 512 → section 1000 | s01 | s04 | mrr | 0.464 | 0.488 | +0.024 | [-0.060, +0.106] | 12 / 7 / 29 | no clear difference |
| Chunking, BM25: fixed 512 → section 1000 | s01 | s04 | recall@5 | 0.625 | 0.646 | +0.021 | [-0.083, +0.125] | 6 / 3 / 39 | no clear difference |
| Retriever, section 1000: BM25 → dense MiniLM | s04 | s05 | mrr | 0.488 | 0.627 | +0.139 | [+0.012, +0.265] | 20 / 9 / 19 | B is better |
| Retriever, section 1000: BM25 → dense MiniLM | s04 | s05 | recall@5 | 0.646 | 0.781 | +0.135 | [+0.000, +0.271] | 10 / 4 / 34 | no clear difference |
| Retriever, section 1000: dense MiniLM → dense BGE-small | s05 | s06 | mrr | 0.627 | 0.575 | -0.052 | [-0.147, +0.039] | 11 / 15 / 22 | no clear difference |
| Retriever, section 1000: dense MiniLM → dense BGE-small | s05 | s06 | recall@5 | 0.781 | 0.698 | -0.083 | [-0.208, +0.042] | 4 / 9 / 35 | no clear difference |
| Retriever, section 1000: BM25 → hybrid RRF | s04 | s07 | mrr | 0.488 | 0.665 | +0.177 | [+0.102, +0.253] | 23 / 2 / 23 | B is better |
| Retriever, section 1000: BM25 → hybrid RRF | s04 | s07 | recall@5 | 0.646 | 0.802 | +0.156 | [+0.062, +0.260] | 8 / 0 / 40 | B is better |
| Retriever, section 1000: dense MiniLM → hybrid RRF | s05 | s07 | mrr | 0.627 | 0.665 | +0.038 | [-0.073, +0.144] | 16 / 8 / 24 | no clear difference |
| Retriever, section 1000: dense MiniLM → hybrid RRF | s05 | s07 | recall@5 | 0.781 | 0.802 | +0.021 | [-0.083, +0.125] | 5 / 3 / 40 | no clear difference |
| Fusion, section 1000: RRF → weighted (0.5) | s07 | s08 | mrr | 0.665 | 0.652 | -0.013 | [-0.067, +0.037] | 6 / 7 / 35 | no clear difference |
| Fusion, section 1000: RRF → weighted (0.5) | s07 | s08 | recall@5 | 0.802 | 0.802 | +0.000 | [+0.000, +0.000] | 0 / 0 / 48 | no clear difference |
| Chunking, dense MiniLM: section 1000 → fixed 512 | s05 | s09 | mrr | 0.627 | 0.475 | -0.152 | [-0.271, -0.034] | 12 / 21 / 15 | A is better |
| Chunking, dense MiniLM: section 1000 → fixed 512 | s05 | s09 | recall@5 | 0.781 | 0.688 | -0.094 | [-0.219, +0.031] | 3 / 9 / 36 | no clear difference |
| Chunking, dense MiniLM: section 1000 → sentence 800 | s05 | s10 | mrr | 0.627 | 0.616 | -0.011 | [-0.110, +0.092] | 12 / 15 / 21 | no clear difference |
| Chunking, dense MiniLM: section 1000 → sentence 800 | s05 | s10 | recall@5 | 0.781 | 0.771 | -0.010 | [-0.146, +0.125] | 6 / 7 / 35 | no clear difference |
| Reranking: BM25 → BM25 + cross-encoder | s04 | s11 | mrr | 0.488 | 0.663 | +0.175 | [+0.098, +0.256] | 20 / 1 / 27 | B is better |
| Reranking: BM25 → BM25 + cross-encoder | s04 | s11 | recall@5 | 0.646 | 0.781 | +0.135 | [+0.042, +0.250] | 7 / 1 / 40 | B is better |
| Reranking: hybrid RRF → hybrid RRF + cross-encoder | s07 | s12 | mrr | 0.665 | 0.670 | +0.005 | [-0.057, +0.068] | 9 / 9 / 30 | no clear difference |
| Reranking: hybrid RRF → hybrid RRF + cross-encoder | s07 | s12 | recall@5 | 0.802 | 0.781 | -0.021 | [-0.073, +0.021] | 1 / 2 / 45 | no clear difference |

## Relevance-rule sensitivity

s13 and s14 use the same pipeline as s07; only the relevance rule (min_overlap) differs, so these rows show how much the scores depend on the rule rather than on retrieval.

| Comparison | A | B | Metric | A mean | B mean | B − A | 95% CI | B better / A better / tie | Verdict |
|---|---|---|---|---:|---:|---:|---|---|---|
| Relevance-rule sensitivity: min_overlap 0.5 → 0.3 | s07 | s13 | mrr | 0.665 | 0.665 | +0.000 | [+0.000, +0.000] | 0 / 0 / 48 | no clear difference |
| Relevance-rule sensitivity: min_overlap 0.5 → 0.3 | s07 | s13 | recall@5 | 0.802 | 0.802 | +0.000 | [+0.000, +0.000] | 0 / 0 / 48 | no clear difference |
| Relevance-rule sensitivity: min_overlap 0.5 → 0.7 | s07 | s14 | mrr | 0.665 | 0.665 | +0.000 | [+0.000, +0.000] | 0 / 0 / 48 | no clear difference |
| Relevance-rule sensitivity: min_overlap 0.5 → 0.7 | s07 | s14 | recall@5 | 0.802 | 0.802 | +0.000 | [+0.000, +0.000] | 0 / 0 / 48 | no clear difference |
