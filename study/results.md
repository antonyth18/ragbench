# Study results

Generated 2026-12-11T17:46:03+00:00 by scripts/make_study_results.py from the stored runs; no number in this file was typed by hand.

Corpus: indian_acts (data hash 2abe9e80bb81), 48 questions. Metrics are means over questions. Latency is the search time per question on the CPU (mean and 95th percentile, ms); build time covers chunking, model loading and indexing (embeddings were computed, not read from the cache, unless the run's meta.json says otherwise).

## Corpus

| Document | Characters | Words | Questions with a gold passage in it |
|---|---:|---:|---:|
| consumer_protection_2019 | 125,589 | 20,826 | 12 |
| contract_act_1872 | 153,602 | 27,701 | 12 |
| it_act_2000 | 122,539 | 19,432 | 12 |
| rti_act_2005 | 65,808 | 10,504 | 12 |
| all 4 documents | 467,538 | 78,463 | |

| Question type | Questions |
|---|---:|
| paraphrase | 20 |
| lexical | 12 |
| definition | 8 |
| multi_section | 8 |
| all | 48 |

Gold passages per question: 39 questions with 1, 9 questions with 2; 57 gold passages in all.

## All runs

| Config | Pipeline | MRR | hit@1 | recall@5 | recall@10 | nDCG@10 | Latency mean (ms) | Latency p95 (ms) | Chunks | Index (MiB) | Build (s) | Cache | Run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| s01 | fixed-512 · bm25 | 0.464 | 0.333 | 0.625 | 0.688 | 0.511 | 2.73 | 4.44 | 1045 | 0.60 | 0.1 | bm25 miss | 20261211-173355-9e3ef6 |
| s02 | fixed-1000 · bm25 | 0.516 | 0.375 | 0.677 | 0.781 | 0.568 | 1.57 | 2.43 | 522 | 0.50 | 0.1 | bm25 miss | 20261211-173356-9a3cf1 |
| s03 | sentence-800 · bm25 | 0.507 | 0.354 | 0.708 | 0.802 | 0.564 | 2.19 | 3.52 | 826 | 0.58 | 0.1 | bm25 miss | 20261211-173356-8d5ecc |
| s04 | section-1000 · bm25 | 0.488 | 0.354 | 0.646 | 0.750 | 0.551 | 2.39 | 3.89 | 833 | 0.50 | 0.1 | bm25 miss | 20261211-173356-3c8f0f |
| s05 | section-1000 · dense all-MiniLM-L6-v2 | 0.627 | 0.500 | 0.781 | 0.854 | 0.669 | 9.50 | 10.96 | 833 | 1.22 | 18.6 | embeddings miss | 20261211-173416-f0a66a |
| s06 | section-1000 · dense bge-small-en-v1.5 | 0.575 | 0.458 | 0.698 | 0.771 | 0.615 | 15.97 | 18.76 | 833 | 1.22 | 24.7 | embeddings miss | 20261211-173442-307b40 |
| s07 | section-1000 · hybrid rrf | 0.665 | 0.542 | 0.802 | 0.844 | 0.701 | 11.74 | 15.18 | 833 | 1.72 | 0.0 | bm25 hit, embeddings hit | 20261211-173443-ee03ee |
| s08 | section-1000 · hybrid weighted | 0.652 | 0.521 | 0.802 | 0.865 | 0.700 | 11.02 | 13.72 | 833 | 1.72 | 0.0 | bm25 hit, embeddings hit | 20261211-173443-e304bc |
| s09 | fixed-512 · dense all-MiniLM-L6-v2 | 0.475 | 0.292 | 0.688 | 0.771 | 0.542 | 9.62 | 11.58 | 1045 | 1.53 | 12.0 | embeddings miss | 20261211-173456-ad326a |
| s10 | sentence-800 · dense all-MiniLM-L6-v2 | 0.616 | 0.458 | 0.771 | 0.875 | 0.657 | 9.82 | 13.46 | 826 | 1.21 | 14.4 | embeddings miss | 20261211-173511-23100a |
| s11 | section-1000 · bm25 · rerank | 0.663 | 0.562 | 0.781 | 0.812 | 0.700 | 1129.50 | 1410.16 | 833 | 0.50 | 4.1 | bm25 hit | 20261211-173609-a16b04 |
| s12 | section-1000 · hybrid rrf · rerank | 0.670 | 0.562 | 0.781 | 0.854 | 0.714 | 1362.46 | 1826.69 | 833 | 1.72 | 0.0 | bm25 hit, embeddings hit | 20261211-173715-72380d |
| s13 | section-1000 · hybrid rrf · overlap 0.3 | 0.665 | 0.542 | 0.802 | 0.844 | 0.701 | 13.58 | 17.22 | 833 | 1.72 | 0.0 | bm25 hit, embeddings hit | 20261211-173715-343a48 |
| s14 | section-1000 · hybrid rrf · overlap 0.7 | 0.665 | 0.542 | 0.802 | 0.844 | 0.701 | 12.39 | 14.98 | 833 | 1.72 | 0.0 | bm25 hit, embeddings hit | 20261211-173716-fbb602 |

## mrr by question type

| Config | Pipeline | definition (n=8) | lexical (n=12) | multi_section (n=8) | paraphrase (n=20) |
|---|---|---:|---:|---:|---:|
| s01 | fixed-512 · bm25 | 0.379 | 0.859 | 0.388 | 0.291 |
| s02 | fixed-1000 · bm25 | 0.510 | 0.829 | 0.635 | 0.283 |
| s03 | sentence-800 · bm25 | 0.385 | 0.861 | 0.667 | 0.280 |
| s04 | section-1000 · bm25 | 0.350 | 0.830 | 0.546 | 0.315 |
| s05 | section-1000 · dense all-MiniLM-L6-v2 | 0.617 | 0.729 | 0.854 | 0.478 |
| s06 | section-1000 · dense bge-small-en-v1.5 | 0.495 | 0.783 | 0.664 | 0.446 |
| s07 | section-1000 · hybrid rrf | 0.469 | 0.938 | 0.792 | 0.529 |
| s08 | section-1000 · hybrid weighted | 0.462 | 0.938 | 0.667 | 0.550 |
| s09 | fixed-512 · dense all-MiniLM-L6-v2 | 0.606 | 0.440 | 0.479 | 0.442 |
| s10 | sentence-800 · dense all-MiniLM-L6-v2 | 0.671 | 0.581 | 0.812 | 0.537 |
| s11 | section-1000 · bm25 · rerank | 0.567 | 0.944 | 0.708 | 0.514 |
| s12 | section-1000 · hybrid rrf · rerank | 0.560 | 0.944 | 0.708 | 0.534 |
| s13 | section-1000 · hybrid rrf · overlap 0.3 | 0.469 | 0.938 | 0.792 | 0.529 |
| s14 | section-1000 · hybrid rrf · overlap 0.7 | 0.469 | 0.938 | 0.792 | 0.529 |

## recall@5 by question type

| Config | Pipeline | definition (n=8) | lexical (n=12) | multi_section (n=8) | paraphrase (n=20) |
|---|---|---:|---:|---:|---:|
| s01 | fixed-512 · bm25 | 0.750 | 0.917 | 0.438 | 0.475 |
| s02 | fixed-1000 · bm25 | 0.750 | 0.917 | 0.875 | 0.425 |
| s03 | sentence-800 · bm25 | 0.750 | 1.000 | 0.688 | 0.525 |
| s04 | section-1000 · bm25 | 0.625 | 0.917 | 0.812 | 0.425 |
| s05 | section-1000 · dense all-MiniLM-L6-v2 | 0.750 | 1.000 | 0.812 | 0.650 |
| s06 | section-1000 · dense bge-small-en-v1.5 | 0.625 | 0.833 | 0.688 | 0.650 |
| s07 | section-1000 · hybrid rrf | 0.750 | 1.000 | 0.875 | 0.675 |
| s08 | section-1000 · hybrid weighted | 0.750 | 1.000 | 0.875 | 0.675 |
| s09 | fixed-512 · dense all-MiniLM-L6-v2 | 0.750 | 0.750 | 0.625 | 0.650 |
| s10 | sentence-800 · dense all-MiniLM-L6-v2 | 0.750 | 0.750 | 0.750 | 0.800 |
| s11 | section-1000 · bm25 · rerank | 0.875 | 1.000 | 0.938 | 0.550 |
| s12 | section-1000 · hybrid rrf · rerank | 0.750 | 1.000 | 0.938 | 0.600 |
| s13 | section-1000 · hybrid rrf · overlap 0.3 | 0.750 | 1.000 | 0.875 | 0.675 |
| s14 | section-1000 · hybrid rrf · overlap 0.7 | 0.750 | 1.000 | 0.875 | 0.675 |

## Chunks longer than a model's input limit

Counted with each model's own tokenizer (special tokens included). A model reads only the first `limit` tokens of a longer chunk. For the reranker the question shares the same input, so the count is a lower bound.

| Config | Pipeline | Model role | Model | Limit (tokens) | Chunks over the limit |
|---|---|---|---|---:|---|
| s05 | section-1000 · dense all-MiniLM-L6-v2 | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |
| s06 | section-1000 · dense bge-small-en-v1.5 | embedding | BAAI/bge-small-en-v1.5 | 512 | 0 of 833 (0.0%) |
| s07 | section-1000 · hybrid rrf | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |
| s08 | section-1000 · hybrid weighted | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |
| s09 | fixed-512 · dense all-MiniLM-L6-v2 | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 0 of 1045 (0.0%) |
| s10 | sentence-800 · dense all-MiniLM-L6-v2 | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 3 of 826 (0.4%) |
| s11 | section-1000 · bm25 · rerank | reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | 512 | 0 of 833 (0.0%) |
| s12 | section-1000 · hybrid rrf · rerank | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |
| s12 | section-1000 · hybrid rrf · rerank | reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | 512 | 0 of 833 (0.0%) |
| s13 | section-1000 · hybrid rrf · overlap 0.3 | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |
| s14 | section-1000 · hybrid rrf · overlap 0.7 | embedding | sentence-transformers/all-MiniLM-L6-v2 | 256 | 13 of 833 (1.6%) |

## Configs

Every setting of every run, read from the run's stored config (defaults included).

| Config | File | Chunker | Retriever | Reranker | Relevance | Run id |
|---|---|---|---|---|---|---|
| s01 | configs/study/s01_fixed512_bm25.yaml | type=fixed, overlap=64, size=512 | type=bm25, b=0.75, k1=1.5 | none | min_overlap=0.5 | 20261211-173355-9e3ef6 |
| s02 | configs/study/s02_fixed1000_bm25.yaml | type=fixed, overlap=100, size=1000 | type=bm25, b=0.75, k1=1.5 | none | min_overlap=0.5 | 20261211-173356-9a3cf1 |
| s03 | configs/study/s03_sentence800_bm25.yaml | type=sentence, max_size=800, overlap_sentences=1 | type=bm25, b=0.75, k1=1.5 | none | min_overlap=0.5 | 20261211-173356-8d5ecc |
| s04 | configs/study/s04_section1000_bm25.yaml | type=section, include_heading=True, max_size=1000 | type=bm25, b=0.75, k1=1.5 | none | min_overlap=0.5 | 20261211-173356-3c8f0f |
| s05 | configs/study/s05_section1000_dense_minilm.yaml | type=section, include_heading=True, max_size=1000 | type=dense, batch_size=32, device=cpu, doc_prefix='', model=sentence-transformers/all-MiniLM-L6-v2, query_prefix='' | none | min_overlap=0.5 | 20261211-173416-f0a66a |
| s06 | configs/study/s06_section1000_dense_bge.yaml | type=section, include_heading=True, max_size=1000 | type=dense, batch_size=32, device=cpu, doc_prefix='', model=BAAI/bge-small-en-v1.5, query_prefix='Represent this sentence for searching relevant passages: ' | none | min_overlap=0.5 | 20261211-173442-307b40 |
| s07 | configs/study/s07_section1000_hybrid_rrf.yaml | type=section, include_heading=True, max_size=1000 | type=hybrid, bm25.b=0.75, bm25.k1=1.5, dense.batch_size=32, dense.device=cpu, dense.doc_prefix='', dense.model=sentence-transformers/all-MiniLM-L6-v2, dense.query_prefix='', dense_weight=0.5, fusion=rrf, rrf_k=60 | none | min_overlap=0.5 | 20261211-173443-ee03ee |
| s08 | configs/study/s08_section1000_hybrid_weighted.yaml | type=section, include_heading=True, max_size=1000 | type=hybrid, bm25.b=0.75, bm25.k1=1.5, dense.batch_size=32, dense.device=cpu, dense.doc_prefix='', dense.model=sentence-transformers/all-MiniLM-L6-v2, dense.query_prefix='', dense_weight=0.5, fusion=weighted, rrf_k=60 | none | min_overlap=0.5 | 20261211-173443-e304bc |
| s09 | configs/study/s09_fixed512_dense_minilm.yaml | type=fixed, overlap=64, size=512 | type=dense, batch_size=32, device=cpu, doc_prefix='', model=sentence-transformers/all-MiniLM-L6-v2, query_prefix='' | none | min_overlap=0.5 | 20261211-173456-ad326a |
| s10 | configs/study/s10_sentence800_dense_minilm.yaml | type=sentence, max_size=800, overlap_sentences=1 | type=dense, batch_size=32, device=cpu, doc_prefix='', model=sentence-transformers/all-MiniLM-L6-v2, query_prefix='' | none | min_overlap=0.5 | 20261211-173511-23100a |
| s11 | configs/study/s11_section1000_bm25_rerank.yaml | type=section, include_heading=True, max_size=1000 | type=bm25, b=0.75, k1=1.5 | batch_size=32, candidates=50, device=cpu, model=cross-encoder/ms-marco-MiniLM-L-6-v2 | min_overlap=0.5 | 20261211-173609-a16b04 |
| s12 | configs/study/s12_section1000_hybrid_rrf_rerank.yaml | type=section, include_heading=True, max_size=1000 | type=hybrid, bm25.b=0.75, bm25.k1=1.5, dense.batch_size=32, dense.device=cpu, dense.doc_prefix='', dense.model=sentence-transformers/all-MiniLM-L6-v2, dense.query_prefix='', dense_weight=0.5, fusion=rrf, rrf_k=60 | batch_size=32, candidates=50, device=cpu, model=cross-encoder/ms-marco-MiniLM-L-6-v2 | min_overlap=0.5 | 20261211-173715-72380d |
| s13 | configs/study/s13_section1000_hybrid_rrf_overlap03.yaml | type=section, include_heading=True, max_size=1000 | type=hybrid, bm25.b=0.75, bm25.k1=1.5, dense.batch_size=32, dense.device=cpu, dense.doc_prefix='', dense.model=sentence-transformers/all-MiniLM-L6-v2, dense.query_prefix='', dense_weight=0.5, fusion=rrf, rrf_k=60 | none | min_overlap=0.3 | 20261211-173715-343a48 |
| s14 | configs/study/s14_section1000_hybrid_rrf_overlap07.yaml | type=section, include_heading=True, max_size=1000 | type=hybrid, bm25.b=0.75, bm25.k1=1.5, dense.batch_size=32, dense.device=cpu, dense.doc_prefix='', dense.model=sentence-transformers/all-MiniLM-L6-v2, dense.query_prefix='', dense_weight=0.5, fusion=rrf, rrf_k=60 | none | min_overlap=0.7 | 20261211-173716-fbb602 |
