"""Relevance judgement and ranking metrics.

Everything here is a pure function so it can be checked against hand-computed
values (tests/test_metrics.py). Definitions:

Relevance
    A retrieved chunk is relevant to a gold span if they are in the same document
    and the characters they share cover at least `min_overlap` of the gold span
    OR of the chunk. The "or" matters: a 300-character chunk can never cover 50%
    of a 2,000-character gold section, but if the chunk lies inside that section
    it is clearly a good result.

For one question, `hits` is a list aligned with the ranked results: hits[i] is
the set of gold-span indices that result i is relevant to (empty if none).

recall@k
    Fraction of the question's gold spans hit by at least one of the top k results.

hit@k
    1 if any of the question's gold spans is hit by the top k results, else 0.
    Equal to recall@k for single-passage questions. For multi-passage questions
    it asks "did the top k contain anything useful at all".

reciprocal rank
    1 / rank of the first relevant result (rank starts at 1); 0 if none was
    retrieved. Averaged over questions this is MRR.

nDCG@k
    Binary gains. A result earns gain 1 only for hitting a gold span that no
    higher-ranked result already hit, so returning three overlapping chunks of
    the same passage is not rewarded three times. The ideal ranking puts one hit
    per gold span at the top, so IDCG covers min(k, number of gold spans) results.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from .chunking import Chunk
from .corpus import GoldSpan

Hits = Sequence[set[int]]


def overlap_chars(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def is_relevant(chunk: Chunk, gold: GoldSpan, min_overlap: float) -> bool:
    if chunk.doc_id != gold.doc_id:
        return False
    shared = overlap_chars(chunk.start, chunk.end, gold.start, gold.end)
    if shared == 0:
        return False
    chunk_len = chunk.end - chunk.start
    return shared >= min_overlap * gold.length or shared >= min_overlap * chunk_len


def judge(chunks: Sequence[Chunk], gold: Sequence[GoldSpan], min_overlap: float) -> list[set[int]]:
    """For each ranked chunk, the indices of the gold spans it is relevant to."""
    return [{g for g, span in enumerate(gold) if is_relevant(c, span, min_overlap)} for c in chunks]


def recall_at_k(hits: Hits, n_gold: int, k: int) -> float:
    if n_gold <= 0:
        raise ValueError("a question must have at least one gold span")
    found: set[int] = set().union(*hits[:k]) if hits[:k] else set()
    return len(found) / n_gold


def hit_at_k(hits: Hits, k: int) -> float:
    return 1.0 if any(hits[:k]) else 0.0


def reciprocal_rank(hits: Hits) -> float:
    for rank, h in enumerate(hits, start=1):
        if h:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: Hits, n_gold: int, k: int) -> float:
    if n_gold <= 0:
        raise ValueError("a question must have at least one gold span")
    credited: set[int] = set()
    dcg = 0.0
    for i, h in enumerate(hits[:k]):
        new = h - credited
        if new:
            dcg += 1.0 / math.log2(i + 2)
            credited |= new
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, n_gold)))
    return dcg / idcg


def question_metrics(hits: Hits, n_gold: int, k_values: Sequence[int]) -> dict[str, float]:
    m: dict[str, float] = {"mrr": reciprocal_rank(hits)}
    for k in k_values:
        m[f"recall@{k}"] = recall_at_k(hits, n_gold, k)
        m[f"hit@{k}"] = hit_at_k(hits, k)
        m[f"ndcg@{k}"] = ndcg_at_k(hits, n_gold, k)
    return m


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def mean_by_group(rows: Sequence[dict[str, float]], groups: Sequence[str]) -> dict[str, dict[str, float]]:
    """Mean metrics per question type, with the group size under 'n'."""
    by: dict[str, list[dict[str, float]]] = defaultdict(list)
    for r, g in zip(rows, groups, strict=True):
        by[g].append(r)
    return {g: {"n": len(rs), **mean_metrics(rs)} for g, rs in sorted(by.items())}


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), p in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
