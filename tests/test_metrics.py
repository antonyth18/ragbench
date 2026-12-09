"""Metric implementations checked against values computed by hand.

The ranked example used throughout (two gold spans, five results):

    rank 1: no hit
    rank 2: hits gold 0
    rank 3: no hit
    rank 4: hits gold 0 and gold 1
    rank 5: hits gold 1

recall@1 = 0/2 = 0
recall@2 = 1/2 = 0.5          (gold 0 found at rank 2)
recall@4 = 2/2 = 1.0          (gold 1 found at rank 4)
RR       = 1/2                (first hit at rank 2)
nDCG@5:
    rank 2 is new (gold 0)      -> 1/log2(3) = 0.6309297536
    rank 4 is new (gold 1)      -> 1/log2(5) = 0.4306765581
    rank 5 repeats gold 1       -> 0
    DCG  = 1.0616063117
    IDCG = 1/log2(2) + 1/log2(3) = 1.6309297536   (two gold spans -> two ideal hits)
    nDCG = 0.6509209...
"""

import numpy as np
import pytest

from ragbench.chunking import Chunk
from ragbench.corpus import GoldSpan
from ragbench.metrics import (
    hit_at_k,
    question_metrics,
    is_relevant,
    judge,
    mean_by_group,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

HITS = [set(), {0}, set(), {0, 1}, {1}]


def chunk(start, end, doc="d"):
    return Chunk(f"{doc}#x", doc, start, end, "")


def test_recall_at_k_hand_computed():
    assert recall_at_k(HITS, 2, 1) == 0.0
    assert recall_at_k(HITS, 2, 2) == 0.5
    assert recall_at_k(HITS, 2, 3) == 0.5
    assert recall_at_k(HITS, 2, 4) == 1.0
    assert recall_at_k(HITS, 2, 10) == 1.0  # k larger than the list


def test_reciprocal_rank_hand_computed():
    assert reciprocal_rank(HITS) == 0.5
    assert reciprocal_rank([{0}]) == 1.0
    assert reciprocal_rank([set(), set(), set()]) == 0.0
    assert reciprocal_rank([]) == 0.0


def test_ndcg_hand_computed():
    assert ndcg_at_k(HITS, 2, 5) == pytest.approx(1.0616063117 / 1.6309297536)
    assert ndcg_at_k(HITS, 2, 5) == pytest.approx(0.650921, abs=1e-6)
    # Only rank 1 counts and it is not relevant.
    assert ndcg_at_k(HITS, 2, 1) == 0.0
    # k=2: DCG = 1/log2(3) = 0.6309; IDCG = 1 + 0.6309 (still two ideal hits).
    assert ndcg_at_k(HITS, 2, 2) == pytest.approx(0.6309297536 / 1.6309297536)


def test_ndcg_perfect_and_duplicates():
    assert ndcg_at_k([{0}, {1}], 2, 5) == pytest.approx(1.0)
    # Three chunks of the same passage are not rewarded three times:
    # DCG = 1, IDCG = 1 (one gold span) -> 1.0, not more.
    assert ndcg_at_k([{0}, {0}, {0}], 1, 3) == pytest.approx(1.0)


def test_metrics_reject_questions_without_gold():
    with pytest.raises(ValueError):
        recall_at_k(HITS, 0, 5)
    with pytest.raises(ValueError):
        ndcg_at_k(HITS, 0, 5)


def test_relevance_rule():
    # Chunk contains the whole gold span: 50 shared / 50 gold = 100%.
    assert is_relevant(chunk(0, 100), GoldSpan("d", 40, 90), 0.5)
    # Chunk lies inside a long gold section: 100 shared / 100 chunk = 100%.
    assert is_relevant(chunk(100, 200), GoldSpan("d", 0, 2000), 0.5)
    # Only grazes the gold span: 20 shared = 9% of gold (220) and 20% of chunk (100).
    assert not is_relevant(chunk(0, 100), GoldSpan("d", 80, 300), 0.5)
    # Exactly at the threshold counts: 50 shared = 50% of gold (100), 25% of chunk (200).
    assert is_relevant(chunk(950, 1150), GoldSpan("d", 900, 1000), 0.5)
    # Just below it does not: 49 shared = 49% of gold, 24.5% of chunk.
    assert not is_relevant(chunk(951, 1151), GoldSpan("d", 900, 1000), 0.5)
    # Same offsets in a different document are never relevant.
    assert not is_relevant(chunk(0, 100, doc="other"), GoldSpan("d", 0, 100), 0.5)
    # Touching but not overlapping.
    assert not is_relevant(chunk(0, 100), GoldSpan("d", 100, 200), 0.1)


def test_judge_maps_each_chunk_to_gold_indices():
    gold = [GoldSpan("d", 0, 50), GoldSpan("d", 200, 260)]
    ranked = [chunk(180, 280), chunk(500, 600), chunk(0, 60)]
    assert judge(ranked, gold, 0.5) == [{1}, set(), {0}]


def test_mean_by_group():
    rows = [{"mrr": 1.0}, {"mrr": 0.0}, {"mrr": 0.5}]
    out = mean_by_group(rows, ["a", "a", "b"])
    assert out == {"a": {"n": 2, "mrr": 0.5}, "b": {"n": 1, "mrr": 0.5}}


@pytest.mark.parametrize("p", [0, 25, 50, 95, 100])
def test_percentile_matches_numpy(p):
    values = [3.0, 1.0, 4.0, 1.5, 9.0, 2.6]
    assert percentile(values, p) == pytest.approx(float(np.percentile(values, p)))


def test_hit_at_k_hand_computed():
    assert hit_at_k(HITS, 1) == 0.0
    assert hit_at_k(HITS, 2) == 1.0
    assert hit_at_k(HITS, 10) == 1.0
    assert hit_at_k([], 3) == 0.0


def test_question_metrics_include_hit_at_k():
    m = question_metrics(HITS, 2, [1, 2])
    assert m["hit@1"] == 0.0 and m["hit@2"] == 1.0 and m["recall@2"] == 0.5
