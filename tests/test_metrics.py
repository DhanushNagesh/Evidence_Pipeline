"""Metric tests on tiny hand-computed examples. Each docstring holds the arithmetic.

Rankings are written as rank positions of the includes (1-based) in a pool of N records.
"""

import numpy as np
import pytest

from evidence.metrics import (
    confusion,
    ndcg_at_k,
    rank_by_score,
    recall_at_k,
    screening_summary,
    wss_at_recall,
)


def ranked(n: int, include_ranks: list[int]) -> list[int]:
    labels = [0] * n
    for r in include_ranks:
        labels[r - 1] = 1
    return labels


POOL = ranked(10, [2, 7])  # the WP0 prompt's example


def test_recall_at_k_prompt_example():
    """N=10, includes at ranks 2 and 7.

    recall@5 = includes in top 5 / all includes = 1/2 = 0.5   (rank 2 is in, rank 7 is not)
    recall@1 = 0/2 = 0.0
    recall@7 = 2/2 = 1.0
    """
    assert recall_at_k(POOL, 5) == 0.5
    assert recall_at_k(POOL, 1) == 0.0
    assert recall_at_k(POOL, 7) == 1.0


def test_recall_at_k_beyond_pool_size():
    """k=20 > N=10: the top 20 is the whole pool, so both includes are found: 2/2 = 1.0."""
    assert recall_at_k(POOL, 20) == 1.0


@pytest.mark.parametrize("k", [0, -1, True, 2.5])
def test_recall_at_k_rejects_non_positive_or_non_integer_k(k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recall_at_k(POOL, k)


def test_wss_prompt_example():
    """N=10, includes at ranks 2 and 7, R=0.95.

    target = ceil(0.95 * 2) = ceil(1.9) = 2, so both must be found -> read down to rank 7.
    WSS@95 = (10 - 7) / 10 - 0.05 = 0.30 - 0.05 = 0.25
    """
    assert wss_at_recall(POOL) == pytest.approx(0.25, abs=1e-12)


def test_wss_ceil_rule_five_includes_needs_all_five():
    """N=20, includes at ranks 1, 2, 3, 4, 20.

    target = ceil(0.95 * 5) = ceil(4.75) = 5 -> the 5th include is at rank 20.
    WSS@95 = (20 - 20) / 20 - 0.05 = -0.05. One late include erases the savings.
    """
    assert wss_at_recall(ranked(20, [1, 2, 3, 4, 20])) == pytest.approx(-0.05, abs=1e-12)


def test_wss_ceil_rule_twenty_includes_allows_one_miss():
    """N=100, includes at ranks 1..19 and 100.

    target = ceil(0.95 * 20) = ceil(19.0) = 19 -> the 19th include is at rank 19.
    WSS@95 = (100 - 19) / 100 - 0.05 = 0.81 - 0.05 = 0.76. The 20th include at rank 100 is
    never needed.
    """
    assert wss_at_recall(ranked(100, [*range(1, 20), 100])) == pytest.approx(0.76, abs=1e-12)


def test_wss_target_uses_exact_arithmetic():
    """N=200, includes at ranks 1..100, R=0.55.

    target = ceil(0.55 * 100) = ceil(55) = 55 -> rank 55.
    WSS@55 = (200 - 55) / 200 - 0.45 = 0.725 - 0.45 = 0.275.
    In floats 0.55 * 100 = 55.00000000000001, which would ceil to 56 and give 0.27.
    """
    assert wss_at_recall(ranked(200, list(range(1, 101))), recall=0.55) == pytest.approx(
        0.275, abs=1e-12
    )


def test_wss_best_and_worst_single_include():
    """N=10, one include.

    At rank 1: (10 - 1) / 10 - 0.05 = 0.85, the best possible here.
    At rank 10: (10 - 10) / 10 - 0.05 = -0.05, worse than random order.
    """
    assert wss_at_recall(ranked(10, [1])) == pytest.approx(0.85, abs=1e-12)
    assert wss_at_recall(ranked(10, [10])) == pytest.approx(-0.05, abs=1e-12)


@pytest.mark.parametrize("recall", [0, -0.1, 1.5])
def test_wss_rejects_recall_outside_unit_interval(recall):
    with pytest.raises(ValueError, match="recall must be in"):
        wss_at_recall(POOL, recall=recall)


def test_ndcg_hand_example():
    """N=5, includes at ranks 1 and 3, k=3.

    DCG  = 1/log2(1+1) + 1/log2(3+1) = 1/1 + 1/2 = 1.5
    IDCG = includes at ranks 1 and 2 = 1/log2(2) + 1/log2(3) = 1 + 0.630930 = 1.630930
    nDCG@3 = 1.5 / 1.630930 = 0.919721
    """
    assert ndcg_at_k(ranked(5, [1, 3]), 3) == pytest.approx(0.919721, abs=1e-6)


def test_ndcg_ideal_is_capped_at_k():
    """N=5, includes at ranks 1, 2, 3, k=2.

    DCG = 1 + 1/log2(3) = 1.630930. The ideal top 2 also holds 2 includes, so IDCG is the same
    and nDCG@2 = 1.0. Counting all 3 includes in IDCG (1 + 0.630930 + 0.5 = 2.130930) would
    wrongly give 0.765.
    """
    assert ndcg_at_k(ranked(5, [1, 2, 3]), 2) == pytest.approx(1.0)


def test_ndcg_k_beyond_pool_size():
    """N=3, include at rank 3, k=10 -> k is cut to 3.

    DCG = 1/log2(4) = 0.5; IDCG = 1/log2(2) = 1; nDCG = 0.5.
    """
    assert ndcg_at_k(ranked(3, [3]), 10) == pytest.approx(0.5)


def test_ndcg_no_include_in_top_k_is_zero():
    """N=10, includes at ranks 2 and 7, k=1: DCG = 0, so nDCG@1 = 0."""
    assert ndcg_at_k(POOL, 1) == 0.0


@pytest.mark.parametrize(
    "fn",
    [
        lambda y: recall_at_k(y, 5),
        wss_at_recall,
        lambda y: ndcg_at_k(y, 5),
        lambda y: screening_summary(y, y),
    ],
)
def test_zero_includes_raise(fn):
    with pytest.raises(ValueError, match="no included records"):
        fn([0] * 10)


def test_rank_by_score_breaks_ties_pessimistically():
    """scores [0.9, 0.5, 0.5, 0.1], labels [0, 1, 0, 1].

    Rank 1 is the 0.9 record (exclude). The two 0.5 records tie: the exclude goes first, then
    the include. Rank 4 is the 0.1 include. Ranked labels = [0, 0, 1, 1], so recall@2 = 0/2 = 0.
    Keeping input order would give [0, 1, 0, 1] and recall@2 = 1/2, credit the scores never
    earned.
    """
    y = rank_by_score([0.9, 0.5, 0.5, 0.1], [0, 1, 0, 1])
    assert y.tolist() == [0, 0, 1, 1]
    assert recall_at_k(y, 2) == 0.0


def test_constant_scores_get_the_worst_ranking():
    """N=10, 2 includes, all scores equal: both includes land at ranks 9 and 10.

    WSS@95 = (10 - 10) / 10 - 0.05 = -0.05.
    """
    y = rank_by_score([0.3] * 10, ranked(10, [1, 4]))
    assert y.tolist() == ranked(10, [9, 10])
    assert wss_at_recall(y) == pytest.approx(-0.05, abs=1e-12)


def test_rank_by_score_rejects_nan_and_length_mismatch():
    with pytest.raises(ValueError, match="NaN"):
        rank_by_score([0.1, float("nan")], [0, 1])
    with pytest.raises(ValueError, match="shape"):
        rank_by_score([0.1, 0.2, 0.3], [0, 1])


def test_confusion_counts():
    """y_true [1, 1, 0, 0, 0], y_pred [1, 0, 1, 0, 0].

    item 0: true 1, pred 1 -> TP; item 1: 1, 0 -> FN; item 2: 0, 1 -> FP; items 3-4: TN.
    TP=1, FP=1, FN=1, TN=2, N=5.
    """
    c = confusion([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert (c.tp, c.fp, c.fn, c.tn, c.n) == (1, 1, 1, 2, 5)


def test_screening_summary_hand_example():
    """N=10, includes are items 0 and 1. The screener says include for items 0, 2, 3.

    TP=1 (item 0), FN=1 (item 1), FP=2 (items 2, 3), TN=6 (items 4-9).
    recall      = TP / (TP + FN) = 1 / 2 = 0.5
    precision   = TP / (TP + FP) = 1 / 3 = 0.3333
    specificity = TN / (TN + FP) = 6 / 8 = 0.75
    workload saved = (TN + FN) / N = 7 / 10 = 0.7   (records predicted exclude, never read)
    """
    s = screening_summary(ranked(10, [1, 2]), ranked(10, [1, 3, 4]))
    assert (s.tp, s.fp, s.fn, s.tn, s.n) == (1, 2, 1, 6, 10)
    assert s.recall == 0.5
    assert s.precision == pytest.approx(1 / 3)
    assert s.specificity == 0.75
    assert s.workload_saved == 0.7


def test_screening_summary_undefined_ratios_are_none():
    """Everything predicted exclude: y_true [1, 0, 0], y_pred [0, 0, 0].

    TP=0, FP=0 -> precision = 0/0, reported as None (not 0, which would read as "all wrong").
    recall = 0/1 = 0; specificity = 2/2 = 1; workload saved = 3/3 = 1.
    No excludes at all: y_true [1, 1], y_pred [1, 1] -> specificity = 0/0 -> None.
    """
    s = screening_summary([1, 0, 0], [0, 0, 0])
    assert (s.recall, s.precision, s.specificity, s.workload_saved) == (0.0, None, 1.0, 1.0)
    assert screening_summary([1, 1], [1, 1]).specificity is None


def test_bool_and_numpy_inputs_are_accepted():
    assert recall_at_k(np.array([False, True, False]), 2) == 1.0
    assert confusion([True, False], np.array([1.0, 0.0])).tp == 1


@pytest.mark.parametrize(
    "y_true,y_pred,match",
    [
        ([1, 0], [1, 2], "only 0/1"),
        ([1, 0], ["include", "uncertain"], "only 0/1"),
        ([1, 0], [1], "items"),
        ([], [], "non-empty"),
        ([[1, 0]], [[1, 0]], "1-D"),
    ],
)
def test_screening_inputs_must_be_binary_and_aligned(y_true, y_pred, match):
    with pytest.raises(ValueError, match=match):
        confusion(y_true, y_pred)
