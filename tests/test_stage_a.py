"""Stage A: percentile features, the threshold rule, and folds grouped by review."""

import numpy as np
import pytest

from evidence.screening import baseline
from evidence.screening.features import FEATURES, feature_matrix, percentile


def test_percentile_top_is_one_bottom_is_zero_ties_share():
    p = percentile(np.array([0.1, 0.9, 0.5, 0.5]))
    # ranks 4, 1, 2.5, 2.5 of n=4 -> 1 - (rank-1)/3
    assert p.tolist() == pytest.approx([0.0, 1.0, 0.5, 0.5])


def test_feature_matrix_columns():
    raw = {m: np.array([3.0, 1.0, 2.0]) for m in ("bm25", "bge", "medcpt", "hybrid")}
    raw["hybrid+rerank"] = np.array([1.0, 3.0, 2.0])
    X = feature_matrix(raw, rerank_depth=2)
    col = dict(zip(FEATURES, X.T, strict=True))
    assert col["pct_hybrid"].tolist() == [1.0, 0.0, 0.5]
    assert col["pct_rerank"].tolist() == [0.0, 1.0, 0.5]
    assert col["in_rerank_top"].tolist() == [1.0, 0.0, 1.0]
    assert col["log_rank_hybrid"] == pytest.approx(np.log([1, 3, 2]))
    assert col["log_pool_size"] == pytest.approx([np.log(3)] * 3)


def test_choose_threshold_hand_example():
    # Review A: includes at 0.9 and 0.2. Review B: one include at 0.6.
    scores = {"A": np.array([0.9, 0.2, 0.1]), "B": np.array([0.6, 0.3])}
    labels = {"A": np.array([1, 1, 0]), "B": np.array([1, 0])}
    # t=0.2 keeps all includes (macro 1.0); t=0.6 drops A's 0.2 (A 0.5, B 1.0 -> 0.75);
    # t=0.9 drops B too (A 0.5, B 0 -> 0.25).
    assert baseline.choose_threshold(scores, labels, 1.0) == 0.2
    assert baseline.choose_threshold(scores, labels, 0.75) == 0.6
    assert baseline.choose_threshold(scores, labels, 0.7) == 0.6
    assert baseline.choose_threshold(scores, labels, 0.25) == 0.9
    assert baseline.macro_recall(scores, labels, 0.6) == 0.75


def test_out_of_fold_never_scores_a_review_with_its_own_labels():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"r{i}" for i in range(10)], 50)
    X = rng.normal(size=(500, len(FEATURES)))
    y = (rng.random(500) < 0.2).astype(int)
    y[::50] = 1
    scores, fold = baseline.out_of_fold(X, y, groups, list(FEATURES), n_splits=5)
    assert not np.isnan(scores).any()
    for g in np.unique(groups):
        assert len(set(fold[groups == g])) == 1  # a review sits in exactly one fold
    # Refit the fold model by hand for one fold and compare.
    f0 = fold == 0
    model = baseline.fit(X[~f0], y[~f0], list(FEATURES))
    assert model.score(X[f0]) == pytest.approx(scores[f0])


def test_stage_a_model_round_trips_as_plain_numbers():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(size=200) > 1).astype(int)
    m = baseline.fit(X, y, ["a", "b", "c"])
    again = baseline.StageAModel.model_validate(m.model_dump())
    assert again.score(X) == pytest.approx(m.score(X))
    assert m.coef[0] > 0
