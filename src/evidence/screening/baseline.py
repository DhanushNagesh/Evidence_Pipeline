"""Stage A: a cross-review logistic regression over retrieval features, and its threshold (D3).

The model is fit on (review, record) pairs pooled over train reviews with no labels from the
review being screened. `class_weight="balanced"` reweights the ~3% includes to half the loss, so
scores are not squashed toward zero; the threshold is chosen on out-of-fold scores anyway, so
calibration does not matter, only order across reviews.
"""

from collections.abc import Mapping

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


class StageAModel(BaseModel):
    """A fitted model as plain numbers, so the frozen config alone can reproduce every score."""

    model_config = ConfigDict(extra="forbid")

    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float

    def score(self, X: np.ndarray) -> np.ndarray:
        z = (X - np.asarray(self.mean)) / np.asarray(self.scale)
        logit = z @ np.asarray(self.coef) + self.intercept
        return 1.0 / (1.0 + np.exp(-logit))


def fit(X: np.ndarray, y: np.ndarray, features: list[str], C: float = 1.0) -> StageAModel:
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(class_weight="balanced", C=C, max_iter=2000)
    lr.fit(scaler.transform(X), y)
    return StageAModel(
        features=list(features),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=lr.coef_[0].tolist(),
        intercept=float(lr.intercept_[0]),
    )


def out_of_fold(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    features: list[str],
    n_splits: int = 5,
    seed: int = 20261202,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores with folds by review (no review is in its own model's training data).

    Returns (scores, fold index per row). Folds come from GroupKFold over a seeded shuffle of
    review keys, so which reviews share a fold does not depend on load order.
    """
    keys = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = {k: i for i, k in enumerate(rng.permutation(keys))}
    shuffled = np.array([order[g] for g in groups])
    scores = np.full(len(y), np.nan)
    fold_of = np.full(len(y), -1)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, shuffled)):
        model = fit(X[tr], y[tr], features)
        scores[te] = model.score(X[te])
        fold_of[te] = f
    return scores, fold_of


def recall_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Recall within the pool when records scoring below `threshold` are auto-excluded."""
    inc = labels.astype(bool)
    if not inc.any():
        raise ValueError("pool has no included records")
    return float((scores[inc] >= threshold).sum() / inc.sum())


def macro_recall(
    scores: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], threshold: float
) -> float:
    return float(np.mean([recall_at(scores[k], labels[k], threshold) for k in scores]))


def choose_threshold(
    scores: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray], target: float = 0.95
) -> float:
    """The highest threshold whose macro recall over reviews is at least `target`.

    Macro recall only changes at an included record's score, and it does not increase with the
    threshold, so a binary search over the sorted included scores finds the answer. The result is
    an included record's score, so that record (and every record tied with it) is kept.
    """
    candidates = np.unique(np.concatenate([s[labels[k].astype(bool)] for k, s in scores.items()]))
    lo, hi = 0, len(candidates) - 1
    if macro_recall(scores, labels, candidates[0]) < target:
        raise ValueError("no threshold reaches the target (impossible: the lowest keeps all)")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if macro_recall(scores, labels, candidates[mid]) >= target:
            lo = mid
        else:
            hi = mid - 1
    return float(candidates[lo])
