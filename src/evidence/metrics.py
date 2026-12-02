"""Ranking and screening metrics: pure functions over 0/1 labels, no I/O.

Conventions:
- Label 1 means the expert included the record, 0 means excluded. Bools are accepted.
- `ranked_labels` lists labels in ranked order: index 0 is rank 1.
- Screening predictions are 1 = include, 0 = exclude. Map an "uncertain" decision to 1 before
  calling (D10); these functions reject anything that is not 0/1.
- Every function raises ValueError when there are no included records. Recall is undefined
  then, and returning 0 or 1 would hide an empty pool or a broken join.
"""

import math
from fractions import Fraction

import numpy as np
from pydantic import BaseModel


def _binary(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if arr.dtype != bool and not (
        np.issubdtype(arr.dtype, np.number) and np.isin(arr, (0, 1)).all()
    ):
        raise ValueError(f"{name} must contain only 0/1 or bool values")
    return arr.astype(np.int64)


def _n_includes(labels: np.ndarray) -> int:
    n = int(labels.sum())
    if n == 0:
        raise ValueError("no included records, so recall is undefined")
    return n


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def rank_by_score(scores, labels) -> np.ndarray:
    """Labels reordered by score, highest score first.

    Ties are broken pessimistically: within a group of equal scores, excludes come before
    includes. A scorer that cannot separate records gets no credit for input order, so a
    constant score yields the worst possible ranking.
    """
    s = np.asarray(scores, dtype=float)
    y = _binary(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores has shape {s.shape} but labels has {y.shape}")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    # lexsort sorts by the last key first: score descending, then label ascending (0 before 1).
    return y[np.lexsort((y, -s))]


def recall_at_k(ranked_labels, k: int) -> float:
    """Share of all includes found in the top k. k larger than the pool means the whole pool."""
    y = _binary(ranked_labels, "ranked_labels")
    n_inc = _n_includes(y)
    _check_k(k)
    return int(y[:k].sum()) / n_inc


def wss_at_recall(ranked_labels, recall: float = 0.95) -> float:
    """Work saved over sampling at a target recall (Cohen et al. 2006, doi:10.1197/jamia.M1929).

    WSS@R = (N - n_read) / N - (1 - R), where n_read is the rank at which ceil(R * n_includes)
    includes have been found. Screening in random order reads a fraction R of the pool on
    average to reach recall R, so WSS is the fraction saved beyond that. With few includes the
    ceiling decides: at R = 0.95 a review with 5 includes needs all 5 (ceil(4.75) = 5).
    The best possible value is (N - n_target) / N - (1 - R); a bad ranking goes negative.
    """
    n_read = reads_to_recall(ranked_labels, recall)
    n = len(ranked_labels)
    return float(Fraction(n - n_read, n) - (1 - Fraction(str(recall))))


def reads_to_recall(ranked_labels, recall: float = 0.95) -> int:
    """Rank position (1-based) at which ceil(recall * n_includes) includes have been found."""
    if not 0 < recall <= 1:
        raise ValueError(f"recall must be in (0, 1], got {recall!r}")
    y = _binary(ranked_labels, "ranked_labels")
    n_inc = _n_includes(y)
    # Exact decimal arithmetic: in floats 0.55 * 100 == 55.00000000000001, which would ceil to 56.
    n_target = math.ceil(Fraction(str(recall)) * n_inc)
    return int(np.flatnonzero(y)[n_target - 1]) + 1


def ndcg_at_k(ranked_labels, k: int) -> float:
    """Binary-relevance nDCG@k.

    DCG@k = sum over ranks i <= k of label_i / log2(i + 1). It is divided by the DCG of the
    ideal ranking (all includes first), which has min(k, n_includes) includes in its top k.
    k larger than the pool means the whole pool.
    """
    y = _binary(ranked_labels, "ranked_labels")
    n_inc = _n_includes(y)
    _check_k(k)
    k_eff = min(k, y.size)
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2))
    dcg = float((y[:k_eff] * discounts).sum())
    ideal = float(discounts[: min(n_inc, k_eff)].sum())
    return dcg / ideal


class Confusion(BaseModel):
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


class ScreeningSummary(BaseModel):
    tp: int
    fp: int
    fn: int
    tn: int
    n: int
    recall: float
    precision: float | None  # None when nothing was predicted include (0/0)
    specificity: float | None  # None when the pool has no excludes (0/0)
    workload_saved: float  # (tn + fn) / n: share of records predicted exclude, never read


def confusion(y_true, y_pred) -> Confusion:
    t = _binary(y_true, "y_true")
    p = _binary(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValueError(f"y_true has {t.size} items but y_pred has {p.size}")
    return Confusion(
        tp=int(((t == 1) & (p == 1)).sum()),
        fp=int(((t == 0) & (p == 1)).sum()),
        fn=int(((t == 1) & (p == 0)).sum()),
        tn=int(((t == 0) & (p == 0)).sum()),
    )


def screening_summary(y_true, y_pred) -> ScreeningSummary:
    c = confusion(y_true, y_pred)
    if c.tp + c.fn == 0:
        raise ValueError("no included records, so recall is undefined")
    return ScreeningSummary(
        **c.model_dump(),
        n=c.n,
        recall=c.tp / (c.tp + c.fn),
        precision=c.tp / (c.tp + c.fp) if c.tp + c.fp else None,
        specificity=c.tn / (c.tn + c.fp) if c.tn + c.fp else None,
        workload_saved=(c.tn + c.fn) / c.n,
    )
