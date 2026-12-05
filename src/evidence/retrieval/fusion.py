"""Reciprocal rank fusion (Cormack, Clarke, Buettcher, SIGIR 2009, doi:10.1145/1571941.1572114).

    RRF(d) = sum over rankers r of 1 / (k + rank_r(d)),   rank 1 = best, k = 60

RRF uses ranks only, so BM25 scores (unbounded) and cosine similarities (about -1 to 1) combine
without any score normalization. k = 60 is the paper's value; it damps the gap between rank 1
and rank 2 so that one ranker's top hit cannot dominate.
"""

import numpy as np

RRF_K = 60


def ranks(scores) -> np.ndarray:
    """1-based ranks by score, highest first. Tied scores share their average rank.

    Average ranks keep fusion independent of input order: with first-come ranks, BM25's many
    zero-score records would get ranks decided by OpenAlex id.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D sequence")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    order = np.argsort(-s, kind="stable")
    sorted_s = s[order]
    out = np.empty(s.size, dtype=float)
    start = 0
    for end in range(1, s.size + 1):
        if end == s.size or sorted_s[end] != sorted_s[start]:
            out[order[start:end]] = (start + 1 + end) / 2  # mean of ranks start+1 .. end
            start = end
    return out


def rrf(score_lists, k: int = RRF_K) -> np.ndarray:
    """Fused RRF score per document from several rankers' score arrays over the same documents."""
    if not score_lists:
        raise ValueError("no rankers to fuse")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    r = [ranks(s) for s in score_lists]
    if len({x.size for x in r}) != 1:
        raise ValueError("rankers scored different numbers of documents")
    return np.sum([1.0 / (k + x) for x in r], axis=0)
