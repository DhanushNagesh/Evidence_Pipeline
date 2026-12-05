"""BM25 over one review's pool, with `rank_bm25.BM25Okapi` (D6).

Tokenizer (`tokenize`): lowercase; split on anything that is not a letter or digit (Unicode-aware,
underscore counts as a separator); drop scikit-learn's English stopword list (318 words); drop
one-character tokens unless they are digits; keep numbers. No stemming, so "screening" and
"screened" are different terms. Fragile inputs: hyphenated terms split ("covid-19" becomes
"covid" and "19", "type 2 diabetes" keeps "2"); Greek letters and accented words survive as
letters, but "β-blocker" becomes "β" (dropped, one character) and "blocker".

BM25Okapi scoring, as implemented in rank_bm25 0.2.2 (read from its source):
    score(q, d) = sum over query tokens t of idf(t) * f(t,d) * (k1 + 1)
                  / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln((N - n(t) + 0.5) / (n(t) + 0.5)), and a term in more than half of the pool (a
    negative idf) gets epsilon * mean idf instead. Quirk: a term in exactly half the pool gets
    idf 0, less than a term in more than half (which gets the positive floor). Only common terms
    are affected, and they carry little weight either way.
The sum runs over query tokens with repeats, so a term that appears 3 times in the query counts
3 times. Terms absent from the pool contribute 0. IDF and avgdl are computed from the review's own
pool only, so no other review's text or labels enter the score.
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

K1 = 1.5
B = 0.75
EPSILON = 0.25

_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    return [
        t
        for t in _TOKEN.findall(text.lower())
        if t not in ENGLISH_STOP_WORDS and (len(t) > 1 or t.isdigit())
    ]


class PoolBM25:
    """BM25 index over one pool's documents."""

    def __init__(self, docs: list[str], k1: float = K1, b: float = B, epsilon: float = EPSILON):
        if not docs:
            raise ValueError("empty pool")
        self.tokens = [tokenize(d) for d in docs]
        self.index = BM25Okapi(self.tokens, k1=k1, b=b, epsilon=epsilon)

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        if not q:
            raise ValueError(f"query has no tokens after stopword removal: {query!r}")
        return np.asarray(self.index.get_scores(q), dtype=float)

    def explain(self, query: str, doc: int) -> list[dict]:
        """Per-query-token contribution to one document's score (for worked examples)."""
        ix = self.index
        dl = ix.doc_len[doc]
        rows = []
        for t in tokenize(query):
            tf = ix.doc_freqs[doc].get(t, 0)
            idf = ix.idf.get(t, 0.0)
            norm = ix.k1 * (1 - ix.b + ix.b * dl / ix.avgdl)
            rows.append(
                {
                    "term": t,
                    "n_docs_with_term": sum(1 for d in ix.doc_freqs if t in d),
                    "idf": idf,
                    "tf": tf,
                    "contribution": idf * tf * (ix.k1 + 1) / (tf + norm) if tf else 0.0,
                }
            )
        return rows
