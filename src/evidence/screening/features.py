"""Stage-A features for every (review, record) pair, from the frozen retrieval scores (D3, D45).

`score_pool` gives one score array per retrieval method. Raw scores live on different scales in
each review (BM25 grows with query length, MedCPT dot products are unnormalized, D26), so the
model reads within-review rank percentiles, which mean the same thing in every pool, plus two
pool-position features. Raw scores are kept in the cache for inspection, not used by the model.

Percentile: 1.0 for the top record, 0.0 for the bottom, ties share their average rank
(`fusion.ranks`). `hybrid+rerank` is the reranked order, not a cross-encoder score (D27): its
percentile and an in-top-200 indicator are the reranker features.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from evidence.config import PROJECT_ROOT
from evidence.retrieval.fusion import ranks
from evidence.retrieval.pipeline import METHODS, Models, RetrievalConfig, score_pool
from evidence.schemas import Record, Review

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "stage_a"

PERCENTILE_OF = {
    "pct_bm25": "bm25",
    "pct_bge": "bge",
    "pct_medcpt": "medcpt",
    "pct_hybrid": "hybrid",
    "pct_rerank": "hybrid+rerank",
}
# The model's inputs, in column order.
FEATURES: tuple[str, ...] = (*PERCENTILE_OF, "in_rerank_top", "log_rank_hybrid", "log_pool_size")


def percentile(scores: np.ndarray) -> np.ndarray:
    n = scores.size
    if n == 1:
        return np.ones(1)
    return 1.0 - (ranks(scores) - 1.0) / (n - 1.0)


def feature_matrix(raw: dict[str, np.ndarray], rerank_depth: int) -> np.ndarray:
    """(n, len(FEATURES)) from one pool's `score_pool` output."""
    n = raw["hybrid"].size
    cols = {name: percentile(raw[method]) for name, method in PERCENTILE_OF.items()}
    hybrid_rank = ranks(raw["hybrid"])
    cols["in_rerank_top"] = (hybrid_rank <= rerank_depth).astype(float)
    cols["log_rank_hybrid"] = np.log(hybrid_rank)
    cols["log_pool_size"] = np.full(n, np.log(n))
    return np.column_stack([cols[f] for f in FEATURES])


def _cache_path(review: Review, records: list[Record], cfg: RetrievalConfig) -> Path:
    h = hashlib.sha256(
        json.dumps(
            {
                "review": review.key,
                "query": [review.title, review.research_question, review.eligibility_criteria_text],
                "records": [(r.openalex_id, r.title, r.abstract) for r in records],
                "cfg": cfg.model_dump(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    return CACHE_DIR / f"{review.key}-{h}.npz"


def review_scores(
    review: Review, records: list[Record], models: Models, cfg: RetrievalConfig
) -> dict[str, np.ndarray]:
    """`score_pool` output for one pool, cached on disk (data/cache is gitignored) by a hash of
    the review text, the pool's text and ids, and the retrieval config."""
    path = _cache_path(review, records, cfg)
    if path.exists():
        with np.load(path) as z:
            return {m: z[m.replace("+", "_")] for m in METHODS}
    raw = score_pool(review, records, models, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{m.replace("+", "_"): raw[m] for m in METHODS})
    return raw
