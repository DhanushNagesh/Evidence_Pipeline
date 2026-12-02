"""Cross-encoder reranking of the top of a ranking with `BAAI/bge-reranker-base` (MIT).

The reranker reads query and document together (one 512-token input), so it is far slower than
the bi-encoders and runs only on the top `depth` records of the hybrid list. Records below the
depth keep their hybrid order. Raw logits are used (no sigmoid): only their order matters, and a
sigmoid would squash large logits into float ties.

Fragile: query and document share the 512-token window. With a long query (research question
plus criteria, often 300+ tokens) the document is truncated hard, so query variants are compared
for the reranker separately on train.
"""

import logging
import time
from collections.abc import Sequence

import numpy as np
import psycopg

from evidence.retrieval.compute_log import log_compute
from evidence.retrieval.dense import pick_device
from evidence.retrieval.queries import sha256

log = logging.getLogger(__name__)

RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_DEPTH = 200
RERANK_MAX_LENGTH = 512


class Reranker:
    def __init__(
        self,
        model_id: str = RERANK_MODEL,
        max_length: int = RERANK_MAX_LENGTH,
        device: str | None = None,
        batch_size: int = 32,
    ):
        import torch
        from sentence_transformers import CrossEncoder

        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or pick_device()
        self.model = CrossEncoder(
            model_id, max_length=max_length, device=self.device, activation_fn=torch.nn.Identity()
        )

    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.predict(
                [(query, d) for d in docs], batch_size=self.batch_size, show_progress_bar=False
            ),
            dtype=float,
        )

    def revision(self) -> dict[str, str]:
        return {self.model_id: str(self.model.model.config._commit_hash)}


class RerankCache:
    """Reranker scores stored in Postgres by (model, max_length, query hash, document hash)."""

    def __init__(self, conn: psycopg.Connection, make_reranker, label: str):
        self.conn = conn
        self.label = label
        self.make_reranker = make_reranker
        self._reranker: Reranker | None = None
        self.pairs_scored = 0
        self.pairs_cached = 0
        self.seconds = 0.0

    def scores(self, query: str, docs: Sequence[str], model_id: str, max_length: int):
        q = sha256(query)
        keys = [sha256(d) for d in docs]
        rows = self.conn.execute(
            "SELECT text_sha256, score FROM rerank_scores WHERE model_id = %s AND max_length = %s"
            " AND query_sha256 = %s AND text_sha256 = ANY(%s)",
            (model_id, max_length, q, list(set(keys))),
        ).fetchall()
        known = dict(rows)
        todo = sorted({k: d for k, d in zip(keys, docs, strict=True) if k not in known}.items())
        if todo:
            if self._reranker is None:
                self._reranker = self.make_reranker()
            r = self._reranker
            if (r.model_id, r.max_length) != (model_id, max_length):
                raise ValueError("reranker settings differ from the requested cache key")
            t0 = time.perf_counter()
            new = r.score(query, [d for _, d in todo])
            took = time.perf_counter() - t0
            self.seconds += took
            with self.conn.transaction(), self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO rerank_scores"
                    " (model_id, max_length, query_sha256, text_sha256, score)"
                    " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    [
                        (model_id, max_length, q, k, float(s))
                        for (k, _), s in zip(todo, new, strict=True)
                    ],
                )
            log_compute(self.conn, "rerank", model_id, self.label, r.device, len(todo), took)
            known.update({k: float(s) for (k, _), s in zip(todo, new, strict=True)})
            self.pairs_scored += len(todo)
        self.pairs_cached += len(keys) - len(todo)
        return np.array([known[k] for k in keys], dtype=float)


def rerank_scores(base_scores, rerank_top: np.ndarray, top_idx: np.ndarray) -> np.ndarray:
    """One score array whose order is: reranked top block by cross-encoder score, then the rest
    in base order.

    `top_idx` are the indices of the top `depth` records by base score; `rerank_top` their
    cross-encoder scores. Block scores are shifted above every base score (an order-preserving
    affine shift), so `rank_by_score` on the result gives the two-tier order exactly.
    """
    base = np.asarray(base_scores, dtype=float)
    out = base.copy()
    if len(top_idx):
        ce = np.asarray(rerank_top, dtype=float)
        out[top_idx] = ce - ce.min() + base.max() + 1.0
    return out


def top_indices(scores, depth: int) -> np.ndarray:
    """Indices of the `depth` highest scores, best first. Ties keep input order (stable sort)."""
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}")
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:depth]
