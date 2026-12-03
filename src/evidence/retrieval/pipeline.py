"""Score one review's pool with every retrieval method; the frozen configuration's schema.

`score_pool` is what the screening cascade calls for retrieval features (D3): it needs only the
review's question/criteria and the pool's text, never labels.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
import yaml
from pydantic import BaseModel, ConfigDict, Field

from evidence.config import PROJECT_ROOT
from evidence.retrieval import dense, fusion, rerank
from evidence.retrieval.bm25 import EPSILON, K1, B, PoolBM25
from evidence.retrieval.queries import Variant, build_query, record_text
from evidence.schemas import Record, Review

FROZEN_PATH = PROJECT_ROOT / "configs" / "frozen" / "retrieval.yaml"

Component = Literal["bm25", "bge", "medcpt"]
Method = Literal["bm25", "bge", "medcpt", "hybrid", "hybrid+rerank"]
METHODS: tuple[Method, ...] = ("bm25", "bge", "medcpt", "hybrid", "hybrid+rerank")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BM25Settings(_Strict):
    variant: Variant
    k1: float = K1
    b: float = B
    epsilon: float = EPSILON


class BgeSettings(_Strict):
    model: Literal["BAAI/bge-small-en-v1.5"] = dense.BGE_MODEL
    variant: Variant


class MedCPTSettings(_Strict):
    query_model: Literal["ncbi/MedCPT-Query-Encoder"] = dense.MEDCPT_QUERY_MODEL
    article_model: Literal["ncbi/MedCPT-Article-Encoder"] = dense.MEDCPT_ARTICLE_MODEL
    variant: Variant
    query_max_length: int = Field(ge=8, le=512)


class HybridSettings(_Strict):
    components: list[Component] = Field(min_length=2)
    rrf_k: int = fusion.RRF_K


class RerankSettings(_Strict):
    model: Literal["BAAI/bge-reranker-base"] = rerank.RERANK_MODEL
    variant: Variant
    depth: int = Field(default=rerank.RERANK_DEPTH, ge=1)
    max_length: int = rerank.RERANK_MAX_LENGTH


class RetrievalConfig(_Strict):
    """What configs/frozen/retrieval.yaml holds. `final` is the method headlined on test."""

    chosen_on: str
    selection_rule: str
    bm25: BM25Settings
    bge: BgeSettings
    medcpt: MedCPTSettings
    hybrid: HybridSettings
    rerank: RerankSettings
    final: Method


def load_config(path: Path = FROZEN_PATH) -> RetrievalConfig:
    with open(path, encoding="utf-8") as f:
        return RetrievalConfig.model_validate(yaml.safe_load(f))


class Models:
    """Encoders and reranker, each built on first use (torch models take seconds to load)."""

    def __init__(self, conn: psycopg.Connection, label: str, device: str | None = None):
        self.conn = conn
        self.label = label
        self.device = device
        self._bge: dense.Bge | None = None
        self._medcpt: dense.MedCPT | None = None
        self._rerank: dict[tuple[str, int], rerank.RerankCache] = {}

    @property
    def bge(self) -> dense.Bge:
        if self._bge is None:
            self._bge = dense.Bge(device=self.device)
        return self._bge

    @property
    def medcpt(self) -> dense.MedCPT:
        if self._medcpt is None:
            self._medcpt = dense.MedCPT(device=self.device)
        return self._medcpt

    def reranker(self, model_id: str, max_length: int) -> rerank.RerankCache:
        key = (model_id, max_length)
        if key not in self._rerank:
            self._rerank[key] = rerank.RerankCache(
                self.conn,
                lambda: rerank.Reranker(model_id, max_length, device=self.device),
                self.label,
            )
        return self._rerank[key]

    def revisions(self) -> dict[str, str]:
        """Cached snapshot hash of every retrieval model, loaded in this run or not: stored
        embeddings and rerank scores came from these snapshots."""
        models = (dense.BGE_MODEL, dense.MEDCPT_QUERY_MODEL, dense.MEDCPT_ARTICLE_MODEL)
        return {m: dense.hf_revision(m) for m in (*models, rerank.RERANK_MODEL)}


# A component run: (component, query variant, MedCPT query length or None).
Spec = tuple[Component, Variant, int | None]


def component_scores(
    review: Review, records: Sequence[Record], models: Models, specs: Sequence[Spec]
) -> dict[Spec, np.ndarray]:
    """Scores for each requested (component, variant) over the pool, in `records` order."""
    out: dict[Spec, np.ndarray] = {}
    wanted = {c for c, _, _ in specs}
    if "bm25" in wanted:
        index = PoolBM25([record_text(r) for r in records])
        for spec in specs:
            if spec[0] == "bm25":
                out[spec] = index.scores(build_query(review, spec[1]))
    for name in ("bge", "medcpt"):
        if name not in wanted:
            continue
        encoder = getattr(models, name)
        matrix = dense.load_doc_matrix(models.conn, encoder, records)
        mine = [s for s in specs if s[0] == name]
        for qlen in sorted({s[2] for s in mine}, key=lambda x: x or 0):
            group = [s for s in mine if s[2] == qlen]
            qvecs = encoder.encode_queries([build_query(review, s[1]) for s in group], qlen)
            for spec, qv in zip(group, qvecs, strict=True):
                out[spec] = dense.dense_scores(qv, matrix)
    return out


def rerank_pool(
    review: Review,
    records: Sequence[Record],
    base_scores: np.ndarray,
    models: Models,
    settings: RerankSettings,
) -> np.ndarray:
    """Rerank the top `depth` of `base_scores`; the rest keep their base order below them."""
    top = rerank.top_indices(base_scores, settings.depth)
    cache = models.reranker(settings.model, settings.max_length)
    ce = cache.scores(
        build_query(review, settings.variant),
        [record_text(records[i]) for i in top],
        settings.model,
        settings.max_length,
    )
    return rerank.rerank_scores(base_scores, ce, top)


def frozen_specs(cfg: RetrievalConfig) -> dict[Component, Spec]:
    return {
        "bm25": ("bm25", cfg.bm25.variant, None),
        "bge": ("bge", cfg.bge.variant, None),
        "medcpt": ("medcpt", cfg.medcpt.variant, cfg.medcpt.query_max_length),
    }


def score_pool(
    review: Review, records: Sequence[Record], models: Models, cfg: RetrievalConfig
) -> dict[Method, np.ndarray]:
    """Every method's scores for one pool under a fixed configuration. Higher = more relevant."""
    specs = frozen_specs(cfg)
    comp = component_scores(review, records, models, list(specs.values()))
    out: dict[Method, np.ndarray] = {c: comp[specs[c]] for c in ("bm25", "bge", "medcpt")}
    hybrid = fusion.rrf([out[c] for c in cfg.hybrid.components], k=cfg.hybrid.rrf_k)
    out["hybrid"] = hybrid
    out["hybrid+rerank"] = rerank_pool(review, records, hybrid, models, cfg.rerank)
    return out
