"""Pass 3: embedding similarity on title + abstract, neighbors from an HNSW index in pgvector.

Each record is embedded once with bge-small-en-v1.5 (unit-length vectors, so cosine = dot).
For every record the index returns its k nearest neighbors; a pair is kept if its cosine
similarity is at least the floor. HNSW is approximate: it can miss a true neighbor, so the eval
compares its neighbors with exact (brute-force) ones and reports the loss (D7).
"""

import hashlib
import logging
from collections.abc import Callable

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from evidence.dedup.records import DedupRecord, Pair, pair

log = logging.getLogger(__name__)

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384

Embedder = Callable[[list[str]], np.ndarray]


def embed_text(record: DedupRecord) -> str:
    return f"{record.title} {record.abstract}" if record.abstract else record.title


def text_hash(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\0{text}".encode()).hexdigest()


def sentence_transformer(model_name: str = MODEL, batch_size: int = 64) -> Embedder:
    """bge-small via sentence-transformers. Imported lazily: torch takes seconds to load."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 500,
        )

    return encode


def sync_embeddings(
    conn: psycopg.Connection,
    records: list[DedupRecord],
    make_embedder: Callable[[], Embedder],
    model: str = MODEL,
) -> dict:
    """Embed records whose text or model changed since the last run; skip the rest.

    `make_embedder` is called only if something needs embedding, so an idempotent rerun never
    loads the model.
    """
    register_vector(conn)
    existing = dict(conn.execute("SELECT record_id, text_hash FROM corpus_embeddings"))
    todo = []
    for r in records:
        h = text_hash(model, embed_text(r))
        if existing.get(r.id) != h:
            todo.append((r, h))
    if todo:
        vectors = np.asarray(make_embedder()([embed_text(r) for r, _ in todo]), dtype=np.float32)
        if vectors.shape != (len(todo), DIM):
            raise ValueError(f"embedder returned shape {vectors.shape}, expected (n, {DIM})")
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO corpus_embeddings (record_id, model, text_hash, embedding)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT (record_id) DO UPDATE SET"
                " model = EXCLUDED.model, text_hash = EXCLUDED.text_hash,"
                " embedding = EXCLUDED.embedding",
                [(r.id, model, h, v) for (r, h), v in zip(todo, vectors, strict=True)],
            )
    return {"embedded": len(todo), "unchanged": len(records) - len(todo)}


def neighbor_pairs(
    conn: psycopg.Connection, k: int, floor: float, ef_search: int = 100
) -> dict[Pair, float]:
    """Pairs among each record's k approximate nearest neighbors with cosine >= floor."""
    register_vector(conn)
    with conn.transaction():
        # SET LOCAL lasts for this transaction only. Default ef_search is 40; a larger list of
        # candidates per query costs time and recovers neighbors the default would miss.
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        rows = conn.execute(
            """
            SELECT a.record_id, n.record_id, 1 - (a.embedding <=> n.embedding) AS sim
            FROM corpus_embeddings a
            CROSS JOIN LATERAL (
                SELECT b.record_id, b.embedding
                FROM corpus_embeddings b
                WHERE b.record_id <> a.record_id
                ORDER BY b.embedding <=> a.embedding
                LIMIT %s
            ) n
            """,
            (k,),
        ).fetchall()
    out: dict[Pair, float] = {}
    for a, b, sim in rows:
        if sim >= floor:
            out[pair(a, b)] = round(float(sim), 6)
    return out


def load_vectors(conn: psycopg.Connection) -> tuple[list[int], np.ndarray]:
    register_vector(conn)
    rows = conn.execute("SELECT record_id, embedding FROM corpus_embeddings ORDER BY 1").fetchall()
    ids = [r[0] for r in rows]
    matrix = np.vstack([_as_array(r[1]) for r in rows]) if rows else None
    return ids, matrix


def _as_array(value) -> np.ndarray:
    # pgvector >= 0.4 returns a Vector object; older versions returned a numpy array.
    return np.asarray(value.to_numpy() if hasattr(value, "to_numpy") else value, dtype=np.float32)


def exact_neighbor_pairs(
    ids: list[int], matrix: np.ndarray, k: int, floor: float, chunk: int = 1000
) -> dict[Pair, float]:
    """Brute-force version of neighbor_pairs, for measuring what HNSW misses.

    Rows are scored in chunks: the full 10K x 10K similarity matrix would be 400 MB.
    """
    n = len(ids)
    kk = min(k, n - 1)
    out: dict[Pair, float] = {}
    for start in range(0, n, chunk):
        sims = matrix[start : start + chunk] @ matrix.T
        for i in range(sims.shape[0]):
            sims[i, start + i] = -np.inf  # not its own neighbor
        top = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]
        for i, row in enumerate(top):
            for j in row:
                if sims[i, j] >= floor:
                    out[pair(ids[start + i], ids[j])] = round(float(sims[i, j]), 6)
    return out
