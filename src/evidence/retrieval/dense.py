"""Dense retrieval: bge-small-en-v1.5 and the MedCPT query/article pair, embeddings in pgvector.

Storage key (D23): (model_id, sha256 of the exact text the model embedded). D21 keeps one
abstract per (review, work), and some works' abstracts differ between reviews, so keying by
openalex_id alone would show a review an embedding of another review's text. Hashing the input
also embeds identical text once, however many reviews share it.

Input formats, from the model cards (read 2026-12-02):
- bge-small-en-v1.5: documents as "title\\nabstract"; queries prefixed with
  "Represent this sentence for searching relevant passages: "; 512 tokens; normalized vectors,
  so cosine = dot. License MIT.
- MedCPT: the article encoder takes a [title, abstract] pair (512 tokens), the query encoder a
  string (the card uses max_length 64); the [CLS] vector of the last layer is the embedding, and
  the two are trained for dot-product scoring, so vectors are stored unnormalized and scored by
  dot product. License: US-government public domain, no restrictions.
Fragile: a query longer than the encoder's limit is cut silently. A research question plus
criteria runs to hundreds of tokens, so with MedCPT at 64 the criteria barely enter the query;
the MedCPT query length is a parameter (`encode_queries(..., max_length=)`) for that reason,
and 64 and 512 are both compared on train.

Scoring within a pool is exact: every pool vector against the query (D7), no ANN index.
"""

import logging
import time
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from evidence.retrieval.compute_log import log_compute
from evidence.retrieval.queries import record_text, sha256
from evidence.schemas import Record

log = logging.getLogger(__name__)

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
MEDCPT_ID = "ncbi/MedCPT"


def hf_revision(repo_id: str) -> str:
    """Commit hash of the locally cached snapshot of a Hugging Face model.

    Read from the cache path (.../snapshots/<sha>/config.json); transformers 5 dropped
    `config._commit_hash`. Returns "unknown" if the model is not in the standard cache.
    """
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, "config.json")
    if not isinstance(path, str) or "/snapshots/" not in path:
        return "unknown"
    return path.split("/snapshots/")[1].split("/")[0]


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Encoder(Protocol):
    model_id: str
    device: str
    dim: int
    similarity: str  # "cosine" (vectors normalized) or "dot"

    def doc_input(self, record: Record) -> str: ...
    def encode_docs(self, records: Sequence[Record]) -> np.ndarray: ...
    def encode_queries(
        self, queries: Sequence[str], max_length: int | None = None
    ) -> np.ndarray: ...
    def revision(self) -> dict[str, str]: ...


class Bge:
    model_id = BGE_MODEL
    dim = 384
    similarity = "cosine"

    def __init__(self, device: str | None = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.device = device or pick_device()
        self.batch_size = batch_size
        self.model = SentenceTransformer(BGE_MODEL, device=self.device)

    def doc_input(self, record: Record) -> str:
        return record_text(record)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def encode_docs(self, records: Sequence[Record]) -> np.ndarray:
        return self._encode([self.doc_input(r) for r in records])

    def encode_queries(self, queries: Sequence[str], max_length: int | None = None) -> np.ndarray:
        if max_length not in (None, self.model.max_seq_length):
            raise ValueError("bge query length is fixed at the model's 512 tokens")
        return self._encode([BGE_QUERY_PREFIX + q for q in queries])

    def revision(self) -> dict[str, str]:
        return {BGE_MODEL: hf_revision(BGE_MODEL)}


class MedCPT:
    model_id = MEDCPT_ID
    dim = 768
    similarity = "dot"

    def __init__(self, device: str | None = None, batch_size: int = 32, query_max_length: int = 64):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or pick_device()
        self.batch_size = batch_size
        self.query_max_length = query_max_length
        self.q_tok = AutoTokenizer.from_pretrained(MEDCPT_QUERY_MODEL)
        self.q_model = AutoModel.from_pretrained(MEDCPT_QUERY_MODEL).to(self.device).eval()
        self._a_tok = None
        self._a_model = None

    def _article(self):
        # Loaded on first use: an eval rerun with every article embedding stored needs only the
        # query encoder.
        if self._a_model is None:
            from transformers import AutoModel, AutoTokenizer

            self._a_tok = AutoTokenizer.from_pretrained(MEDCPT_ARTICLE_MODEL)
            self._a_model = AutoModel.from_pretrained(MEDCPT_ARTICLE_MODEL)
            self._a_model = self._a_model.to(self.device).eval()
        return self._a_tok, self._a_model

    def doc_input(self, record: Record) -> str:
        # The hash input must capture the pair, not a joined string: ("a b", "c") and ("a", "b c")
        # tokenize differently. A NUL byte never occurs in titles or abstracts.
        return f"{record.title}\0{record.abstract or ''}"

    def _cls(self, tok, model, inputs, max_length: int) -> np.ndarray:
        import torch

        out = []
        # Sort by length so each batch pads to similar lengths; restore order at the end.
        order = sorted(range(len(inputs)), key=lambda i: len(str(inputs[i])))
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                batch = [inputs[i] for i in order[start : start + self.batch_size]]
                enc = tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=max_length,
                ).to(self.device)
                out.append(model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy())
        vecs = np.concatenate(out) if out else np.empty((0, self.dim), np.float32)
        result = np.empty_like(vecs)
        result[order] = vecs
        return result.astype(np.float32)

    def encode_docs(self, records: Sequence[Record]) -> np.ndarray:
        tok, model = self._article()
        pairs = [[r.title, r.abstract or ""] for r in records]
        return self._cls(tok, model, pairs, max_length=512)

    def encode_queries(self, queries: Sequence[str], max_length: int | None = None) -> np.ndarray:
        n = max_length or self.query_max_length
        return self._cls(self.q_tok, self.q_model, list(queries), n)

    def revision(self) -> dict[str, str]:
        rev = {MEDCPT_QUERY_MODEL: hf_revision(MEDCPT_QUERY_MODEL)}
        if self._a_model is not None:
            rev[MEDCPT_ARTICLE_MODEL] = hf_revision(MEDCPT_ARTICLE_MODEL)
        return rev


def doc_keys(encoder: Encoder, records: Sequence[Record]) -> list[str]:
    return [sha256(encoder.doc_input(r)) for r in records]


def sync_embeddings(
    conn: psycopg.Connection,
    encoder: Encoder,
    records: Sequence[Record],
    label: str,
    chunk: int = 2048,
) -> dict:
    """Embed and store every record whose (model, text) pair is not stored yet.

    Idempotent and resumable: each chunk commits on its own, so an interrupted run keeps what it
    finished and the next run embeds only the rest. Each chunk's runtime is logged under `label`
    (the split) in retrieval_compute_log. Returns counts and this call's throughput.
    """
    register_vector(conn)
    keys = doc_keys(encoder, records)
    unique: dict[str, Record] = {}
    for k, r in zip(keys, records, strict=True):
        unique.setdefault(k, r)
    stored = {
        row[0]
        for row in conn.execute(
            "SELECT text_sha256 FROM retrieval_embeddings"
            " WHERE model_id = %s AND text_sha256 = ANY(%s)",
            (encoder.model_id, list(unique)),
        )
    }
    todo = [(k, r) for k, r in unique.items() if k not in stored]
    t0 = time.perf_counter()
    for start in range(0, len(todo), chunk):
        part = todo[start : start + chunk]
        tc = time.perf_counter()
        vecs = encoder.encode_docs([r for _, r in part])
        chunk_seconds = time.perf_counter() - tc
        if vecs.shape != (len(part), encoder.dim):
            raise ValueError(
                f"{encoder.model_id} returned {vecs.shape}, expected (n, {encoder.dim})"
            )
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO retrieval_embeddings (model_id, text_sha256, dim, embedding)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [
                    (encoder.model_id, k, encoder.dim, v)
                    for (k, _), v in zip(part, vecs, strict=True)
                ],
            )
        log_compute(
            conn, "embed", encoder.model_id, label, encoder.device, len(part), chunk_seconds
        )
        done = start + len(part)
        rate = done / (time.perf_counter() - t0)
        log.info("%s: embedded %d/%d (%.1f texts/s)", encoder.model_id, done, len(todo), rate)
    seconds = time.perf_counter() - t0
    return {
        "texts_in_pools": len(records),
        "unique_texts": len(unique),
        "already_stored": len(stored),
        "embedded_now": len(todo),
        "seconds": round(seconds, 1),
        "texts_per_second": round(len(todo) / seconds, 1) if todo else None,
    }


def load_doc_matrix(
    conn: psycopg.Connection, encoder: Encoder, records: Sequence[Record]
) -> np.ndarray:
    """Stored embeddings for `records`, in their order. Raises if any is missing."""
    register_vector(conn)
    keys = doc_keys(encoder, records)
    rows = conn.execute(
        "SELECT text_sha256, embedding FROM retrieval_embeddings"
        " WHERE model_id = %s AND text_sha256 = ANY(%s)",
        (encoder.model_id, list(set(keys))),
    ).fetchall()
    by_key = {k: np.asarray(v.to_numpy(), dtype=np.float32) for k, v in rows}
    if missing := [k for k in keys if k not in by_key]:
        raise LookupError(f"{len(missing)} embeddings missing for {encoder.model_id}; sync first")
    return np.vstack([by_key[k] for k in keys])


def dense_scores(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Exact inner product of the query with every document. For bge both sides are unit
    length, so this is cosine similarity; for MedCPT it is the dot product it was trained on."""
    return (doc_matrix @ np.asarray(query_vec, dtype=np.float32)).astype(float)
