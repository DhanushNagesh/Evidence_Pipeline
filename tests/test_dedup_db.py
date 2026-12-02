"""Load + dedup against a real Postgres (skips without one): idempotency and the HNSW pass."""

import hashlib

import numpy as np
import pytest

from evidence.db import connect, migrate, migration_files
from evidence.dedup import pipeline
from evidence.dedup.embed import DIM, exact_neighbor_pairs, load_vectors, neighbor_pairs
from evidence.normalize.load import load_records
from evidence.normalize.records import CorpusRecord, title_key

CONFIG = pipeline.DedupConfig.model_validate(
    {
        "fuzzy": {"floor": 0.7, "threshold": 0.9},
        "embed": {"model": "fake", "k": 3, "floor": 0.5, "ef_search": 40, "threshold": 0.95},
    }
)


def bag_of_words(texts):
    """Deterministic stand-in for bge-small: hashed word counts, unit length."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in title_key(text).split():
            out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class CountingFactory:
    def __init__(self):
        self.calls = 0
        self.texts = 0

    def __call__(self):
        self.calls += 1

        def encode(texts):
            self.texts += len(texts)
            return bag_of_words(texts)

        return encode


def r(source_id, title, **kw):
    source = source_id.split(":")[0]
    return CorpusRecord(source=source, source_id=source_id, title=title, raw_file="f", **kw)


SLEEVE = "Robotic versus laparoscopic sleeve gastrectomy: a cohort study."
RECORDS = [
    r(
        "pubmed:1",
        SLEEVE,
        pmid="1",
        doi="10.1/sleeve",
        first_author="Lee",
        year=2024,
        abstract="We compared robotic and laparoscopic sleeve gastrectomy in 400 patients.",
    ),
    r(
        "europepmc:MED:1",
        SLEEVE,
        pmid="1",
        doi="10.1/sleeve",
        first_author="Lee",
        year=2024,
        abstract="We compared robotic and laparoscopic sleeve gastrectomy in 400 patients.",
    ),
    r(
        "europepmc:PPR:PPR9",
        "Robotic vs laparoscopic sleeve gastrectomy: cohort study",
        doi="10.1101/2023.1",
        first_author="Lee",
        year=2023,
        abstract="We compared robotic and laparoscopic sleeve gastrectomy in 400 patients.",
    ),
    r(
        "pubmed:2",
        "Single-port robotic cholecystectomy outcomes.",
        pmid="2",
        year=2024,
        first_author="Kim",
    ),
    r(
        "pubmed:3",
        "Erratum: Single-port robotic cholecystectomy outcomes.",
        pmid="3",
        year=2024,
        pub_types=["Published Erratum"],
        links=[("ErratumFor", "2")],
    ),
    r(
        "pubmed:4",
        "Costs of robotic hernia repair in rural hospitals.",
        pmid="4",
        year=2024,
        first_author="Diaz",
    ),
]


def _snapshot(conn):
    return {
        t: conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall()
        for t in ("corpus_records", "dedup_pairs", "dedup_clusters")
    } | {"emb": conn.execute("SELECT record_id, text_hash FROM corpus_embeddings").fetchall()}


@pytest.fixture
def db(fresh_database):
    applied = migrate(fresh_database)
    assert "301_corpus_dedup.sql" in applied
    assert applied == [p.name for p in migration_files()]
    with connect(fresh_database) as conn:
        yield conn


def test_load_then_dedup_rerun_changes_nothing(db):
    first_load = load_records(db, RECORDS)
    assert first_load.as_dict() == {"inserted": 6, "updated": 0, "deleted": 0, "unchanged": 0}
    factory = CountingFactory()
    first = pipeline.run(db, CONFIG, factory)
    assert first["changes"] > 0 and factory.calls == 1 and factory.texts == 6
    before = _snapshot(db)

    again_load = load_records(db, RECORDS)
    assert again_load.changes == 0 and again_load.unchanged == 6
    again = pipeline.run(db, CONFIG, factory)
    assert again["changes"] == 0
    assert factory.calls == 1  # the embedding model was not even loaded
    for step in ("exact_doi", "exact_pmid", "fuzzy", "embed", "clusters"):
        assert again[step]["inserted"] == again[step]["updated"] == again[step]["deleted"] == 0
    assert _snapshot(db) == before


def test_clusters_and_canonical_on_known_records(db):
    load_records(db, RECORDS)
    pipeline.run(db, CONFIG, CountingFactory())
    rows = db.execute(
        "SELECT r.source_id, c.cluster_id, c.is_canonical, k.source_id"
        " FROM dedup_clusters c JOIN corpus_records r ON r.id = c.record_id"
        " JOIN corpus_records k ON k.id = c.cluster_id ORDER BY r.source_id"
    ).fetchall()
    canon = {sid: k for sid, _, _, k in rows}
    # PubMed copy, Europe PMC copy, and the preprint merge; the PubMed record is canonical.
    assert canon["pubmed:1"] == canon["europepmc:MED:1"] == "pubmed:1"
    assert canon["europepmc:PPR:PPR9"] == "pubmed:1"
    # The erratum stays apart from its article at these thresholds.
    assert canon["pubmed:3"] == "pubmed:3" and canon["pubmed:2"] == "pubmed:2"


def test_changed_record_is_updated_and_reembedded_alone(db):
    load_records(db, RECORDS)
    factory = CountingFactory()
    pipeline.run(db, CONFIG, factory)
    edited = [*RECORDS[:5], r("pubmed:4", "Costs of robotic hernia repair.", pmid="4", year=2024)]
    assert load_records(db, edited).as_dict() == {
        "inserted": 0,
        "updated": 1,
        "deleted": 0,
        "unchanged": 5,
    }
    report = pipeline.run(db, CONFIG, factory)
    assert report["embeddings"] == {"embedded": 1, "unchanged": 5}
    assert load_records(db, RECORDS[:5]).deleted == 1


def test_hnsw_neighbors_match_exact_on_a_small_set(db):
    load_records(db, RECORDS)
    pipeline.run(db, CONFIG, CountingFactory())
    ids, matrix = load_vectors(db)
    approx = neighbor_pairs(db, k=3, floor=0.0, ef_search=40)
    exact = exact_neighbor_pairs(ids, matrix, k=3, floor=0.0)
    assert set(approx) == set(exact)
    for p in approx:
        assert approx[p] == pytest.approx(exact[p], abs=1e-5)
