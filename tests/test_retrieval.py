import math

import numpy as np
import pytest

from eval import retrieval as ev
from evidence.config import PROJECT_ROOT
from evidence.db import connect, migrate
from evidence.retrieval import dense, fusion, rerank
from evidence.retrieval.bm25 import PoolBM25, tokenize
from evidence.retrieval.queries import VARIANTS, build_query, record_text
from evidence.schemas import Record, Review


def _review(**kw) -> Review:
    base = dict(
        key="X_2020",
        title="Robots in surgery",
        research_question="Do robots reduce complications?",
        eligibility_criteria_text="Include RCTs.",
        split="train",
        domain="Health Sciences",
    )
    return Review(**(base | kw))


def test_query_variants():
    r = _review()
    assert [build_query(r, v) for v in VARIANTS] == [
        "Do robots reduce complications?",
        "Robots in surgery",
        "Do robots reduce complications?\n\nInclude RCTs.",
        "Robots in surgery\n\nInclude RCTs.",
    ]
    with pytest.raises(ValueError, match="no research question"):
        build_query(_review(research_question=None), "research_question")


def test_metric_wiring_on_a_ten_record_pool():
    # Includes at indices 3 and 7; scores put them at ranks 2 and 5.
    labels = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    scores = np.array([9, 8, 7, 8.5, 1, 2, 3, 6, 0, -1], dtype=float)
    r = ev.evaluate(scores, labels)
    assert (r["n"], r["n_included"]) == (10, 2)
    assert r["recall@50"] == r["recall@100"] == r["recall@500"] == 1.0  # k > pool
    assert r["reads_to_95"] == 5  # ceil(0.95 * 2) = 2 includes; the 2nd is at rank 5
    assert r["wss@95"] == pytest.approx((10 - 5) / 10 - 0.05)
    ideal = 1 + 1 / math.log2(3)
    assert r["ndcg@100"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(6)) / ideal)

    per = {"a": r, "b": ev.evaluate(-scores, labels)}
    agg = ev.aggregate(per, {"a": "Health Sciences", "b": "Physical Sciences"})
    assert agg["macro"]["n_reviews"] == 2
    assert agg["macro"]["wss@95"] == pytest.approx(round((r["wss@95"] + per["b"]["wss@95"]) / 2, 4))
    assert agg["by_domain"]["Physical Sciences"]["wss@95"] == round(per["b"]["wss@95"], 4)


def test_rrf_hand_example():
    # BM25 ranks docs (0, 2, 1); dense ranks them (1, 2, 0).
    bm25 = [3.0, 1.0, 2.0]
    dense_ = [0.1, 0.9, 0.5]
    fused = fusion.rrf([bm25, dense_], k=60)
    assert fused[0] == pytest.approx(1 / 61 + 1 / 63)  # ranks 1 and 3
    assert fused[1] == pytest.approx(1 / 63 + 1 / 61)  # ranks 3 and 1
    assert fused[2] == pytest.approx(1 / 62 + 1 / 62)  # rank 2 twice
    # Two middling ranks lose, narrowly, to one first place and one last place.
    assert fused[0] == fused[1] > fused[2]


def test_tied_scores_share_their_average_rank():
    assert fusion.ranks([5, 5, 1, 7]).tolist() == [2.5, 2.5, 4.0, 1.0]


def test_bm25_idf_is_zero_for_a_term_in_exactly_half_the_pool():
    """rank_bm25 quirk: ln((N - n + 0.5) / (n + 0.5)) is 0 at n = N/2, while a term in more
    than half gets the positive epsilon floor. Real pools (median ~700 records) rarely hit it."""
    index = PoolBM25(["robot a", "robot b", "cat", "dog"])
    assert index.index.idf["robot"] == 0.0
    assert index.scores("robot").tolist() == [0.0, 0.0, 0.0, 0.0]


def test_bm25_tokenizer_and_explain():
    assert tokenize("COVID-19 and the Type 2 β-blocker, a_b") == [
        "covid",
        "19",
        "type",
        "2",
        "blocker",
    ]
    docs = ["robot surgery outcomes", "robot vacuum", "laparoscopic surgery", "diet", "sleep"]
    index = PoolBM25(docs)
    s = index.scores("robot surgery")
    assert s[0] > max(s[1], s[2]) > 0 and s[3] == 0
    parts = index.explain("robot surgery", 0)
    assert [p["term"] for p in parts] == ["robot", "surgery"]
    assert sum(p["contribution"] for p in parts) == pytest.approx(s[0])


def test_rerank_keeps_the_tail_in_base_order():
    base = np.array([0.9, 0.1, 0.8, 0.7, 0.2])
    top = rerank.top_indices(base, 3)
    assert top.tolist() == [0, 2, 3]
    out = rerank.rerank_scores(base, np.array([-2.0, 5.0, 1.0]), top)
    assert np.argsort(-out).tolist() == [2, 3, 0, 4, 1]


def test_test_split_without_final_is_refused():
    with pytest.raises(SystemExit):
        ev.main(["--split", "test"])


def test_final_refuses_without_a_committed_frozen_config(monkeypatch):
    def sealed(*a, **k):
        raise AssertionError("test data was read before the frozen-config check")

    monkeypatch.setattr(ev, "load_reviews", sealed)
    monkeypatch.setattr(ev, "load_pool", sealed)
    missing = PROJECT_ROOT / "configs" / "frozen" / "no_such_config.yaml"
    monkeypatch.setattr(ev, "FROZEN_PATH", missing)
    with pytest.raises(ev.FrozenConfigError, match="does not exist"):
        ev.main(["--split", "test", "--final"])

    untracked = PROJECT_ROOT / "configs" / "frozen" / "untracked_test_config.yaml"
    untracked.parent.mkdir(parents=True, exist_ok=True)
    untracked.write_text("final: bm25\n")
    try:
        monkeypatch.setattr(ev, "FROZEN_PATH", untracked)
        with pytest.raises(ev.FrozenConfigError, match="not committed"):
            ev.main(["--split", "test", "--final"])
    finally:
        untracked.unlink()


class FakeEncoder:
    """Deterministic 4-d 'embedding' from text length, so tests need no model download."""

    model_id = "fake/encoder"
    dim = 4
    similarity = "dot"
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def doc_input(self, record: Record) -> str:
        return record_text(record)

    def encode_docs(self, records):
        self.calls += len(records)
        return np.array([[len(self.doc_input(r)), 1, 0, 0] for r in records], dtype=np.float32)

    def encode_queries(self, queries, max_length=None):
        return np.array([[1, 0, 0, 0] for _ in queries], dtype=np.float32)


def test_embeddings_follow_the_text_not_the_work(fresh_database):
    """D21/D23: one work whose abstract differs between two reviews gets two embeddings."""
    migrate(fresh_database)
    a = Record(openalex_id="W1", title="T", abstract="short", source="synergy")
    b = Record(openalex_id="W1", title="T", abstract="a longer abstract", source="synergy")
    c = Record(openalex_id="W2", title="T", abstract="short", source="synergy")  # same text as a
    enc = FakeEncoder()
    with connect(fresh_database) as conn:
        first = dense.sync_embeddings(conn, enc, [a, b, c], label="train")
        assert (first["unique_texts"], first["embedded_now"]) == (2, 2)
        again = dense.sync_embeddings(conn, enc, [a, b, c], label="train")
        assert (again["already_stored"], again["embedded_now"]) == (2, 0)
        assert enc.calls == 2
        m = dense.load_doc_matrix(conn, enc, [a, b, c])
        assert m[:, 0].tolist() == [len("T\nshort"), len("T\na longer abstract"), len("T\nshort")]
        logged = conn.execute("SELECT sum(n_items) FROM retrieval_compute_log").fetchone()[0]
        assert logged == 2
