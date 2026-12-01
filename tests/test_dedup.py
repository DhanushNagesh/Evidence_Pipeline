import numpy as np
import pytest

from evidence.dedup.cluster import UnionFind, canonical_key, cluster
from evidence.dedup.embed import exact_neighbor_pairs
from evidence.dedup.exact import exact_pairs
from evidence.dedup.fuzzy import blocked_together, blocking_keys, compatible, fuzzy_pairs
from evidence.dedup.records import DedupRecord, pair


def rec(id, title="A title", source="pubmed", **kw):
    return DedupRecord(id=id, source=source, source_id=f"{source}:{id}", title=title, **kw)


# Union-find


def test_union_find_is_transitive():
    uf = UnionFind(range(1, 7))
    uf.union(1, 2)
    uf.union(2, 3)  # 1~2, 2~3 => 1~3 without ever comparing 1 and 3
    uf.union(5, 6)
    assert uf.find(1) == uf.find(3)
    assert uf.find(1) != uf.find(4)
    assert sorted(uf.groups()) == [[1, 2, 3], [4], [5, 6]]


def test_union_find_chain_order_does_not_matter():
    pairs = [(1, 2), (3, 4), (2, 3), (5, 4)]
    for order in (pairs, pairs[::-1], [pairs[2], pairs[0], pairs[3], pairs[1]]):
        uf = UnionFind()
        for a, b in order:
            uf.union(a, b)
        assert uf.groups() == [[1, 2, 3, 4, 5]]


def test_union_returns_false_when_already_joined():
    uf = UnionFind()
    assert uf.union(1, 2) is True
    assert uf.union(2, 1) is False


def test_pair_orders_ids_and_rejects_self():
    assert pair(9, 3) == (3, 9)
    with pytest.raises(ValueError):
        pair(4, 4)


# Canonical rule


def test_canonical_prefers_pmid_then_longer_abstract_then_pubmed():
    epmc_long = rec(1, source="europepmc", pmid="10", abstract="x" * 900)
    pubmed_short = rec(2, pmid="10", abstract="x" * 500)
    preprint = rec(3, source="europepmc", abstract="x" * 2000)  # no PMID
    result = cluster([epmc_long, pubmed_short, preprint], [(1, 2), (2, 3)])
    assert result == {1: (1, True), 2: (1, False), 3: (1, False)}

    same_abstract = [rec(5, source="europepmc", pmid="7"), rec(6, pmid="7")]
    assert min(same_abstract, key=canonical_key).id == 6  # PubMed wins the tie


def test_cluster_gives_singletons_their_own_cluster():
    result = cluster([rec(1), rec(2), rec(3)], [(1, 2)])
    assert result[3] == (3, True)
    assert result[1][0] == result[2][0]


# Exact pass


def test_exact_pairs_on_doi_and_pmid():
    records = [
        rec(1, doi="10.1/a", pmid="100"),
        rec(2, source="europepmc", doi="10.1/a", pmid="100"),
        rec(3, doi="10.1/a"),
        rec(4, doi=None, pmid=None),
        rec(5, doi="10.1/b", pmid="100"),
    ]
    assert exact_pairs(records, "doi") == {(1, 2): 1.0, (1, 3): 1.0, (2, 3): 1.0}
    assert set(exact_pairs(records, "pmid")) == {(1, 2), (1, 5), (2, 5)}
    with pytest.raises(ValueError):
        exact_pairs(records, "title")


# Fuzzy pass


def test_blocking_keys_use_first_three_title_tokens_and_surname():
    r = rec(1, title="Robot-assisted radical prostatectomy: outcomes.", first_author="O'Brien")
    assert blocking_keys(r) == ["t:robot assisted radical", "s:obrien"]
    assert blocking_keys(rec(2, title="Robotics")) == ["t:robotics"]


def test_compatible_needs_year_within_one_and_matching_surnames():
    a = rec(1, year=2023, first_author="Smith")
    assert compatible(a, rec(2, year=2024, first_author="SMITH"))
    assert not compatible(a, rec(3, year=2025, first_author="Smith"))
    assert not compatible(a, rec(4, year=2023, first_author="Jones"))
    assert compatible(a, rec(5, year=None, first_author=None))  # missing never blocks


def test_fuzzy_pairs_score_and_floor():
    title = "Robotic versus laparoscopic sleeve gastrectomy: a cohort study"
    records = [
        rec(1, title=title, year=2023, first_author="Lee"),
        rec(
            2,
            title=title.replace("versus", "vs.") + ".",
            year=2024,
            first_author="Lee",
            source="europepmc",
        ),
        rec(3, title="Robotic versus open hernia repair", year=2023, first_author="Lee"),
        rec(4, title=title, year=2020, first_author="Lee"),  # year too far
        rec(5, title=title, year=2023, first_author="Kim"),  # other first author
    ]
    pairs = fuzzy_pairs(records, floor=0.5)
    assert (1, 2) in pairs and 0.9 < pairs[(1, 2)] < 1.0
    assert (1, 4) not in pairs and (1, 5) not in pairs
    assert pairs[(1, 3)] < pairs[(1, 2)]
    assert (1, 3) not in fuzzy_pairs(records, floor=0.8)


def test_surname_block_catches_a_retitled_version():
    a = rec(1, title="Outcomes of robotic hernia repair", year=2023, first_author="Nguyen")
    b = rec(2, title="Robotic hernia repair outcomes", year=2023, first_author="Nguyen")
    assert blocking_keys(a)[0] != blocking_keys(b)[0]
    assert blocked_together(a, b)
    assert (1, 2) in fuzzy_pairs([a, b], floor=0.0)


# Exact neighbors (the HNSW reference)


def test_exact_neighbor_pairs_matches_brute_force():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(30, 8)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    ids = list(range(100, 130))
    got = exact_neighbor_pairs(ids, m, k=3, floor=-1.0, chunk=7)
    sims = m @ m.T
    want = set()
    for i in range(30):
        order = [j for j in np.argsort(-sims[i]) if j != i][:3]
        want |= {pair(ids[i], ids[j]) for j in order}
    assert set(got) == want
    assert all(v >= 0.5 for v in exact_neighbor_pairs(ids, m, k=3, floor=0.5).values())


def test_ann_misses_separates_ties_from_real_misses():
    from evidence.dedup.embed import ann_misses

    exact = {1: [(2, 0.99), (3, 0.95), (4, 0.90)]}
    # Returned 2 and 5; 5 ties with 4 at 0.90 (fine), but 3 at 0.95 was really missed.
    approx = {1: [(2, 0.99), (5, 0.90)]}
    assert ann_misses(exact, approx, floor=0.85) == {
        "exact_slots": 3,
        "missed_strict": 1,
        "missed_tie": 1,
    }
    assert ann_misses(exact, approx, floor=0.92)["exact_slots"] == 2


def test_doi_conflict_vetoes_different_articles_but_not_preprints():
    from evidence.dedup.cluster import doi_conflict

    s3_left = rec(1, doi="10.1510/mmcts.2025.064")
    s3_right = rec(2, doi="10.1510/mmcts.2025.063")
    assert doi_conflict(s3_left, s3_right)
    assert not doi_conflict(s3_left, rec(3, doi="10.1510/mmcts.2025.064"))  # same DOI
    assert not doi_conflict(s3_left, rec(4, doi=None))  # nothing to compare
    preprint = rec(5, source="europepmc", doi="10.1101/2025.01.01.25300000")
    preprint.source_id = "europepmc:PPR:PPR1"
    assert not doi_conflict(s3_left, preprint)
    assert not doi_conflict(s3_left, rec(6, doi="10.21203/rs.3.rs-1/v1"))  # Research Square
    assert not doi_conflict(s3_left, rec(7, doi="10.9/x", pub_types=["Preprint"]))
    snapshot = {"doi": "10.9/y", "source_id": "pubmed:8", "pub_types": []}
    assert doi_conflict(snapshot, {"doi": "10.9/z", "source_id": "pubmed:9", "pub_types": []})
