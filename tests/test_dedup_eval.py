import random

import pytest

from evidence.dedup import evaluate as ev
from evidence.dedup.label_cli import current_labels, label_loop, pair_id, render_pair
from evidence.dedup.records import DedupRecord
from evidence.dedup.sampling import (
    allocate,
    band,
    band_edges,
    hard_case_pools,
    sample_candidates,
    stratum,
)


def rec(id, source="pubmed", **kw):
    kw.setdefault("title", f"Title {id}")
    return DedupRecord(id=id, source=source, source_id=f"{source}:{id}", **kw)


# Silver-set metrics


def test_silver_positives_and_pairwise_pr():
    records = [
        rec(1, pmid="10"),
        rec(2, source="europepmc", pmid="10"),
        rec(3, pmid="20"),
        rec(4, source="europepmc", pmid="20"),
        rec(5, source="europepmc"),  # preprint, outside the silver domain
    ]
    positives = ev.silver_positives(records)
    domain = ev.silver_domain(records)
    assert positives == {(1, 2), (3, 4)}
    # (1,2) right, (1,3) wrong, (2,5) ignored because 5 has no PMID.
    out = ev.pr({(1, 2), (1, 3), (2, 5)}, positives, domain)
    assert out == {"predicted": 2, "tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5}
    assert ev.pr(set(), positives, domain)["precision"] is None


def test_sweep_and_threshold_selection():
    positives = {(1, 2), (3, 4)}
    domain = {1, 2, 3, 4}
    pairs = {(1, 2): 0.99, (3, 4): 0.90, (1, 3): 0.85}
    rows = ev.sweep(pairs, positives, domain, [0.8, 0.86, 0.95, 1.0])
    assert [(r["threshold"], r["precision"], r["recall"]) for r in rows] == [
        (0.8, 2 / 3, 1.0),
        (0.86, 1.0, 1.0),
        (0.95, 1.0, 0.5),
        (1.0, None, 0.0),
    ]
    assert ev.select_threshold(rows, 0.99) == 0.86
    assert ev.select_threshold(rows, 0.5) == 0.8
    # A dip at a high threshold stops the walk down even if lower ones recover.
    dip = [
        {"threshold": 0.9, "precision": 1.0},
        {"threshold": 0.95, "precision": 0.5},
        {"threshold": 1.0, "precision": 1.0},
    ]
    assert ev.select_threshold(dip, 0.9) == 1.0


def test_grid_is_inclusive_and_rounded():
    assert ev.grid(0.95) == [0.95, 0.96, 0.97, 0.98, 0.99, 1.0]


def test_cluster_pairs_is_the_transitive_closure():
    assignment = {1: (1, True), 2: (1, False), 3: (1, False), 4: (4, True)}
    assert ev.cluster_pairs(assignment) == {(1, 2), (1, 3), (2, 3)}


# Hand-label estimates


def lp(stratum, size, dup, **scores):
    return ev.LabeledPair("x", "candidates", stratum, size, scores, dup)


def test_weighted_precision_uses_stratum_weights():
    # Stratum A: 100 pairs, 2 labeled, both duplicates (weight 50 each).
    # Stratum B: 900 pairs, 3 labeled, 1 duplicate (weight 300 each).
    rows = [
        lp("A", 100, True, fuzzy=0.99),
        lp("A", 100, True, fuzzy=0.98),
        lp("B", 900, True, fuzzy=0.80),
        lp("B", 900, False, fuzzy=0.75),
        lp("B", 900, False, fuzzy=0.72),
    ]
    everything = ev.weighted_pr(rows, ev.predicate({"fuzzy": 0.7}))
    # (2*50 + 1*300) / (2*50 + 3*300) = 400 / 1000; unweighted would say 3/5.
    assert everything["precision"] == pytest.approx(0.4)
    assert everything["recall"] == pytest.approx(1.0)
    strict = ev.weighted_pr(rows, ev.predicate({"fuzzy": 0.9}))
    assert strict["precision"] == pytest.approx(1.0)
    assert strict["recall"] == pytest.approx(100 / 400)
    assert strict["est_pairs_flagged"] == 100.0
    ci = ev.posterior_interval(rows, ev.predicate({"fuzzy": 0.7}), draws=500)
    assert ci["precision"][0] <= 0.4 <= ci["precision"][1]


def test_posterior_interval_keeps_uncertainty_of_unanimous_strata():
    # A: fully labeled, both flagged duplicates. B: 20 of 10,000 labeled, all unflagged "n".
    rows = [lp("A", 2, True, fuzzy=0.99)] * 2 + [lp("B", 10_000, False, fuzzy=0.75)] * 20
    accepts = ev.predicate({"fuzzy": 0.9})
    assert ev.weighted_pr(rows, accepts)["recall"] == 1.0
    ci = ev.posterior_interval(rows, accepts)
    # Nothing unlabeled is flagged, so precision is known exactly.
    assert ci["precision"] == [1.0, 1.0]
    # 0 of 20 cannot rule out duplicates among B's 9,980 unlabeled pairs, so recall is uncertain,
    # but the interval still reaches the point estimate (modified Jeffreys).
    assert ci["recall"][0] < 0.1 and ci["recall"][1] == 1.0


def test_posterior_interval_of_a_census_is_the_point_estimate():
    rows = [
        lp("A", 3, True, fuzzy=0.99),
        lp("A", 3, False, fuzzy=0.95),
        lp("A", 3, True, fuzzy=0.8),
    ]
    ci = ev.posterior_interval(rows, ev.predicate({"fuzzy": 0.9}), draws=200)
    assert ci == {"precision": [0.5, 0.5], "recall": [0.5, 0.5]}


def test_posterior_interval_when_nothing_is_flagged():
    rows = [lp("A", 50, False, fuzzy=0.75)] * 3
    # No precision without flagged pairs. Recall is 0 in every draw that puts a duplicate among
    # the 47 unlabeled pairs, since none of them is flagged.
    assert ev.posterior_interval(rows, ev.predicate({"fuzzy": 0.9}), draws=50) == {
        "precision": None,
        "recall": [0.0, 0.0],
    }


def test_predicate_exact_passes_need_no_threshold():
    accepts = ev.predicate({"exact_doi": None, "embed": 0.95})
    assert accepts({"exact_doi": 1.0})
    assert accepts({"embed": 0.96})
    assert not accepts({"embed": 0.9, "fuzzy": 0.99})


def test_hard_case_table_counts_false_merges_and_misses():
    sample = [
        {
            "pair_id": "a",
            "design": "hard_case",
            "stratum": "erratum_or_comment",
            "stratum_size": 4,
            "scores": {"fuzzy": 0.97},
        },
        {
            "pair_id": "b",
            "design": "hard_case",
            "stratum": "erratum_or_comment",
            "stratum_size": 4,
            "scores": {},
        },
        {
            "pair_id": "c",
            "design": "hard_case",
            "stratum": "same_author_year",
            "stratum_size": 9,
            "scores": {},
        },
    ]
    labels = {"a": "n", "b": "n", "c": "y"}
    fuzzy = ev.predicate({"fuzzy": 0.95})
    table = ev.hard_case_table(sample, labels, {"fuzzy": fuzzy, "any": fuzzy})
    assert table["erratum_or_comment"]["false_merges"] == 1
    assert table["erratum_or_comment"]["flagged_by"] == {"fuzzy": 1}
    assert table["same_author_year"]["missed_duplicates"] == 1


# Sampling


def test_band_edges_bracket_the_threshold():
    edges = band_edges(0.7, 0.9)
    assert edges == [0.7, 0.8, 0.9, 0.95]
    assert band(0.85, edges) == "[0.8,0.9)"
    assert band(0.9, edges) == "[0.9,0.95)"
    assert band(1.0, edges) == "[0.95,1]"
    with pytest.raises(ValueError):
        band(0.5, edges)


def test_stratum_priority_exact_then_fuzzy_then_embed():
    fe, ee = band_edges(0.7, 0.9), band_edges(0.85, 0.97)
    assert stratum({"exact_pmid": 1.0, "fuzzy": 0.99}, fe, ee) == "exact"
    assert stratum({"fuzzy": 0.75, "embed": 0.99}, fe, ee) == "fuzzy [0.7,0.8)"
    assert stratum({"embed": 0.99}, fe, ee) == "embed [0.985,1]"


def test_allocate_spreads_evenly_and_redistributes_small_strata():
    assert allocate({"a": 100, "b": 100, "c": 2}, 20) == {"a": 9, "b": 9, "c": 2}
    assert allocate({"exact": 50, "a": 100}, 20, fixed={"exact": 5}) == {"exact": 5, "a": 15}
    assert allocate({"a": 3, "b": 4}, 20) == {"a": 3, "b": 4}


def test_sample_candidates_is_seeded_and_records_stratum_sizes():
    scores = {(i, i + 1000): {"fuzzy": 0.70 + (i % 30) / 100} for i in range(300)}
    fe, ee = band_edges(0.7, 0.9), band_edges(0.85, 0.97)
    one = sample_candidates(scores, fe, ee, 40, 0, random.Random(1))
    two = sample_candidates(scores, fe, ee, 40, 0, random.Random(1))
    assert [p.pair for p in one] == [p.pair for p in two]
    assert len(one) == 40
    sizes = {p.stratum: p.stratum_size for p in one}
    assert sum(sizes.values()) == 300


def test_hard_case_pools():
    records = [
        rec(1, pmid="1", title="Robotic hernia repair outcomes", first_author="Lee", year=2024),
        rec(
            2, pmid="2", title="Costs of single port cholecystectomy", first_author="Lee", year=2024
        ),
        rec(
            3,
            pmid="3",
            title="Robotic hernia repair outcomes",
            first_author="Lee",
            year=2024,
            pub_types=["Congress"],
        ),
        rec(4, pmid="4", title="Erratum", links=[["ErratumFor", "1"]]),
        rec(5, pmid="5", title="Other", links=[["Cites", "1"]]),
        rec(6, pmid="6", title="Paper", links=[["Comment in", "7"]]),  # article -> notice
        rec(7, pmid="7", title="Comment on: Paper"),
        rec(8, source="europepmc", title="Paper, preprint", links=[["Preprint of", "6"]]),
    ]
    pools = hard_case_pools(records)
    assert (1, 2) in pools["same_author_year"] and (1, 3) not in pools["same_author_year"]
    assert pools["conference_vs_journal"] == [(1, 3)]
    assert pools["erratum_or_comment"] == [(1, 4), (6, 7)]
    assert pools["preprint_vs_published"] == [(6, 8)]


# Labeling loop


def _sample_rows(n):
    rows = []
    for i in range(n):
        a = {
            "source_id": f"pubmed:{i}",
            "title": f"Paper {i}",
            "authors": ["Lee A"],
            "year": 2024,
            "journal": "J",
            "doi": None,
            "pmid": str(i),
            "pub_types": [],
            "abstract": "x " * 400,
        }
        b = a | {"source_id": f"europepmc:MED:{i}"}
        rows.append(
            {
                "pair_id": pair_id(a["source_id"], b["source_id"]),
                "a": a,
                "b": b,
                "design": "candidates",
                "stratum": "exact",
                "stratum_size": n,
                "scores": {},
            }
        )
    return rows


def test_label_loop_records_undoes_and_resumes(tmp_path):
    sample = _sample_rows(4)
    path = tmp_path / "labels.jsonl"
    answers = iter(["y", "n", "u", "s", "q"])
    out = []
    label_loop(sample, path, ask=lambda _: next(answers), show=out.append, width=120)
    # y on pair 0, n on pair 1, undo pair 1, skip pair 1, quit before pair 2.
    labels = current_labels(path)
    assert labels == {sample[0]["pair_id"]: "y", sample[1]["pair_id"]: "skip"}
    assert "2 pairs left" in out[-1]

    answers = iter(["maybe", "n", "y"])
    label_loop(sample, path, ask=lambda _: next(answers), show=lambda _: None, width=120)
    labels = current_labels(path)
    assert labels[sample[2]["pair_id"]] == "n" and labels[sample[3]["pair_id"]] == "y"
    assert len(labels) == 4

    answers = iter(["y"])
    label_loop(sample, path, ask=lambda _: next(answers), show=lambda _: None, revisit_skips=True)
    assert current_labels(path)[sample[1]["pair_id"]] == "y"


def test_render_pair_marks_equal_and_different_fields():
    row = _sample_rows(1)[0]
    text = render_pair(row, width=120)
    assert "~ source_id" in text and "= title" in text
    assert " ..." in text  # long abstract truncated


def test_predicate_veto_blocks_only_similarity_passes():
    accepts = ev.predicate({"exact_doi": None, "fuzzy": 0.9}, veto=True)
    assert not accepts({"fuzzy": 0.99}, True)
    assert accepts({"fuzzy": 0.99}, False)
    assert accepts({"exact_doi": 1.0, "fuzzy": 0.99}, True)
    assert ev.predicate({"fuzzy": 0.9})({"fuzzy": 0.99}, True)  # no veto requested


def test_label_loop_shows_abstracts_from_lookup_not_the_sample(tmp_path):
    sample = _sample_rows(1)
    for side in ("a", "b"):
        sample[0][side].pop("abstract")
    shown = []
    label_loop(
        sample,
        tmp_path / "l.jsonl",
        ask=lambda _: "q",
        show=shown.append,
        width=120,
        abstracts={"pubmed:0": "Looked up in Postgres."},
    )
    page = "\n".join(shown)
    assert "Looked up in Postgres." in page and "(not in database)" in page
    assert "abstract" not in sample[0]["a"]  # the sample rows themselves are not modified


def test_agreement_and_kappa():
    from evidence.dedup.evaluate import agreement

    claude = {"a": "y", "b": "y", "c": "n", "d": "n", "e": "skip", "f": "y"}
    human = {"a": "y", "b": "n", "c": "n", "d": "n", "e": "y"}
    out = agreement(claude, human)
    assert (out["both_answered"], out["both_y_or_n"], out["skipped_by_either"]) == (5, 4, 1)
    assert out["agree"] == 3 and out["disagreements"] == ["b"]
    # p_claude_y = 2/4, p_human_y = 1/4: chance = 0.5*0.25 + 0.5*0.75 = 0.5; (0.75-0.5)/0.5
    assert out["cohens_kappa"] == pytest.approx(0.5)
    assert agreement({"a": "y"}, {"a": "y"})["cohens_kappa"] is None


def test_check_subset_is_seeded_sized_and_in_sample_order():
    from evidence.dedup.label_cli import draw_check

    sample = _sample_rows(20)
    one = draw_check(sample, n=5, seed=3)
    assert one == draw_check(sample, n=5, seed=3) and len(one) == 5
    order = [row["pair_id"] for row in sample]
    assert one == sorted(one, key=order.index)
