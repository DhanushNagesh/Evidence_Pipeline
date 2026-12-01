"""SYNERGY+ ingest on a synthetic source tree: idempotency, drop reasons, identifier policy."""

import csv
import hashlib
import json

import pytest

from evidence.db import connect, migrate
from evidence.ingest import synergy
from evidence.ingest.synergy import SourceError, ingest
from tests import synergy_fixture as fx


@pytest.fixture
def source(tmp_path):
    return fx.build(tmp_path)


@pytest.fixture
def db(fresh_database):
    migrate(fresh_database)
    return fresh_database


def run(db, source, **kw):
    source_root, export_dir = source
    return ingest(
        db,
        source_root=source_root,
        export_dir=export_dir,
        manifest_path=None,
        log=lambda _: None,
        **kw,
    )


def rows(db, sql):
    with connect(db) as conn:
        return conn.execute(sql).fetchall()


def test_rerun_changes_zero_rows(db, source):
    first = run(db, source)
    assert first.reviews.inserted == 2
    assert first.records.inserted == 8  # W1..W8, W1 once although both reviews screened it
    assert first.review_records.inserted == 9
    before = rows(db, "SELECT * FROM review_records ORDER BY 1, 2")

    second = run(db, source)

    assert second.changed == 0
    assert second.model_dump(include={"reviews", "records", "review_records"}) == {
        t: {"inserted": 0, "updated": 0, "deleted": 0}
        for t in ("reviews", "records", "review_records")
    }
    assert rows(db, "SELECT * FROM review_records ORDER BY 1, 2") == before


def test_drop_reasons_and_pool(db, source):
    run(db, source)
    status = dict(
        ((k, o), (e, r))
        for k, o, e, r in rows(
            db, "SELECT review_key, openalex_id, in_pool, drop_reason FROM review_records"
        )
    )
    assert status[(fx.TEST_KEY, "W3")] == (False, "not_open_access")
    assert status[(fx.TEST_KEY, "W4")] == (False, "not_in_works")
    assert status[(fx.TRAIN_KEY, "W7")] == (False, "no_valid_abstract")
    assert status[(fx.TRAIN_KEY, "W8")] == (False, "no_title")
    assert status[(fx.TRAIN_KEY, "W1")] == (True, None)

    pool = rows(db, "SELECT review_key, openalex_id FROM benchmark_pool ORDER BY 1, 2")
    assert pool == [
        (fx.TEST_KEY, "W1"),
        (fx.TEST_KEY, "W2"),
        (fx.TRAIN_KEY, "W1"),
        (fx.TRAIN_KEY, "W5"),
        (fx.TRAIN_KEY, "W6"),
    ]
    # Abstracts are kept only for pairs in the pool.
    assert rows(
        db, "SELECT review_key, openalex_id FROM review_records WHERE abstract IS NOT NULL"
    ) == rows(db, "SELECT review_key, openalex_id FROM review_records WHERE in_pool")


def test_identifier_policy(db, source):
    report = run(db, source)
    by_id = {r[0]: r[1:] for r in rows(db, "SELECT openalex_id, doi, pmid FROM records")}
    assert by_id["W1"] == ("10.1000/abc", "111")
    # D16: a DOI that doesn't normalize is nulled and counted; the record and its label stay.
    assert by_id["W2"] == (None, None)
    assert report.anomalies["doi_invalid_nulled"] == 1
    assert report.anomalies["exported_without_title_dropped"] == 1
    assert rows(db, "SELECT label_included FROM review_records WHERE openalex_id = 'W2'") == [
        (False,)
    ]


def test_review_fields(db, source):
    run(db, source)
    # Review text comes from review_metadata.csv (reviews.csv wins in the package), not raw JSON.
    text = rows(
        db,
        f"SELECT title, research_question, eligibility_criteria FROM reviews"
        f" WHERE key = '{fx.TRAIN_KEY}'",
    )
    assert text == [
        (
            f"A review of robots: a systematic review ({fx.TRAIN_KEY})",
            "Does robotic surgery reduce complications?",
            f"Include RCTs.\n1. Adults ({fx.TRAIN_KEY})",
        )
    ]
    got = rows(db, "SELECT key, doi, official_split, domain FROM reviews ORDER BY key")
    assert got == [
        (fx.TEST_KEY, "10.9999/review", "test", "Health Sciences"),
        (fx.TRAIN_KEY, "10.9999/review", "train", "Health Sciences"),
    ]
    ta = rows(
        db,
        "SELECT review_key, label_abstract_included FROM review_records WHERE openalex_id = 'W1'",
    )
    assert sorted(ta) == [(fx.TEST_KEY, True), (fx.TRAIN_KEY, None)]


def test_unlabeled_work_raises(db, source):
    # The package looks up a label for every work in the zips; an unlabeled one is corrupt input.
    labels = source[0] / "synergy-dataset-plus" / fx.TRAIN_KEY / "labels.csv"
    lines = labels.read_text().splitlines(keepends=True)
    labels.write_text("".join(line for line in lines if "/w7," not in line))
    with pytest.raises(SourceError, match="has no label"):
        run(db, source)


def test_label_change_updates_one_row(db, source):
    run(db, source)
    labels = source[0] / "synergy-dataset-plus" / fx.TEST_KEY / "labels.csv"
    text = labels.read_text().replace(
        "https://openalex.org/w4,,,,0,0", "https://openalex.org/w4,,,,1,0"
    )
    labels.write_text(text)
    report = run(db, source)
    assert report.review_records.updated == 1
    assert report.changed == 1


def test_labeled_work_removed_is_deleted(db, source):
    run(db, source)
    labels = source[0] / "synergy-dataset-plus" / fx.TEST_KEY / "labels.csv"
    lines = labels.read_text().splitlines(keepends=True)
    labels.write_text("".join(line for line in lines if "/w4," not in line))
    report = run(db, source)
    assert report.review_records.deleted == 1
    assert report.records.deleted == 1  # W4 was screened only by this review
    assert report.changed == 2


def test_refuses_without_export(db, source):
    source_root, export_dir = source
    (export_dir / "metadata" / "review_metadata.csv").unlink()
    with pytest.raises(SourceError, match="legal prompt"):
        run(db, source)


def test_refuses_when_counts_differ_from_export(db, source):
    meta = source[1] / "metadata" / "review_metadata.csv"
    with open(meta, newline="") as f:
        table = list(csv.DictReader(f))
    for row in table:
        if row["key"] == fx.TRAIN_KEY:
            row["n_records"] = str(int(row["n_records"]) + 1)
    with open(meta, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with pytest.raises(SourceError, match="drifted"):
        run(db, source)


def test_verify_source_detects_changed_file(tmp_path, source):
    src = synergy.source_dir(source[0])
    rel = f"{fx.TRAIN_KEY}/labels.csv"
    data = (src / rel).read_bytes()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": "test",
                "files": {rel: {"sha1": hashlib.sha1(data).hexdigest(), "size": len(data)}},
            }
        )
    )
    assert synergy.verify_source(src, manifest) == 1
    (src / rel).write_bytes(data.replace(b"w5,,,,0", b"w5,,,,1"))
    with pytest.raises(SourceError, match="differ from the vtest manifest"):
        synergy.verify_source(src, manifest)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://pubmed.ncbi.nlm.nih.gov/17459732", "17459732"),
        ("17459732", "17459732"),
        ("", None),
        ("https://pubmed.ncbi.nlm.nih.gov/abc", None),
    ],
)
def test_clean_pmid(raw, expected):
    assert synergy.clean_pmid(raw, synergy.Anomalies()) == expected


def test_cross_review_differences(tmp_path):
    reviews = {k: {**v, "works": list(v["works"])} for k, v in fx.REVIEWS.items()}
    source_root, export_dir = fx.build(tmp_path / "same", reviews)
    src, meta = synergy.source_dir(source_root), fx.meta_rows(export_dir)
    check = synergy.CrossReviewCheck()
    for key in reviews:
        check.add(synergy.read_review(src / key, "train", meta[key], synergy.Anomalies()))
    assert set(check.counts().values()) == {0}

    reviews[fx.TRAIN_KEY]["works"][0] = fx.work("W1", "Shared study, retitled")
    source_root, export_dir = fx.build(tmp_path / "differs", reviews)
    src, meta = synergy.source_dir(source_root), fx.meta_rows(export_dir)
    check = synergy.CrossReviewCheck()
    for key in reviews:
        check.add(synergy.read_review(src / key, "train", meta[key], synergy.Anomalies()))
    assert check.counts() == {
        "works_differing_ids_across_reviews": 0,
        "works_differing_metadata_across_reviews": 1,
        "works_differing_abstract_across_reviews": 0,
        "works_differing_pool_status_across_reviews": 0,
    }


def test_each_review_keeps_its_own_abstract_copy(db, tmp_path):
    """Copies of one work differ between reviews' files; each pool must show its own review's."""
    other = fx.LONG_ABSTRACT.replace("Robotic", "Robot")
    reviews = {k: {**v, "works": list(v["works"])} for k, v in fx.REVIEWS.items()}
    reviews[fx.TRAIN_KEY]["works"][0] = fx.work("W1", "Shared included study", abstract=other)
    source = fx.build(tmp_path / "copies", reviews)
    report = run(db, source)
    got = dict(rows(db, "SELECT review_key, abstract FROM benchmark_pool WHERE openalex_id = 'W1'"))
    assert got == {fx.TEST_KEY: fx.LONG_ABSTRACT, fx.TRAIN_KEY: other}
    assert report.anomalies["works_differing_abstract_across_reviews"] == 1
