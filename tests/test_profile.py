"""Profile arithmetic on the synthetic SYNERGY+ tree."""

from eval.profile_synergy import aggregate, review_profile
from evidence.ingest import synergy
from tests import synergy_fixture as fx


def test_review_profile_counts_drops_and_ceiling(tmp_path):
    source_root, export_dir = fx.build(tmp_path)
    src = synergy.source_dir(source_root)
    meta = fx.meta_rows(export_dir)[fx.TEST_KEY]
    rows = synergy.read_review(src / fx.TEST_KEY, "test", meta, synergy.Anomalies())
    p = review_profile(fx.TEST_KEY, "test", rows)
    # W1 incl exported, W2 excl exported, W3 incl not OA, W4 excl not in works.
    assert (p["labeled"], p["labeled_included"], p["pool"], p["pool_included"]) == (
        4,
        2,
        2,
        1,
    )
    assert p["dropped_included"] == 1
    assert p["dropped_included_by_reason"] == {
        "not_in_works": 0,
        "not_open_access": 1,
        "no_valid_abstract": 0,
        "no_title": 0,
    }
    assert p["recall_ceiling"] == 0.5
    assert p["inclusion_rate"] == 0.5
    assert p["pmid_coverage_included"] == 0.5  # W1 has a PMID, W3 does not
    assert p["has_ta_labels"] is True

    total = aggregate([p, p])
    assert total["reviews"] == 2 and total["pool"] == 4 and total["recall_ceiling"] == 0.5


def test_review_profile_separates_package_export_from_pool(tmp_path):
    source_root, export_dir = fx.build(tmp_path)
    meta = fx.meta_rows(export_dir)[fx.TRAIN_KEY]
    rows = synergy.read_review(
        synergy.source_dir(source_root) / fx.TRAIN_KEY, "train", meta, synergy.Anomalies()
    )
    p = review_profile(fx.TRAIN_KEY, "train", rows)
    # W1, W5, W6, W8 pass the package filter; W8 has no title, so the pool is W1, W5, W6.
    assert (p["exported"], p["pool"]) == (4, 3)
    assert p["dropped_by_reason"]["no_title"] == 1
