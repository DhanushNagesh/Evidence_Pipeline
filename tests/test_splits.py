"""Dev selection and the guarded loaders, on synthetic data."""

import pytest
import yaml

from eval.make_splits import MIN_DEV_INCLUDES, ReviewStats, select_dev
from evidence.db import migrate
from evidence.ingest.synergy import ingest
from evidence.splits import SealedSplitError, load_pool, load_reviews
from tests import synergy_fixture as fx


def stats(n: int, *, ta: bool = True, includes: int = MIN_DEV_INCLUDES) -> list[ReviewStats]:
    domains = ["Health Sciences", "Physical Sciences", "Social Sciences"]
    return [ReviewStats(f"R{i:02d}", domains[i % 3], 100 * (i + 1), includes, ta) for i in range(n)]


def test_select_dev_is_seeded_and_deterministic():
    pool = stats(30)
    assert select_dev(pool, seed=1) == select_dev(list(reversed(pool)), seed=1)
    assert len(set(select_dev(pool, seed=1))) == 8


def test_select_dev_covers_domains_in_proportion():
    picked = set(select_dev(stats(30), seed=7))
    by_domain = {s.domain for s in stats(30) if s.key in picked}
    assert len(by_domain) == 3


def test_select_dev_prefers_ta_labels_and_include_floor():
    pool = stats(20, ta=True) + [
        ReviewStats(f"X{i}", "Health Sciences", 50, 50, False) for i in range(20)
    ]
    pool += [ReviewStats("Tiny", "Health Sciences", 10, MIN_DEV_INCLUDES - 1, True)]
    picked = select_dev(pool, seed=3)
    assert all(k.startswith("R") for k in picked)


def test_select_dev_falls_back_when_few_reviews_have_ta_labels():
    pool = stats(5, ta=True) + stats(20, ta=False)[5:]
    assert len(select_dev(pool, seed=3)) == 8


@pytest.fixture
def loaded(fresh_database, tmp_path):
    migrate(fresh_database)
    source_root, export_dir = fx.build(tmp_path / "src")
    ingest(
        fresh_database,
        source_root=source_root,
        export_dir=export_dir,
        manifest_path=None,
        log=lambda _: None,
    )
    splits_path = tmp_path / "splits.yaml"
    splits_path.write_text(
        yaml.safe_dump(
            {
                "synergy_package_version": "2.2",
                "synergy_data_version": "3.0",
                "seed": 1,
                "dev_rule": "test",
                "train": [fx.TRAIN_KEY],
                "dev": [],
                "test": [fx.TEST_KEY],
            }
        )
    )
    return fresh_database, splits_path


def test_load_pool_returns_exported_records_and_seals_test(loaded):
    db, splits_path = loaded
    pool = load_pool(fx.TRAIN_KEY, database_url=db, splits_path=splits_path)
    assert [p.record.openalex_id for p in pool] == ["W1", "W5", "W6"]
    assert [p.label_included for p in pool] == [True, False, True]
    assert pool[0].record.doi == "10.1000/abc" and pool[0].record.pmid == "111"
    with pytest.raises(SealedSplitError):
        load_pool(fx.TEST_KEY, database_url=db, splits_path=splits_path)
    final = load_pool(fx.TEST_KEY, final=True, database_url=db, splits_path=splits_path)
    assert [p.record.openalex_id for p in final] == ["W1", "W2"]


def test_load_reviews_train(loaded):
    db, splits_path = loaded
    (review,) = load_reviews("train", database_url=db, splits_path=splits_path)
    assert review.key == fx.TRAIN_KEY and review.split == "train"
    assert review.eligibility_criteria_text.startswith("Include RCTs.\n1. Adults")


def test_load_reviews_returns_research_question(loaded):
    db, splits_path = loaded
    (review,) = load_reviews("train", database_url=db, splits_path=splits_path)
    assert review.research_question == "Does robotic surgery reduce complications?"
    (sealed,) = load_reviews("test", final=True, database_url=db, splits_path=splits_path)
    assert sealed.research_question == "Does robotic surgery reduce complications?"
