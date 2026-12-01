"""Split leakage rules (CLAUDE.md non-negotiable 2, D2).

The data/splits.yaml checks run everywhere, CI included. The database checks skip when Postgres is
down or SYNERGY+ has not been ingested.
"""

import ast
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from synergy_dataset import TEST_SPLIT

from evidence import splits as sp
from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.ingest.synergy import SYNERGY_DATA_VERSION, SYNERGY_PACKAGE_VERSION

SPLITS = sp.load_splits()


def test_test_split_is_exactly_the_official_one():
    assert SPLITS.test == list(TEST_SPLIT)


def test_train_and_test_are_disjoint():
    assert not set(SPLITS.train) & set(SPLITS.test)


def test_dev_is_a_subset_of_train():
    assert len(SPLITS.dev) == 8
    assert set(SPLITS.dev) <= set(SPLITS.train)


def test_splits_record_the_pinned_versions():
    assert SPLITS.synergy_package_version == SYNERGY_PACKAGE_VERSION
    assert SPLITS.synergy_data_version == SYNERGY_DATA_VERSION


def test_test_reviews_are_sealed_without_final():
    test_key, train_key = SPLITS.test[0], SPLITS.train[0]
    with pytest.raises(sp.SealedSplitError):
        sp.load_reviews("test")
    with pytest.raises(sp.SealedSplitError):
        sp.review_keys("test")
    with pytest.raises(sp.SealedSplitError):
        sp.load_pool(test_key)
    with pytest.raises(sp.SealedSplitError):
        sp.check_readable(test_key)
    sp.check_readable(train_key)
    assert sp.review_keys("test", final=True) == SPLITS.test


def _calls_with_final_true(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and any(
            kw.arg == "final" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        )
    ]


def test_no_library_or_eval_code_passes_a_literal_final_true():
    """Only eval/*.py --final may unseal test, via final=args.final, never a hardcoded True."""
    offenders = {
        str(path.relative_to(PROJECT_ROOT)): lines
        for root in ("src", "eval")
        for path in Path(PROJECT_ROOT, root).rglob("*.py")
        if (lines := _calls_with_final_true(path))
    }
    assert offenders == {}


def test_final_true_scan_finds_a_call(tmp_path):
    path = tmp_path / "x.py"
    path.write_text('load_reviews("test", final=True)\n"""final=True in a docstring"""\n')
    assert _calls_with_final_true(path) == [1]


def test_splits_model_rejects_leaky_files(tmp_path):
    base = SPLITS.model_dump()
    for bad in (
        {**base, "train": base["train"] + [base["test"][0]]},
        {**base, "dev": base["dev"] + [base["test"][0]]},
        {**base, "test": base["test"] + [base["test"][0]]},
    ):
        path = tmp_path / "splits.yaml"
        path.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValidationError):
            sp.load_splits(path)


@pytest.fixture
def ingested(database_url):
    with connect(database_url) as conn:
        if conn.execute("SELECT to_regclass('public.reviews')").fetchone()[0] is None:
            pytest.skip("reviews table missing; run `uv run python -m evidence.ingest.synergy`")
        rows = conn.execute("SELECT key, official_split FROM reviews").fetchall()
    if not rows:
        pytest.skip("SYNERGY+ not ingested; run `uv run python -m evidence.ingest.synergy`")
    return database_url, dict(rows)


def test_every_db_review_has_exactly_one_split(ingested):
    _, db_splits = ingested
    for key, official in db_splits.items():
        assert (key in SPLITS.train) + (key in SPLITS.test) == 1, key
        assert SPLITS.official_split(key) == official, key
    assert set(db_splits) == set(SPLITS.train) | set(SPLITS.test)


def test_load_reviews_with_final_returns_every_test_review(ingested):
    database_url, _ = ingested
    reviews = sp.load_reviews("test", final=True, database_url=database_url)
    assert [r.key for r in reviews] == SPLITS.test
    assert {r.split for r in reviews} == {"test"}


def test_splits_yaml_is_what_make_splits_produces(ingested):
    """The committed file must be reproducible from the database and the recorded seed."""
    from eval.make_splits import build_splits

    database_url, _ = ingested
    with connect(database_url) as conn:
        assert build_splits(conn, seed=SPLITS.seed) == SPLITS
