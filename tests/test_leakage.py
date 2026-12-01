"""Split leakage rules (CLAUDE.md non-negotiable 2, D2). WP1 fills this module in."""

import pytest


@pytest.mark.skip(reason="placeholder until WP1 builds data/splits.yaml and load_reviews()")
def test_split_leakage():
    """WP1 replaces this with tests that check:

    - data/splits.yaml `test` equals the SYNERGY+ package's official TEST_SPLIT exactly
    - train and test are disjoint, and dev is a subset of train
    - every review in the database has exactly one split
    - load_reviews(split="test") raises unless called with final=True
    """
