"""Train/dev/test membership of SYNERGY+ reviews, and the loaders that enforce the test seal.

`data/splits.yaml` (written once by `eval/make_splits.py`) is the only source of split membership.
Test reviews are sealed (CLAUDE.md rule 2): every loader here raises `SealedSplitError` for a test
review unless called with `final=True`, which only `eval/*.py --final` passes. The flag cannot stop
someone who passes it on purpose; `tests/test_leakage.py` checks that no module under `src/` does.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.schemas import Record, Review

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.yaml"

Split = Literal["train", "dev", "test"]


class SealedSplitError(RuntimeError):
    """A test review was requested without final=True."""


class Splits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    synergy_package_version: str
    synergy_data_version: str
    seed: int
    dev_rule: str
    train: list[str]
    dev: list[str]
    test: list[str]

    @model_validator(mode="after")
    def _partition(self):
        for name in ("train", "dev", "test"):
            keys = getattr(self, name)
            if len(set(keys)) != len(keys):
                raise ValueError(f"{name} lists a review twice")
        if overlap := set(self.train) & set(self.test):
            raise ValueError(f"reviews in both train and test: {sorted(overlap)}")
        if outside := set(self.dev) - set(self.train):
            raise ValueError(f"dev reviews not in train: {sorted(outside)}")
        return self

    def official_split(self, review_key: str) -> Literal["train", "test"]:
        if review_key in self.test:
            return "test"
        if review_key in self.train:
            return "train"
        raise KeyError(f"{review_key} is in no split")


def load_splits(path: Path = SPLITS_PATH) -> Splits:
    with open(path, encoding="utf-8") as f:
        return Splits.model_validate(yaml.safe_load(f))


def review_keys(split: Split, *, final: bool = False, path: Path = SPLITS_PATH) -> list[str]:
    """Review keys in a split. `train` includes the dev reviews (dev is a subset of train)."""
    if split == "test" and not final:
        raise SealedSplitError("test reviews are sealed; only eval/*.py --final passes final=True")
    return list(getattr(load_splits(path), split))


def check_readable(review_key: str, *, final: bool = False, path: Path = SPLITS_PATH) -> None:
    """Raise SealedSplitError if `review_key` is a test review and final is False."""
    if not final and load_splits(path).official_split(review_key) == "test":
        raise SealedSplitError(f"{review_key} is a test review; pass final=True only from --final")


def load_reviews(
    split: Split,
    *,
    final: bool = False,
    database_url: str | None = None,
    splits_path: Path = SPLITS_PATH,
) -> list[Review]:
    """The reviews in `split`, in splits.yaml order, read from Postgres."""
    keys = review_keys(split, final=final, path=splits_path)
    with connect(database_url) as conn:
        rows = conn.execute(
            "SELECT key, title, doi, eligibility_criteria, domain, research_question"
            " FROM reviews WHERE key = ANY(%s)",
            (keys,),
        ).fetchall()
    by_key = {row[0]: row for row in rows}
    if missing := [k for k in keys if k not in by_key]:
        raise LookupError(f"reviews in splits.yaml but not in the database: {missing}")
    return [
        Review(
            key=key,
            title=by_key[key][1],
            doi=by_key[key][2],
            eligibility_criteria_text=by_key[key][3],
            split=split,
            domain=by_key[key][4],
            research_question=by_key[key][5],
        )
        for key in keys
    ]


class LabeledRecord(BaseModel):
    """One record in a review's screening pool with the expert labels for that review."""

    model_config = ConfigDict(extra="forbid")

    record: Record
    label_included: bool
    label_abstract_included: bool | None


def load_pool(
    review_key: str,
    *,
    final: bool = False,
    database_url: str | None = None,
    splits_path: Path = SPLITS_PATH,
) -> list[LabeledRecord]:
    """One review's benchmark pool, ordered by OpenAlex id.

    The pool is what the SYNERGY+ export keeps (open access, valid abstract) minus untitled works
    (D22). Included works outside it are reported as a recall ceiling (D17), never scored.
    """
    check_readable(review_key, final=final, path=splits_path)
    with connect(database_url) as conn:
        rows = conn.execute(
            "SELECT openalex_id, doi, pmid, title, abstract, authors, year, journal,"
            " label_included, label_abstract_included"
            " FROM benchmark_pool WHERE review_key = %s ORDER BY openalex_id",
            (review_key,),
        ).fetchall()
    return [
        LabeledRecord(
            record=Record(
                openalex_id=r[0],
                doi=r[1],
                pmid=r[2],
                title=r[3],
                abstract=r[4],
                authors=r[5],
                year=r[6],
                journal=r[7],
                source="synergy",
            ),
            label_included=r[8],
            label_abstract_included=r[9],
        )
        for r in rows
    ]
