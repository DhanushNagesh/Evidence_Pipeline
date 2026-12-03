"""Schemas shared across layers: bibliographic records, reviews, and eligibility criteria.

Identifier fields are normalized on the way in, so the same paper from SYNERGY+, PubMed, and
Europe PMC carries identical keys for exact-match dedup and joins.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_OPENALEX_PREFIX = re.compile(r"^https?://openalex\.org/", re.IGNORECASE)


def normalize_doi(value: str | None) -> str | None:
    """Lowercase a DOI and strip a `https://doi.org/`, `http://dx.doi.org/`, or `doi:` prefix.

    DOIs are case-insensitive, so the lowercase form works as an exact-match key. Blank becomes
    None. Raises ValueError if what is left does not start with "10.". Not handled: a
    percent-encoded DOI copied from a URL ("10.1002%2Fsim.1" stays as is and will not match
    "10.1002/sim.1").
    """
    if value is None:
        return None
    doi = _DOI_PREFIX.sub("", value.strip()).strip().lower()
    if not doi:
        return None
    if not doi.startswith("10."):
        raise ValueError(f"not a DOI: {value!r}")
    return doi


def _blank_to_none(value):
    if isinstance(value, str) and not value.strip():
        return None
    return value


class Record(BaseModel):
    """One bibliographic record as a source delivered it, after normalization."""

    model_config = ConfigDict(extra="forbid")

    openalex_id: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    title: str = Field(min_length=1)
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list, description="In byline order.")
    year: int | None = Field(default=None, ge=1800, le=2100)
    journal: str | None = None
    source: Literal["synergy", "pubmed", "europepmc"]

    @field_validator("doi", mode="before")
    @classmethod
    def _doi(cls, v):
        return normalize_doi(v)

    @field_validator("openalex_id", mode="before")
    @classmethod
    def _openalex_id(cls, v):
        v = _blank_to_none(v)
        if v is None:
            return None
        short = _OPENALEX_PREFIX.sub("", v.strip()).upper()
        if not re.fullmatch(r"W\d+", short):
            raise ValueError(f"not an OpenAlex work id: {v!r}")
        return short

    @field_validator("pmid", mode="before")
    @classmethod
    def _pmid(cls, v):
        v = _blank_to_none(v)
        if v is None:
            return None
        pmid = str(v).strip()
        if not pmid.isdigit():
            raise ValueError(f"PMID must be digits: {v!r}")
        return pmid

    @field_validator("pmcid", mode="before")
    @classmethod
    def _pmcid(cls, v):
        v = _blank_to_none(v)
        if v is None:
            return None
        pmcid = str(v).strip().upper()
        if pmcid.isdigit():
            pmcid = f"PMC{pmcid}"
        if not re.fullmatch(r"PMC\d+", pmcid):
            raise ValueError(f"not a PMCID: {v!r}")
        return pmcid


class Review(BaseModel):
    """A published systematic review used as a benchmark task."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, description="SYNERGY+ dataset name, e.g. 'Abgaz_2023'.")
    title: str = Field(min_length=1, description="Title of the review paper.")
    research_question: str | None = Field(
        default=None, description="From SYNERGY+ reviews.csv; present for all 114 reviews (D18)."
    )
    doi: str | None = None
    eligibility_criteria_text: str = Field(min_length=1)
    split: Literal["train", "dev", "test"]
    domain: str | None = None

    @field_validator("doi", mode="before")
    @classmethod
    def _doi(cls, v):
        return normalize_doi(v)


class Criterion(BaseModel):
    """One inclusion or exclusion criterion parsed out of a review's criteria text."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: Literal["inclusion", "exclusion"]
    text: str = Field(min_length=1)
    abstract_decidable: bool = Field(
        default=True,
        description="False for criteria a title/abstract cannot settle (language, peer review, "
        "full-text access, publication date, duplicates); the screener is not asked about them.",
    )
    role: Literal["required", "any_of_1", "any_of_2", "any_of_3", "note"] = Field(
        default="required",
        description="required: must hold (inclusion) or excludes alone (exclusion). any_of_N: "
        "inclusion alternatives, one of the group suffices. note: context, never judged.",
    )
