"""Query variants built from a review, and the record text that retrieval models see."""

import hashlib
from typing import Literal, get_args

from evidence.schemas import Record, Review

Variant = Literal[
    "research_question",
    "title",
    "research_question+criteria",
    "title+criteria",
]
VARIANTS: tuple[Variant, ...] = get_args(Variant)


def build_query(review: Review, variant: Variant) -> str:
    """The query text for one variant. Criteria are appended after a blank line, unparsed.

    Raises if the review has no research question: every SYNERGY+ review has one (D18), so a
    missing one means a broken load, not a review to skip.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown query variant {variant!r}; expected one of {VARIANTS}")
    head, _, tail = variant.partition("+")
    if head == "research_question":
        if not review.research_question:
            raise ValueError(f"{review.key} has no research question")
        base = review.research_question.strip()
    else:
        base = review.title.strip()
    if tail == "criteria":
        return f"{base}\n\n{review.eligibility_criteria_text.strip()}"
    return base


def record_text(record: Record) -> str:
    """Title and abstract as one string, for BM25, bge, and the reranker."""
    if record.abstract:
        return f"{record.title}\n{record.abstract}"
    return record.title


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
