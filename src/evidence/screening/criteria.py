"""Parse each review's eligibility criteria text into `Criterion` items with one LLM call.

    uv run python -m evidence.screening.criteria --split train              # estimate only
    uv run python -m evidence.screening.criteria --split train --confirm-spend

Output: data/criteria/<review>.yaml with the parsed items, the source text, the review DOI, and the
model and prompt that produced them. Ids are assigned in code (I1, I2, ... then E1, E2, ...) in
the order the model returned them, so the model cannot invent or reuse an id. Test reviews are
parsed only inside `eval/screening.py --split test --final`, which passes final through.

Each item also carries `source_overlap`: the share of its word tokens that occur in the source
text. It is not used to accept or reject anything; it points a human checker at items the model
may have reworded or invented (low overlap).
"""

import argparse
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evidence.config import PROJECT_ROOT
from evidence.llm.base import LLMProvider
from evidence.schemas import Criterion, Review

CRITERIA_DIR = PROJECT_ROOT / "data" / "criteria"
PROMPT_NAME = "criteria_parse"
PROMPT_VERSION = 3
# Criteria parsing runs once per review, so it can afford a stronger model than the per-record
# screener (D48).
# The output cap is higher than the screener's: reasoning tokens count against it, and Bosch_2023's
# reply was cut off at 2,048 (1,216 visible + 832 reasoning tokens).
CRITERIA_MODEL = {"model": "gpt-5-mini", "reasoning_effort": "low", "max_output_tokens": 8192}

Reason = Literal[
    "decidable",
    "language",
    "peer_review",
    "full_text_availability",
    "publication_date",
    "duplicate",
]


Role = Literal["required", "any_of_1", "any_of_2", "any_of_3", "note"]


class ParsedCriterion(BaseModel):
    """v2 of the prompt dropped v1's separate `abstract_decidable` boolean: the model set it to true
    while naming a not-decidable reason (4 of 91 train replies). It is now derived from the reason,
    so the two cannot disagree. v3 added `role`, after the dev spot-check found alternative
    inclusion criteria and definitions parsed as if each had to hold (D48). Roles are one field,
    not a role plus a group number, for the same reason."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["inclusion", "exclusion"]
    text: str
    not_decidable_because: Reason
    role: Role

    @property
    def abstract_decidable(self) -> bool:
        return self.not_decidable_because == "decidable"


class CriteriaParse(BaseModel):
    """The LLM's reply. Strict-mode schemas allow no defaults, so every field is required."""

    model_config = ConfigDict(extra="forbid")

    criteria: list[ParsedCriterion] = Field(min_length=1)


def check_parse(parse: CriteriaParse) -> None:
    for i, c in enumerate(parse.criteria):
        if not c.text.strip():
            raise ValueError(f"criterion {i} has empty text")
    if not any(c.abstract_decidable and c.role != "note" for c in parse.criteria):
        raise ValueError("no criterion is both a condition and decidable from an abstract")


class ReviewCriteria(BaseModel):
    """What data/criteria/<review>.yaml holds."""

    model_config = ConfigDict(extra="forbid")

    review_key: str
    review_doi: str | None
    produced_by: str
    criteria: list[Criterion]
    not_decidable_because: dict[str, Reason]
    source_overlap: dict[str, float]
    source_text: str
    hand_edits: list[str] = Field(
        default_factory=list,
        description="Changes a person made to the parsed items after the spot-check, one line each.",
    )

    def decidable(self) -> list[Criterion]:
        """Criteria the screener gives a verdict on: decidable from an abstract and not a note."""
        return [c for c in self.criteria if c.abstract_decidable and c.role != "note"]

    def notes(self) -> list[Criterion]:
        """Notes shown to the screener as context (decidable ones only; the rest are full text)."""
        return [c for c in self.criteria if c.abstract_decidable and c.role == "note"]


_WORD = re.compile(r"\w+", re.UNICODE)


def source_overlap(item: str, source: str) -> float:
    words = [w.lower() for w in _WORD.findall(item)]
    if not words:
        return 0.0
    vocab = {w.lower() for w in _WORD.findall(source)}
    return round(sum(w in vocab for w in words) / len(words), 3)


def assign_ids(parse: CriteriaParse) -> list[tuple[Criterion, Reason]]:
    counters = {"inclusion": 0, "exclusion": 0}
    out = []
    for c in parse.criteria:
        counters[c.kind] += 1
        cid = f"{'I' if c.kind == 'inclusion' else 'E'}{counters[c.kind]}"
        out.append(
            (
                Criterion(
                    id=cid,
                    kind=c.kind,
                    text=c.text.strip(),
                    abstract_decidable=c.abstract_decidable,
                    # An exclusion "alternative" acts like a required exclusion: any one excludes.
                    role="required"
                    if c.kind == "exclusion" and c.role.startswith("any_of")
                    else c.role,
                ),
                c.not_decidable_because,
            )
        )
    # Inclusion first, then exclusion; within a kind, the order the text gives.
    out.sort(key=lambda pair: (pair[0].kind != "inclusion", int(pair[0].id[1:])))
    return out


def prompt_variables(review: Review) -> dict[str, str]:
    if not review.research_question:
        raise ValueError(f"{review.key} has no research question")
    return {
        "title": review.title.strip(),
        "research_question": review.research_question.strip(),
        "criteria_text": review.eligibility_criteria_text.strip(),
    }


def parse_review(provider: LLMProvider, review: Review) -> ReviewCriteria:
    parse, _trace = provider.generate(
        PROMPT_NAME, PROMPT_VERSION, prompt_variables(review), CriteriaParse, check=check_parse
    )
    items = assign_ids(parse)
    return ReviewCriteria(
        review_key=review.key,
        review_doi=review.doi,
        produced_by=f"{provider.model} via {PROMPT_NAME}/v{PROMPT_VERSION}",
        criteria=[c for c, _ in items],
        not_decidable_because={c.id: r for c, r in items if r != "decidable"},
        source_overlap={
            c.id: source_overlap(c.text, review.eligibility_criteria_text) for c, _ in items
        },
        source_text=review.eligibility_criteria_text,
    )


def criteria_path(review_key: str, directory: Path = CRITERIA_DIR) -> Path:
    return directory / f"{review_key}.yaml"


def save(rc: ReviewCriteria, directory: Path = CRITERIA_DIR) -> Path:
    path = criteria_path(rc.review_key, directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(rc.model_dump(), f, sort_keys=False, allow_unicode=True, width=100)
    return path


def load(review_key: str, directory: Path = CRITERIA_DIR) -> ReviewCriteria:
    with open(criteria_path(review_key, directory), encoding="utf-8") as f:
        return ReviewCriteria.model_validate(yaml.safe_load(f))


def main(argv: list[str] | None = None) -> int:
    from evidence.screening.runner import open_provider, spend_gate
    from evidence.splits import load_reviews

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument("--confirm-spend", action="store_true")
    parser.add_argument("--model", default=CRITERIA_MODEL["model"])
    parser.add_argument("--reasoning-effort", default=CRITERIA_MODEL["reasoning_effort"])
    args = parser.parse_args(argv)

    reviews = load_reviews(args.split)
    settings = {
        **CRITERIA_MODEL,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort or None,
    }
    with open_provider(f"criteria_parse:{args.split}", **settings) as provider:
        requests = [
            (PROMPT_NAME, PROMPT_VERSION, prompt_variables(r), CriteriaParse) for r in reviews
        ]
        spend_gate(provider, requests, output_tokens=1500, confirm_spend=args.confirm_spend)
        failures = []
        for review in reviews:
            try:
                rc = parse_review(provider, review)
            except Exception as exc:  # reported and counted; never written as criteria
                failures.append((review.key, f"{type(exc).__name__}: {exc}"))
                continue
            save(rc)
            undecidable = [c.id for c in rc.criteria if not c.abstract_decidable]
            print(f"{review.key}: {len(rc.criteria)} criteria, not decidable {undecidable}")
    print(f"parsed {len(reviews) - len(failures)} of {len(reviews)}; failures {len(failures)}")
    for key, err in failures:
        print(f"  FAILED {key}: {err}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
