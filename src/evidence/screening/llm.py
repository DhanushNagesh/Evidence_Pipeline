"""LLM title/abstract screener: three prompt strategies over one record each (D4, D10, D46).

- zero_shot: question, criteria, record -> ScreeningDecision (the model decides).
- few_shot: the same, preceded by worked examples from other train reviews (never a dev or test
  review, never the target review), with the expert's title/abstract decision.
- criteria: the model returns a verdict per criterion only; the decision is computed in code by
  `decide_from_verdicts`.

Every reply must list exactly the review's abstract-decidable criterion ids, once each; a missing,
extra, or repeated id raises StructuredOutputError (D4). Criteria an abstract cannot decide are
not shown to the model (they are checked at full text).
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evidence.llm.base import LLMProvider
from evidence.schemas import Criterion, Record, Review
from evidence.screening.criteria import ReviewCriteria

Strategy = Literal["zero_shot", "few_shot", "criteria"]
STRATEGIES: tuple[Strategy, ...] = ("zero_shot", "few_shot", "criteria")
PROMPTS: dict[Strategy, tuple[str, int]] = {
    "zero_shot": ("screen_zero_shot", 1),
    "few_shot": ("screen_few_shot", 1),
    "criteria": ("screen_criteria", 1),
}
Decision = Literal["include", "exclude", "uncertain"]
Verdict = Literal["met", "not_met", "unclear"]

# An abstract longer than this is cut (with a marker). SYNERGY+ abstracts above it are rare and
# are mostly structured abstracts with full results; the cut bounds the per-call cost.
MAX_ABSTRACT_CHARS = 4000


class CriterionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    verdict: Verdict


class ScreeningDecision(BaseModel):
    """D4. For an exclusion criterion, "met" means the exclusion applies to the record."""

    model_config = ConfigDict(extra="forbid")

    decision: Decision
    criteria: list[CriterionCheck]
    reason: str


class CriteriaVerdicts(BaseModel):
    """The criteria strategy's reply: no decision field, so the model cannot override the rule."""

    model_config = ConfigDict(extra="forbid")

    criteria: list[CriterionCheck]
    reason: str


def check_ids(expected: Sequence[str]):
    want = list(expected)

    def check(reply: ScreeningDecision | CriteriaVerdicts) -> None:
        got = [c.criterion_id for c in reply.criteria]
        if sorted(got) != sorted(want):
            missing = sorted(set(want) - set(got))
            extra = sorted(set(got) - set(want))
            dup = sorted({g for g in got if got.count(g) > 1})
            raise ValueError(
                f"criterion ids differ: missing {missing}, extra {extra}, repeated {dup}"
            )

    return check


def decide_from_verdicts(criteria: Sequence[Criterion], verdicts: dict[str, Verdict]) -> Decision:
    """The criteria strategy's rule (D46), recall first.

    exclude: some inclusion criterion is not_met, or some exclusion criterion is met.
    include: every inclusion criterion is met and every exclusion criterion is not_met.
    uncertain: otherwise (nothing fails, something is unclear). Uncertain counts as include (D10).
    """
    fails = any(
        (c.kind == "inclusion" and verdicts[c.id] == "not_met")
        or (c.kind == "exclusion" and verdicts[c.id] == "met")
        for c in criteria
    )
    if fails:
        return "exclude"
    if all(verdicts[c.id] == ("met" if c.kind == "inclusion" else "not_met") for c in criteria):
        return "include"
    return "uncertain"


def criteria_block(criteria: Sequence[Criterion]) -> str:
    lines = []
    for kind, head in (("inclusion", "Inclusion criteria"), ("exclusion", "Exclusion criteria")):
        items = [c for c in criteria if c.kind == kind]
        if items:
            lines.append(f"{head}:")
            lines.extend(f"- {c.id}: {c.text}" for c in items)
    return "\n".join(lines)


def abstract_text(record: Record) -> str:
    text = (record.abstract or "").strip() or "(no abstract)"
    if len(text) > MAX_ABSTRACT_CHARS:
        text = text[:MAX_ABSTRACT_CHARS] + " [abstract cut]"
    return text


class FewShotExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_key: str
    research_question: str
    record_title: str
    record_abstract: str
    expert_decision: Literal["include", "exclude"]


def examples_block(examples: Sequence[FewShotExample]) -> str:
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(
            f"Example {i} (a different review)\n"
            f"Research question: {ex.research_question}\n"
            f"Title: {ex.record_title}\n"
            f"Abstract: {ex.record_abstract}\n"
            f"Expert title/abstract decision: {ex.expert_decision}"
        )
    return "\n\n".join(parts)


class ScreeningResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Decision
    verdicts: dict[str, Verdict]
    reason: str
    model_decision: Decision | None  # what the model said, for zero/few-shot; None for criteria


def screen(
    provider: LLMProvider,
    strategy: Strategy,
    review: Review,
    criteria: ReviewCriteria,
    record: Record,
    examples: Sequence[FewShotExample] = (),
):
    """One record through one strategy. Returns (ScreeningResult, CallTrace); raises
    StructuredOutputError or LLMCallError, never returns a default."""
    decidable = criteria.decidable()
    variables = {
        "research_question": (review.research_question or "").strip(),
        "criteria": criteria_block(decidable),
        "title": record.title.strip(),
        "abstract": abstract_text(record),
    }
    if strategy == "few_shot":
        if not examples:
            raise ValueError("few_shot needs examples")
        if any(ex.review_key == review.key for ex in examples):
            raise ValueError(f"a few-shot example comes from the target review {review.key}")
        variables["examples"] = examples_block(examples)
    name, version = PROMPTS[strategy]
    check = check_ids([c.id for c in decidable])
    if strategy == "criteria":
        reply, trace = provider.generate(name, version, variables, CriteriaVerdicts, check=check)
        verdicts = {c.criterion_id: c.verdict for c in reply.criteria}
        decision = decide_from_verdicts(decidable, verdicts)
        model_decision = None
    else:
        reply, trace = provider.generate(name, version, variables, ScreeningDecision, check=check)
        verdicts = {c.criterion_id: c.verdict for c in reply.criteria}
        decision = model_decision = reply.decision
    return (
        ScreeningResult(
            decision=decision, verdicts=verdicts, reason=reply.reason, model_decision=model_decision
        ),
        trace,
    )


def request(
    provider: LLMProvider,
    strategy: Strategy,
    review: Review,
    criteria: ReviewCriteria,
    record: Record,
    examples: Sequence[FewShotExample] = (),
):
    """The (name, version, variables, schema) `screen` would send, for the spend gate."""
    variables = {
        "research_question": (review.research_question or "").strip(),
        "criteria": criteria_block(criteria.decidable()),
        "title": record.title.strip(),
        "abstract": abstract_text(record),
    }
    if strategy == "few_shot":
        variables["examples"] = examples_block(examples)
    name, version = PROMPTS[strategy]
    schema = CriteriaVerdicts if strategy == "criteria" else ScreeningDecision
    return name, version, variables, schema
