"""LLM title/abstract screener: three prompt strategies over one record each (D4, D10, D46).

- zero_shot: question, criteria, record -> ScreeningDecision (the model decides).
- few_shot: the same, preceded by worked examples from other train reviews (never a dev or test
  review, never the target review), with the expert's title/abstract decision.
- criteria: the model returns a verdict per criterion only; the decision is computed in code by
  `decide_from_verdicts`.

Every reply carries one verdict per abstract-decidable criterion id, under a schema built for the
review with exactly those keys (D49); a mismatch raises StructuredOutputError (D4). Criteria an
abstract cannot decide are not shown to the model (they are checked at full text).
"""

from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, create_model

from evidence.llm.base import LLMProvider
from evidence.schemas import Criterion, Record, Review
from evidence.screening.criteria import ReviewCriteria

Strategy = Literal["zero_shot", "few_shot", "criteria"]
STRATEGIES: tuple[Strategy, ...] = ("zero_shot", "few_shot", "criteria")
PROMPTS: dict[Strategy, tuple[str, int]] = {
    "zero_shot": ("screen_zero_shot", 2),
    "few_shot": ("screen_few_shot", 2),
    "criteria": ("screen_criteria", 2),
}
# A dev candidate is a strategy at a prompt version, written "criteria@3".


def parse_candidate(text: str) -> tuple[Strategy, int]:
    strategy, _, version = text.partition("@")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    return strategy, int(version) if version else PROMPTS[strategy][1]  # type: ignore[return-value]


Decision = Literal["include", "exclude", "uncertain"]
Verdict = Literal["met", "not_met", "unclear"]

# An abstract longer than this is cut (with a marker). SYNERGY+ abstracts above it are rare and
# are mostly structured abstracts with full results; the cut bounds the per-call cost.
MAX_ABSTRACT_CHARS = 4000


def reply_schema(ids: Sequence[str], with_decision: bool) -> type[BaseModel]:
    """The reply schema for one review: `criteria` is an object with exactly one required key per
    criterion id (D4, amended in D49).

    D4's `list[CriterionCheck]` let the model write any id string: on the first dev run 224 of 458
    zero-shot replies added ids such as "exclusion" or "Exclusion1", mostly for reviews whose
    exclusion criteria are all full-text-only. With fixed keys, strict decoding cannot add, drop,
    or repeat an id. These are not D4's arbitrary-key maps: every key is named in the schema.
    For an exclusion criterion, "met" means the exclusion applies to the record.
    """
    return _reply_schema(tuple(ids), with_decision)


@lru_cache(maxsize=512)
def _reply_schema(ids: tuple[str, ...], with_decision: bool) -> type[BaseModel]:
    if not ids:
        raise ValueError("a review needs at least one criterion to judge")
    if len(set(ids)) != len(ids):
        raise ValueError(f"repeated criterion ids: {ids}")
    strict = ConfigDict(extra="forbid")
    verdicts = create_model(
        "CriterionVerdicts", __config__=strict, **{i: (Verdict, ...) for i in ids}
    )
    fields: dict = {"criteria": (verdicts, ...), "reason": (str, ...)}
    if with_decision:
        fields = {"decision": (Decision, ...), **fields}
    name = "ScreeningDecision" if with_decision else "CriteriaVerdicts"
    return create_model(name, __config__=strict, **fields)


def check_ids(expected: Sequence[str]):
    """The schema already fixes the keys; this states the rule in code as well (D4)."""
    want = sorted(expected)

    def check(reply: BaseModel) -> None:
        got = sorted(reply.criteria.model_dump())
        if got != want:
            raise ValueError(f"criterion ids differ: expected {want}, got {got}")

    return check


def decide_from_verdicts(criteria: Sequence[Criterion], verdicts: dict[str, Verdict]) -> Decision:
    """The criteria strategy's rule (D46, groups added in D48), recall first.

    Inclusion criteria with role "required" must each be met; an "any_of_N" group is met when at
    least one member is met and fails only when every member is not_met. Any exclusion criterion
    that is met excludes. Notes never reach this function.

    exclude: a required inclusion is not_met, a whole any-of group is not_met, or an exclusion
    is met.
    include: every required inclusion is met, every group has a met member, every exclusion not_met.
    uncertain: otherwise (nothing fails, something is unclear). Uncertain counts as include (D10).
    """
    if any(c.role == "note" for c in criteria):
        raise ValueError("notes are context, not criteria to decide on")
    required = [c for c in criteria if c.kind == "inclusion" and c.role == "required"]
    groups: dict[str, list[Criterion]] = {}
    for c in criteria:
        if c.kind == "inclusion" and c.role.startswith("any_of"):
            groups.setdefault(c.role, []).append(c)
    exclusions = [c for c in criteria if c.kind == "exclusion"]

    fails = (
        any(verdicts[c.id] == "not_met" for c in required)
        or any(all(verdicts[c.id] == "not_met" for c in g) for g in groups.values())
        or any(verdicts[c.id] == "met" for c in exclusions)
    )
    if fails:
        return "exclude"
    passes = (
        all(verdicts[c.id] == "met" for c in required)
        and all(any(verdicts[c.id] == "met" for c in g) for g in groups.values())
        and all(verdicts[c.id] == "not_met" for c in exclusions)
    )
    return "include" if passes else "uncertain"


def criteria_block(criteria: Sequence[Criterion], notes: Sequence[Criterion] = ()) -> str:
    """The criteria as the screener sees them: required inclusion criteria, each any-of group
    with its rule spelled out, exclusion criteria, then notes (no id, nothing to judge)."""
    lines = []
    required = [c for c in criteria if c.kind == "inclusion" and c.role == "required"]
    groups: dict[str, list[Criterion]] = {}
    for c in criteria:
        if c.kind == "inclusion" and c.role.startswith("any_of"):
            groups.setdefault(c.role, []).append(c)
    exclusions = [c for c in criteria if c.kind == "exclusion"]
    if required:
        lines.append("Inclusion criteria (each must be met):")
        lines.extend(f"- {c.id}: {c.text}" for c in required)
    for members in groups.values():
        ids = ", ".join(c.id for c in members)
        lines.append(f"Inclusion criteria, alternatives (at least one of {ids} must be met):")
        lines.extend(f"- {c.id}: {c.text}" for c in members)
    if exclusions:
        lines.append("Exclusion criteria (any one that applies excludes the record):")
        lines.extend(f"- {c.id}: {c.text}" for c in exclusions)
    if notes:
        lines.append("Notes from the review authors (context for the criteria above; no verdict):")
        lines.extend(f"- {c.text}" for c in notes)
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
    version: int | None = None,
):
    """One record through one strategy. Returns (ScreeningResult, CallTrace); raises
    StructuredOutputError or LLMCallError, never returns a default."""
    decidable = criteria.decidable()
    variables = {
        "research_question": (review.research_question or "").strip(),
        "criteria": criteria_block(decidable, criteria.notes()),
        "title": record.title.strip(),
        "abstract": abstract_text(record),
    }
    if strategy == "few_shot":
        if not examples:
            raise ValueError("few_shot needs examples")
        if any(ex.review_key == review.key for ex in examples):
            raise ValueError(f"a few-shot example comes from the target review {review.key}")
        variables["examples"] = examples_block(examples)
    name, default_version = PROMPTS[strategy]
    version = version or default_version
    ids = [c.id for c in decidable]
    schema = reply_schema(ids, with_decision=strategy != "criteria")
    reply, trace = provider.generate(name, version, variables, schema, check=check_ids(ids))
    verdicts = reply.criteria.model_dump()
    if strategy == "criteria":
        decision = decide_from_verdicts(decidable, verdicts)
        model_decision = None
    else:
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
    version: int | None = None,
):
    """The (name, version, variables, schema) `screen` would send, for the spend gate."""
    variables = {
        "research_question": (review.research_question or "").strip(),
        "criteria": criteria_block(criteria.decidable(), criteria.notes()),
        "title": record.title.strip(),
        "abstract": abstract_text(record),
    }
    if strategy == "few_shot":
        variables["examples"] = examples_block(examples)
    name, default_version = PROMPTS[strategy]
    version = version or default_version
    ids = [c.id for c in criteria.decidable()]
    return name, version, variables, reply_schema(ids, with_decision=strategy != "criteria")
