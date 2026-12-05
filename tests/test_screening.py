"""LLM screener strategies, the criteria rule, id checks, metrics, and the sealed test path."""

import json

import pytest

from eval import screening as ev
from evidence.llm.base import StructuredOutputError
from evidence.schemas import Criterion, Record, Review
from evidence.screening import llm as sl
from evidence.screening.criteria import ReviewCriteria
from tests.test_llm import Scripted

REVIEW = Review(
    key="Demo_2024",
    title="Robotic hernia repair",
    research_question="Does robotic repair shorten stay?",
    eligibility_criteria_text="Adults. RCTs. Not case reports. English only.",
    split="train",
)
CRIT = ReviewCriteria(
    review_key="Demo_2024",
    review_doi=None,
    produced_by="test",
    criteria=[
        Criterion(id="I1", kind="inclusion", text="Adults"),
        Criterion(id="I2", kind="inclusion", text="RCTs"),
        Criterion(id="E1", kind="exclusion", text="Case reports"),
        Criterion(id="E2", kind="exclusion", text="Not in English", abstract_decidable=False),
    ],
    not_decidable_because={"E2": "language"},
    source_overlap={},
    source_text="Adults. RCTs. Not case reports. English only.",
)
RECORD = Record(
    title="A randomized trial in adults", abstract="We randomized 80 adults.", source="synergy"
)
DECIDABLE = [c for c in CRIT.criteria if c.abstract_decidable]


def verdicts(**v):
    return dict(v)


@pytest.mark.parametrize(
    ("v", "expected"),
    [
        ({"I1": "met", "I2": "met", "E1": "not_met"}, "include"),
        ({"I1": "met", "I2": "not_met", "E1": "not_met"}, "exclude"),
        ({"I1": "met", "I2": "met", "E1": "met"}, "exclude"),
        ({"I1": "unclear", "I2": "met", "E1": "not_met"}, "uncertain"),
        ({"I1": "met", "I2": "met", "E1": "unclear"}, "uncertain"),
        ({"I1": "unclear", "I2": "not_met", "E1": "unclear"}, "exclude"),
    ],
)
def test_decide_from_verdicts(v, expected):
    assert sl.decide_from_verdicts(DECIDABLE, v) == expected


def test_criteria_strategy_decides_in_code_and_hides_undecidable_criteria():
    reply = {"criteria": verdicts(I1="met", I2="met", E1="unclear"), "reason": "r"}
    p = Scripted([json.dumps(reply)])
    res, _ = sl.screen(p, "criteria", REVIEW, CRIT, RECORD)
    assert res.decision == "uncertain" and res.model_decision is None
    sent = sl.request(p, "criteria", REVIEW, CRIT, RECORD)[2]
    assert "E2" not in sent["criteria"] and "I1: Adults" in sent["criteria"]


def test_zero_shot_keeps_the_model_decision():
    reply = {
        "decision": "exclude",
        "criteria": verdicts(I1="met", I2="not_met", E1="not_met"),
        "reason": "not an RCT",
    }
    res, _ = sl.screen(Scripted([json.dumps(reply)]), "zero_shot", REVIEW, CRIT, RECORD)
    assert res.decision == res.model_decision == "exclude"


@pytest.mark.parametrize(
    "ids",
    [
        {"I1": "met", "I2": "met"},  # missing E1
        {"I1": "met", "I2": "met", "E1": "not_met", "E2": "not_met"},  # undecidable one returned
        {"I1": "met", "I2": "met", "E1": "not_met", "exclusion": "met"},  # invented
    ],
)
def test_wrong_criterion_ids_fail_the_schema(ids):
    reply = {"decision": "include", "criteria": verdicts(**ids), "reason": "r"}
    with pytest.raises(StructuredOutputError) as info:
        sl.screen(Scripted([json.dumps(reply)]), "zero_shot", REVIEW, CRIT, RECORD)
    assert info.value.trace.error_kind == "validation"


def test_schema_has_exactly_the_review_ids_and_check_ids_backs_it():
    schema = sl.reply_schema(["I1", "I2", "E1"], with_decision=True).model_json_schema()
    inner = schema["$defs"]["CriterionVerdicts"]
    assert inner["required"] == ["I1", "I2", "E1"] and inner["additionalProperties"] is False
    other = sl.reply_schema(["I1"], with_decision=False)
    reply = other.model_validate({"criteria": {"I1": "met"}, "reason": "r"})
    with pytest.raises(ValueError):
        sl.check_ids(["I1", "I2"])(reply)


def test_few_shot_refuses_an_example_from_the_target_review():
    ex = sl.FewShotExample(
        review_key="Demo_2024",
        research_question="q",
        record_title="t",
        record_abstract="a",
        expert_decision="include",
    )
    with pytest.raises(ValueError, match="target review"):
        sl.screen(Scripted([]), "few_shot", REVIEW, CRIT, RECORD, [ex])


def test_screening_schemas_are_openai_strict():
    from evidence.llm.openai_provider import strict_schema

    strict_schema(sl.reply_schema(["I1", "E1"], with_decision=True).model_json_schema())
    strict_schema(sl.reply_schema(["I1", "E1"], with_decision=False).model_json_schema())


def test_outcome_rows_counts_failures_as_sent_to_a_human():
    items = [
        {"label": True, "label_abstract": True, "pred": True, "decision": "include"},
        {"label": True, "label_abstract": True, "pred": None, "decision": None},  # failed
        {"label": True, "label_abstract": True, "pred": False, "decision": "exclude"},
        {"label": False, "label_abstract": True, "pred": True, "decision": "uncertain"},
        {"label": False, "label_abstract": False, "pred": False, "decision": "exclude"},
    ]
    row = ev.outcome_rows(items)
    assert row["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert row["failed"] == 1 and row["uncertain"] == 1
    assert row["recall"] == pytest.approx(2 / 3, abs=1e-4)
    # Against the abstract label, record 4 is a true positive.
    assert row["vs_abstract_label"]["confusion"] == {"tp": 3, "fp": 0, "fn": 1, "tn": 1}


def test_population_weighted_precision():
    items = [
        {"label": True, "label_abstract": None, "pred": True, "weight": 1.0},
        {"label": False, "label_abstract": None, "pred": True, "weight": 9.0},
        {"label": False, "label_abstract": None, "pred": False, "weight": 9.0},
    ]
    row = ev.outcome_rows(items)
    assert row["precision"] == 0.5
    assert row["precision_population_weighted"] == pytest.approx(0.1)


def test_dev_sample_keeps_all_includes_and_caps_size():
    import random

    from evidence.splits import LabeledRecord

    pool = [
        LabeledRecord(
            record=Record(title=f"t{i}", source="synergy"),
            label_included=i < 5,
            label_abstract_included=None,
        )
        for i in range(1000)
    ]
    sample, w = ev.dev_sample(pool, random.Random(0))
    assert len(sample) == ev.DEV_SAMPLE_MAX
    assert sum(p.label_included for p in sample) == 5
    assert w == pytest.approx(995 / 395)
    again, _ = ev.dev_sample(pool, random.Random(0))
    assert [p.record.title for p in again] == [p.record.title for p in sample]


def test_test_run_refuses_before_reading_test_data(monkeypatch):
    """Without --final, or without a committed frozen cascade, no test pool is read or scored."""
    from eval.retrieval import FrozenConfigError
    from evidence.splits import SealedSplitError

    def boom(*a, **k):
        raise AssertionError("stage A scored a test pool")

    monkeypatch.setattr(ev, "review_scores", boom)
    from pydantic import ValidationError

    # FrozenConfigError: not committed; ValidationError: committed but the screener block is
    # missing; SealedSplitError: final=False. Each stops before any test record is read.
    with pytest.raises((FrozenConfigError, SealedSplitError, FileNotFoundError, ValidationError)):
        ev.run_test(final=False, confirm_spend=False)
    with pytest.raises(SystemExit):
        ev.main(["--split", "test"])
    with pytest.raises(SystemExit):
        ev.main(["--split", "dev", "--final"])


def test_test_run_needs_final_even_with_a_committed_config(monkeypatch):
    from evidence.splits import SealedSplitError

    monkeypatch.setattr(ev, "frozen_commit", lambda path: "abc")
    monkeypatch.setattr(ev, "review_scores", lambda *a, **k: pytest.fail("scored a test pool"))
    if not ev.CASCADE_PATH.exists():
        pytest.skip("no frozen cascade yet")
    try:
        ev.load_frozen()
    except Exception:
        pytest.skip("cascade.yaml has no screener block yet")
    with pytest.raises(SealedSplitError):
        ev.run_test(final=False, confirm_spend=False)


GROUPED = [
    Criterion(id="I1", kind="inclusion", text="Children", role="required"),
    Criterion(id="I2", kind="inclusion", text="Diagnosed DCD", role="any_of_1"),
    Criterion(id="I3", kind="inclusion", text="Probable DCD by questionnaire", role="any_of_1"),
    Criterion(id="E1", kind="exclusion", text="Case reports"),
]


@pytest.mark.parametrize(
    ("v", "expected"),
    [
        ({"I1": "met", "I2": "not_met", "I3": "met", "E1": "not_met"}, "include"),
        ({"I1": "met", "I2": "not_met", "I3": "unclear", "E1": "not_met"}, "uncertain"),
        ({"I1": "met", "I2": "not_met", "I3": "not_met", "E1": "not_met"}, "exclude"),
        ({"I1": "not_met", "I2": "met", "I3": "met", "E1": "not_met"}, "exclude"),
        ({"I1": "met", "I2": "met", "I3": "met", "E1": "met"}, "exclude"),
    ],
)
def test_any_of_group_needs_one_member(v, expected):
    assert sl.decide_from_verdicts(GROUPED, v) == expected


def test_notes_are_shown_without_ids_and_never_judged():
    crit = CRIT.model_copy(
        update={
            "criteria": [
                *CRIT.criteria,
                Criterion(id="I3", kind="inclusion", text="Adults means 18 or older", role="note"),
            ]
        }
    )
    sent = sl.request(Scripted([]), "zero_shot", REVIEW, crit, RECORD)[2]["criteria"]
    assert "- Adults means 18 or older" in sent and "I3" not in sent
    with pytest.raises(ValueError):
        sl.decide_from_verdicts(crit.criteria, {})
    block = sl.criteria_block(GROUPED)
    assert "at least one of I2, I3 must be met" in block


def _res(recall, kept):
    return {"macro": {"recall": recall, "kept_share": kept}}


def test_select_lowest_kept_share_above_the_floor():
    results = {"a@1": _res(0.95, 0.80), "b@1": _res(0.91, 0.40), "c@1": _res(0.85, 0.20)}
    sel = ev.select(results, floor=0.90)
    assert (
        sel["chosen"] == "b@1"
        and sel["floor_met"]
        and sorted(sel["meeting_floor"])
        == [
            "a@1",
            "b@1",
        ]
    )


def test_select_falls_back_to_highest_recall_and_says_so():
    sel = ev.select({"a@1": _res(0.80, 0.30), "b@1": _res(0.85, 0.90)}, floor=0.90)
    assert sel["chosen"] == "b@1" and not sel["floor_met"] and "adds little" in sel["note"]


def test_parse_candidate():
    assert sl.parse_candidate("criteria@3") == ("criteria", 3)
    assert sl.parse_candidate("zero_shot") == ("zero_shot", sl.PROMPTS["zero_shot"][1])
    with pytest.raises(ValueError):
        sl.parse_candidate("vibes@1")


def test_run_many_returns_errors_in_order_and_raises_on_a_stall():
    import threading

    from evidence.screening.runner import StalledRunError, run_many

    def fn(x):
        if x == 2:
            raise ValueError("bad")
        return x * 10

    out = run_many(fn, [1, 2, 3], workers=2)
    assert [(i, r) for i, r, _ in out] == [(1, 10), (2, None), (3, 30)]
    assert isinstance(out[1][2], ValueError)

    release = threading.Event()
    with pytest.raises(StalledRunError):
        run_many(lambda x: release.wait(5), [1], workers=1, stall_seconds=0.2)
    release.set()


def test_run_many_stops_on_quota_exhaustion():
    from evidence.llm.base import QuotaExhaustedError
    from evidence.screening.runner import run_many

    def fn(x):
        if x == 3:
            raise QuotaExhaustedError("OpenAI quota exhausted")
        return x

    with pytest.raises(QuotaExhaustedError):
        run_many(fn, range(10), workers=1)
