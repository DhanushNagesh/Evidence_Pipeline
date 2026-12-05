"""Criteria parsing: ids assigned in code, contradictions raise, the YAML round trip."""

import json

import pytest

from evidence.llm.base import StructuredOutputError
from evidence.schemas import Review
from evidence.screening import criteria as cr
from tests.test_llm import Scripted

REVIEW = Review(
    key="Demo_2024",
    title="Robotic hernia repair",
    research_question="Does robotic repair shorten stay?",
    doi="10.1000/demo",
    eligibility_criteria_text="Adults having inguinal hernia repair. RCTs only.17 Excluded: "
    "non-English papers; case reports.",
    split="train",
)


def item(kind, text, why="decidable", role="required"):
    return {"kind": kind, "text": text, "not_decidable_because": why, "role": role}


def test_parse_assigns_ids_and_flags_undecidable(tmp_path):
    reply = json.dumps(
        {
            "criteria": [
                item("exclusion", "Non-English papers", "language"),
                item("inclusion", "Adults having inguinal hernia repair"),
                item("exclusion", "Case reports"),
                item("inclusion", "RCTs only"),
            ]
        }
    )
    rc = cr.parse_review(Scripted([reply]), REVIEW)
    assert [(c.id, c.text) for c in rc.criteria] == [
        ("I1", "Adults having inguinal hernia repair"),
        ("I2", "RCTs only"),
        ("E1", "Non-English papers"),
        ("E2", "Case reports"),
    ]
    assert [c.id for c in rc.decidable()] == ["I1", "I2", "E2"]
    assert rc.not_decidable_because == {"E1": "language"}
    assert rc.source_overlap["I1"] == 1.0
    path = cr.save(rc, tmp_path)
    assert cr.load("Demo_2024", tmp_path) == rc
    assert "source_text" in path.read_text()


@pytest.mark.parametrize(
    "items",
    [
        [item("inclusion", "Non-English", "language")],
        [
            {
                "kind": "inclusion",
                "text": "Adults",
                "abstract_decidable": True,
                "not_decidable_because": "decidable",
            }
        ],
        [item("inclusion", "   ")],
        [],
    ],
)
def test_undecidable_only_extra_field_or_empty_parse_raises(items):
    with pytest.raises(StructuredOutputError):
        cr.parse_review(Scripted([json.dumps({"criteria": items})]), REVIEW)


def test_source_overlap_flags_invented_wording():
    assert cr.source_overlap("RCTs only", REVIEW.eligibility_criteria_text) == 1.0
    assert cr.source_overlap("Published after 2010", REVIEW.eligibility_criteria_text) == 0.0


def test_parse_schema_is_openai_strict():
    from evidence.llm.openai_provider import strict_schema

    strict_schema(cr.CriteriaParse.model_json_schema())


def test_roles_notes_and_exclusion_alternatives():
    reply = json.dumps(
        {
            "criteria": [
                item("inclusion", "Adults having inguinal hernia repair", role="any_of_1"),
                item("inclusion", "RCTs only", role="any_of_1"),
                item("inclusion", "Adults means 18 or older", role="note"),
                item("exclusion", "Case reports", role="any_of_2"),
            ]
        }
    )
    rc = cr.parse_review(Scripted([reply]), REVIEW)
    roles = {c.id: c.role for c in rc.criteria}
    assert roles == {"I1": "any_of_1", "I2": "any_of_1", "I3": "note", "E1": "required"}
    assert [c.id for c in rc.decidable()] == ["I1", "I2", "E1"]
    assert [c.id for c in rc.notes()] == ["I3"]


def test_only_notes_raise():
    reply = json.dumps({"criteria": [item("inclusion", "Adults means 18+", role="note")]})
    with pytest.raises(StructuredOutputError):
        cr.parse_review(Scripted([reply]), REVIEW)
