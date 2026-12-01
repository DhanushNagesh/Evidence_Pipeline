import pytest
from pydantic import ValidationError

from evidence.schemas import Criterion, Record, Review, normalize_doi


@pytest.mark.parametrize(
    "raw",
    [
        "10.1197/jamia.M1929",
        "10.1197/JAMIA.M1929",
        "  10.1197/jamia.M1929  ",
        "https://doi.org/10.1197/jamia.M1929",
        "http://doi.org/10.1197/jamia.M1929",
        "https://dx.doi.org/10.1197/jamia.M1929",
        "HTTPS://DOI.ORG/10.1197/jamia.M1929",
        "doi:10.1197/jamia.M1929",
        "DOI: 10.1197/jamia.M1929",
    ],
)
def test_doi_forms_normalize_to_one_key(raw):
    assert normalize_doi(raw) == "10.1197/jamia.m1929"


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_blank_doi_is_none(raw):
    assert normalize_doi(raw) is None


@pytest.mark.parametrize("raw", ["not a doi", "https://example.org/10.1/x", "DOI 10.1/x"])
def test_non_doi_raises(raw):
    with pytest.raises(ValueError, match="not a DOI"):
        normalize_doi(raw)


def _record(**overrides):
    fields = {"title": "A title", "source": "pubmed"} | overrides
    return Record(**fields)


def test_record_normalizes_identifiers():
    # DOI and PMID are Cohen et al. 2006 (verification.md section 7); the other two are synthetic.
    r = _record(
        doi="https://doi.org/10.1197/JAMIA.M1929",
        openalex_id="https://openalex.org/w1234567890",
        pmid=16357352,
        pmcid="7654321",
    )
    assert r.doi == "10.1197/jamia.m1929"
    assert r.openalex_id == "W1234567890"
    assert r.pmid == "16357352"
    assert r.pmcid == "PMC7654321"


def test_record_blank_ids_become_none():
    r = _record(doi="", openalex_id=" ", pmid="", pmcid="")
    assert (r.doi, r.openalex_id, r.pmid, r.pmcid) == (None, None, None, None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pmid", "PMID:123"),
        ("pmcid", "PMCX12"),
        ("openalex_id", "A12345"),
        ("doi", "garbage"),
        ("source", "scopus"),
        ("year", 202),
        ("title", ""),
    ],
)
def test_record_rejects_bad_values(field, value):
    with pytest.raises(ValidationError):
        _record(**{field: value})


def test_record_rejects_unknown_field():
    with pytest.raises(ValidationError, match="abstact"):
        _record(abstact="typo in the field name")


def test_review_normalizes_doi_and_checks_split():
    review = Review(
        key="Example_2024",
        title="A review",
        doi="doi:10.1000/XYZ",
        eligibility_criteria_text="Include RCTs.",
        split="train",
    )
    assert review.doi == "10.1000/xyz"
    with pytest.raises(ValidationError):
        Review(**(review.model_dump() | {"split": "validation"}))


def test_criterion_kind_is_inclusion_or_exclusion():
    assert Criterion(id="I1", kind="inclusion", text="Adults").kind == "inclusion"
    with pytest.raises(ValidationError):
        Criterion(id="X1", kind="maybe", text="Adults")
