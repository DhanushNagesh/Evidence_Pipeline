"""Raw PubMed XML and Europe PMC JSON into `CorpusRecord`s, with every rejection counted.

`Record` (D16) raises on a DOI that does not normalize and requires a title. Both cases are
handled here before construction: a bad DOI is dropped and the record kept, a record with no
usable title is rejected. Each is listed in the `NormalizeReport`, so nothing disappears silently.
"""

import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field, ValidationError

from evidence.schemas import Record, normalize_doi

# A tag is "<" or "</" directly followed by a letter. "p < 0.05" and "p<0.05" are not tags.
# Fragile: "a<b and c>d" (a letter right after "<" and a ">" later) is read as a tag and removed.
_TAG = re.compile(r"</?([A-Za-z][A-Za-z0-9:_.-]*)(?:\s[^<>]*)?/?>")
# Inline formatting tags vanish without a space, so "CO<sub>2</sub>" reads "CO2" as PubMed XML
# text does; any other tag (<h4>, <p>, <br/>) becomes a space so words do not run together.
# JATS namespace prefixes are ignored: <jats:italic> is <italic>.
_INLINE_TAGS = {
    "b",
    "bold",
    "em",
    "i",
    "italic",
    "monospace",
    "sc",
    "small",
    "span",
    "strong",
    "sub",
    "sup",
    "tt",
    "u",
    "underline",
}
_SPACE = re.compile(r"\s+")
_YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
# PubMed reference types that point at a related article. "Cites" is a bibliography entry, not a
# relation between two versions of one paper, so it is left out.
_LINK_TYPES_SKIP = {"Cites"}


class CorpusRecord(Record):
    """A `Record` plus what dedup and labeling need: a stable key, publication types, links."""

    source_id: str = Field(description="'pubmed:<pmid>' or 'europepmc:<SRC>:<id>'")
    first_author: str | None = Field(default=None, description="First author's surname as given")
    pub_types: list[str] = Field(default_factory=list)
    links: list[tuple[str, str]] = Field(
        default_factory=list,
        description="(relation, PMID) pairs, e.g. ('ErratumFor', '38000001').",
    )
    raw_file: str


@dataclass
class NormalizeReport:
    seen: Counter = field(default_factory=Counter)
    kept: Counter = field(default_factory=Counter)
    rejected: list[dict] = field(default_factory=list)
    doi_dropped: list[dict] = field(default_factory=list)
    pmcid_dropped: list[dict] = field(default_factory=list)
    year_dropped: list[dict] = field(default_factory=list)
    title_from_fallback: list[dict] = field(default_factory=list)
    duplicate_source_id: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "seen": dict(self.seen),
            "kept": dict(self.kept),
            "rejected": len(self.rejected),
            "rejected_by_reason": dict(Counter(r["reason"] for r in self.rejected)),
            "doi_dropped": len(self.doi_dropped),
            "pmcid_dropped": len(self.pmcid_dropped),
            "year_dropped": len(self.year_dropped),
            "title_from_fallback": len(self.title_from_fallback),
            "duplicate_source_id": len(self.duplicate_source_id),
        }


def clean_text(value: str | None) -> str | None:
    """Strip HTML/JATS tags, decode entities, NFKC-normalize, collapse whitespace.

    Tags are stripped before and after unescaping: the first pass removes real markup while
    "&lt;" still protects a literal "<" in the text, the second removes markup that arrived
    double-escaped ("&lt;i&gt;"). Blank becomes None.
    """
    if value is None:
        return None
    text = _TAG.sub(_tag_replacement, value)
    text = html.unescape(text)
    text = _TAG.sub(_tag_replacement, text)
    text = unicodedata.normalize("NFKC", text)
    text = _SPACE.sub(" ", text).strip()
    return text or None


def _tag_replacement(match: re.Match) -> str:
    return "" if match.group(1).rsplit(":", 1)[-1].lower() in _INLINE_TAGS else " "


def _fold(value: str) -> str:
    """Casefold and drop accents: 'García' -> 'garcia'."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def title_key(title: str | None) -> str:
    """Matching form of a title: folded, punctuation (all dash variants included) to spaces.

    'Robot‐assisted (da Vinci®) surgery.' and 'Robot-assisted da Vinci surgery' both become
    'robot assisted da vinci surgery'. Not handled: spelled-out vs symbol forms ('β' vs 'beta').
    """
    if not title:
        return ""
    folded = _fold(clean_text(title) or "")
    words = re.sub(r"[\W_]+", " ", folded)
    return _SPACE.sub(" ", words).strip()


def surname_key(surname: str | None) -> str | None:
    """Matching form of a surname: "O'Brien" -> 'obrien', 'García-López' -> 'garcialopez'."""
    if not surname:
        return None
    key = re.sub(r"[\W_]+", "", _fold(surname))
    return key or None


def _itertext(el: ET.Element | None) -> str | None:
    return "".join(el.itertext()) if el is not None else None


def _year(*candidates: str | None) -> int | None:
    for c in candidates:
        if c:
            m = _YEAR.search(c)
            if m:
                return int(m.group(1))
    return None


@dataclass
class _Raw:
    """Source fields before identifier validation."""

    source: str
    source_id: str
    title: str | None
    title_fallback: str | None = None
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    first_author: str | None = None
    year: int | None = None
    journal: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    pub_types: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)


def _build(raw: _Raw, raw_file: str, report: NormalizeReport) -> CorpusRecord | None:
    report.seen[raw.source] += 1
    ref = {"source_id": raw.source_id, "raw_file": raw_file}
    title = clean_text(raw.title)
    if not title and raw.title_fallback:
        title = clean_text(raw.title_fallback)
        if title:
            report.title_from_fallback.append(ref)
    if not title:
        report.rejected.append(ref | {"reason": "no title"})
        return None
    doi = raw.doi
    try:
        doi = normalize_doi(doi)
    except ValueError:
        report.doi_dropped.append(ref | {"doi": doi})
        doi = None
    pmcid = raw.pmcid
    if pmcid and not re.fullmatch(r"(?i)(PMC)?\d+", pmcid.strip()):
        report.pmcid_dropped.append(ref | {"pmcid": pmcid})
        pmcid = None
    year = raw.year
    if year is not None and not 1800 <= year <= 2100:
        report.year_dropped.append(ref | {"year": year})
        year = None
    try:
        record = CorpusRecord(
            source=raw.source,
            source_id=raw.source_id,
            pmid=raw.pmid,
            pmcid=pmcid,
            doi=doi,
            title=title,
            abstract=clean_text(raw.abstract),
            authors=raw.authors,
            first_author=clean_text(raw.first_author),
            year=year,
            journal=clean_text(raw.journal),
            pub_types=raw.pub_types,
            links=raw.links,
            raw_file=raw_file,
        )
    except ValidationError as exc:
        reason = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors())
        report.rejected.append(ref | {"reason": f"invalid: {reason}"})
        return None
    return record


def _pubmed_author(au: ET.Element) -> tuple[str | None, str | None]:
    """(display name, surname). A collective author has no surname."""
    last = au.findtext("LastName")
    if last:
        initials = au.findtext("Initials") or ""
        return f"{last} {initials}".strip(), last
    collective = _itertext(au.find("CollectiveName"))
    return (clean_text(collective), None) if collective else (None, None)


def _pubmed_abstract(parent: ET.Element) -> str | None:
    parts = []
    for node in parent.findall("Abstract/AbstractText"):
        text = clean_text(_itertext(node))
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts) or None


def _parse_pubmed_article(art: ET.Element) -> _Raw | None:
    if art.tag == "PubmedArticle":
        mc = art.find("MedlineCitation")
        a = mc.find("Article")
        pmid = mc.findtext("PMID")
        authors_el = a.findall("AuthorList/Author")
        journal_issue = a.find("Journal/JournalIssue/PubDate")
        year = _year(
            journal_issue.findtext("Year") if journal_issue is not None else None,
            journal_issue.findtext("MedlineDate") if journal_issue is not None else None,
            a.findtext("ArticleDate/Year"),
        )
        ids = art.find("PubmedData/ArticleIdList")
        doi = None
        pmcid = None
        if ids is not None:
            doi = ids.findtext("ArticleId[@IdType='doi']")
            pmcid = ids.findtext("ArticleId[@IdType='pmc']")
        if not doi:
            for loc in a.findall("ELocationID[@EIdType='doi']"):
                if loc.get("ValidYN", "Y") == "Y":
                    doi = loc.text
                    break
        links = [
            (cc.get("RefType"), cc.findtext("PMID"))
            for cc in mc.findall("CommentsCorrectionsList/CommentsCorrections")
            if cc.get("RefType") not in _LINK_TYPES_SKIP and cc.findtext("PMID")
        ]
        raw = _Raw(
            source="pubmed",
            source_id=f"pubmed:{pmid}",
            title=_itertext(a.find("ArticleTitle")),
            title_fallback=_itertext(a.find("VernacularTitle")),
            abstract=_pubmed_abstract(a),
            year=year,
            journal=a.findtext("Journal/Title"),
            pmid=pmid,
            pmcid=pmcid,
            doi=doi,
            pub_types=[t.text for t in a.findall("PublicationTypeList/PublicationType") if t.text],
            links=[(t, p.strip()) for t, p in links],
        )
    elif art.tag == "PubmedBookArticle":
        bd = art.find("BookDocument")
        pmid = bd.findtext("PMID")
        authors_el = bd.findall("AuthorList/Author")
        raw = _Raw(
            source="pubmed",
            source_id=f"pubmed:{pmid}",
            title=_itertext(bd.find("ArticleTitle")),
            title_fallback=_itertext(bd.find("Book/BookTitle")),
            abstract=_pubmed_abstract(bd),
            year=_year(bd.findtext("Book/PubDate/Year"), bd.findtext("Book/PubDate/MedlineDate")),
            journal=_itertext(bd.find("Book/BookTitle")),
            pmid=pmid,
            pub_types=[t.text for t in bd.findall("PublicationType") if t.text],
        )
    else:
        return None
    valid = [au for au in authors_el if au.get("ValidYN", "Y") == "Y"]
    for i, au in enumerate(valid):
        name, surname = _pubmed_author(au)
        if name:
            raw.authors.append(name)
        if i == 0:
            raw.first_author = surname  # None when the first author is a collective
    return raw


def parse_pubmed(body: bytes, raw_file: str, report: NormalizeReport) -> Iterator[CorpusRecord]:
    for art in ET.fromstring(body):
        raw = _parse_pubmed_article(art)
        if raw is None:
            continue
        record = _build(raw, raw_file, report)
        if record is not None:
            yield record


def _epmc_raw(r: dict) -> _Raw:
    src, rid = r.get("source"), r.get("id")
    authors, first = [], None
    for i, au in enumerate((r.get("authorList") or {}).get("author") or []):
        last = au.get("lastName")
        if last:
            authors.append(f"{last} {au.get('initials') or ''}".strip())
        elif au.get("collectiveName") or au.get("fullName"):
            authors.append(au.get("collectiveName") or au.get("fullName"))
        if i == 0:
            first = last
    if not authors and r.get("authorString"):
        # "Smith J, Doe A." -> surname is the first author's text before the initials.
        head = r["authorString"].split(",")[0].strip().rstrip(".")
        first = re.sub(r"\s+[A-Z]{1,3}$", "", head) or None
        authors = [a.strip().rstrip(".") for a in r["authorString"].split(",") if a.strip()]
    journal_info = r.get("journalInfo") or {}
    links = []
    for cc in (r.get("commentCorrectionList") or {}).get("commentCorrection") or []:
        if cc.get("source") == "MED" and cc.get("id"):
            links.append((cc.get("type") or "", str(cc["id"])))
    return _Raw(
        source="europepmc",
        source_id=f"europepmc:{src}:{rid}",
        title=r.get("title"),
        abstract=r.get("abstractText"),
        authors=authors,
        first_author=first,
        year=_year(str(r.get("pubYear") or ""), str(journal_info.get("yearOfPublication") or "")),
        journal=(journal_info.get("journal") or {}).get("title")
        or (r.get("bookOrReportDetails") or {}).get("publisher"),
        pmid=r.get("pmid"),
        pmcid=r.get("pmcid"),
        doi=r.get("doi"),
        pub_types=list((r.get("pubTypeList") or {}).get("pubType") or []),
        links=links,
    )


def parse_europepmc(body: bytes, raw_file: str, report: NormalizeReport) -> Iterator[CorpusRecord]:
    for r in json.loads(body)["resultList"]["result"]:
        record = _build(_epmc_raw(r), raw_file, report)
        if record is not None:
            yield record


def normalize_files(
    pubmed_files: Iterable[Path], europepmc_files: Iterable[Path]
) -> tuple[list[CorpusRecord], NormalizeReport]:
    """All records from the given raw files. A source_id seen twice keeps its first record."""
    report = NormalizeReport()
    records: dict[str, CorpusRecord] = {}
    batches = [(p, parse_pubmed) for p in pubmed_files] + [
        (p, parse_europepmc) for p in europepmc_files
    ]
    for path, parse in batches:
        for record in parse(path.read_bytes(), path.name, report):
            if record.source_id in records:
                report.duplicate_source_id.append(record.source_id)
                continue
            records[record.source_id] = record
            report.kept[record.source] += 1
    return list(records.values()), report
