"""Load SYNERGY+ reviews, works, and expert labels into Postgres.

Reads the raw files `synergy get` downloaded (`labels.csv`, `metadata*.json`, `works_*.zip`), not
its CSV export: the export leaves out the works the abstract/OA filter dropped and their PMIDs,
which the profile and the recall ceiling need. Ingest still refuses to run until the export
exists, because only `synergy get` shows the dataset's legal note; the package's Python API
reconstructs plaintext abstracts without showing it.

Run: uv run python -m evidence.ingest.synergy
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from pydantic import BaseModel, ValidationError

from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.schemas import Record, normalize_doi

# Pinned so a silent upstream bump can't change results. The package ships TEST_SPLIT, so its
# version is pinned exactly in pyproject.toml too. The data folder the package downloads into
# (`synergy-dataset-plus/`) carries no version, so verify_source() checks every file against the
# v3.0 file listing instead of trusting the folder name. Dataverse v3.1 (2026-11-12) has the same
# 622 files with the same SHA-1s as v3.0; only its preprint link changed.
SYNERGY_PACKAGE_VERSION = "2.2"
SYNERGY_DATA_VERSION = "3.0"

# Hardcoded in synergy_dataset.base (SYNERGY_ROOT); `synergy get -o` moves only the CSV export.
DEFAULT_SOURCE_ROOT = Path.home() / ".synergy_dataset_source"
SOURCE_SUBDIR = "synergy-dataset-plus"
EXPORT_DIR = PROJECT_ROOT / "data" / "synergy" / "export"
MANIFEST_PATH = PROJECT_ROOT / "data" / f"synergy_plus_v{SYNERGY_DATA_VERSION}_manifest.json"

_PUBMED_URL = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/", re.IGNORECASE)
_OPENALEX_URL = re.compile(r"^https?://openalex\.org/", re.IGNORECASE)

# The first three are the package's export filter; no_title is ours (D22).
DROP_REASONS = ("not_in_works", "not_open_access", "no_valid_abstract", "no_title")


class SourceError(RuntimeError):
    """The local SYNERGY+ files are missing, unaccepted, or not the pinned version."""


def source_dir(root: Path = DEFAULT_SOURCE_ROOT) -> Path:
    return root / SOURCE_SUBDIR


def require_export(export_dir: Path = EXPORT_DIR) -> Path:
    """Path of the export's review_metadata.csv. Raises if `synergy get` has not been run."""
    path = export_dir / "metadata" / "review_metadata.csv"
    if not path.exists():
        raise SourceError(
            f"{path} not found. Run `SYNERGY_VERSION={SYNERGY_DATA_VERSION} uv run synergy get "
            f"-o {export_dir}` and read and accept its legal prompt "
            "yourself first. Never pass --ignore-legal."
        )
    return path


def check_package_version() -> None:
    import synergy_dataset

    if synergy_dataset.__version__ != SYNERGY_PACKAGE_VERSION:
        raise SourceError(
            f"synergy-dataset {synergy_dataset.__version__} installed, "
            f"{SYNERGY_PACKAGE_VERSION} pinned; TEST_SPLIT may differ"
        )


def verify_source(src: Path, manifest_path: Path = MANIFEST_PATH) -> int:
    """Check every file in the pinned manifest exists in `src` with the listed size and SHA-1.

    Returns the number of files checked. Hashing 1.5 GB takes a few seconds.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for rel, expected in manifest["files"].items():
        path = src / rel
        if not path.exists():
            bad.append(f"missing {rel}")
            continue
        if path.stat().st_size != expected["size"]:
            bad.append(f"size differs {rel}")
            continue
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected["sha1"]:
            bad.append(f"sha1 differs {rel}")
    if bad:
        shown = "; ".join(bad[:5])
        raise SourceError(
            f"{len(bad)} files differ from the v{manifest['version']} manifest: {shown}"
        )
    return len(manifest["files"])


def openalex_short(value: str) -> str:
    short = _OPENALEX_URL.sub("", value.strip()).upper()
    if not re.fullmatch(r"W\d+", short):
        raise SourceError(f"not an OpenAlex work id: {value!r}")
    return short


@dataclass
class Anomalies:
    """Values ingest changed or dropped, by kind. Each is reported in the profile."""

    # Reported even when zero, so "none happened" is a number, not a missing key.
    KINDS = (
        "doi_invalid_nulled",
        "doi_percent_encoded_kept",
        "pmid_invalid_nulled",
        "year_out_of_range_nulled",
        "duplicate_label_rows_skipped",
        "duplicate_works_skipped",
        "exported_without_title_dropped",
        "exported_without_title_dropped_included",
        "not_open_access_with_abstract_in_files",
    )

    counts: Counter = field(default_factory=Counter)

    def add(self, kind: str, n: int = 1) -> None:
        if kind not in self.KINDS:
            raise KeyError(kind)
        self.counts[kind] += n

    def as_dict(self, extra: dict[str, int] | None = None) -> dict[str, int]:
        return {k: self.counts.get(k, 0) for k in self.KINDS} | (extra or {})


def clean_doi(value: str | None, anomalies: Anomalies) -> str | None:
    """D16 policy for SYNERGY+: a DOI that doesn't normalize to `10.` is nulled and counted.

    The record is kept, because its OpenAlex id is the join key and its label still counts.
    """
    try:
        doi = normalize_doi(value)
    except ValueError:
        anomalies.add("doi_invalid_nulled")
        return None
    if doi and "%" in doi:
        anomalies.add("doi_percent_encoded_kept")
    return doi


def clean_pmid(value: str | None, anomalies: Anomalies) -> str | None:
    """labels.csv stores PMIDs as `https://pubmed.ncbi.nlm.nih.gov/<digits>`."""
    if not value or not value.strip():
        return None
    pmid = _PUBMED_URL.sub("", value.strip()).strip("/")
    if not pmid.isdigit():
        anomalies.add("pmid_invalid_nulled")
        return None
    return pmid


@dataclass(frozen=True)
class Label:
    openalex_id: str
    doi: str | None
    pmid: str | None
    label_included: bool
    label_abstract_included: bool | None


def read_labels(review_dir: Path, anomalies: Anomalies) -> dict[str, Label]:
    """labels.csv keyed by short OpenAlex id. Every labeled work, before any filter."""
    labels: dict[str, Label] = {}
    with open(review_dir / "labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            oid = openalex_short(row["openalex_id"])
            if oid in labels:
                anomalies.add("duplicate_label_rows_skipped")
                continue
            ta = (row.get("label_abstract_included") or "").strip()
            labels[oid] = Label(
                openalex_id=oid,
                doi=clean_doi(row.get("doi"), anomalies),
                pmid=clean_pmid(row.get("pmid"), anomalies),
                label_included=_bit(row["label_included"]),
                label_abstract_included=_bit(ta) if ta else None,
            )
    return labels


def _bit(value: str) -> bool:
    if value.strip() not in ("0", "1"):
        raise SourceError(f"label is not 0 or 1: {value!r}")
    return value.strip() == "1"


def iter_works(review_dir: Path) -> Iterator[dict]:
    """Raw OpenAlex work objects from a review's works_*.zip, in the package's read order."""
    for zpath in sorted(review_dir.glob("works_*.zip")):
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                with z.open(member) as f:
                    yield from json.loads(f.read())


def drop_reason(work: dict) -> str | None:
    """None if `Dataset.iter()` would yield this work, else why it doesn't.

    Mirrors synergy_dataset 2.2 `Dataset.iter()`: open access first, then a cleaned abstract of
    at least 20 words or 100 characters. ingest() cross-checks the resulting counts against the
    numbers `synergy get` wrote to review_metadata.csv, so a drift here fails loudly.
    """
    from synergy_dataset.base import _is_valid_abstract

    if not (work.get("open_access") or {}).get("is_oa", False):
        return "not_open_access"
    if not _is_valid_abstract(work.get("abstract_inverted_index_cleaned")):
        return "no_valid_abstract"
    return None


@dataclass
class ReviewRows:
    review: tuple
    works: list[tuple]
    labels: list[tuple]
    # What the package exports (open access, valid abstract), checked against review_metadata.csv.
    # The pool is this minus untitled works (D22).
    exported: int
    exported_included: int


def read_review(
    review_dir: Path, official_split: str, meta_row: dict, anomalies: Anomalies
) -> ReviewRows:
    """One review's row and all its labeled works.

    Title, eligibility criteria, and research question come from `meta_row` (review_metadata.csv as
    `synergy get` wrote it), where the curated reviews.csv values win over the raw JSON, as in the
    package. The raw JSON truncates some subtitles and flattens criteria line breaks and numbering.
    """
    from synergy_dataset import WORK_EXTRACTORS, Dataset

    key = review_dir.name
    pub = Dataset(key, path=review_dir).metadata["publication"]
    title = (meta_row.get("title") or "").strip()
    criteria = (meta_row.get("eligibility_criteria") or "").strip()
    if not title or not criteria:
        raise SourceError(f"{key}: review title or eligibility criteria missing")
    review = (
        key,
        title,
        (meta_row.get("research_question") or "").strip() or None,
        clean_doi(pub.get("doi"), anomalies),
        criteria,
        official_split,
        review_domain(pub),
    )

    labels = read_labels(review_dir, anomalies)
    works, label_rows, seen = [], [], set()
    exported = exported_included = 0
    for work in iter_works(review_dir):
        oid = openalex_short(work["id"])
        if oid not in labels:
            raise SourceError(f"{key}: work {oid} has no label")
        if oid in seen:
            anomalies.add("duplicate_works_skipped")
            continue
        seen.add(oid)
        label = labels[oid]
        reason = drop_reason(work)
        if reason == "not_open_access" and (
            work.get("abstract_inverted_index") or work.get("abstract_inverted_index_cleaned")
        ):
            # Informs D17: whether a title+abstract screen of dropped works is even possible.
            anomalies.add("not_open_access_with_abstract_in_files")
        title = WORK_EXTRACTORS["title"](work)
        title = title.strip() if isinstance(title, str) and title.strip() else None
        if reason is None:
            exported += 1
            exported_included += label.label_included
            if title is None:
                # D22: Record requires a title, and load_pool builds Records.
                reason = "no_title"
                anomalies.add("exported_without_title_dropped")
                anomalies.add("exported_without_title_dropped_included", label.label_included)
        abstract = WORK_EXTRACTORS["abstract"](work) if reason is None else None
        year = work.get("publication_year")
        if year is not None and not 1800 <= year <= 2100:
            anomalies.add("year_out_of_range_nulled")
            year = None
        authors = [a for a in WORK_EXTRACTORS["author_names"](work) if a]
        if reason is None:
            # Validates identifiers and fields the same way as PubMed and Europe PMC records.
            Record(
                openalex_id=oid,
                doi=label.doi,
                pmid=label.pmid,
                title=title,
                abstract=abstract,
                authors=authors,
                year=year,
                journal=WORK_EXTRACTORS["journal_name"](work),
                source="synergy",
            )
        works.append(
            (
                key,
                oid,
                label.doi,
                label.pmid,
                title,
                authors,
                year,
                WORK_EXTRACTORS["journal_name"](work),
            )
        )
        label_rows.append(
            (
                key,
                oid,
                label.label_included,
                label.label_abstract_included,
                reason is None,
                reason,
                abstract,
            )
        )
    for oid in labels.keys() - seen:
        label = labels[oid]
        works.append((key, oid, label.doi, label.pmid, None, [], None, None))
        label_rows.append(
            (
                key,
                oid,
                label.label_included,
                label.label_abstract_included,
                False,
                "not_in_works",
                None,
            )
        )
    return ReviewRows(review, works, label_rows, exported, exported_included)


class CrossReviewCheck:
    """Counts works whose copies differ between the reviews that screened them.

    Compares labels.csv identifiers across every copy, title/authors/year/journal across copies
    found in the works files, abstracts across pool copies, and pool status across copies.
    Keeps the first copy's values (hashed) per work, so memory stays near one tuple per work.
    """

    KINDS = ("ids", "metadata", "abstract", "pool_status")

    def __init__(self) -> None:
        self._first: dict[str, list] = {}
        self._differs: dict[str, set[str]] = {k: set() for k in self.KINDS}

    def add(self, rows: "ReviewRows") -> None:
        for work, label in zip(rows.works, rows.labels, strict=True):
            oid, in_pool, reason = work[1], label[4], label[5]
            values = [
                (work[2], work[3]),
                hash((work[4], tuple(work[5]), work[6], work[7]))
                if reason != "not_in_works"
                else None,
                hash(label[6]) if in_pool else None,
                in_pool,
            ]
            first = self._first.setdefault(oid, values)
            if first is values:
                continue
            for i, kind in enumerate(self.KINDS):
                if values[i] is None:
                    continue
                if first[i] is None:
                    first[i] = values[i]
                elif values[i] != first[i]:
                    self._differs[kind].add(oid)

    def counts(self) -> dict[str, int]:
        return {f"works_differing_{k}_across_reviews": len(v) for k, v in self._differs.items()}


def review_domain(pub: dict) -> str | None:
    """OpenAlex domain of the review paper's primary topic (e.g. 'Health Sciences')."""
    topic = pub.get("primary_topic") or {}
    return (topic.get("domain") or {}).get("display_name")


def read_review_metadata(path: Path) -> dict[str, dict]:
    """review_metadata.csv as written by `synergy get`, keyed by review key."""
    with open(path, newline="", encoding="utf-8") as f:
        return {row["key"]: row for row in csv.DictReader(f)}


class TableChanges(BaseModel):
    inserted: int = 0
    updated: int = 0
    deleted: int = 0

    @property
    def total(self) -> int:
        return self.inserted + self.updated + self.deleted


class IngestReport(BaseModel):
    reviews: TableChanges
    records: TableChanges
    review_records: TableChanges
    n_reviews: int
    n_records: int
    n_review_records: int
    anomalies: dict[str, int]

    @property
    def changed(self) -> int:
        return self.reviews.total + self.records.total + self.review_records.total


_REVIEW_COLS = (
    "key",
    "title",
    "research_question",
    "doi",
    "eligibility_criteria",
    "official_split",
    "domain",
)
_RECORD_COLS = ("openalex_id", "doi", "pmid", "title", "authors", "year", "journal")
_LABEL_COLS = (
    "review_key",
    "openalex_id",
    "label_included",
    "label_abstract_included",
    "in_pool",
    "drop_reason",
    "abstract",
)


def ingest(
    database_url: str | None = None,
    *,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    export_dir: Path = EXPORT_DIR,
    manifest_path: Path | None = MANIFEST_PATH,
    log=print,
) -> IngestReport:
    """Upsert every benchmark review into Postgres. A rerun on unchanged files changes 0 rows.

    The review set is exactly what `synergy get` wrote to review_metadata.csv (the package drops
    reviews with fewer than MIN_INCLUSIONS exported includes). Reviews, labels, and records that
    are no longer in the source are deleted, so the database always mirrors one full load.
    Pass manifest_path=None only for synthetic test data.
    """
    from synergy_dataset import TEST_SPLIT

    check_package_version()
    metadata_csv = require_export(export_dir)
    src = source_dir(source_root)
    if manifest_path is not None:
        log(f"verified {verify_source(src, manifest_path)} files against {manifest_path.name}")

    expected = read_review_metadata(metadata_csv)
    test_keys = set(TEST_SPLIT)
    anomalies = Anomalies()
    check = CrossReviewCheck()
    with connect(database_url) as conn, conn.transaction():
        _create_stage_tables(conn)
        for key in sorted(expected, key=str.lower):
            split = "test" if key in test_keys else "train"
            if split != expected[key]["split"]:
                raise SourceError(
                    f"{key}: split {split} but review_metadata.csv says {expected[key]['split']}"
                )
            rows = read_review(src / key, split, expected[key], anomalies)
            n_rec, n_inc = int(expected[key]["n_records"]), int(expected[key]["n_records_included"])
            if (rows.exported, rows.exported_included) != (n_rec, n_inc):
                raise SourceError(
                    f"{key}: {rows.exported} exported / {rows.exported_included} included here, "
                    f"{n_rec} / {n_inc} in review_metadata.csv; drop_reason() drifted"
                )
            check.add(rows)
            _copy(conn, "stage_reviews", _REVIEW_COLS, [rows.review])
            _copy(conn, "stage_works", ("review_key",) + _RECORD_COLS, rows.works)
            _copy(conn, "stage_labels", _LABEL_COLS, rows.labels)
            log(f"{key}: {len(rows.labels)} labeled, {rows.exported} exported")
        report_counts = _merge(conn)
        n_reviews, n_records, n_pairs = (
            conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("reviews", "records", "review_records")
        )
    return IngestReport(
        **report_counts,
        n_reviews=n_reviews,
        n_records=n_records,
        n_review_records=n_pairs,
        anomalies=anomalies.as_dict(check.counts()),
    )


def _create_stage_tables(conn: psycopg.Connection) -> None:
    conn.execute("CREATE TEMP TABLE stage_reviews (LIKE reviews) ON COMMIT DROP")
    conn.execute(
        "CREATE TEMP TABLE stage_works (review_key text NOT NULL, LIKE records) ON COMMIT DROP"
    )
    conn.execute("CREATE TEMP TABLE stage_labels (LIKE review_records) ON COMMIT DROP")


def _copy(conn: psycopg.Connection, table: str, cols: tuple[str, ...], rows: list[tuple]) -> None:
    with conn.cursor().copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
        for row in rows:
            cp.write_row(row)


def _upsert(conn, table: str, cols: tuple[str, ...], keys: tuple[str, ...], select: str) -> dict:
    """INSERT ... ON CONFLICT DO UPDATE, touching only rows whose values actually differ."""
    value_cols = [c for c in cols if c not in keys]
    target = ", ".join(f"{table}.{c}" for c in value_cols)
    excluded = ", ".join(f"EXCLUDED.{c}" for c in value_cols)
    rows = conn.execute(
        f"INSERT INTO {table} ({', '.join(cols)}) {select}"
        f" ON CONFLICT ({', '.join(keys)}) DO UPDATE SET"
        f" {', '.join(f'{c} = EXCLUDED.{c}' for c in value_cols)}"
        f" WHERE ({target}) IS DISTINCT FROM ({excluded})"
        # xmax = 0 only on a freshly inserted row version.
        f" RETURNING (xmax = 0) AS inserted"
    ).fetchall()
    inserted = sum(1 for (ins,) in rows if ins)
    return {"inserted": inserted, "updated": len(rows) - inserted}


def _merge(conn: psycopg.Connection) -> dict[str, TableChanges]:
    reviews = _upsert(
        conn,
        "reviews",
        _REVIEW_COLS,
        ("key",),
        f"SELECT {', '.join(_REVIEW_COLS)} FROM stage_reviews",
    )
    # One copy per work: one from the works files (it has a title), then the copy with a PMID, then
    # with a DOI, then the alphabetically first review. CrossReviewCheck counts differing copies.
    records = _upsert(
        conn,
        "records",
        _RECORD_COLS,
        ("openalex_id",),
        f"SELECT DISTINCT ON (openalex_id) {', '.join(_RECORD_COLS)} FROM stage_works"
        " ORDER BY openalex_id, (title IS NULL), (pmid IS NULL), (doi IS NULL), review_key",
    )
    labels = _upsert(
        conn,
        "review_records",
        _LABEL_COLS,
        ("review_key", "openalex_id"),
        f"SELECT {', '.join(_LABEL_COLS)} FROM stage_labels",
    )
    labels_deleted = conn.execute(
        "DELETE FROM review_records rr WHERE NOT EXISTS (SELECT 1 FROM stage_labels s"
        " WHERE s.review_key = rr.review_key AND s.openalex_id = rr.openalex_id)"
    ).rowcount
    reviews_deleted = conn.execute(
        "DELETE FROM reviews r WHERE NOT EXISTS (SELECT 1 FROM stage_reviews s WHERE s.key = r.key)"
    ).rowcount
    records_deleted = conn.execute(
        "DELETE FROM records r WHERE NOT EXISTS"
        " (SELECT 1 FROM review_records rr WHERE rr.openalex_id = r.openalex_id)"
    ).rowcount
    return {
        "reviews": TableChanges(**reviews, deleted=reviews_deleted),
        "records": TableChanges(**records, deleted=records_deleted),
        "review_records": TableChanges(**labels, deleted=labels_deleted),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR)
    args = parser.parse_args(argv)
    from evidence.db import migrate

    migrate()
    try:
        report = ingest(source_root=args.source_root, export_dir=args.export_dir)
    except (SourceError, ValidationError) as exc:
        print(f"ingest failed: {exc}", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=1))
    print(f"rows changed: {report.changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
