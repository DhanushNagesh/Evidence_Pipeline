"""Idempotent load of normalized records into `corpus_records`.

Each record is upserted on its `source_id`. A content hash over the stored fields decides
whether an existing row changes, so loading the same records twice writes nothing the second
time, and the returned counts say so.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

import psycopg
from psycopg.types.json import Jsonb

from evidence.normalize.records import CorpusRecord

COLUMNS = (
    "source",
    "source_id",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "abstract",
    "authors",
    "first_author",
    "year",
    "journal",
    "pub_types",
    "links",
    "raw_file",
)


@dataclass
class LoadCounts:
    inserted: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0

    @property
    def changes(self) -> int:
        return self.inserted + self.updated + self.deleted

    def as_dict(self) -> dict:
        return asdict(self)


def record_row(record: CorpusRecord) -> dict:
    row = {c: getattr(record, c) for c in COLUMNS}
    row["links"] = [list(link) for link in record.links]
    row["content_hash"] = hashlib.sha256(
        json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return row


def load_records(conn: psycopg.Connection, records: list[CorpusRecord]) -> LoadCounts:
    """Make corpus_records hold exactly these records. Rows for other source_ids are deleted.

    Deleting cascades to their pairs, embeddings, and cluster rows. Runs in one transaction.
    """
    rows = {r.source_id: record_row(r) for r in records}
    counts = LoadCounts()
    with conn.transaction():
        existing = dict(conn.execute("SELECT source_id, content_hash FROM corpus_records"))
        new = [r for sid, r in rows.items() if sid not in existing]
        changed = [
            r for sid, r in rows.items() if sid in existing and existing[sid] != r["content_hash"]
        ]
        gone = [sid for sid in existing if sid not in rows]
        cols = COLUMNS + ("content_hash",)
        params = [_params(r, cols) for r in new]
        with conn.cursor() as cur:
            if params:
                placeholders = ", ".join(f"%({c})s" for c in cols)
                cur.executemany(
                    f"INSERT INTO corpus_records ({', '.join(cols)}) VALUES ({placeholders})",
                    params,
                )
            if changed:
                assignments = ", ".join(f"{c} = %({c})s" for c in cols if c != "source_id")
                cur.executemany(
                    f"UPDATE corpus_records SET {assignments} WHERE source_id = %(source_id)s",
                    [_params(r, cols) for r in changed],
                )
            if gone:
                cur.execute("DELETE FROM corpus_records WHERE source_id = ANY(%s)", (gone,))
    counts.inserted, counts.updated, counts.deleted = len(new), len(changed), len(gone)
    counts.unchanged = len(rows) - len(new) - len(changed)
    return counts


def _params(row: dict, cols: tuple[str, ...]) -> dict:
    out = {c: row[c] for c in cols}
    out["links"] = Jsonb(row["links"])
    return out
