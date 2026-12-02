"""The view of a corpus record that the dedup passes work on."""

from dataclasses import dataclass, field
from functools import cached_property

import psycopg

from evidence.normalize.records import surname_key, title_key

Pair = tuple[int, int]  # (smaller id, larger id)


def pair(a: int, b: int) -> Pair:
    if a == b:
        raise ValueError(f"a record cannot pair with itself: {a}")
    return (a, b) if a < b else (b, a)


@dataclass
class DedupRecord:
    id: int
    source: str
    source_id: str
    title: str
    pmid: str | None = None
    doi: str | None = None
    abstract: str | None = None
    first_author: str | None = None
    year: int | None = None
    journal: str | None = None
    authors: list[str] = field(default_factory=list)
    pub_types: list[str] = field(default_factory=list)
    links: list[list[str]] = field(default_factory=list)

    @cached_property
    def title_key(self) -> str:
        return title_key(self.title)

    @cached_property
    def surname_key(self) -> str | None:
        return surname_key(self.first_author)


_FIELDS = (
    "id, source, source_id, title, pmid, doi, abstract, first_author, year, journal, authors,"
    " pub_types, links"
)


def fetch_records(conn: psycopg.Connection) -> list[DedupRecord]:
    rows = conn.execute(f"SELECT {_FIELDS} FROM corpus_records ORDER BY id").fetchall()
    return [DedupRecord(*row) for row in rows]
