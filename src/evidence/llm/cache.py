"""Response cache keyed by sha256(model, prompt name, prompt version, rendered input, schema,
generation settings); see `base.cache_key`.

A cached reply is replayed through the same parser, so a reply that failed to parse fails again on
a rerun, at no cost. Rerunning an eval therefore never re-bills (D11) and never turns an earlier
failure into a success by asking again.
"""

import threading
from datetime import datetime
from typing import Protocol

import psycopg
from pydantic import BaseModel, ConfigDict

_COLUMNS = (
    "cache_key, model, prompt_name, prompt_version, response_text, finish_reason, model_version,"
    " input_tokens, output_tokens, thinking_tokens, usage_reported, latency_ms, pricing_tier,"
    " cost_usd"
)


class CacheEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_key: str
    model: str
    prompt_name: str
    prompt_version: str
    response_text: str | None
    finish_reason: str | None
    model_version: str | None
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    usage_reported: bool
    latency_ms: float
    pricing_tier: str
    cost_usd: float
    created_at: datetime | None = None


class CacheStore(Protocol):
    def get(self, key: str) -> CacheEntry | None: ...
    def put(self, entry: CacheEntry) -> None: ...


class MemoryCache:
    def __init__(self):
        self.entries: dict[str, CacheEntry] = {}

    def get(self, key: str) -> CacheEntry | None:
        return self.entries.get(key)

    def put(self, entry: CacheEntry) -> None:
        self.entries.setdefault(entry.cache_key, entry)


class PostgresCache:
    """Thread-safe over one connection (a lock serializes statements; each is a few ms)."""

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self.lock = threading.Lock()

    def get(self, key: str) -> CacheEntry | None:
        with self.lock:
            row = self.conn.execute(
                f"SELECT {_COLUMNS}, created_at FROM llm_cache WHERE cache_key = %s", (key,)
            ).fetchone()
        return _entry(row) if row else None

    def get_many(self, keys: list[str]) -> dict[str, CacheEntry]:
        with self.lock:
            rows = self.conn.execute(
                f"SELECT {_COLUMNS}, created_at FROM llm_cache WHERE cache_key = ANY(%s)",
                (keys,),
            ).fetchall()
        return {r[0]: _entry(r) for r in rows}

    def put(self, entry: CacheEntry) -> None:
        values = entry.model_dump(exclude={"created_at"})
        with self.lock, self.conn.transaction():
            self.conn.execute(
                f"INSERT INTO llm_cache ({_COLUMNS}) VALUES"
                f" ({', '.join(['%s'] * len(values))}) ON CONFLICT (cache_key) DO NOTHING",
                list(values.values()),
            )


def _entry(row) -> CacheEntry:
    names = [c.strip() for c in _COLUMNS.split(",")] + ["created_at"]
    return CacheEntry(**dict(zip(names, row, strict=True)))
