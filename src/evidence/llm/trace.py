"""One row per `generate` call in Postgres table `llm_calls` (D11), cache hits included."""

import threading
from typing import Literal, Protocol

import psycopg
from pydantic import BaseModel, ConfigDict


class CallTrace(BaseModel):
    """What one generate() call did. Token counts and cost are 0 on a cache hit (nothing billed);
    latency is the lookup time on a hit and the API round trip on a miss."""

    model_config = ConfigDict(extra="forbid")

    run_label: str
    model: str
    prompt_name: str
    prompt_version: str
    cache_key: str
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_ms: float
    cost_usd: float
    parse_ok: bool
    error_kind: Literal["parse", "validation", "check", "empty", "api"] | None = None
    error: str | None = None


class Tracer(Protocol):
    def record(self, trace: CallTrace) -> None: ...
    def spent_usd(self) -> float: ...


class MemoryTracer:
    def __init__(self, already_spent: float = 0.0):
        self.traces: list[CallTrace] = []
        self.already_spent = already_spent

    def record(self, trace: CallTrace) -> None:
        self.traces.append(trace)

    def spent_usd(self) -> float:
        return self.already_spent + sum(t.cost_usd for t in self.traces)


class PostgresTracer:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self.lock = threading.Lock()

    def record(self, trace: CallTrace) -> None:
        values = trace.model_dump()
        with self.lock, self.conn.transaction():
            self.conn.execute(
                f"INSERT INTO llm_calls ({', '.join(values)})"
                f" VALUES ({', '.join(['%s'] * len(values))})",
                list(values.values()),
            )

    def spent_usd(self) -> float:
        """Phase spend so far: every billed call ever traced in this database."""
        with self.lock:
            return float(
                self.conn.execute("SELECT coalesce(sum(cost_usd), 0) FROM llm_calls").fetchone()[0]
            )
