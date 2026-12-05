import pytest

from eval import spend
from evidence.db import connect, migrate

ROW = (
    "INSERT INTO llm_calls (run_label, model, prompt_name, prompt_version, cache_key, cache_hit,"
    " input_tokens, output_tokens, thinking_tokens, latency_ms, cost_usd, parse_ok, error_kind,"
    " error) VALUES (%s, %s, 'p', 'v1', %s, %s, %s, %s, 0, 1.0, %s, %s, %s, %s)"
)


def test_llm_section_totals_costs_and_counts_cache_hits(fresh_database):
    migrate(fresh_database)
    key = "0" * 64
    with connect(fresh_database, autocommit=True) as conn:
        conn.execute(ROW, ("run", "m", key, False, 100, 10, 0.25, True, None, None))
        conn.execute(ROW, ("run", "m", key, True, 0, 0, 0.0, True, None, None))
        conn.execute(ROW, ("run", "m", key, False, 0, 0, 0.0, False, "api", "400 Request blocked."))
        out = spend.llm_section(conn)
    (row,) = out["by_run"]
    assert (row["calls"], row["cache_hits"], row["api_calls"], row["api_errors"]) == (3, 1, 2, 1)
    assert row["input_tokens"] == 100
    assert out["total_usd"] == pytest.approx(0.25)
    assert out["api_errors_by_run"] == {"run": {"refused: request blocked": 1}}
