import uuid

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from evidence.config import get_settings


@pytest.fixture(scope="session")
def database_url() -> str:
    """URL of the dev database. Skips (with the reason shown under -ra) when it is not running.

    CI has no database, so tests that use this fixture skip there.
    """
    url = get_settings().database_url
    if not url:
        pytest.skip("DATABASE_URL not set (no .env)")
    try:
        with psycopg.connect(url, connect_timeout=2):
            pass
    except psycopg.OperationalError as exc:
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        pytest.skip(f"Postgres not reachable, run `docker compose up -d db`: {reason}")
    return url


@pytest.fixture
def fresh_database(database_url):
    """URL of a new empty database on the dev server, dropped after the test."""
    name = f"evidence_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield make_conninfo(database_url, dbname=name)
    finally:
        with psycopg.connect(database_url, autocommit=True) as conn:
            conn.execute(
                sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
            )
