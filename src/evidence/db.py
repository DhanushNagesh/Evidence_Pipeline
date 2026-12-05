"""Postgres connection helper and a forward-only migration runner over sql/*.sql."""

import hashlib
import re
from pathlib import Path

import psycopg

from evidence.config import PROJECT_ROOT, get_settings

SQL_DIR = PROJECT_ROOT / "sql"

# Three-digit prefix so lexical order is apply order: "10_x.sql" would otherwise sort before
# "2_x.sql". The corpus and dedup migrations use the 3xx range so parallel worktrees never pick
# the same number.
MIGRATION_NAME = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")

# Session-level advisory lock id. Parallel worktrees share one database, so two migrate()
# calls can race; the second waits for the first instead of applying the same file twice.
_MIGRATION_LOCK_ID = 2026_11_30


class MigrationError(RuntimeError):
    pass


def connect(database_url: str | None = None, **kwargs) -> psycopg.Connection:
    url = database_url or get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env and fill it in")
    return psycopg.connect(url, **kwargs)


def migration_files(sql_dir: Path = SQL_DIR) -> list[Path]:
    """Migrations in apply order. Raises on a badly named file or a reused number."""
    files = sorted(sql_dir.glob("*.sql"))
    seen: dict[str, str] = {}
    for path in files:
        match = MIGRATION_NAME.match(path.name)
        if not match:
            raise MigrationError(f"{path.name}: expected a name like 001_description.sql")
        prefix = match.group(1)
        if prefix in seen:
            raise MigrationError(f"{path.name} and {seen[prefix]} share number {prefix}")
        seen[prefix] = path.name
    return files


def migrate(database_url: str | None = None, sql_dir: Path = SQL_DIR) -> list[str]:
    """Apply each sql_dir/*.sql not yet recorded in schema_migrations, once, in name order.

    Each file runs in its own transaction together with its schema_migrations row, so a failing
    file leaves no trace and is retried on the next call. Returns the file names applied now
    (empty on a rerun). Fragile: a statement that cannot run inside a transaction block
    (CREATE INDEX CONCURRENTLY, VACUUM) fails here; such a migration needs special handling.
    Editing a file after it was applied raises, because the database would no longer match it.
    """
    files = migration_files(sql_dir)
    applied_now: list[str] = []
    with connect(database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK_ID,))
        try:
            applied = _applied_checksums(conn)
            for path in files:
                body = path.read_text(encoding="utf-8")
                checksum = hashlib.sha256(body.encode("utf-8")).hexdigest()
                if path.name in applied:
                    if applied[path.name] != checksum:
                        raise MigrationError(
                            f"{path.name} changed after it was applied; write a new migration"
                        )
                    continue
                with conn.transaction():
                    # No parameters, so psycopg sends the whole file and multiple statements work.
                    conn.execute(body)
                    conn.execute(
                        "INSERT INTO schema_migrations (filename, checksum) VALUES (%s, %s)",
                        (path.name, checksum),
                    )
                applied_now.append(path.name)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK_ID,))
    return applied_now


def _applied_checksums(conn: psycopg.Connection) -> dict[str, str]:
    exists = conn.execute("SELECT to_regclass('public.schema_migrations')").fetchone()[0]
    if exists is None:
        return {}
    rows = conn.execute("SELECT filename, checksum FROM schema_migrations").fetchall()
    return dict(rows)
