import shutil

import psycopg
import pytest

from evidence.db import SQL_DIR, MigrationError, connect, migrate, migration_files


def _write(path, text="SELECT 1;"):
    path.write_text(text)
    return path


def test_repo_migrations_are_valid_and_start_with_init():
    files = migration_files()
    assert files[0].name == "001_init.sql"


def test_migration_order_is_numeric_across_ranges(tmp_path):
    for name in ["301_dedup.sql", "010_x.sql", "002_synergy.sql", "001_init.sql"]:
        _write(tmp_path / name)
    names = [p.name for p in migration_files(tmp_path)]
    assert names == ["001_init.sql", "002_synergy.sql", "010_x.sql", "301_dedup.sql"]


@pytest.mark.parametrize("bad", ["1_init.sql", "001-init.sql", "001_Init.sql", "init.sql"])
def test_badly_named_migration_raises(tmp_path, bad):
    _write(tmp_path / bad)
    with pytest.raises(MigrationError, match="expected a name like"):
        migration_files(tmp_path)


def test_reused_migration_number_raises(tmp_path):
    _write(tmp_path / "002_synergy.sql")
    _write(tmp_path / "002_dedup.sql")
    with pytest.raises(MigrationError, match="share number 002"):
        migration_files(tmp_path)


def test_migrate_twice_applies_once_and_enables_vector(fresh_database):
    repo = [p.name for p in migration_files()]
    assert migrate(fresh_database) == repo
    assert migrate(fresh_database) == []
    with connect(fresh_database) as conn:
        assert conn.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchone()
        rows = conn.execute("SELECT filename FROM schema_migrations ORDER BY 1").fetchall()
    assert [r[0] for r in rows] == repo


def test_failed_migration_is_rolled_back_and_retried(fresh_database, tmp_path):
    shutil.copy(SQL_DIR / "001_init.sql", tmp_path)
    bad = _write(tmp_path / "002_t.sql", "CREATE TABLE t (id int); SELECT no_such_column FROM t;")
    with pytest.raises(psycopg.errors.UndefinedColumn):
        migrate(fresh_database, tmp_path)
    with connect(fresh_database) as conn:
        assert conn.execute("SELECT to_regclass('public.t')").fetchone()[0] is None
        done = [r[0] for r in conn.execute("SELECT filename FROM schema_migrations")]
    assert done == ["001_init.sql"]

    _write(bad, "CREATE TABLE t (id int);")
    assert migrate(fresh_database, tmp_path) == ["002_t.sql"]


def test_editing_an_applied_migration_raises(fresh_database, tmp_path):
    shutil.copy(SQL_DIR / "001_init.sql", tmp_path)
    m = _write(tmp_path / "002_t.sql", "CREATE TABLE t (id int);")
    migrate(fresh_database, tmp_path)
    _write(m, "CREATE TABLE t (id bigint);")
    with pytest.raises(MigrationError, match="changed after it was applied"):
        migrate(fresh_database, tmp_path)
