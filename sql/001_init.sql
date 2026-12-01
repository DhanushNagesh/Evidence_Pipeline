CREATE EXTENSION IF NOT EXISTS vector;

-- One row per applied sql/*.sql file, written by evidence.db.migrate().
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   text PRIMARY KEY,
    checksum   text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
);
