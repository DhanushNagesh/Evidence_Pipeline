"""Run the dedup passes over corpus_records and store pairs and clusters, idempotently.

    uv run python -m evidence.dedup.pipeline            # all passes
    uv run python -m evidence.dedup.pipeline --no-embed # skip the embedding pass

Each pass computes its full set of candidate pairs and the table is synced to it: new pairs
inserted, changed scores updated, vanished pairs deleted. A rerun on unchanged records reports
zero changes at every step, which tests/test_dedup_db.py asserts.
"""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import psycopg
import yaml
from pydantic import BaseModel, ConfigDict, Field

from evidence.config import PROJECT_ROOT
from evidence.dedup import embed as embed_pass
from evidence.dedup.cluster import cluster, doi_conflict
from evidence.dedup.exact import exact_pairs
from evidence.dedup.fuzzy import fuzzy_pairs
from evidence.dedup.records import DedupRecord, Pair, fetch_records

log = logging.getLogger("evidence.dedup")

CONFIG_PATH = PROJECT_ROOT / "configs" / "dedup.yaml"
EXACT_PASSES = ("exact_doi", "exact_pmid")


class _Fuzzy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    floor: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)


class _Embed(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    k: int = Field(ge=1)
    floor: float = Field(ge=-1, le=1)
    ef_search: int = Field(ge=1)
    threshold: float = Field(ge=-1, le=1)


class DedupConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fuzzy: _Fuzzy
    embed: _Embed


def load_config(path: Path = CONFIG_PATH) -> DedupConfig:
    return DedupConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def sync_pairs(conn: psycopg.Connection, pass_name: str, pairs: dict[Pair, float]) -> dict:
    with conn.transaction():
        existing = {
            (a, b): s
            for a, b, s in conn.execute(
                "SELECT record_a, record_b, score FROM dedup_pairs WHERE pass = %s", (pass_name,)
            )
        }
        new = [(a, b, pass_name, s) for (a, b), s in pairs.items() if (a, b) not in existing]
        changed = [
            (s, a, b, pass_name)
            for (a, b), s in pairs.items()
            if (a, b) in existing and existing[(a, b)] != s
        ]
        gone = [(a, b, pass_name) for (a, b) in existing if (a, b) not in pairs]
        with conn.cursor() as cur:
            if new:
                cur.executemany(
                    "INSERT INTO dedup_pairs (record_a, record_b, pass, score)"
                    " VALUES (%s, %s, %s, %s)",
                    new,
                )
            if changed:
                cur.executemany(
                    "UPDATE dedup_pairs SET score = %s"
                    " WHERE record_a = %s AND record_b = %s AND pass = %s",
                    changed,
                )
            if gone:
                cur.executemany(
                    "DELETE FROM dedup_pairs WHERE record_a = %s AND record_b = %s AND pass = %s",
                    gone,
                )
    counts = {"inserted": len(new), "updated": len(changed), "deleted": len(gone)}
    return {"pairs": len(pairs)} | counts


def accepted_pairs(
    conn: psycopg.Connection, config: DedupConfig, records: list[DedupRecord]
) -> tuple[set[Pair], int]:
    """Pairs merged into clusters, and how many the DOI-conflict veto removed.

    Every exact pair is accepted. A fuzzy or embedding pair at or above its threshold is
    accepted unless the two records carry different DOIs and neither is a preprint (D38).
    """
    by_id = {r.id: r for r in records}
    rows = conn.execute(
        "SELECT record_a, record_b, pass FROM dedup_pairs"
        " WHERE pass = ANY(%s)"
        " OR (pass = 'fuzzy' AND score >= %s)"
        " OR (pass = 'embed' AND score >= %s)",
        (list(EXACT_PASSES), config.fuzzy.threshold, config.embed.threshold),
    ).fetchall()
    exact = {(a, b) for a, b, p in rows if p in EXACT_PASSES}
    similar = {(a, b) for a, b, p in rows if p not in EXACT_PASSES} - exact
    vetoed = {(a, b) for a, b in similar if doi_conflict(by_id[a], by_id[b])}
    return exact | (similar - vetoed), len(vetoed)


def sync_clusters(conn: psycopg.Connection, assignment: dict[int, tuple[int, bool]]) -> dict:
    with conn.transaction():
        existing = {
            rid: (cid, canon)
            for rid, cid, canon in conn.execute(
                "SELECT record_id, cluster_id, is_canonical FROM dedup_clusters"
            )
        }
        new = [(r, c, k) for r, (c, k) in assignment.items() if r not in existing]
        changed = [
            (c, k, r) for r, (c, k) in assignment.items() if r in existing and existing[r] != (c, k)
        ]
        gone = [(r,) for r in existing if r not in assignment]
        with conn.cursor() as cur:
            if new:
                cur.executemany(
                    "INSERT INTO dedup_clusters (record_id, cluster_id, is_canonical)"
                    " VALUES (%s, %s, %s)",
                    new,
                )
            if changed:
                cur.executemany(
                    "UPDATE dedup_clusters SET cluster_id = %s, is_canonical = %s"
                    " WHERE record_id = %s",
                    changed,
                )
            if gone:
                cur.executemany("DELETE FROM dedup_clusters WHERE record_id = %s", gone)
    sizes = Counter(Counter(c for c, _ in assignment.values()).values())
    return {
        "records": len(assignment),
        "clusters": sum(sizes.values()),
        "cluster_sizes": {str(k): v for k, v in sorted(sizes.items())},
        "inserted": len(new),
        "updated": len(changed),
        "deleted": len(gone),
    }


def run(
    conn: psycopg.Connection,
    config: DedupConfig,
    make_embedder: Callable[[], embed_pass.Embedder] | None,
) -> dict:
    """All passes, then clustering. `make_embedder=None` skips the embedding pass."""
    records: list[DedupRecord] = fetch_records(conn)
    report: dict = {"records": len(records)}
    for field, name in (("doi", "exact_doi"), ("pmid", "exact_pmid")):
        report[name] = sync_pairs(conn, name, exact_pairs(records, field))
        log.info("%s: %s", name, report[name])
    report["fuzzy"] = sync_pairs(conn, "fuzzy", fuzzy_pairs(records, config.fuzzy.floor))
    log.info("fuzzy: %s", report["fuzzy"])
    if make_embedder is not None:
        report["embeddings"] = embed_pass.sync_embeddings(
            conn, records, make_embedder, config.embed.model
        )
        log.info("embeddings: %s", report["embeddings"])
        neighbors = embed_pass.neighbor_pairs(
            conn, config.embed.k, config.embed.floor, config.embed.ef_search
        )
        report["embed"] = sync_pairs(conn, "embed", neighbors)
        log.info("embed: %s", report["embed"])
    accepted, vetoed = accepted_pairs(conn, config, records)
    report["clusters"] = sync_clusters(conn, cluster(records, accepted))
    report["clusters"]["vetoed_doi_conflict"] = vetoed
    log.info("clusters: %s", report["clusters"])
    changes = sum(
        v.get("inserted", 0) + v.get("updated", 0) + v.get("deleted", 0) + v.get("embedded", 0)
        for v in report.values()
        if isinstance(v, dict)
    )
    report["changes"] = changes
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the dedup passes and clustering.")
    parser.add_argument("--no-embed", action="store_true", help="skip the embedding pass")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    # Hugging Face Hub logs every model-file request through httpx2 at INFO.
    for name in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    from evidence.db import connect, migrate

    config = load_config()
    migrate()
    with connect() as conn:
        report = run(
            conn,
            config,
            None if args.no_embed else lambda: embed_pass.sentence_transformer(config.embed.model),
        )
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
