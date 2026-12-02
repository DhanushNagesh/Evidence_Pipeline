"""The robotic-surgery corpus: queries from configs/corpus.yaml, plus fetch and load commands.

    uv run python -m evidence.ingest.corpus count   # hit counts, for sizing a query (network)
    uv run python -m evidence.ingest.corpus fetch   # fill the raw store; rerun = zero calls
    uv run python -m evidence.ingest.corpus load    # normalize from the store, upsert to Postgres

`load` runs the fetchers in offline mode, so it can never touch the network: a raw store miss
raises and says to run `fetch` first.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from evidence.config import PROJECT_ROOT
from evidence.ingest.europepmc import EuropePMCFetcher
from evidence.ingest.pubmed import PubMedFetcher, PubMedQuery
from evidence.ingest.rawstore import RawStore

log = logging.getLogger("evidence.corpus")

CONFIG_PATH = PROJECT_ROOT / "configs" / "corpus.yaml"


class _PubMedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term: str
    mindate: str
    maxdate: str
    datetype: str = "pdat"


class _EuropePMCConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    page_size: int = 1000


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pubmed: _PubMedConfig
    europepmc: _EuropePMCConfig

    @property
    def pubmed_query(self) -> PubMedQuery:
        return PubMedQuery(**self.pubmed.model_dump())


def load_config(path: Path = CONFIG_PATH) -> CorpusConfig:
    return CorpusConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def fetch(config: CorpusConfig, store: RawStore, offline: bool = False):
    pubmed = PubMedFetcher(store, offline=offline)
    pm = pubmed.fetch(config.pubmed_query)
    epmc = EuropePMCFetcher(store, page_size=config.europepmc.page_size, offline=offline)
    ep = epmc.fetch(config.europepmc.query)
    return pm, ep


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # httpx logs every request URL at INFO, query string included, which would print the API key.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["count", "fetch", "load"])
    args = parser.parse_args(argv)
    setup_logging()
    config = load_config()
    store = RawStore()
    log.info("raw store: %s", store.root)

    if args.command == "count":
        pm = PubMedFetcher(store).count(config.pubmed_query)
        ep = EuropePMCFetcher(store).count(config.europepmc.query)
        print(json.dumps({"pubmed": pm, "europepmc": ep}))
        return 0

    if args.command == "fetch":
        pm, ep = fetch(config, store)
        totals = {
            "pubmed": {
                "hits": pm.count,
                "files": len(pm.files),
                "network_calls": pm.network_calls,
                "store_hits": pm.store_hits,
                "missing_pmids": len(pm.missing_pmids),
            },
            "europepmc": {
                "hits": ep.hit_count,
                "records": ep.records,
                "files": len(ep.files),
                "network_calls": ep.network_calls,
                "store_hits": ep.store_hits,
            },
        }
        log.info("network calls this run: %d", pm.network_calls + ep.network_calls)
        print(json.dumps(totals, indent=1))
        return 0

    from evidence.db import connect, migrate
    from evidence.normalize.load import load_records
    from evidence.normalize.records import normalize_files

    pm, ep = fetch(config, store, offline=True)
    records, report = normalize_files(pm.files, ep.files)
    migrate()
    with connect() as conn:
        counts = load_records(conn, records)
    print(json.dumps({"normalize": report.summary(), "load": counts.as_dict()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
