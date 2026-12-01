"""Europe PMC REST search fetcher: resultType=core, format=json, cursorMark paging.

Each page is stored under (query, pageSize, cursorMark). A page's nextCursorMark is read from
the stored page, so a rerun walks the same chain of keys through the store with no network.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from evidence.ingest.http import FetchError, PoliteClient, TokenBucket
from evidence.ingest.rawstore import RawStore

log = logging.getLogger(__name__)

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
SOURCE = "europepmc"
# Europe PMC publishes no hard request limit; 5/s is a polite default well under what its
# documentation has historically tolerated.
DEFAULT_RATE = 5.0


@dataclass
class FetchSummary:
    hit_count: int = 0
    records: int = 0
    files: list[Path] = field(default_factory=list)
    network_calls: int = 0
    store_hits: int = 0


class EuropePMCFetcher:
    def __init__(
        self,
        store: RawStore,
        page_size: int = 1000,
        client: PoliteClient | None = None,
        rate: float = DEFAULT_RATE,
        offline: bool = False,
    ):
        self.store = store
        self.page_size = page_size
        self.rate = rate
        self._client = client
        self.offline = offline
        self.network_calls = 0
        self.store_hits = 0

    @property
    def client(self) -> PoliteClient:
        if self.offline:
            raise FetchError("raw store miss in offline mode; run the fetch step first")
        if self._client is None:
            self._client = PoliteClient(TokenBucket(self.rate))
        return self._client

    def page_request(self, query: str, cursor: str) -> dict:
        return {
            "source": SOURCE,
            "endpoint": "search",
            "query": query,
            "resultType": "core",
            "format": "json",
            "pageSize": self.page_size,
            "cursorMark": cursor,
        }

    def get_page(self, query: str, cursor: str) -> tuple[dict, bool]:
        """One page and whether it came from the raw store."""
        request = self.page_request(query, cursor)
        body = self.store.get(SOURCE, request, "json")
        if body is not None:
            self.store_hits += 1
            return _parse_page(body), True
        params = {k: v for k, v in request.items() if k not in ("source", "endpoint")}
        client = self.client  # raises first in offline mode, so the counter stays honest
        self.network_calls += 1
        body = client.request("GET", SEARCH_URL, params=params).content
        page = _parse_page(body)
        self.store.put(SOURCE, request, "json", body)
        return page, False

    def count(self, query: str) -> int:
        """Hit count only (pageSize=1, not stored). For sizing a query; always a network call."""
        params = {"query": query, "format": "json", "resultType": "lite", "pageSize": 1}
        client = self.client
        self.network_calls += 1
        body = client.request("GET", SEARCH_URL, params=params).content
        return int(_parse_page(body)["hitCount"])

    def fetch(self, query: str) -> FetchSummary:
        summary = FetchSummary()
        cursor = "*"
        while True:
            page, from_store = self.get_page(query, cursor)
            results = page["resultList"]["result"]
            summary.hit_count = int(page["hitCount"])
            summary.records += len(results)
            summary.files.append(self.store.path(SOURCE, self.page_request(query, cursor), "json"))
            log.info(
                "%s page %d: %d records (%d of %d)",
                "raw store hit" if from_store else "network",
                len(summary.files),
                len(results),
                summary.records,
                summary.hit_count,
            )
            next_cursor = page.get("nextCursorMark")
            # The last page either repeats the cursor or comes back empty.
            if not results or not next_cursor or next_cursor == cursor:
                break
            if summary.records >= summary.hit_count:
                break
            cursor = next_cursor
        if summary.records != summary.hit_count:
            log.warning("fetched %d records but hitCount is %d", summary.records, summary.hit_count)
        summary.network_calls = self.network_calls
        summary.store_hits = self.store_hits
        return summary


def _parse_page(body: bytes) -> dict:
    data = json.loads(body)
    if "hitCount" not in data or "resultList" not in data:
        raise FetchError(f"unexpected Europe PMC response: {body[:200]!r}")
    return data
