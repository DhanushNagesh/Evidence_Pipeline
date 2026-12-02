"""PubMed E-utilities fetcher: esearch on the history server, then efetch in batches.

Every response goes through the raw store first, so a rerun reads files and makes no network
calls. The client is created lazily, on the first store miss, which makes "zero network calls"
checkable: `fetcher.network_calls` stays 0.

Store keys are logical, not literal URLs. An efetch batch is keyed by (esearch key, retstart,
retmax), not by its WebEnv, because the WebEnv is a session token that differs on every search;
keying on it would make every rerun a cache miss.
"""

import json
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from evidence.config import get_settings
from evidence.ingest.http import FetchError, PoliteClient, TokenBucket
from evidence.ingest.rawstore import RawStore, request_key

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
TOOL = "evidence-pipeline"
SOURCE = "pubmed"
# esearch returns at most 10,000 ids per call. The full id list is kept so every efetch batch
# can be checked against it; above this count that check is impossible, so the fetcher refuses
# and asks for a narrower date window instead.
MAX_IDS = 10_000
# NCBI allows 10 requests/s with an API key and 3/s without, counted on NCBI's clock. Sends are
# spaced exactly 1/rate apart here; network jitter can bunch them on arrival, so a 10th request
# could land inside the same second as the 1st. Running 5% under the limit absorbs that.
RATE_WITH_KEY = 9.5
RATE_WITHOUT_KEY = 2.85


@dataclass(frozen=True)
class PubMedQuery:
    term: str
    mindate: str  # YYYY/MM/DD (or YYYY, YYYY/MM), as E-utilities accepts
    maxdate: str
    datetype: str = "pdat"


@dataclass
class FetchSummary:
    count: int = 0
    files: list[Path] = field(default_factory=list)
    network_calls: int = 0
    store_hits: int = 0
    missing_pmids: list[str] = field(default_factory=list)


class PubMedFetcher:
    def __init__(
        self,
        store: RawStore,
        api_key: str | None = None,
        email: str | None = None,
        batch_size: int = 500,
        client: PoliteClient | None = None,
        offline: bool = False,
    ):
        if api_key is None and email is None:
            settings = get_settings()
            api_key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None
            email = settings.ncbi_email
        self.store = store
        self.api_key = api_key or None
        self.email = email or None
        self.batch_size = batch_size
        self._client = client
        self.offline = offline
        self.network_calls = 0
        self.store_hits = 0

    @property
    def rate(self) -> float:
        return RATE_WITH_KEY if self.api_key else RATE_WITHOUT_KEY

    @property
    def client(self) -> PoliteClient:
        if self.offline:
            raise FetchError("raw store miss in offline mode; run the fetch step first")
        if self._client is None:
            self._client = PoliteClient(TokenBucket(self.rate))
        return self._client

    def _identity(self) -> dict:
        params = {"tool": TOOL}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        return params

    def _call(self, method: str, endpoint: str, params: dict) -> bytes:
        client = self.client  # raises first in offline mode, so the counter stays honest
        self.network_calls += 1
        resp = client.request(
            method,
            EUTILS + endpoint,
            params=params | self._identity() if method == "GET" else self._identity(),
            data=params if method == "POST" else None,
        )
        return resp.content

    def search_request(self, query: PubMedQuery) -> dict:
        return {
            "source": SOURCE,
            "endpoint": "esearch",
            "db": "pubmed",
            "term": query.term,
            "datetype": query.datetype,
            "mindate": query.mindate,
            "maxdate": query.maxdate,
            "usehistory": "y",
            "retmax": MAX_IDS,
            "retmode": "json",
        }

    def search(self, query: PubMedQuery) -> dict:
        """The esearch result (count, webenv, querykey, idlist), from the store when present."""
        request = self.search_request(query)
        body = self.store.get(SOURCE, request, "json")
        if body is None:
            params = {k: v for k, v in request.items() if k not in ("source", "endpoint")}
            body = self._call("GET", "esearch.fcgi", params)
            result = _parse_esearch(body)
            self.store.put(SOURCE, request, "json", body)
            log.info(
                "network esearch: %s hits for %r [%s..%s]",
                result["count"],
                query.term,
                query.mindate,
                query.maxdate,
            )
        else:
            self.store_hits += 1
            result = _parse_esearch(body)
            log.info("raw store hit esearch: %s hits for %r", result["count"], query.term)
        return result

    def count(self, query: PubMedQuery) -> int:
        """Hit count only (retmax=0, not stored). For sizing a query; always a network call."""
        params = {
            "db": "pubmed",
            "term": query.term,
            "datetype": query.datetype,
            "mindate": query.mindate,
            "maxdate": query.maxdate,
            "retmax": 0,
            "retmode": "json",
        }
        return int(_parse_esearch(self._call("GET", "esearch.fcgi", params))["count"])

    def fetch(self, query: PubMedQuery) -> FetchSummary:
        """Fetch every record matching the query into the raw store, batch by batch."""
        search = self.search(query)
        count = int(search["count"])
        if count > MAX_IDS:
            raise FetchError(
                f"{count} hits exceeds {MAX_IDS}; split the date window into smaller queries"
            )
        ids = list(search["idlist"])
        if len(ids) != count:
            raise FetchError(f"esearch listed {len(ids)} ids for {count} hits")
        search_key = request_key(self.search_request(query))
        summary = FetchSummary(count=count)
        for retstart in range(0, count, self.batch_size):
            expected = ids[retstart : retstart + self.batch_size]
            request = {
                "source": SOURCE,
                "endpoint": "efetch",
                "search": search_key,
                "retstart": retstart,
                "retmax": self.batch_size,
                "rettype": "abstract",
                "retmode": "xml",
            }
            path = self.store.path(SOURCE, request, "xml")
            if path.exists():
                self.store_hits += 1
                got = pmids_in(path.read_bytes())
                log.info("raw store hit efetch %d-%d", retstart, retstart + len(expected) - 1)
            else:
                body, got = self._fetch_batch(search, retstart, expected)
                self.store.put(SOURCE, request, "xml", body)
            got_set = set(got)
            summary.missing_pmids += [p for p in expected if p not in got_set]
            summary.files.append(path)
        summary.network_calls = self.network_calls
        summary.store_hits = self.store_hits
        return summary

    def _fetch_batch(self, search: dict, retstart: int, expected: list[str]) -> tuple[bytes, list]:
        """One efetch batch via WebEnv, falling back to an explicit id list.

        The fallback covers an expired WebEnv (NCBI drops them after some hours idle, so a run
        resumed the next day hits it) and a history batch whose PMIDs differ from the esearch
        id list. If the id-list fetch still lacks some PMIDs, they are returned as missing
        (typically deleted records) rather than retried forever.
        """
        params = {
            "db": "pubmed",
            "WebEnv": search["webenv"],
            "query_key": search["querykey"],
            "retstart": retstart,
            "retmax": self.batch_size,
            "rettype": "abstract",
            "retmode": "xml",
        }
        try:
            body = self._call("GET", "efetch.fcgi", params)
            got = pmids_in(body)
            if set(got) == set(expected):
                log.info("network efetch %d-%d via history", retstart, retstart + len(got) - 1)
                return body, got
            problem = f"history batch returned {len(got)} PMIDs, expected {len(expected)}"
        except (FetchError, ET.ParseError, ValueError) as exc:
            problem = str(exc)
        log.warning("efetch %d via history failed (%s); fetching by id list", retstart, problem)
        body = self._call(
            "POST",
            "efetch.fcgi",
            {"db": "pubmed", "id": ",".join(expected), "rettype": "abstract", "retmode": "xml"},
        )
        got = pmids_in(body)
        extra = set(got) - set(expected)
        if extra:
            raise FetchError(f"efetch by id returned unrequested PMIDs: {sorted(extra)[:5]}")
        log.info("network efetch %d by id list: %d of %d", retstart, len(got), len(expected))
        return body, got


def _parse_esearch(body: bytes) -> dict:
    data = json.loads(body)
    if "error" in data:
        raise FetchError(f"esearch error: {data['error']}")
    result = data.get("esearchresult")
    if not isinstance(result, dict) or "count" not in result:
        raise FetchError(f"unexpected esearch response: {body[:200]!r}")
    if "ERROR" in result:
        raise FetchError(f"esearch error: {result['ERROR']}")
    return result


def pmids_in(body: bytes) -> list[str]:
    """PMIDs of the articles in an efetch XML body. Raises ValueError on an error document."""
    root = ET.fromstring(body)
    if root.tag != "PubmedArticleSet":
        message = root.findtext("ERROR") or root.tag
        raise ValueError(f"efetch returned {message!r}, not a PubmedArticleSet")
    pmids = []
    for article in root:
        if article.tag == "PubmedArticle":
            pmids.append(article.findtext("MedlineCitation/PMID"))
        elif article.tag == "PubmedBookArticle":
            pmids.append(article.findtext("BookDocument/PMID"))
    return pmids
