import json
import random
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from evidence.ingest import rawstore
from evidence.ingest.europepmc import SEARCH_URL, EuropePMCFetcher
from evidence.ingest.http import FetchError, PoliteClient, TokenBucket, redact
from evidence.ingest.pubmed import EUTILS, PubMedFetcher, PubMedQuery
from evidence.ingest.rawstore import RawStore, canonical_request, request_key

API_KEY = "test-key-0000"
EMAIL = "someone@example.org"


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _client(clock, rate=10.0):
    return PoliteClient(
        TokenBucket(rate, clock=clock, sleep=clock.sleep),
        client=httpx.Client(),
        sleep=clock.sleep,
        rng=random.Random(0),
    )


# Raw store


def test_store_roundtrip_and_never_overwrites(tmp_path):
    store = RawStore(tmp_path)
    req = {"source": "pubmed", "term": "x", "retstart": 0}
    assert store.get("pubmed", req, "json") is None
    path = store.put("pubmed", req, "json", b'{"a": 1}')
    assert path.parent == tmp_path / "pubmed"
    assert path.name == f"{request_key(req)}.json"
    assert store.get("pubmed", req, "json") == b'{"a": 1}'
    with pytest.raises(FileExistsError):
        store.put("pubmed", req, "json", b'{"a": 2}')
    assert store.get("pubmed", req, "json") == b'{"a": 1}'
    assert store.files("pubmed", "json") == [path]  # the .meta sidecar is not listed


def test_canonical_request_ignores_key_order_and_credentials():
    a = {"term": "x", "retstart": 0, "api_key": "secret", "email": "e@x.org", "tool": "t"}
    b = {"retstart": 0, "term": "x"}
    assert canonical_request(a) == canonical_request(b) == '{"retstart":0,"term":"x"}'
    assert request_key(a) == request_key(b)
    assert request_key({"retstart": 0}) != request_key({"retstart": "0"})


def test_sidecar_records_request_without_credentials(tmp_path):
    path = RawStore(tmp_path).put("pubmed", {"term": "x", "api_key": API_KEY}, "xml", b"<a/>")
    meta = json.loads(path.with_name(path.name + ".meta").read_text())
    assert meta["request"] == {"term": "x"}
    assert API_KEY not in path.with_name(path.name + ".meta").read_text()


def test_crash_between_sidecar_and_body_is_recoverable(tmp_path):
    store = RawStore(tmp_path)
    req = {"term": "x"}
    path = store.path("pubmed", req, "json")
    path.parent.mkdir(parents=True)
    path.with_name(path.name + ".meta").write_text("{}")
    store.put("pubmed", req, "json", b"{}")
    assert path.read_bytes() == b"{}"


def test_raw_dir_comes_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_DIR", str(tmp_path / "elsewhere"))
    assert RawStore().root == tmp_path / "elsewhere"
    monkeypatch.delenv("RAW_DIR")
    monkeypatch.setattr(rawstore._RawStoreSettings, "model_config", {"env_file": None})
    assert rawstore.default_root() == rawstore.PROJECT_ROOT / "data" / "raw"


# Rate limiter and retry


@pytest.mark.parametrize("rate", [3.0, 10.0])
def test_token_bucket_never_exceeds_rate_in_any_one_second_window(rate):
    clock = FakeClock()
    bucket = TokenBucket(rate, clock=clock, sleep=clock.sleep)
    sends = []
    for _ in range(40):
        bucket.acquire()
        sends.append(clock.now)
    assert sends[0] == 0.0
    gaps = [b - a for a, b in zip(sends, sends[1:], strict=False)]
    assert min(gaps) == pytest.approx(1 / rate)
    # 1e-9 absorbs float drift in the summed waits: send 11 at rate 10 lands at 0.9999999999.
    for start in sends:
        assert sum(start <= t < start + 1.0 - 1e-9 for t in sends) <= rate
    # And it is not slower than needed: 40 sends take (40 - 1) / rate seconds.
    assert sends[-1] == pytest.approx(39 / rate)


def test_token_bucket_refills_while_idle():
    clock = FakeClock()
    bucket = TokenBucket(3.0, clock=clock, sleep=clock.sleep)
    bucket.acquire()
    clock.now += 5.0
    assert bucket.acquire() == 0.0


def test_token_bucket_with_capacity_allows_a_burst():
    clock = FakeClock()
    bucket = TokenBucket(3.0, capacity=3, clock=clock, sleep=clock.sleep)
    assert [bucket.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert bucket.acquire() == pytest.approx(1 / 3)


@respx.mock
def test_retries_429_and_5xx_with_backoff_then_succeeds():
    url = "https://api.example.org/x"
    route = respx.get(url).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, text="ok"),
        ]
    )
    clock = FakeClock()
    client = _client(clock)
    assert client.request("GET", url).text == "ok"
    assert route.call_count == 3
    backoffs = [s for s in clock.sleeps if s > 0.11]  # drop rate-limiter waits (0.1 s at 10/s)
    assert len(backoffs) == 2
    assert backoffs[0] <= 1.0  # attempt 1: uniform in [0, 1]
    assert backoffs[1] >= 7.0  # Retry-After wins over the jittered [0, 2]


@respx.mock
def test_transport_errors_are_retried():
    url = "https://api.example.org/x"
    route = respx.get(url).mock(
        side_effect=[httpx.ConnectTimeout("slow"), httpx.Response(200, text="ok")]
    )
    assert _client(FakeClock()).request("GET", url).text == "ok"
    assert route.call_count == 2


@respx.mock
def test_other_4xx_raises_at_once_with_key_redacted():
    url = "https://api.example.org/x"
    route = respx.get(url).mock(
        return_value=httpx.Response(400, json={"error": "API key invalid", "api-key": API_KEY})
    )
    with pytest.raises(FetchError) as info:
        _client(FakeClock()).request("GET", url, params={"api_key": API_KEY, "email": EMAIL})
    assert route.call_count == 1
    assert API_KEY not in str(info.value)
    assert EMAIL not in str(info.value)


@respx.mock
def test_gives_up_after_max_attempts():
    url = "https://api.example.org/x"
    route = respx.get(url).mock(return_value=httpx.Response(502))
    client = _client(FakeClock())
    client.max_attempts = 4
    with pytest.raises(FetchError, match="gave up after 4 attempts"):
        client.request("GET", url)
    assert route.call_count == 4


def test_redact_masks_query_and_json_forms():
    assert redact(f"a?api_key={API_KEY}&email={EMAIL}&x=1") == (
        "a?api_key=REDACTED&email=REDACTED&x=1"
    )
    assert API_KEY not in redact(f'{{"api-key": "{API_KEY}"}}')


# PubMed


def pubmed_xml(pmids):
    articles = "".join(
        f"<PubmedArticle><MedlineCitation><PMID>{p}</PMID>"
        f"<Article><ArticleTitle>Title {p}</ArticleTitle></Article>"
        f"</MedlineCitation></PubmedArticle>"
        for p in pmids
    )
    return f'<?xml version="1.0"?><PubmedArticleSet>{articles}</PubmedArticleSet>'.encode()


QUERY = PubMedQuery(term='"robotic surgical procedures"[MeSH]', mindate="2024", maxdate="2024")
IDS = [str(40_000_000 + i) for i in range(1203)]


def _esearch(ids=IDS):
    return httpx.Response(
        200,
        json={
            "esearchresult": {
                "count": str(len(ids)),
                "retmax": str(len(ids)),
                "retstart": "0",
                "querykey": "1",
                "webenv": "MCID_abc",
                "idlist": ids,
            }
        },
    )


def _history_efetch(request):
    q = parse_qs(request.url.query.decode())
    assert q["WebEnv"] == ["MCID_abc"] and q["query_key"] == ["1"]
    start, size = int(q["retstart"][0]), int(q["retmax"][0])
    return httpx.Response(200, content=pubmed_xml(IDS[start : start + size]))


def _fetcher(store, clock, api_key=API_KEY):
    return PubMedFetcher(
        store, api_key=api_key, email=EMAIL, batch_size=500, client=_client(clock, 10.0)
    )


@respx.mock
def test_pubmed_pages_through_history_then_rerun_makes_no_calls(tmp_path):
    store = RawStore(tmp_path)
    esearch = respx.get(EUTILS + "esearch.fcgi").mock(return_value=_esearch())
    efetch = respx.get(EUTILS + "efetch.fcgi").mock(side_effect=_history_efetch)

    first = _fetcher(store, FakeClock()).fetch(QUERY)
    assert (first.count, first.network_calls, first.store_hits) == (1203, 4, 0)
    assert esearch.call_count == 1 and efetch.call_count == 3
    starts = [parse_qs(c.request.url.query.decode())["retstart"] for c in efetch.calls]
    assert starts == [["0"], ["500"], ["1000"]]
    sent = parse_qs(esearch.calls[0].request.url.query.decode())
    assert sent["api_key"] == [API_KEY] and sent["tool"] == ["evidence-pipeline"]
    assert sent["usehistory"] == ["y"] and sent["datetype"] == ["pdat"]

    second = PubMedFetcher(store, api_key=API_KEY, email=EMAIL, batch_size=500)
    result = second.fetch(QUERY)
    assert (result.network_calls, result.store_hits) == (0, 4)
    assert second._client is None  # no HTTP client was ever created
    assert result.files == first.files
    assert esearch.call_count == 1 and efetch.call_count == 3
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert API_KEY.encode() not in path.read_bytes()
            assert EMAIL.encode() not in path.read_bytes()


@respx.mock
def test_pubmed_expired_webenv_falls_back_to_id_list(tmp_path):
    respx.get(EUTILS + "esearch.fcgi").mock(return_value=_esearch(IDS[:300]))
    respx.get(EUTILS + "efetch.fcgi").mock(
        return_value=httpx.Response(
            200, content=b"<eFetchResult><ERROR>Unable to obtain query #1</ERROR></eFetchResult>"
        )
    )
    missing = IDS[7]
    by_id = respx.post(EUTILS + "efetch.fcgi").mock(
        side_effect=lambda r: httpx.Response(
            200,
            content=pubmed_xml(
                [p for p in parse_qs(r.content.decode())["id"][0].split(",") if p != missing]
            ),
        )
    )
    result = _fetcher(RawStore(tmp_path), FakeClock()).fetch(QUERY)
    assert by_id.call_count == 1
    assert parse_qs(by_id.calls[0].request.content.decode())["id"][0].split(",") == IDS[:300]
    assert result.missing_pmids == [missing]
    assert len(result.files) == 1 and result.files[0].exists()


@respx.mock
def test_pubmed_error_response_is_not_stored(tmp_path):
    respx.get(EUTILS + "esearch.fcgi").mock(
        return_value=httpx.Response(200, json={"error": "API key invalid"})
    )
    with pytest.raises(FetchError, match="API key invalid"):
        _fetcher(RawStore(tmp_path), FakeClock()).fetch(QUERY)
    assert not list(tmp_path.rglob("*.json"))


def test_pubmed_rate_depends_on_key(tmp_path):
    # 5% under NCBI's 10/s and 3/s limits.
    assert PubMedFetcher(RawStore(tmp_path), api_key=API_KEY, email=EMAIL).rate == 9.5
    assert PubMedFetcher(RawStore(tmp_path), api_key="", email=EMAIL).rate == 2.85


# Europe PMC


def _epmc_pages(request):
    q = parse_qs(request.url.query.decode())
    assert q["resultType"] == ["core"] and q["format"] == ["json"]
    cursor = q["cursorMark"][0]
    order = ["*", "c1", "c2"]
    i = order.index(cursor)
    n = [1000, 1000, 500][i]
    nxt = order[i + 1] if i + 1 < len(order) else cursor
    results = [{"id": f"{i}-{j}", "source": "MED"} for j in range(n)]
    return httpx.Response(
        200, json={"hitCount": 2500, "nextCursorMark": nxt, "resultList": {"result": results}}
    )


@respx.mock
def test_europepmc_follows_cursor_then_rerun_makes_no_calls(tmp_path):
    route = respx.get(SEARCH_URL).mock(side_effect=_epmc_pages)
    store = RawStore(tmp_path)
    first = EuropePMCFetcher(store, client=_client(FakeClock(), 5.0)).fetch("robot")
    assert (first.records, first.hit_count, first.network_calls) == (2500, 2500, 3)
    assert [parse_qs(c.request.url.query.decode())["cursorMark"] for c in route.calls] == [
        ["*"],
        ["c1"],
        ["c2"],
    ]
    second = EuropePMCFetcher(store)
    again = second.fetch("robot")
    assert (again.records, again.network_calls, again.store_hits) == (2500, 0, 3)
    assert second._client is None
    assert route.call_count == 3


@respx.mock
def test_europepmc_stops_on_repeated_cursor(tmp_path):
    respx.get(SEARCH_URL).mock(
        return_value=httpx.Response(
            200, json={"hitCount": 5, "nextCursorMark": "*", "resultList": {"result": [{}] * 5}}
        )
    )
    result = EuropePMCFetcher(RawStore(tmp_path), client=_client(FakeClock())).fetch("robot")
    assert (result.records, result.network_calls) == (5, 1)
