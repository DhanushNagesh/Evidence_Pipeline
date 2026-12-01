"""HTTP plumbing shared by the PubMed and Europe PMC fetchers: rate limit, retry, redaction."""

import logging
import random
import re
import time
from collections.abc import Callable, Mapping

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
# Query strings (api_key=...) and JSON error bodies: NCBI echoes a rejected key as "api-key": "...".
_SECRET_PARAM = re.compile(
    r"((?:api[_-]key|email)[\"']?\s*[:=]\s*[\"']?)[^\"'&\s,}]+", re.IGNORECASE
)


class FetchError(RuntimeError):
    pass


def redact(text: str) -> str:
    """Mask api_key and email values so URLs and error bodies can be logged or raised."""
    return _SECRET_PARAM.sub(r"\1REDACTED", text)


class TokenBucket:
    """Blocks until a request may be sent, so sends never exceed `rate` per second.

    Capacity 1 (the default) allows no burst: sends are spaced at least 1/rate seconds apart,
    so any one-second window holds at most `rate` sends. A larger capacity would let `capacity`
    requests out at once after an idle spell, and a burst of 3 right after a refill can put 5
    requests inside one second at rate 3, which NCBI counts as over the limit.
    """

    def __init__(
        self,
        rate: float,
        capacity: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if rate <= 0 or capacity < 1:
            raise ValueError("rate must be > 0 and capacity >= 1")
        self.rate = rate
        self.capacity = capacity
        self._clock = clock
        self._sleep = sleep
        self._tokens = capacity
        self._last = clock()

    def acquire(self) -> float:
        """Take one token, sleeping first if none is available. Returns the seconds slept."""
        self._refill()
        waited = 0.0
        if self._tokens < 1:
            waited = (1 - self._tokens) / self.rate
            self._sleep(waited)
            self._refill()
            # A real sleep can return a hair early; never go negative on that rounding.
            self._tokens = max(self._tokens, 1.0)
        self._tokens -= 1
        return waited

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now


class PoliteClient:
    """httpx client wrapper: one token per attempt, retry with backoff on 429/5xx and timeouts.

    Backoff is "full jitter": attempt n sleeps a uniform random time in [0, base * 2**(n-1)],
    capped at max_delay, or at least the server's Retry-After seconds when it sends one. Other
    4xx responses raise at once (a bad query does not get better on retry).
    """

    def __init__(
        self,
        bucket: TokenBucket,
        client: httpx.Client | None = None,
        max_attempts: int = 6,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ):
        self.bucket = bucket
        self.client = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._rng = rng or random.Random()
        self.attempts = 0

    def request(
        self,
        method: str,
        url: str,
        params: Mapping | None = None,
        data: Mapping | None = None,
    ) -> httpx.Response:
        last_problem = ""
        for attempt in range(1, self.max_attempts + 1):
            self.bucket.acquire()
            self.attempts += 1
            retry_after = None
            try:
                resp = self.client.request(method, url, params=params, data=data)
            except httpx.TransportError as exc:
                last_problem = f"{type(exc).__name__}: {redact(str(exc))}"
            else:
                if resp.status_code < 400:
                    return resp
                where = redact(str(resp.request.url))
                if resp.status_code not in RETRY_STATUS:
                    body = redact(resp.text[:300])
                    raise FetchError(f"HTTP {resp.status_code} from {where}: {body}")
                last_problem = f"HTTP {resp.status_code} from {where}"
                retry_after = _retry_after_seconds(resp)
            if attempt == self.max_attempts:
                break
            delay = self._rng.uniform(0, min(self.max_delay, self.base_delay * 2 ** (attempt - 1)))
            if retry_after is not None:
                delay = max(delay, min(retry_after, self.max_delay))
            log.warning("attempt %d failed (%s); retrying in %.1fs", attempt, last_problem, delay)
            self._sleep(delay)
        raise FetchError(f"gave up after {self.max_attempts} attempts: {last_problem}")

    def close(self) -> None:
        self.client.close()


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        # HTTP-date form; rare for these APIs, so fall back to the computed backoff.
        return None
