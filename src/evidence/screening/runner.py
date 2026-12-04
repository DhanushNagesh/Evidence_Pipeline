"""Opening a traced, cached, budget-guarded provider, the pre-run spend gate, and a thread pool.

Every paid script goes through `open_provider` and `spend_gate` (CLAUDE.md rule 6): the gate prints
the estimated $ of the calls not yet cached and the Phase budget left, and refuses to continue
without --confirm-spend or when the estimate exceeds what is left.
"""

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from typing import Any

from evidence.db import connect
from evidence.llm.base import LLMProvider
from evidence.llm.budget import BudgetGuard, Tier, load_prices, preflight, remaining_usd
from evidence.llm.cache import PostgresCache
from evidence.llm.trace import PostgresTracer

log = logging.getLogger(__name__)

# D44. reasoning_effort "minimal" is the lowest gpt-5-nano accepts.
WORKHORSE = {"model": "gpt-5-nano", "reasoning_effort": "minimal"}

# Characters per input token, for estimates only. English prose runs about 4 characters per
# token on OpenAI's tokenizers; 3.5 overstates the token count a little, so estimates err high.
CHARS_PER_TOKEN = 3.5


def make_provider(
    conn,
    run_label: str,
    *,
    model: str,
    reasoning_effort: str | None = None,
    thinking_level: str | None = None,
    tier: Tier = "standard",
    max_output_tokens: int = 2048,
    remaining: float,
) -> LLMProvider:
    prices = load_prices()
    prices.check_model(model)
    common = dict(
        cache=PostgresCache(conn),
        tracer=PostgresTracer(conn),
        prices=prices,
        budget=BudgetGuard(remaining),
        run_label=run_label,
        tier=tier,
    )
    provider = prices.models[model].provider
    if provider == "openai":
        from evidence.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(
            model, reasoning_effort=reasoning_effort, max_output_tokens=max_output_tokens, **common
        )
    if provider == "gemini":
        from evidence.llm.gemini import GeminiProvider

        if thinking_level:
            return GeminiProvider(
                model, thinking_budget=None, thinking_level=thinking_level, **common
            )
        return GeminiProvider(model, **common)
    raise ValueError(f"no provider class for {provider!r}")


@contextmanager
def open_provider(run_label: str, **model_settings) -> Iterator[LLMProvider]:
    settings = {**WORKHORSE, **model_settings}
    with connect(autocommit=True) as conn:
        spent = PostgresTracer(conn).spent_usd()
        yield make_provider(conn, run_label, remaining=remaining_usd(spent), **settings)


Request = tuple[str, int, dict[str, str], type]


def spend_gate(
    provider: LLMProvider,
    requests: Sequence[Request],
    *,
    output_tokens: float,
    confirm_spend: bool,
    input_tokens_per_char: float = 1 / CHARS_PER_TOKEN,
) -> float:
    """Estimate the uncached requests' cost, print it with the budget left, and gate the run.

    `output_tokens` is the expected billed output per call (visible output plus reasoning). Returns
    the estimate. Raises BudgetExceededError, or SystemExit without --confirm-spend.
    """
    keys_and_chars = []
    for name, version, variables, schema in requests:
        key, rendered, json_schema = provider.request_key(name, version, variables, schema)
        keys_and_chars.append((key, len(rendered) + len(str(json_schema))))
    cached = set()
    get_many = getattr(provider.cache, "get_many", None)
    if get_many is not None:
        cached = set(get_many([k for k, _ in keys_and_chars]))
    else:
        cached = {k for k, _ in keys_and_chars if provider.cache.get(k) is not None}
    todo = [c for k, c in keys_and_chars if k not in cached]
    mean_in = (sum(todo) / len(todo)) * input_tokens_per_char if todo else 0.0
    estimate = provider.prices.estimate(
        provider.model, len(todo), mean_in, output_tokens, provider.tier
    )
    print(
        f"{provider.model} ({provider.tier}): {len(requests)} requests, {len(cached)} cached, "
        f"{len(todo)} to call; ~{mean_in:.0f} input and {output_tokens:.0f} output tokens per call"
    )
    remaining = provider.budget.remaining if provider.budget is not None else float("inf")
    preflight(estimate, remaining, confirm_spend=confirm_spend)
    return estimate


def run_many(
    fn: Callable[[Any], Any], items: Iterable[Any], *, workers: int = 8
) -> list[tuple[Any, Any, BaseException | None]]:
    """Apply fn to each item on a thread pool. Returns (item, result, error) in input order.

    Errors are returned, not raised, so one failed call cannot hide the others; the caller counts
    them. BudgetExceededError is re-raised at once: every later call would fail the same way.
    """
    from evidence.llm.budget import BudgetExceededError

    items = list(items)
    out: list[tuple[Any, Any, BaseException | None] | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
        for done, fut in enumerate(as_completed(futures), 1):
            if done % 500 == 0:
                log.info("run_many: %d of %d done", done, len(items))
            i = futures[fut]
            try:
                out[i] = (items[i], fut.result(), None)
            except BudgetExceededError:
                for f in futures:
                    f.cancel()
                raise
            except Exception as exc:  # counted by the caller
                out[i] = (items[i], None, exc)
    return out  # type: ignore[return-value]
