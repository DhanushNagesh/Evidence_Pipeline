"""Provider-independent structured LLM calls: prompt rendering, cache, trace, budget, parsing.

`LLMProvider.generate` is the only way code here talks to a model. It renders a versioned prompt
file, looks the request up in the cache, calls the provider on a miss, and validates the reply
against a Pydantic schema. Any reply that does not validate raises `StructuredOutputError` after
the call is traced. The caller gets an object or an exception, never a default label.
"""

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evidence.llm.budget import BudgetGuard, PriceTable, Tier
from evidence.llm.cache import CacheEntry, CacheStore
from evidence.llm.trace import CallTrace, Tracer

PROMPTS_DIR = Path(__file__).parent / "prompts"
_PLACEHOLDER = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model's reply was empty, not JSON, did not match the schema, or failed a code check."""

    def __init__(self, message: str, trace: CallTrace):
        super().__init__(message)
        self.trace = trace


class LLMCallError(RuntimeError):
    """The API call itself failed (after retries). Nothing came back to parse."""

    def __init__(self, message: str, trace: CallTrace | None = None):
        super().__init__(message)
        self.trace = trace


class QuotaExhaustedError(LLMCallError):
    """The provider refused for lack of credit or a reached spend limit. Every later call would
    fail the same way, so a run must stop here rather than count the rest as failed records."""


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    thinking_tokens: int = Field(ge=0)
    reported: bool = True


class RawResponse(BaseModel):
    """What a provider returns from one API call, before any parsing."""

    model_config = ConfigDict(extra="forbid")

    text: str | None
    usage: Usage
    latency_ms: float
    finish_reason: str | None = None
    model_version: str | None = None


def prompt_path(name: str, version: int) -> Path:
    return PROMPTS_DIR / name / f"v{version}.md"


def render_prompt(name: str, version: int, variables: Mapping[str, str]) -> str:
    """Fill `{{var}}` placeholders in prompts/<name>/v<version>.md.

    Raises if a placeholder has no value or a value has no placeholder: either means the prompt and
    the calling code disagree. Values are inserted verbatim, so an abstract containing "{{x}}" is
    not expanded (substitution is a single pass over the template).
    """
    template = prompt_path(name, version).read_text(encoding="utf-8")
    wanted = set(_PLACEHOLDER.findall(template))
    given = set(variables)
    if wanted != given:
        raise ValueError(
            f"prompt {name}/v{version}: missing {sorted(wanted - given)}, "
            f"unused {sorted(given - wanted)}"
        )
    return _PLACEHOLDER.sub(lambda m: str(variables[m.group(1)]), template)


def cache_key(
    model: str,
    prompt_name: str,
    prompt_version: int,
    rendered: str,
    json_schema: dict,
    generation: Mapping[str, object],
) -> str:
    """sha256 over everything that changes the reply: model, prompt id, rendered input, output
    schema, and generation settings (temperature, thinking, token cap)."""
    payload = json.dumps(
        {
            "model": model,
            "prompt_name": prompt_name,
            "prompt_version": f"v{prompt_version}",
            "input": rendered,
            "schema": json_schema,
            "generation": dict(generation),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


ErrorKind = Literal["parse", "validation", "check", "empty", "api"]


class LLMProvider(ABC):
    """Subclasses implement `_call`; everything else is shared."""

    def __init__(
        self,
        model: str,
        *,
        cache: CacheStore,
        tracer: Tracer,
        prices: PriceTable,
        budget: BudgetGuard | None,
        run_label: str,
        tier: Tier = "standard",
    ):
        self.model = model
        self.cache = cache
        self.tracer = tracer
        self.prices = prices
        self.budget = budget
        self.run_label = run_label
        self.tier = tier
        prices.check_model(model)

    @abstractmethod
    def generation_settings(self) -> dict[str, object]:
        """Settings that change the reply; part of the cache key."""

    @abstractmethod
    def _call(self, prompt_text: str, json_schema: dict) -> RawResponse:
        """One API call. Raise LLMCallError if nothing usable came back from the API."""

    def request_key(
        self, prompt_name: str, prompt_version: int, variables: Mapping[str, str], schema: type
    ) -> tuple[str, str, dict]:
        rendered = render_prompt(prompt_name, prompt_version, variables)
        json_schema = schema.model_json_schema()
        key = cache_key(
            self.model,
            prompt_name,
            prompt_version,
            rendered,
            json_schema,
            self.generation_settings(),
        )
        return key, rendered, json_schema

    def cached(
        self, prompt_name: str, prompt_version: int, variables: Mapping[str, str], schema: type
    ) -> CacheEntry | None:
        """The cached reply for this request, if any. Costs nothing and writes no trace."""
        key, _, _ = self.request_key(prompt_name, prompt_version, variables, schema)
        return self.cache.get(key)

    def generate(
        self,
        prompt_name: str,
        prompt_version: int,
        variables: Mapping[str, str],
        schema: type[T],
        check: Callable[[T], None] | None = None,
    ) -> tuple[T, CallTrace]:
        """Validated reply and its trace. Raises StructuredOutputError or LLMCallError.

        `check` runs after schema validation for rules a JSON schema cannot state (for example,
        that returned criterion ids equal the expected ones); a ValueError from it is a failure
        like any other.
        """
        key, rendered, json_schema = self.request_key(
            prompt_name, prompt_version, variables, schema
        )
        started = time.perf_counter()
        entry = self.cache.get(key)
        hit = entry is not None
        if entry is None:
            if self.budget is not None:
                self.budget.check_can_spend()
            try:
                raw = self._call(rendered, json_schema)
            except LLMCallError as exc:
                trace = self._trace(
                    key, prompt_name, prompt_version, False, None, 0.0, started, "api", str(exc)
                )
                exc.trace = trace
                raise
            cost = self.prices.cost(self.model, raw.usage, self.tier)
            entry = CacheEntry(
                cache_key=key,
                model=self.model,
                prompt_name=prompt_name,
                prompt_version=f"v{prompt_version}",
                response_text=raw.text,
                finish_reason=raw.finish_reason,
                model_version=raw.model_version,
                input_tokens=raw.usage.input_tokens,
                output_tokens=raw.usage.output_tokens,
                thinking_tokens=raw.usage.thinking_tokens,
                usage_reported=raw.usage.reported,
                latency_ms=raw.latency_ms,
                pricing_tier=self.tier,
                cost_usd=cost,
            )
            self.cache.put(entry)
            if self.budget is not None:
                self.budget.charge(cost)
        cost_now = 0.0 if hit else entry.cost_usd

        kind: ErrorKind | None = None
        message = None
        obj = None
        if not entry.response_text or not entry.response_text.strip():
            kind, message = "empty", f"empty reply (finish_reason={entry.finish_reason})"
        else:
            try:
                obj = schema.model_validate_json(entry.response_text)
            except ValidationError as exc:
                kind = "parse" if _is_json_error(exc) else "validation"
                message = _short(str(exc))
            if obj is not None and check is not None:
                try:
                    check(obj)
                except ValueError as exc:
                    kind, message, obj = "check", _short(str(exc)), None
        trace = self._trace(
            key, prompt_name, prompt_version, hit, entry, cost_now, started, kind, message
        )
        if kind is not None:
            raise StructuredOutputError(f"{prompt_name}/v{prompt_version}: {message}", trace)
        return obj, trace

    def _trace(
        self,
        key: str,
        prompt_name: str,
        prompt_version: int,
        hit: bool,
        entry: CacheEntry | None,
        cost: float,
        started: float,
        kind: ErrorKind | None,
        message: str | None,
    ) -> CallTrace:
        latency = (time.perf_counter() - started) * 1000 if hit or entry is None else None
        trace = CallTrace(
            run_label=self.run_label,
            model=self.model,
            prompt_name=prompt_name,
            prompt_version=f"v{prompt_version}",
            cache_key=key,
            cache_hit=hit,
            input_tokens=0 if hit or entry is None else entry.input_tokens,
            output_tokens=0 if hit or entry is None else entry.output_tokens,
            thinking_tokens=0 if hit or entry is None else entry.thinking_tokens,
            latency_ms=latency if latency is not None else entry.latency_ms,
            cost_usd=cost,
            parse_ok=kind is None,
            error_kind=kind,
            error=message,
        )
        self.tracer.record(trace)
        return trace


def _is_json_error(exc: ValidationError) -> bool:
    return any(e["type"] == "json_invalid" for e in exc.errors())


def _short(text: str, limit: int = 2000) -> str:
    return text if len(text) <= limit else text[:limit] + "..."
