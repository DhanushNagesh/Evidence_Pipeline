"""OpenAI via the Responses API with a strict JSON-schema text format (D43).

`client.responses.create(text={"format": {"type": "json_schema", "strict": True, ...}})` decodes
against the schema. Strict mode requires every object to list all its properties as required
and to set `additionalProperties: false`; `strict_schema` checks a Pydantic schema for that before
any request, so a model with a defaulted field fails here instead of as a 400 per call.

Reasoning models (gpt-5 family) reject `temperature`, so it is sent only when a reasoning effort
is not; for those models the run is not deterministic, and the cache is what makes reruns stable.
Usage: `output_tokens` includes reasoning tokens, so the visible part is stored as output and
`output_tokens_details.reasoning_tokens` as thinking; cost adds them back (both bill as output).
"""

import random
import time

import openai
from openai import OpenAI

from evidence.config import get_settings
from evidence.llm.base import (
    LLMCallError,
    LLMProvider,
    QuotaExhaustedError,
    RawResponse,
    Usage,
)

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def strict_schema(schema: dict) -> dict:
    """Return `schema` unchanged if OpenAI strict mode accepts its object shapes; else raise."""

    def walk(node, path):
        if isinstance(node, dict):
            if node.get("type") == "object":
                props = set(node.get("properties", {}))
                if set(node.get("required", [])) != props:
                    raise ValueError(f"{path}: strict mode needs every property required")
                if node.get("additionalProperties") is not False:
                    raise ValueError(f"{path}: strict mode needs additionalProperties false")
            if "default" in node:
                raise ValueError(f"{path}: defaults are not allowed in strict mode")
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}/{i}")

    walk(schema, "#")
    return schema


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        model: str,
        *,
        reasoning_effort: str | None,
        max_output_tokens: int = 2048,
        max_attempts: int = 6,
        timeout_s: float = 120.0,
        client: OpenAI | None = None,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts
        if client is None:
            key = get_settings().openai_api_key
            if key is None or not key.get_secret_value():
                raise RuntimeError("OPENAI_API_KEY is empty in .env")
            # The SDK's own retries are off so the retry policy (and its count) lives here.
            client = OpenAI(api_key=key.get_secret_value(), timeout=timeout_s, max_retries=0)
        self.client = client

    def generation_settings(self) -> dict[str, object]:
        return {
            "temperature": None if self.reasoning_effort else 0.0,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
        }

    def _request(self, prompt_text: str, json_schema: dict) -> dict:
        req = {
            "model": self.model,
            "input": prompt_text,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": json_schema.get("title", "output"),
                    "schema": strict_schema(json_schema),
                    "strict": True,
                }
            },
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        if self.reasoning_effort:
            req["reasoning"] = {"effort": self.reasoning_effort}
        else:
            req["temperature"] = 0.0
        return req

    def _call(self, prompt_text: str, json_schema: dict) -> RawResponse:
        req = self._request(prompt_text, json_schema)
        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                resp = self.client.responses.create(**req)
            except openai.APIStatusError as exc:
                if exc.status_code in RETRY_STATUS and attempt < self.max_attempts:
                    if _out_of_quota(exc):
                        raise QuotaExhaustedError(f"OpenAI quota exhausted: {exc.message}") from exc
                    _sleep(attempt)
                    continue
                raise LLMCallError(f"OpenAI API error {exc.status_code}: {exc.message}") from exc
            except (openai.APIConnectionError, openai.APITimeoutError) as exc:
                if attempt < self.max_attempts:
                    _sleep(attempt)
                    continue
                raise LLMCallError(f"OpenAI transport error: {type(exc).__name__}") from exc
            return _raw(resp, (time.perf_counter() - started) * 1000)
        raise AssertionError("unreachable")


def _out_of_quota(exc: openai.APIStatusError) -> bool:
    """429 for no credit or a reached spend limit: waiting does not help, so it is not retried."""
    body = exc.body if isinstance(exc.body, dict) else {}
    err = body.get("error", body) if isinstance(body, dict) else {}
    return isinstance(err, dict) and (
        err.get("type") == "insufficient_quota"
        or err.get("code") in {"insufficient_quota", "credit_balance_exhausted"}
    )


def _sleep(attempt: int) -> None:
    time.sleep(min(60.0, random.uniform(0, 2 ** (attempt - 1))))


def _raw(resp, latency_ms: float) -> RawResponse:
    u = resp.usage
    if u is None:
        usage = Usage(input_tokens=0, output_tokens=0, thinking_tokens=0, reported=False)
    else:
        reasoning = (
            (u.output_tokens_details.reasoning_tokens or 0) if u.output_tokens_details else 0
        )
        usage = Usage(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens - reasoning,
            thinking_tokens=reasoning,
        )
    finish = resp.status
    if resp.incomplete_details is not None and resp.incomplete_details.reason:
        finish = f"incomplete:{resp.incomplete_details.reason}"
    # output_text joins every output_text part; a refusal part contributes nothing, so a refusal
    # arrives as an empty reply and fails as "empty".
    text = resp.output_text or None
    return RawResponse(
        text=text,
        usage=usage,
        latency_ms=latency_ms,
        finish_reason=finish,
        model_version=resp.model,
    )
