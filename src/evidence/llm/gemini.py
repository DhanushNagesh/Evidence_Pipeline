"""Gemini via `google-genai` `models.generate_content` with `response_json_schema` (D41).

The request sets temperature 0, `response_mime_type="application/json"`, the Pydantic model's JSON
schema, an explicit thinking config, and an output token cap. Token counts come from the
response's `usage_metadata` (prompt, candidates, thoughts), never from an estimate.

Transport failures (HTTP 429 and 5xx, timeouts) are retried with jittered exponential backoff.
A reply that arrives but does not parse is never retried: it goes to the cache and the parser
raises, so the same request always yields the same outcome.
"""

import random
import time

import httpx
from google import genai
from google.genai import errors, types

from evidence.config import get_settings
from evidence.llm.base import LLMCallError, LLMProvider, RawResponse, Usage

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class GeminiProvider(LLMProvider):
    def __init__(
        self,
        model: str,
        *,
        thinking_budget: int | None = 0,
        thinking_level: str | None = None,
        max_output_tokens: int = 2048,
        max_attempts: int = 6,
        timeout_s: float = 120.0,
        client: genai.Client | None = None,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        if (thinking_budget is None) == (thinking_level is None):
            raise ValueError("set exactly one of thinking_budget and thinking_level")
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts
        if client is None:
            key = get_settings().gemini_api_key
            if key is None or not key.get_secret_value():
                raise RuntimeError("GEMINI_API_KEY is empty in .env")
            client = genai.Client(
                api_key=key.get_secret_value(),
                http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
            )
        self.client = client

    def generation_settings(self) -> dict[str, object]:
        return {
            "temperature": 0.0,
            "thinking_budget": self.thinking_budget,
            "thinking_level": self.thinking_level,
            "max_output_tokens": self.max_output_tokens,
        }

    def _config(self, json_schema: dict) -> types.GenerateContentConfig:
        thinking = (
            types.ThinkingConfig(thinking_budget=self.thinking_budget)
            if self.thinking_budget is not None
            else types.ThinkingConfig(thinking_level=self.thinking_level)
        )
        return types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=json_schema,
            thinking_config=thinking,
            max_output_tokens=self.max_output_tokens,
        )

    def _call(self, prompt_text: str, json_schema: dict) -> RawResponse:
        config = self._config(json_schema)
        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt_text, config=config
                )
            except errors.APIError as exc:
                if exc.code in RETRY_STATUS and attempt < self.max_attempts:
                    _sleep(attempt)
                    continue
                raise LLMCallError(f"Gemini API error {exc.code}: {exc.message}") from exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < self.max_attempts:
                    _sleep(attempt)
                    continue
                raise LLMCallError(f"Gemini transport error: {type(exc).__name__}") from exc
            latency_ms = (time.perf_counter() - started) * 1000
            return _raw(resp, latency_ms)
        raise AssertionError("unreachable")


def _sleep(attempt: int) -> None:
    time.sleep(min(60.0, random.uniform(0, 2 ** (attempt - 1))))


def _raw(resp: types.GenerateContentResponse, latency_ms: float) -> RawResponse:
    um = resp.usage_metadata
    if um is None:
        usage = Usage(input_tokens=0, output_tokens=0, thinking_tokens=0, reported=False)
    else:
        usage = Usage(
            input_tokens=um.prompt_token_count or 0,
            output_tokens=um.candidates_token_count or 0,
            thinking_tokens=um.thoughts_token_count or 0,
        )
    finish = None
    text = None
    if resp.candidates:
        cand = resp.candidates[0]
        finish = cand.finish_reason.name if cand.finish_reason is not None else None
        if cand.content and cand.content.parts:
            # Thought summaries are off (include_thoughts unset), so every part is answer text.
            text = "".join(p.text for p in cand.content.parts if p.text and not p.thought) or None
    return RawResponse(
        text=text,
        usage=usage,
        latency_ms=latency_ms,
        finish_reason=finish,
        model_version=resp.model_version,
    )
