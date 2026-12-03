"""LLM provider plumbing with a scripted provider: parse failures raise, the cache, the budget."""

from typing import Literal

import pytest
from google.genai import types
from pydantic import BaseModel, ConfigDict

from evidence.db import connect, migrate
from evidence.llm import base
from evidence.llm.base import LLMCallError, LLMProvider, RawResponse, StructuredOutputError, Usage
from evidence.llm.budget import (
    BudgetExceededError,
    BudgetGuard,
    load_prices,
    preflight,
)
from evidence.llm.cache import MemoryCache, PostgresCache
from evidence.llm.gemini import GeminiProvider
from evidence.llm.trace import MemoryTracer, PostgresTracer

PRICES = load_prices()
MODEL = "gemini-2.5-flash-lite"


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["include", "exclude"]
    words: int


class Scripted(LLMProvider):
    """Returns queued replies in order and counts API calls."""

    def __init__(self, replies, **kwargs):
        kwargs.setdefault("cache", MemoryCache())
        kwargs.setdefault("tracer", MemoryTracer())
        kwargs.setdefault("prices", PRICES)
        kwargs.setdefault("budget", None)
        kwargs.setdefault("run_label", "test")
        super().__init__(MODEL, **kwargs)
        self.replies = list(replies)
        self.calls = 0

    def generation_settings(self):
        return {"temperature": 0.0}

    def _call(self, prompt_text, json_schema):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return RawResponse(
            text=reply,
            usage=Usage(input_tokens=1000, output_tokens=200, thinking_tokens=50),
            latency_ms=12.0,
        )


def gen(p, title="Robotic surgery outcomes", **kw):
    return p.generate("smoke", 1, {"title": title}, Label, **kw)


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        ('{"label": "include", "words": ', "parse"),
        ("not json at all", "parse"),
        ('{"label": "maybe", "words": 3}', "validation"),
        ('{"label": "exclude"}', "validation"),
        ('{"label": "exclude", "words": 3, "extra": 1}', "validation"),
        ("", "empty"),
        (None, "empty"),
    ],
)
def test_bad_reply_raises_and_never_yields_a_label(reply, kind):
    p = Scripted([reply])
    result = None
    with pytest.raises(StructuredOutputError) as info:
        result = gen(p)
    assert result is None
    trace = info.value.trace
    assert trace.parse_ok is False and trace.error_kind == kind
    assert p.tracer.traces == [trace]
    # Billed even though it failed: the tokens were used.
    assert trace.cost_usd > 0


def test_failed_reply_is_cached_and_fails_again_for_free():
    p = Scripted(["{broken"])
    with pytest.raises(StructuredOutputError):
        gen(p)
    with pytest.raises(StructuredOutputError) as info:
        gen(p)
    assert p.calls == 1
    assert info.value.trace.cache_hit and info.value.trace.cost_usd == 0


def test_check_failure_raises():
    def words_must_be_three(obj):
        if obj.words != 3:
            raise ValueError(f"expected 3 words, got {obj.words}")

    p = Scripted(['{"label": "include", "words": 4}'])
    with pytest.raises(StructuredOutputError) as info:
        gen(p, check=words_must_be_three)
    assert info.value.trace.error_kind == "check"


def test_api_error_is_traced_and_raised():
    p = Scripted([LLMCallError("Gemini API error 400: bad schema")])
    with pytest.raises(LLMCallError) as info:
        gen(p)
    assert info.value.trace.error_kind == "api" and info.value.trace.cost_usd == 0
    assert p.cache.entries == {}


def test_cache_hit_costs_nothing_and_makes_no_call():
    p = Scripted(['{"label": "include", "words": 3}'])
    obj1, t1 = gen(p)
    obj2, t2 = gen(p)
    assert obj1 == obj2 == Label(label="include", words=3)
    assert p.calls == 1
    assert not t1.cache_hit and t1.cost_usd == pytest.approx((1000 * 0.10 + 250 * 0.40) / 1e6)
    assert t2.cache_hit and t2.cost_usd == 0 and t2.input_tokens == 0
    assert p.tracer.spent_usd() == pytest.approx(t1.cost_usd)


def test_different_input_or_version_misses_the_cache():
    p = Scripted(['{"label": "include", "words": 3}', '{"label": "exclude", "words": 2}'])
    gen(p, title="Robotic surgery outcomes")
    obj, trace = gen(p, title="Something else")
    assert p.calls == 2 and not trace.cache_hit and obj.label == "exclude"


def test_cost_uses_batch_rate_when_asked():
    usage = Usage(input_tokens=1000, output_tokens=200, thinking_tokens=50)
    assert PRICES.cost(MODEL, usage, "batch") == pytest.approx((1000 * 0.05 + 250 * 0.20) / 1e6)
    assert PRICES.cost("gemini-3.5-flash-lite", usage) == pytest.approx(
        (1000 * 0.30 + 250 * 2.50) / 1e6
    )


def test_unpriced_model_is_refused():
    with pytest.raises(KeyError):
        PRICES.check_model("gemini-9-ultra")


def test_preflight_refuses_an_estimate_over_the_remaining_budget(capsys):
    with pytest.raises(BudgetExceededError):
        preflight(5.01, 5.00, confirm_spend=True)
    assert "remaining Phase budget: $5.0000" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        preflight(1.0, 5.0, confirm_spend=False)
    preflight(1.0, 5.0, confirm_spend=True)


def test_budget_guard_stops_a_run_that_overspends():
    cost = (1000 * 0.10 + 250 * 0.40) / 1e6
    p = Scripted(['{"label": "include", "words": 3}'] * 3, budget=BudgetGuard(remaining=cost * 1.5))
    gen(p, title="a")
    with pytest.raises(BudgetExceededError):
        gen(p, title="b")  # this call's cost pushes spend past the remaining budget
    with pytest.raises(BudgetExceededError):
        gen(p, title="c")  # refused before calling
    assert p.calls == 2
    # A cached request still works after the budget is spent.
    obj, trace = gen(p, title="a")
    assert trace.cache_hit and obj.label == "include"


def test_render_prompt_rejects_missing_and_unused_variables():
    with pytest.raises(ValueError, match="missing"):
        base.render_prompt("smoke", 1, {})
    with pytest.raises(ValueError, match="unused"):
        base.render_prompt("smoke", 1, {"title": "x", "abstract": "y"})
    text = base.render_prompt("smoke", 1, {"title": "A {{title}} B"})
    assert "Record title: A {{title}} B" in text


def _response(text, finish="STOP", usage=True):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text=text)]),
                finish_reason=finish,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=812, candidates_token_count=31, thoughts_token_count=7
        )
        if usage
        else None,
        model_version="gemini-2.5-flash-lite",
    )


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate_content(self, *, model, contents, config):
        self.requests.append((model, contents, config))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def gemini(responses, **kw):
    return GeminiProvider(
        MODEL,
        client=FakeClient(responses),
        cache=MemoryCache(),
        tracer=MemoryTracer(),
        prices=PRICES,
        budget=None,
        run_label="test",
        **kw,
    )


def test_gemini_request_and_usage(monkeypatch):
    from google.genai import errors

    monkeypatch.setattr("evidence.llm.gemini._sleep", lambda attempt: None)
    busy = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded"}})
    p = gemini([busy, _response('{"label": "include", "words": 3}')])
    obj, trace = gen(p)
    assert obj.label == "include"
    model, contents, config = p.client.models.requests[-1]
    assert len(p.client.models.requests) == 2
    assert model == MODEL and "Robotic surgery outcomes" in contents
    assert config.temperature == 0.0
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == Label.model_json_schema()
    assert config.thinking_config.thinking_budget == 0
    assert (trace.input_tokens, trace.output_tokens, trace.thinking_tokens) == (812, 31, 7)
    assert trace.cost_usd == pytest.approx((812 * 0.10 + 38 * 0.40) / 1e6)


def test_gemini_client_error_is_not_retried():
    from google.genai import errors

    bad = errors.ClientError(400, {"error": {"code": 400, "message": "INVALID_ARGUMENT"}})
    p = gemini([bad])
    with pytest.raises(LLMCallError, match="400"):
        gen(p)
    assert len(p.client.models.requests) == 1


def test_gemini_truncated_reply_raises():
    p = gemini([_response('{"label": "incl', finish="MAX_TOKENS")])
    with pytest.raises(StructuredOutputError) as info:
        gen(p)
    assert info.value.trace.error_kind == "parse"


def test_gemini_needs_exactly_one_thinking_setting():
    with pytest.raises(ValueError):
        gemini([], thinking_budget=None)
    with pytest.raises(ValueError):
        gemini([], thinking_budget=0, thinking_level="minimal")


def test_postgres_cache_and_trace_round_trip(fresh_database):
    migrate(fresh_database)
    with connect(fresh_database, autocommit=True) as conn:
        p = Scripted(
            ['{"label": "include", "words": 3}', "{bad"],
            cache=PostgresCache(conn),
            tracer=PostgresTracer(conn),
        )
        gen(p)
        gen(p)
        with pytest.raises(StructuredOutputError):
            gen(p, title="other")
        rows = conn.execute(
            "SELECT cache_hit, parse_ok, error_kind, cost_usd FROM llm_calls ORDER BY id"
        ).fetchall()
        assert [(r[0], r[1], r[2]) for r in rows] == [
            (False, True, None),
            (True, True, None),
            (False, False, "parse"),
        ]
        assert rows[1][3] == 0
        assert p.tracer.spent_usd() == pytest.approx(rows[0][3] + rows[2][3])
        assert conn.execute("SELECT count(*) FROM llm_cache").fetchone()[0] == 2


@pytest.mark.live
def test_live_gemini_smoke(database_url):
    """One real call (about $0.0001). Run with `uv run pytest -m live -k smoke`."""
    p = GeminiProvider(
        MODEL,
        cache=MemoryCache(),
        tracer=MemoryTracer(),
        prices=PRICES,
        budget=BudgetGuard(remaining=0.01),
        run_label="live_smoke",
    )
    obj, trace = gen(p, title="Robotic versus laparoscopic inguinal hernia repair")
    assert obj.label == "include" and obj.words == 6
    assert trace.input_tokens > 0 and trace.output_tokens > 0
    assert trace.thinking_tokens == 0
    print(trace.model_dump())
