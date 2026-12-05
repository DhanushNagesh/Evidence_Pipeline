-- LLM response cache and per-call trace (D11).
--
-- llm_cache holds what the API returned for one exact request, including responses that failed to
-- parse, so a rerun reproduces the same failure without paying again. Its token counts, latency
-- and cost are those of the original call; a cascade that reuses a cached response reports the
-- cost the call had when it was made.
CREATE TABLE llm_cache (
    cache_key       text PRIMARY KEY CHECK (cache_key ~ '^[0-9a-f]{64}$'),
    model           text NOT NULL,
    prompt_name     text NOT NULL,
    prompt_version  text NOT NULL,
    response_text   text,
    finish_reason   text,
    model_version   text,
    input_tokens    integer NOT NULL CHECK (input_tokens >= 0),
    output_tokens   integer NOT NULL CHECK (output_tokens >= 0),
    thinking_tokens integer NOT NULL CHECK (thinking_tokens >= 0),
    usage_reported  boolean NOT NULL,
    latency_ms      double precision NOT NULL,
    pricing_tier    text NOT NULL CHECK (pricing_tier IN ('standard', 'batch')),
    cost_usd        double precision NOT NULL CHECK (cost_usd >= 0),
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- One row per generate() call, cache hits included (cost 0). Spend so far = sum of cost_usd.
CREATE TABLE llm_calls (
    id              bigserial PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    run_label       text NOT NULL,
    model           text NOT NULL,
    prompt_name     text NOT NULL,
    prompt_version  text NOT NULL,
    cache_key       text NOT NULL,
    cache_hit       boolean NOT NULL,
    input_tokens    integer NOT NULL,
    output_tokens   integer NOT NULL,
    thinking_tokens integer NOT NULL,
    latency_ms      double precision NOT NULL,
    cost_usd        double precision NOT NULL CHECK (cost_usd >= 0),
    parse_ok        boolean NOT NULL,
    error_kind      text CHECK (error_kind IN ('parse', 'validation', 'check', 'empty', 'api')),
    error           text
);
CREATE INDEX llm_calls_run_label ON llm_calls (run_label);
