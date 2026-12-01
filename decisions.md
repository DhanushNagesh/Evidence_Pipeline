# Decisions

One entry per non-obvious choice: date, status, decision, reason. Each is labeled **defensible** (the
tradeoff can be explained in an interview) or **cargo-culted** (with the simpler alternative).
Status is `proposed`, `accepted` (Dhanush confirmed), or `superseded by Dn`.

---

### D1 — Benchmark on SYNERGY+, not the original 26-review SYNERGY
2026-11-30 · accepted · defensible
SYNERGY+ (114 reviews, 168,948 records) is the package default. It ships eligibility criteria for every
review and an official train/test split, which removes the hand-written-criteria step and the risk of
choosing our own split after seeing results. The cost: the spec's "26 reviews" numbers and resume template change.

### D2 — Use the official SYNERGY+ split; carve a fixed dev subset out of train
2026-11-30 · proposed · defensible
Test (23 reviews, from `synergy_dataset/splits.py`) is read only by `eval/` scripts run with `--final`,
after thresholds, prompts, and model choices are frozen in `configs/frozen/`. Tuning uses train reviews only.
LLM prompt experiments use a small dev subset of train (chosen by a seeded script, committed before any
LLM run) to keep cost down. A pytest leakage test enforces all of this.

### D3 — Cascade stage A is cross-review (no labels from the target review)
2026-11-30 · accepted · defensible
Stage A scores (review question + criteria, record) pairs with retrieval features (BM25, dense cosine,
rerank score, within-review rank percentiles) and a logistic regression trained on train reviews. It needs
zero labels from a new review, which matches the "give it only the research question" framing and lets a
threshold tuned on train reviews transfer to test reviews. The alternative, a per-review seeded classifier
(ASReview-style active learning), needs labels from the target review and answers a different question.
It is an optional comparison only.

### D4 — `criteria_met` becomes a list, not a dict
2026-11-30 · proposed · defensible
`dict[str, bool | None]` compiles to `additionalProperties`, and Gemini does not document arbitrary-key maps.
A dict also lets the model invent criterion keys. Replacement:
`criteria: list[CriterionCheck]` with `CriterionCheck(criterion_id: str, verdict: Literal["met", "not_met", "unclear"])`.
Code then checks that the returned ids exactly equal the review's parsed criterion ids, and a mismatch raises.

### D5 — Pin Python 3.12 via uv
2026-11-30 · proposed · defensible
System Python is 3.14. torch/transformers/sentence-transformers wheels lag new Python releases, and 3.12 is
the safest version for the Phase 2 fine-tuning stack. The spec allows 3.11+.

### D6 — BM25 via `rank_bm25`, not Postgres full-text search
2026-11-30 · proposed · defensible
Postgres `ts_rank` is not BM25 (no IDF term, different length normalization), so "BM25" in the README would be
wrong. Per-review pools average ~1.5K records, so in-memory BM25 is fast enough.

### D7 — pgvector with exact search for evaluation pools
2026-11-30 · proposed · defensible
Embeddings live in pgvector (`pgvector/pgvector:0.8.7-pg18`). Retrieval within one review's pool uses exact
cosine (no HNSW index). Pools are small, and approximate search would add a second source of recall loss
to the measurement. HNSW is for corpus-wide search (L0 embedding dedup, L4 agent).

### D8 — Gemini model choice for screening
2026-11-30 · proposed · defensible
Workhorse: `gemini-2.5-flash-lite` ($0.10 in / $0.40 out per 1M; no shutdown announced). One comparison
run on test with `gemini-3.5-flash-lite`. Avoid `gemini-3.1-flash-lite` (shutdown 2027-05-07) and
`gemini-2.5-flash` (shut down 2026-12-01). Use Batch mode for bulk eval runs (half price) once the prompt is frozen.

### D9 — Ground-truth label for title/abstract screening
2026-11-30 · proposed, **needs Dhanush** · defensible
Recall is measured against `label_included` (final inclusion): those are the studies whose loss matters.
Where `label_abstract_included` exists, also report precision and specificity against it, because
judging a TA screener's precision against full-text labels unfairly counts correct TA includes as false positives.

### D10 — "uncertain" counts as include
2026-11-30 · proposed · defensible
For recall, workload, and confusion matrices, an `uncertain` decision is routed to a human, so it counts as
include. The uncertain rate is reported separately.

### D11 — LLM call tracing and response cache from day one
2026-11-30 · proposed · defensible
Every LLM call writes a row (model, prompt version, input/output/thinking tokens, latency, cost from a
pinned price table, cache hit, parse success) and is cached by (model, prompt version, input hash).
"$ per 1K abstracts" needs per-call cost, and rerunning evals must not re-bill.

### D12 — Phase 1 LLM budget cap: $25
2026-11-30 · accepted
`PHASE_BUDGET_USD=25`, enforced by the budget guard (D11). It covers gemini-2.5-flash-lite runs (~$10 est.) plus a
gemini-3.5-flash-lite comparison on the records the cascade sends to the LLM. Raising it requires Dhanush.

### D13 — Implementing sessions commit locally
2026-11-30 · accepted
One commit per logical unit, scoped message, no push. Pushing and creating the GitHub repo stay with Dhanush.

### D14 — Metric edge cases: pessimistic ties, raise on zero includes, None for 0/0
2026-11-30 · proposed · defensible
`rank_by_score` breaks score ties by putting excludes before includes, so a scorer gets no credit for input
order (a constant score yields the worst ranking). The simpler alternative, a stable sort, rewards whatever order
the records were loaded in; the expected value over random tie orders is fairer but harder to explain and test.
Every metric raises when a pool has no includes, because recall is undefined and returning 0 or 1 would hide an
empty pool or a broken join. Precision and specificity are `None` (JSON `null`) when their denominator is 0.
The WSS@R target `ceil(R × includes)` is computed in exact decimals: in floats `0.55 × 100 = 55.00000000000001`,
which would ceil to 56. At R = 0.95 floats happen to be right for every include count up to 2000.

### D15 — Hand-written forward-only SQL migrations; one dev database shared by all worktrees
2026-11-30 · proposed · defensible
`evidence.db.migrate()` (about 60 lines) applies `sql/NNN_name.sql` in name order, each once, in its own
transaction with its `schema_migrations` row. The simpler-looking alternative, Alembic, brings SQLAlchemy and
autogeneration we don't use, and the migrations here are plain SQL. Guards: a three-digit name pattern (so
`10_x.sql` can't sort before `2_x.sql`), a reused number raises (WP1 and WP3 write migrations in parallel; WP3
uses 3xx), and a checksum mismatch raises when a file is edited after it was applied. A Postgres advisory lock
makes a second concurrent `migrate()` wait. Without it, the second call would fail on the `schema_migrations`
primary key and roll back, so the lock changes an error into a wait; it adds no safety beyond that.
`docker-compose.yml` sets `name: evidence-pipeline`, so every git worktree reuses one container and volume on
127.0.0.1:5433 (5432 is taken by another project's Postgres on this machine).

### D16 — Identifiers are normalized in the shared `Record` schema
2026-11-30 · proposed · defensible
DOIs are lowercased and stripped of `https://doi.org/`, `http://dx.doi.org/`, and `doi:`; a value that does not
then start with `10.` raises instead of being stored. OpenAlex ids become the bare `W123` form, PMIDs must be
digits, and bare PMCID digits get the `PMC` prefix. Normalizing in one place means WP1 (SYNERGY+) and WP3
(PubMed, Europe PMC) produce identical join and dedup keys without agreeing on it separately. The cost: one
malformed DOI in a source raises during ingest, and the ingest code must decide (drop the DOI, keep the record)
explicitly. Not handled: percent-encoded DOIs copied from URLs.
