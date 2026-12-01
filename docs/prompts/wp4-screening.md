# WP4: Screening cascade (L2)

You are the implementing session for **WP4**. Read `CLAUDE.md`, `docs/phase1-plan.md` (cost table), `decisions.md`
(D3, D4, D8, D9, D10, D11, D17–D22), and `docs/verification.md` §1 ("Measured by WP1") and §4. WP0–WP2 are done:
reviews, splits, retrieval scores, and `configs/frozen/retrieval.yaml` exist. Build only WP4, in the sub-steps below,
in order.

Carried over from WP1:
- Read data only through the `evidence.splits` loaders. The `benchmark_pool` view and the tables enforce no seal.
- Each review has a `research_question` (D18); give it to the screener along with the criteria.
- Recall is recall within the pool (D17). Show the recall ceiling next to it.
- All 8 dev reviews have title/abstract labels (D20), so dev precision can also be reported against
  `label_abstract_included` (D9).
- Criteria text comes from `review_metadata.csv` and can carry raw-text artifacts, such as the stray citation
  marker "17" in Butink_2023.

## 4a. LLM provider (no spend beyond a smoke test)
- `llm/base.py`: `LLMProvider.generate(prompt_name, prompt_version, variables, schema: type[BaseModel]) -> (obj, CallTrace)`.
  Raise `StructuredOutputError` on any parse or validation failure, after tracing it.
- `llm/gemini.py` with `google-genai` (3.6.x verified). Pick `generate_content` + `response_json_schema` or the
  Interactions API's `response_format`, write a `-m live` smoke test, and record the choice in `decisions.md`. Set
  temperature 0 and an explicit thinking config. Record input, output, and thinking tokens from the response's usage
  metadata, not estimates.
- `llm/cache.py`: key = sha256(model, prompt_name, prompt_version, rendered input). `llm/trace.py`: Postgres table
  `llm_calls`. `llm/budget.py`: refuses a run whose estimate exceeds the remaining `PHASE_BUDGET_USD`.
  `configs/prices.yaml`: prices from verification §4, with source and date.
- Tests: mocked provider returning invalid JSON raises and never yields a label; a cache hit costs $0; the budget guard trips.

## 4b. Criteria parsing
- Parse each review's `eligibility_criteria` text into `Criterion` items (id, inclusion|exclusion, text) with one
  structured LLM call per review (cached), saved to `data/criteria/<key>.yaml` along with the source text and review DOI.
- Flag criteria an abstract can't decide (language, peer review, full-text availability, publication date) as
  `abstract_decidable: false`, and exclude them from the LLM's per-criterion task.
- Stop and ask Dhanush to spot-check the 8 dev reviews' YAML before 4d.

## 4c. Stage A: cross-review baseline (D3)
- `screening/features.py`: per (review, record) pair: BM25, dense cosine (each model), rerank score, and each as a
  within-review rank percentile. `screening/baseline.py`: logistic regression with `class_weight="balanced"`.
- Threshold for auto-exclude: grouped K-fold **by review** within train, out-of-fold scores, choose the threshold
  that gives macro recall ≥ 0.95 (also report the worst single review). Write `configs/frozen/cascade.yaml`.
- Optional, only if time remains: TF-IDF + LR as a second stage-A variant.

## 4d. LLM screener prompt strategies (dev reviews only)
- `ScreeningDecision` per D4: `decision: Literal["include","exclude","uncertain"]`,
  `criteria: list[CriterionCheck]`, `reason: str`. Code checks that the returned criterion ids equal the expected
  ids, and a mismatch raises.
- Strategies (one call per record each): zero-shot; few-shot (examples drawn from **other train reviews**, never
  the target review); criteria-by-criteria (per-criterion verdicts, with the final decision computed **in code**
  from the verdicts by a documented rule).
- Sample: per dev review, all included records + random excluded records up to 400 total, seeded. Document it.
- Print the cost estimate first; run only with `--confirm-spend`. Pick the strategy on dev recall first and precision
  second, then freeze the prompt version in `configs/frozen/cascade.yaml`.

## 4e. Final test evaluation
- `eval/screening.py --split test --final`: (1) stage A alone at the frozen threshold, (2) LLM alone on every test
  record, (3) cascade = stage A auto-excludes and the LLM handles the rest. The cascade reuses (2)'s cached responses,
  so it costs nothing extra; compute its $ from the calls it would have made. Use Batch pricing if run via batch.
- Report per review and macro: full confusion matrix, recall, precision, specificity, % auto-excluded,
  uncertain rate, LLM calls, $ per 1K abstracts, p50/p95 latency. Where `label_abstract_included` exists, also report
  precision against it (D9). Write `results/screening_test.json`.
- Comparison model (`gemini-3.5-flash-lite`) only on records the cascade sends to the LLM, and only if the budget
  allows. Estimate and ask first.

## Done when
- All tests pass; parse-failure count and rate are reported, not hidden.
- Test results come from one `--final` run with committed frozen configs.
- Worked examples for Dhanush: one real record through the whole cascade (stage A score → threshold → LLM JSON →
  decision) and one per-review confusion matrix with each cell explained.

## Don't
- Map any failed or empty LLM response to a label. Don't retry with a looser schema.
- Look at test-review records while choosing prompts or thresholds.
- Push, or add a git remote. Commit locally after each logical unit (D13).

Finish with the hand-back note described in CLAUDE.md.
