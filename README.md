# Evidence Pipeline

**Can an AI system reproduce a published systematic review?** Give it only the review's question and
eligibility criteria, then measure how many of the studies the human experts included it finds, and
at what cost. Benchmarked on SYNERGY+ expert screening decisions, then applied to robotic-surgery
literature from PubMed and Europe PMC.

Status: Phase 1 (dedup, retrieval, screening cascade) is being built. Nothing is measured yet, so
every result below is `TBD`.

## Problem

A systematic review searches several databases, removes duplicates, and screens thousands of titles
and abstracts against inclusion criteria by hand. Most records are excluded, and screening is the
most labor-intensive step. Missing an included study (a false negative) costs far more than reading
an extra irrelevant one, so **recall is the primary metric** throughout, and confusion matrices are
reported rather than F1 alone.

SYNERGY+ provides the ground truth: real reviews, each with its eligibility criteria, its candidate
records, and the experts' final inclusion decision for every record. Splits are by review, never by
record, and the test reviews are evaluated once, after every threshold and prompt is frozen.

## Architecture

```
            ┌──────────────┐   ┌──────────────┐
            │ PubMed API   │   │ Europe PMC   │        SYNERGY+ (benchmark)
            └──────┬───────┘   └──────┬───────┘              │
                   ▼                  ▼                      │
            raw/ (immutable JSON/XML, one file per request)  │
                   │                                         │
                   ▼                                         ▼
     L0  Normalize → Deduplicate (DOI/PMID → fuzzy → embedding)
                   │
                   ▼
     L1  Retrieval: BM25 + dense (pgvector) → cross-encoder rerank
                   │
                   ▼
     L2  Screening cascade: cheap classifier → LLM for uncertain only
         L3  Fine-tuned / distilled small model (alternative to the LLM in L2)
                   │
                   ▼
     L5  Grounded extraction (schema + verbatim quote check)
                   │
                   ▼
     Postgres (dev) ──► Snowflake (final load, MERGE)
                   │
     L4  Agent orchestrates L1→L2→L5 from a research question, with human approval
     L6  FastAPI service, tracing, caching, CI eval gates (wraps all of the above)
```

Phase 1 covers L0, L1, and L2. Design decisions and their tradeoffs are in
[decisions.md](decisions.md); the plan is in [docs/phase1-plan.md](docs/phase1-plan.md).

## Results

Every number in this section is written by a script in `eval/` into `results/*.json` and rendered
here by `eval/render_readme.py`, which replaces the text between each pair of
`<!-- results:NAME -->` markers with a table built from `results/NAME.json`. Do not edit between the
markers by hand.

### Benchmark data: SYNERGY+ profile

<!-- results:synergy_profile -->
| Split | Reviews | Records | Included | Inclusion rate | Included records dropped by the abstract/OA filter |
|---|---|---|---|---|---|
| train | 91 | 135,951 | 3,802 | 2.8% | 5,384 of 9,186 (58.6%) |
| dev | 8 | 16,939 | 272 | 1.6% | 363 of 635 (57.2%) |
| test | 23 | 33,000 | 597 | 1.8% | 896 of 1,493 (60.0%) |
| all | 114 | 168,951 | 4,399 | 2.6% | 6,280 of 10,679 (58.8%) |

Records and Included count the benchmark pool: works the SYNERGY+ export keeps (open access with a valid abstract) that also have a title (D22). dev is a subset of train; all = train + test. A dropped included record never reaches retrieval or screening, so recall measured on the pool is capped at the recall ceiling, pool included / all labeled included = 41.2% overall (D17).
<!-- /results:synergy_profile -->

### L0: Deduplication (robotic-surgery corpus)

<!-- results:dedup -->
| Pass | Precision (hand labels) | Recall (PMID silver set) | Cumulative precision | Cumulative recall |
|---|---|---|---|---|
| Exact (DOI / PMID) | TBD | TBD | TBD | TBD |
| Fuzzy title | TBD | TBD | TBD | TBD |
| Embedding | TBD | TBD | TBD | TBD |
<!-- /results:dedup -->

### L1: Retrieval (rank each review's pool from its question)

Train reviews (used to choose the configuration):

<!-- results:retrieval_train -->
| Configuration | Settings | recall@50 | recall@100 | recall@500 | WSS@95 | nDCG@100 |
|---|---|---|---|---|---|---|
| BM25 | `bm25|title+criteria` | 0.298 | 0.450 | 0.813 | 0.323 | 0.273 |
| Dense: bge-small | `bge|research_question+criteria` | 0.432 | 0.569 | 0.872 | 0.506 | 0.411 |
| Dense: MedCPT | `medcpt@q512|title+criteria` | 0.374 | 0.531 | 0.861 | 0.474 | 0.333 |
| Hybrid (RRF) **(frozen)** | `hybrid[bge+medcpt]` | 0.428 | 0.580 | 0.885 | 0.533 | 0.394 |
| Hybrid + rerank | `hybrid[bge+medcpt]+rerank|title` | 0.346 | 0.536 | 0.885 | 0.501 | 0.348 |

Macro averages over 91 train reviews (135,951 pool records). Recall is within the open-access pool: only 41.4% of these reviews' expert-included studies are in it (recall ceiling, D17), so recall of the published review is at most that fraction of the number shown.

By domain, Hybrid (RRF) (macro over reviews):

| Domain | Reviews | recall@100 | recall@500 | WSS@95 | nDCG@100 | Recall ceiling |
|---|---|---|---|---|---|---|
| Health Sciences | 43 | 0.474 | 0.816 | 0.540 | 0.326 | 0.476 |
| Life Sciences | 9 | 0.568 | 0.967 | 0.495 | 0.433 | 0.408 |
| Physical Sciences | 15 | 0.786 | 0.968 | 0.619 | 0.546 | 0.254 |
| Social Sciences | 24 | 0.646 | 0.926 | 0.480 | 0.404 | 0.350 |

Query variants on train (macro WSS@95):

| Component | `research_question` | `title` | `research_question+criteria` | `title+criteria` |
|---|---|---|---|---|
| BM25 | 0.228 | 0.258 | 0.312 | 0.323 |
| bge-small | 0.460 | 0.479 | 0.506 | 0.503 |
| MedCPT, query 64 tokens | 0.413 | 0.434 | 0.417 | 0.471 |
| MedCPT, query 512 tokens | 0.415 | 0.434 | 0.458 | 0.474 |
| Reranker over `hybrid[bge+medcpt]` | 0.495 | 0.501 | 0.462 | 0.473 |

Selection rule: highest macro WSS@95 over train reviews, ties broken by macro nDCG@100 (D24); query variant chosen per component, then the RRF combination, then the reranker's variant.
<!-- /results:retrieval_train -->

Test reviews (one `--final` run with the frozen configuration):

<!-- results:retrieval_test -->
Frozen configuration from `configs/frozen/retrieval.yaml` at commit `7e0e133`, run once with `--final`. Nothing below was used to choose anything.

| Configuration | Settings | recall@50 | recall@100 | recall@500 | WSS@95 | nDCG@100 |
|---|---|---|---|---|---|---|
| BM25 | `bm25|title+criteria` | 0.261 | 0.381 | 0.787 | 0.271 | 0.238 |
| Dense: bge-small | `bge|research_question+criteria` | 0.413 | 0.579 | 0.883 | 0.486 | 0.399 |
| Dense: MedCPT | `medcpt@q512|title+criteria` | 0.292 | 0.457 | 0.839 | 0.372 | 0.263 |
| Hybrid (RRF) **(frozen)** | `hybrid[bge+medcpt]` | 0.401 | 0.605 | 0.887 | 0.464 | 0.372 |
| Hybrid + rerank | `hybrid[bge+medcpt]+rerank|title` | 0.326 | 0.498 | 0.887 | 0.436 | 0.303 |

Macro averages over 23 test reviews (33,000 pool records). Recall is within the open-access pool: only 40.0% of these reviews' expert-included studies are in it (recall ceiling, D17), so recall of the published review is at most that fraction of the number shown.

By domain, Hybrid (RRF) (macro over reviews):

| Domain | Reviews | recall@100 | recall@500 | WSS@95 | nDCG@100 | Recall ceiling |
|---|---|---|---|---|---|---|
| Health Sciences | 9 | 0.564 | 0.834 | 0.531 | 0.372 | 0.412 |
| Life Sciences | 1 | 0.436 | 1.000 | 0.166 | 0.322 | 0.750 |
| Physical Sciences | 7 | 0.576 | 0.890 | 0.428 | 0.356 | 0.380 |
| Social Sciences | 6 | 0.729 | 0.943 | 0.458 | 0.398 | 0.365 |
<!-- /results:retrieval_test -->

### L2: Screening cascade (test reviews)

`uncertain` LLM decisions count as include (D10). Per-review confusion matrices are in the JSON.

<!-- results:screening_test -->
Frozen configuration from `configs/frozen/cascade.yaml` at commit `7a6b312`, run once with `--final`. Screener: `gpt-5-nano`, `screen_criteria/v4` (criteria); stage A threshold 0.2666. Macro over reviews; recall is within the pool.

| Method | Recall | Worst review | Precision | Precision (TA label) | Specificity | Workload saved | LLM calls | $ per 1K abstracts | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Stage A only | 0.971 | 0.857 | 0.058 | 0.190 | 0.412 | 0.399 | 0 | 0 | n/a |
| LLM only | 0.766 | 0.333 | 0.046 | 0.152 | 0.336 | 0.332 | 33000 | 0.1433 | 1536 / 2494 |
| Cascade | 0.748 | 0.333 | 0.066 | 0.205 | 0.594 | 0.581 | 15993 | 0.0706 | 1538 / 2525 |

Recall ceiling for these reviews: 0.400 (D17). Workload saved = share of records not passed to a human. LLM failures (no label; counted as passed to a human, D47): 2187 of 33000 (6.63%), {'api': 2171, 'parse': 16}. Precision (TA label) is against title/abstract labels, where a review has them (D9).
<!-- /results:screening_test -->

### Metric definitions

- **recall@k**: share of a review's included records that appear in the top k of the ranking.
- **WSS@95** (work saved over sampling, Cohen et al. 2006): `(N − n_read) / N − 0.05`, where
  `n_read` is the rank at which `ceil(0.95 × includes)` included records have been found.
- **nDCG@k**: binary relevance, `1 / log2(rank + 1)` discount, normalized by the ideal ranking.
- **Workload saved**: share of records the system excludes, which a human never reads.

Implementations and hand-computed tests: [src/evidence/metrics.py](src/evidence/metrics.py),
[tests/test_metrics.py](tests/test_metrics.py).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
```

```bash
cp .env.example .env
```

Edit `.env` and set a local `POSTGRES_PASSWORD` (and the same password in `DATABASE_URL`). Then
start Postgres with pgvector and apply the migrations in `sql/`:

```bash
docker compose up -d db
```

```bash
uv run python -c "from evidence.db import migrate; print(migrate())"
```

Checks:

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```

`uv run pytest -m live` runs the tests that call real external APIs. They are deselected by default
and never run in CI.
