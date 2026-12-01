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
| Configuration | recall@50 | recall@100 | recall@500 | WSS@95 | nDCG@100 |
|---|---|---|---|---|---|
| BM25 | TBD | TBD | TBD | TBD | TBD |
| Dense: bge-small | TBD | TBD | TBD | TBD | TBD |
| Dense: MedCPT | TBD | TBD | TBD | TBD | TBD |
| Hybrid (RRF) | TBD | TBD | TBD | TBD | TBD |
| Hybrid + rerank | TBD | TBD | TBD | TBD | TBD |
<!-- /results:retrieval_train -->

Test reviews (one `--final` run with the frozen configuration):

<!-- results:retrieval_test -->
| Configuration | recall@50 | recall@100 | recall@500 | WSS@95 | nDCG@100 |
|---|---|---|---|---|---|
| Frozen configuration | TBD | TBD | TBD | TBD | TBD |
<!-- /results:retrieval_test -->

### L2: Screening cascade (test reviews)

`uncertain` LLM decisions count as include (D10). Per-review confusion matrices are in the JSON.

<!-- results:screening_test -->
| Method | Recall | Precision | Specificity | Workload saved | LLM calls | $ per 1K abstracts | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| Stage A only | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| LLM only | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Cascade | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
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
