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

### D17 — Missing abstracts: score only the benchmark pool, report dropped includes as a recall ceiling
2026-11-30 · proposed · defensible
The SYNERGY+ export keeps a labeled work only if OpenAlex marks it open access and its cleaned abstract has at
least 20 words or 100 characters. Every review's benchmark pool is that export minus untitled works (D22)
(`benchmark_pool` view, `evidence.splits.load_pool`). Recall, WSS, nDCG, and confusion matrices use pool works only,
with pool included works as the denominator. Included works outside the pool are not scored. They are reported per
review, per split, per domain, and in total as a **recall ceiling** = pool included / all labeled included, with the
drop reason (`not_open_access`, `no_valid_abstract`, `not_in_works`, `no_title`), in `results/synergy_profile.json`.
The ceiling is low (`totals.all.recall_ceiling` there; almost all dropped includes are `not_open_access`), so any
headline recall must be stated as recall within the pool, next to the ceiling of the reviews it covers.
Why not title-only screening of the dropped works: the SYNERGY+ files carry no abstract at all for non-OA works
(`anomalies.not_open_access_with_abstract_in_files` is 0), the official benchmark and other SYNERGY+ results use the
export, so numbers stay comparable, and the dropped works are not missing at random (paywalled venues), so mixing
title-only records into the pool would change the task. The cost: our recall is recall of the studies an abstract
screener could see, not of the published review. The ceiling keeps that gap visible instead of hiding it.

### D18 — SYNERGY+ ingest reads the raw files, and runs only after an accepted `synergy get`
2026-11-30 · proposed · defensible
`synergy get` is the only path that shows the dataset's legal note (abstracts must not be republished as
plaintext). The package's Python API (`Dataset.iter()`, `to_frame()`) rebuilds plaintext abstracts without
showing it, and acceptance is never stored. So `evidence.ingest.synergy` refuses to run until the CLI export's
`metadata/review_metadata.csv` exists, and it reads the raw `labels.csv`/`works_*.zip` files: the CSV export
lacks the works the filter dropped and the PMIDs, which the profile and D17 need. Ingest recomputes the export
filter to get a drop reason per work, then checks its exported and included counts against the numbers `synergy get`
wrote, per review, so a drift from the package's filter fails loudly. Abstracts live only in local Postgres and the
gitignored `data/synergy/`; `results/` holds counts only. The review set is what `synergy get` wrote (the package
drops reviews with fewer than `MIN_INCLUSIONS` = 3 exported includes).
Review title, eligibility criteria, and research question come from `review_metadata.csv`, where `synergy get` lets
the curated `reviews.csv` win over the raw JSON. The raw JSON truncates some subtitles and flattens criteria line
breaks and numbering, which WP4's criteria parsing needs. `reviews.csv` has a **research question for every
benchmark review** (`reviews.research_question`), which `docs/phase1-plan.md` item 4 assumed did not exist; WP2's
query variants should include it. `Review` in `schemas.py` (WP0) has no field for it yet.
Side effect to know: `import synergy_dataset` installs a process-wide `requests_cache` (24 h, JSON responses) and
writes `synergy_cache.sqlite` to the working directory (gitignored). Don't import it in a process that does live HTTP.

### D19 — Pin SYNERGY+ data by file checksums, not only a version string
2026-11-30 · proposed · defensible
The package downloads every data version into the same unversioned folder (`~/.synergy_dataset_source/
synergy-dataset-plus/`) and replaces changed files, so `SYNERGY_DATA_VERSION = "3.0"` in code proves nothing
about what is on disk. `data/synergy_plus_v3.0_manifest.json` (from the Dataverse v3.0 file listing: 620 files,
size and SHA-1) is committed, and ingest checks every local file against it before loading. The package is pinned
exactly (`synergy-dataset==2.2`) because it ships `TEST_SPLIT`. Dataverse v3.1 (2026-11-12) has the same files and
SHA-1s as v3.0; only its preprint link changed. The simpler alternative, a version string alone, would let a re-run
of `synergy get` under a newer package silently change the data.

### D20 — Dev subset: systematic sample over (domain, size) of train reviews with TA labels
2026-11-30 · proposed · defensible
Rule (recorded verbatim in `data/splits.yaml`, seed 20261130): candidates are train reviews that have
title/abstract-stage labels and at least 10 included records in the pool; sort them by (OpenAlex domain of the
review paper, pool record count, key); take 8 by systematic sampling from a seeded start. Sorting before a fixed-step
pick spreads the sample across domains and sizes in proportion (implicit stratification) without hand-built strata,
which break down when a domain has one or two reviews. TA labels let WP4 report precision against the TA decision
(D9). The 10-include floor keeps dev recall from moving in 33-point steps (a 3-include review). The simpler
alternative, a seeded simple random sample of 8, can land all 8 in Health Sciences.
`domain` is the OpenAlex domain of the review paper's primary topic. It is coarse (four values; software-engineering
reviews land in Physical Sciences), `reviews.csv` has no domain column, and it is not necessarily the variable the
official split was stratified on. None of the 8 dev reviews' `labels.csv` carry PMIDs (`totals.dev` in the profile).

### D21 — SYNERGY+ storage shape and identifier policy
2026-11-30 · proposed · defensible
`records` holds every labeled work once, however many reviews screened it: identifiers, title, authors, year, journal.
`review_records` holds one row per (review, work): both labels, `in_pool`, `drop_reason`, and the abstract (pool pairs
only). Pool status and abstract are per pair because the package decides export from the copy of a work in that
review's own files, and those copies differ: abstracts differ for some works (mostly Unicode hyphens and case, a few
substantially) and pool status for a few (counts in `results/synergy_profile.json` under `anomalies.works_differing_*`).
A single abstract per work would show a review text its export never had. Title/authors/year/journal never differed.
`labels.csv` DOI/PMID do differ between reviews for some works; `records` keeps the copy with a title, then a PMID,
then a DOI, then the alphabetically first review. The profile's PMID coverage uses each review's own labels.
Identifiers: `labels.csv` stores PMIDs as `https://pubmed.ncbi.nlm.nih.gov/<digits>`, so the URL is stripped before
`Record` validation. Per D16, a DOI that does not normalize to `10.` is set to NULL and counted
(`anomalies.doi_invalid_nulled`); the record and its label stay, because the OpenAlex id is the join key.
Percent-encoded DOIs are kept as is and counted (`anomalies.doi_percent_encoded_kept`).
Loads go through temp staging tables and `INSERT ... ON CONFLICT DO UPDATE ... WHERE (cols) IS DISTINCT FROM
(excluded cols)`, then delete rows no longer in the source, so a rerun on unchanged files writes zero rows (tested
on synthetic data, and observed on the real load). The simpler alternative, truncate and reload, is also idempotent
in content, but it rewrites every row each run and can't report what changed.

### D22 — Untitled exported works leave the pool
2026-11-30 · accepted · defensible
Some works pass the package's export filter but have no title (`anomalies.exported_without_title_dropped`), mostly
OpenAlex `paratext` items such as journal front matter. `Record.title` is required (WP0), and `load_pool` returns
`Record`s, so these pairs get `drop_reason = 'no_title'` and stay out of the pool. All of them are excluded studies
(`anomalies.exported_without_title_dropped_included` is 0), so recall and the recall ceiling are unchanged; pool sizes
are slightly smaller than the package's export (`exported` vs `pool` in the profile). Ingest still checks the
package's own counts (pool + untitled = export). Rejected alternative: make `Record.title` optional in `schemas.py`
and keep the pool identical to the export. Dhanush chose to keep untitled works out (2026-11-30), so `Record.title`
stays required for every source.
