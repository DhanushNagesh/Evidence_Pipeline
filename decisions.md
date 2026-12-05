# Decisions

One entry per non-obvious choice: date, status, decision, reason. Each is labeled **defensible** (the
tradeoff can be explained in an interview) or **cargo-culted** (with the simpler alternative).
Status is `proposed`, `accepted` (I confirmed it), or `superseded by Dn`.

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
2026-11-30 · superseded by D44 · defensible
Workhorse: `gemini-2.5-flash-lite` ($0.10 in / $0.40 out per 1M; no shutdown announced). One comparison
run on test with `gemini-3.5-flash-lite`. Avoid `gemini-3.1-flash-lite` (shutdown 2027-05-07) and
`gemini-2.5-flash` (shut down 2026-12-01). Use Batch mode for bulk eval runs (half price) once the prompt is frozen.

### D9 — Ground-truth label for title/abstract screening
2026-11-30 · proposed, **needs my call** · defensible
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
gemini-3.5-flash-lite comparison on the records the cascade sends to the LLM. Raising it needs my sign-off.

### D13 — Claude commits locally; pushing stays with me
2026-11-30 · accepted
Claude's coding sessions make one commit per logical unit, with a scoped message, and never push. Pushing and
creating the GitHub repo stay with me.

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
`10_x.sql` can't sort before `2_x.sql`), a reused number raises (the SYNERGY+ ingest and the corpus and dedup
work wrote migrations in parallel; the latter uses 3xx), and a checksum mismatch raises when a file is edited
after it was applied. A Postgres advisory lock makes a second concurrent `migrate()` wait. Without it, the second call would fail on the `schema_migrations`
primary key and roll back, so the lock changes an error into a wait; it adds no safety beyond that.
`docker-compose.yml` sets `name: evidence-pipeline`, so every git worktree reuses one container and volume on
127.0.0.1:5433 (5432 is taken by another project's Postgres on this machine).

### D16 — Identifiers are normalized in the shared `Record` schema
2026-11-30 · proposed · defensible
DOIs are lowercased and stripped of `https://doi.org/`, `http://dx.doi.org/`, and `doi:`; a value that does not
then start with `10.` raises instead of being stored. OpenAlex ids become the bare `W123` form, PMIDs must be
digits, and bare PMCID digits get the `PMC` prefix. Normalizing in one place means the SYNERGY+ ingest and the
PubMed and Europe PMC ingest produce identical join and dedup keys without agreeing on it separately. The cost:
one malformed DOI in a source raises during ingest, and the ingest code must decide (drop the DOI, keep the record)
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
breaks and numbering, which the screening's criteria parsing needs. `reviews.csv` has a **research question for
every benchmark review** (`reviews.research_question`), which `docs/phase1-plan.md` item 4 assumed did not exist;
the retrieval query variants should include it. `Review` in `schemas.py` (from the scaffold) has no field for it yet.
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
which break down when a domain has one or two reviews. TA labels let the screening eval report precision against
the TA decision (D9). The 10-include floor keeps dev recall from moving in 33-point steps (a 3-include review). The simpler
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
OpenAlex `paratext` items such as journal front matter. `Record.title` is required by the shared schema, and `load_pool` returns
`Record`s, so these pairs get `drop_reason = 'no_title'` and stay out of the pool. All of them are excluded studies
(`anomalies.exported_without_title_dropped_included` is 0), so recall and the recall ceiling are unchanged; pool sizes
are slightly smaller than the package's export (`exported` vs `pool` in the profile). Ingest still checks the
package's own counts (pool + untitled = export). Rejected alternative: make `Record.title` optional in `schemas.py`
and keep the pool identical to the export. I chose to keep untitled works out (2026-11-30), so `Record.title`
stays required for every source.

### D23 — Retrieval embeddings keyed by (model, sha256 of the embedded text)
2026-12-02 · proposed · defensible
`retrieval_embeddings` (sql/003) has primary key (model_id, text_sha256), where the hash is of the exact model input
(bge: "title\nabstract"; MedCPT: title and abstract joined by a NUL byte, because the model reads them as a pair).
D21 stores the abstract per (review, work), and some works' abstracts differ between reviews, so a key of
openalex_id alone would score a review against another review's text. The alternative key,
(model_id, review_key, openalex_id), is also correct but embeds a work once per review that screened it; hashing
embeds identical text once (`unique_texts` vs `texts_in_pools` in `results/retrieval_train.json` → `runtime.this_run.embedding_sync`) and makes reruns and resumes free.
The cost: the table cannot say which review a vector belongs to without recomputing hashes from the pool, and
`load_doc_matrix` raises if any is missing. Cross-encoder scores use the same idea (`rerank_scores`, keyed by
model, max_length, query hash, text hash).

### D24 — Retrieval configuration chosen by macro WSS@95 on train, greedily
2026-12-02 · proposed · defensible
Fixed before any train result existed. Primary: macro WSS@95 over the 91 train reviews; tie-break: macro nDCG@100.
WSS@95 is the recall-first metric (how much of the pool is left unread once 95% of includes are found, CLAUDE.md
rule 4); nDCG@100 rewards putting includes at the very top, which matters for the screening cascade. Macro, so the
11,440-record review counts as much as the 54-record one. The search is greedy: the query variant per component
(BM25; bge; MedCPT with query length 64 or 512), then the RRF combination of components (each pair and all three,
k = 60), then the reranker's query variant over the chosen hybrid (depth 200). `final` is the best of the five
methods. Every candidate's train numbers are kept in `results/retrieval_train.json` under `sweep`, so the choice
can be audited. The simpler alternative, one query variant for the whole system, ignores that the encoders
truncate differently (MedCPT queries at 64 tokens, the reranker shares 512 tokens between query and document).
A full grid would be about 4^4 x 4 configurations of the expensive reranker for little expected gain.

### D25 — BM25 tokenizer: lowercase, Unicode words, sklearn stopwords, keep numbers, no stemming
2026-12-02 · proposed · cargo-culted
`evidence.retrieval.bm25.tokenize`. Stopwords are scikit-learn's 318-word English list; one-character tokens
are dropped unless they are digits (so "type 2" keeps "2"). No stemmer: none is in the dependency set, and the
choice is not tuned. Stemming usually helps BM25 a little on biomedical text; the simpler alternative (no
stopword removal either) would let "the" and "of" dominate long criteria queries. rank_bm25 defaults
k1 = 1.5, b = 0.75, epsilon = 0.25, not tuned. IDF is computed within each review's pool.

### D26 — MedCPT scored by dot product, as trained; bge by cosine
2026-12-02 · proposed · defensible
MedCPT's query and article encoders were trained contrastively with a dot product of [CLS] vectors (model card,
Jin et al. 2023), so vectors are stored unnormalized and scored by dot product. bge-small vectors are normalized,
so its dot product is cosine. Both are exact within the pool (D7). The card encodes queries at max_length 64;
512 is also tried on train because research-question+criteria queries run to hundreds of tokens.

### D27 — Reranker: raw logits over the top 200, the rest keep the hybrid order
2026-12-02 · proposed · defensible
`BAAI/bge-reranker-base` scores the top `depth` = 200 records of the hybrid list (ties at the cutoff keep pool
order). Its raw logits are used: a sigmoid can round large logits to equal floats, which the pessimistic tie rule
(D14) would then break against the includes. To evaluate one ordering with `rank_by_score`, the block's logits
are shifted above every hybrid score, an order-preserving shift. Records below 200 can never move up, so
recall@500 and WSS@95 change only through the top 200.

### D28 — Frozen retrieval: RRF of bge-small and MedCPT, no reranker, no BM25
2026-12-02 · accepted (2026-12-02) · defensible
Applying D24 mechanically to `results/retrieval_train.json` gave `configs/frozen/retrieval.yaml`: bge-small with
research_question+criteria, MedCPT with title+criteria at query length 512, fused by RRF (k = 60); `final: hybrid`.
Two outcomes went against the plan's assumptions, and both are kept rather than overridden. First, reranking the
top 200 with bge-reranker-base lowered macro WSS@95 and nDCG@100 for every query variant (`sweep` in the JSON).
A likely reason, not tested: the reranker was trained on web question-answer pairs, while a review's inclusion
decision turns on study design and population, which an abstract-relevance score misses. Second, adding BM25 to
the fusion lowered WSS@95 against the two dense models alone. The test run still reports all five methods with
their train-chosen settings, so both observations can be checked on test without having chosen anything there.
Changing `final` after seeing test numbers would need a new entry here and is not planned.
Amendment 2026-12-02: on the one sealed test run (`results/retrieval_test.json` → `methods.*.macro`, 23
reviews), bge-small alone beat the hybrid on WSS@95 (0.4863 vs 0.4644) and nDCG@100 (0.3992 vs 0.3718); the
hybrid was higher on recall@100 (0.6051 vs 0.5790). I kept `final: hybrid`. Switching to bge-small now would
be choosing on test, and the gap is small across 23 reviews, with no interval computed. The screening cascade
uses the frozen config as it stands; the test retrieval numbers stay as reported, not re-run.

<!-- The corpus and dedup decisions are numbered from D30 so they could not collide with the SYNERGY+ ingest's,
     written in parallel. -->

### D30 — Robotic-surgery corpus: publication year 2025, MeSH or "da Vinci" in title/abstract
2026-11-30 · proposed · defensible
PubMed: `("robotic surgical procedures"[MeSH] OR "da Vinci"[tiab])`, `datetype=pdat`,
2025/01/01–2025/12/31: 4,410 hits. Europe PMC: `(KW:"Robotic Surgical Procedures" OR
TITLE_ABS:"da vinci") AND PUB_YEAR:2025`: 3,922 hits (3,901 MEDLINE copies, 21 preprints).
Sizing counts (esearch/hitCount, 2026-12-01): the MeSH term alone matched 28,172 PubMed records
over all years; with "da Vinci"[tiab] the PubMed counts were 3,156 (2023), 3,886 (2024), and
4,410 (2025). One recent calendar year is the narrowest window near the ~5K target that is easy
to state. "da Vinci" is restricted to title/abstract because unqualified it also matches
affiliations ("Leonardo da Vinci" hospitals) and in Europe PMC full text. Europe PMC has no MESH
search field (not in its /fields list; `MESH:"..."` silently returned 1,359 records over all
years); MEDLINE MeSH headings are searchable through `KW`, which gave 3,732 for 2025 alone.
Europe PMC's maximum `pageSize` is 1000 (1001 returns "Valid size is between 1 and 1000"), but
1000-record `core` pages took ~53 s and drew five gateway errors in a row, so pages are 500. The
two sources' date semantics differ (PubMed `pdat` matches print or electronic date; PUB_YEAR is
one year), so records near the year boundary are in one source only. Only 21 Europe PMC records
are not MEDLINE copies, so preprint/published pairs are rare in this corpus.

### D31 — Raw store keys are logical requests, not URLs; efetch is keyed without its WebEnv
2026-11-30 · proposed · defensible
A raw file is named by the sha256 of its canonical request (sorted-key JSON, with `api_key`,
`email`, and `tool` removed, so a keyed and a keyless run share one cache and no secret lands in a
file name). An efetch batch is keyed by (esearch request key, retstart, retmax), not by its URL:
the WebEnv in the URL is a session token that changes on every esearch, so URL keys would make
every rerun a cache miss and break "a second run makes zero network calls". Each efetch batch is
checked against the esearch id list; when the WebEnv has expired (NCBI drops idle ones after some
hours, so a run resumed the next day hits it) or the history batch disagrees with the id list,
the batch is refetched by explicit ids under the same key. PMIDs still absent are reported as
missing, not retried. Cost of the id-list check: esearch returns at most 10,000 ids, so a query
with more hits is refused and must be split by date. Files are created with an atomic
create-if-absent (temp file + hard link), so nothing is ever overwritten.

### D32 — Request pacing: a burst-free token bucket at 95% of NCBI's limit
2026-11-30 · proposed · defensible
NCBI allows 10 requests/s with a key and 3/s without. A token bucket with capacity > 1 lets a
burst out after an idle spell (capacity 3 at 3/s can put 5 sends in one second), so capacity is 1:
sends are at least 1/rate apart. Rates are 9.5/s and 2.85/s: sends are spaced on our clock but
counted on NCBI's, and network jitter can bunch them. Europe PMC publishes no limit; it gets 5/s.
Retries use full-jitter exponential backoff (attempt n sleeps uniform [0, 2^(n-1)] s, capped at
60 s, at least Retry-After) on 429, 5xx, and transport errors, up to 6 attempts; other 4xx fail at
once. Error messages and logs pass through a redactor because NCBI echoes a rejected key in its
JSON error body and httpx logs full URLs at INFO (silenced to WARNING in the CLIs).

### D33 — What counts as a duplicate when labeling
2026-11-30 · accepted (2026-12-01) · defensible
A pair is a duplicate if both records are the same publication: two database copies of one
article, or a preprint and its published version. Not duplicates: different papers by the same
authors, a conference abstract and the full paper, and an erratum, comment, or retraction notice
and the article it concerns. Reason: dedup feeds screening, where a preprint and its journal
version get the same decision and screening both is wasted work, while a notice or an abstract is
a different record that review tools keep and link. Alternative: count preprint/journal pairs as
distinct, which is stricter and would lower measured recall on those pairs.

### D34 — Fuzzy pass: two blocking keys, surname must agree, rapidfuzz `ratio`
2026-11-30 · proposed · defensible
A pair is compared if it shares the first three title tokens **or** the first author's surname
key, has years within 1 (or a missing year), and the surnames agree (or one is missing). The score
is `rapidfuzz.fuzz.ratio` on the folded title (normalized Indel similarity, 0–1). The surname
block catches retitled versions whose first three words differ; the surname condition stops two
different papers with near-identical generic titles ("Robotic surgery: a review") from matching.
Blocking recall on the silver set is reported, so its cost is measured, not assumed. Simpler
alternative: one key (first three title tokens), which misses any retitled version.

### D35 — Thresholds: chosen on the silver set by a fixed rule, checked on hand labels
2026-11-30 · proposed · defensible
For the fuzzy and embedding passes the decision threshold is the lowest grid value (step 0.01)
at which ID-blind silver precision, and precision at every higher value, is at least 0.99.
This favors precision: a wrong merge deletes a distinct paper from the corpus, the dedup
equivalent of a missed study. The rule was fixed before the data was seen and before any hand
labels existed, so the hand-label precision and recall at the chosen thresholds are an
out-of-sample check. The silver numbers at those thresholds are in-sample and say so in the
results. Pairs below the threshold down to a storage floor (fuzzy 0.70, embed 0.85) are kept so
the sweep and the labeling sample can see them.

### D36 — Canonical record: has PMID, then longest abstract, then PubMed, then source_id
2026-11-30 · proposed · defensible
Within a cluster the canonical record is the first under the key (no PMID last, abstract length
descending, PubMed before Europe PMC, source_id). PMIDs join to MeSH and everything else, a longer
abstract gives screening more to read, and the final source_id tiebreak makes the choice the same
on every run, so cluster ids (the canonical record's id) are stable and the load stays idempotent.

### D37 — Hand-label sample: stratified candidates with design weights, hard cases apart
2026-11-30 · proposed · defensible
200 pairs: 150 from the union of all stored candidate pairs and 50 rule-based hard cases.
Each candidate pair belongs to one stratum (exact; else a fuzzy score band; else an embedding
band; two bands below each threshold, two above) and strata are sampled uniformly, 10 pairs for
exact and an even split of the rest. Estimates weight each labeled pair by stratum size / labeled
pairs in its stratum (Hajek), so precision describes all candidate pairs, not the oversampled
bands; with equal weights a 20-pair sample of a 3,000-pair band would count as much as a 20-pair
sample of a 50-pair band. Intervals come from a within-stratum bootstrap. Hard cases may lie
outside the candidates, so they are reported in their own table (false merges per pass, and
duplicates no pass proposed). Simpler alternative: a uniform random sample of candidates, which
would be almost all easy cross-source copies and say little about the threshold region.

### D38 — DOI-conflict veto when merging fuzzy and embedding pairs
2026-11-30 · proposed · defensible
A fuzzy or embedding pair above threshold is not merged when both records carry DOIs, the DOIs
differ, and neither record is a preprint (Europe PMC source PPR, publication type "Preprint", or
a preprint-server DOI prefix such as 10.1101/ or 10.21203/). A DOI names one article, so two DOIs
mean two articles. The passes themselves stay ID-blind; the veto applies only at the merge step.
**Added after looking at the data**, which the silver numbers must be read with: at the D35
thresholds the passes merged six different video articles of one series ("Segmentectomies Made
Easy: left S3" vs "right S3", title ratio 0.99) into a 12-record cluster. On the silver set the
veto removed 57 accepted pairs, every one a false positive, and no true pair (none of the
3,819 positives has conflicting DOIs); results/dedup.json `silver.with_doi_veto`. Those silver
numbers are in-sample for this rule; the hand labels, drawn afterwards, are the out-of-sample
check. Fragile: a publisher that re-registers an article under a new DOI, or a mistyped DOI in
one source, splits a real duplicate.

### D39 — Dedup labels: Claude labels all 200 pairs, I check 50 blind
2026-12-01 · accepted (I chose this on 2026-12-01) · defensible
Claude (claude-opus-5-5) labeled all 200 sampled pairs from the fields shown in the labeling CLI,
without pass scores, strata, or hard-case tags, with a one-line reason per answer
(`data/labels/dedup_pairs_claude.jsonl`). I label a seeded uniform-random 50 of them
(`data/labels/dedup_check.txt`, drawn from the sample alone and committed before any label
existed) without seeing Claude's answers. eval/dedup.py reports percent agreement and Cohen's
kappa on those 50, estimates from Claude's labels (the labels of record unless I label
all 200), and estimates with my answers substituted where they exist. Claims must say
"labeled by Claude, 50 checked by hand", never "200 hand-labeled pairs". Simpler and stronger
alternative: I label all 200 (about 1.5-2 h), which the CLI still supports (`--all`).
Two judgment calls in Claude's labels that D33 does not settle: a Portuguese and an English
version of one article are labeled duplicates, and one article that the publisher registered
twice (identical text, two DOIs) is labeled a duplicate. D38's DOI veto splits the latter.
Amendment 2026-12-02: while I labeled, Claude answered general labeling questions and one
specific pair. That pair, and two series pairs the answer's rule decided (labeled within a minute
after it), are listed in `data/labels/dedup_check_discussed.jsonl`. eval/dedup.py reports agreement
on all 50 and on the blind pairs only (`check_subset.agreement_blind_pairs_only`).
Adjudication: I make the final call on each disagreement. My call goes in
`data/labels/dedup_adjudicated.jsonl`, applies to every sampled pair between copies of the same
two articles, and overrides Claude's label of record; agreement still uses my blind answer. The
last row for a pair wins, so a reversed call is appended, not edited. The one disagreement
(Video atlas of pulmonary segmentectomy, right S3 vs right S1: PMIDs 39792047 and 40767623, DOIs
10.1510/mmcts.2024.133 and .2025.076) I first called the same paper, then on 2026-12-02 ruled
not duplicates: different DOIs, a year apart, different lung segments. That matches D33
("different papers by the same authors" are not duplicates) and my own n on the Segmentectomies
Made Easy pairs, so the labels of record equal Claude's and no adjudication changes them.

### D40 — Hand-label intervals: Jeffreys posterior per stratum, not a within-stratum bootstrap
2026-12-02 · proposed · defensible
The first intervals resampled labeled pairs within each stratum. A stratum where every label
agreed then contributed no variance, so the pipeline's precision came out [1.0, 1.0] from 24
labeled pairs. `evaluate.posterior_interval` replaces it. In each of 4,000 draws, the unlabeled
pairs of each stratum are split into flagged and unflagged (Dirichlet over the cells the labels
occupy), each cell's duplicate rate is drawn from Beta(y + 0.5, n + 0.5), and the unlabeled
pairs get simulated labels. A stratum labeled in full adds no uncertainty. Each end of the 95%
interval is widened to reach the Hájek point estimate, which the modified Jeffreys interval does
for one binomial (Brown, Cai and DasGupta 2001). Point estimates are unchanged.
Result: the hand-label intervals are wide (`hand_labels.estimates.*.interval95`). Recall's lower
end is about 0.45 because the two embedding bands below the threshold hold 36,935 and 8,974
candidate pairs with 21 labels each, all "n" (`per_stratum`). Precision's lower end is about
0.78 because few flagged pairs were labeled (10 of 3,819 exact pairs, a few dozen fuzzy or
embedding merges).
So the hand sample cannot bound recall; the silver set and the hard-case table are the recall
evidence. Alternatives: per-stratum Clopper-Pearson bounds combined with a Bonferroni
correction (valid, but very conservative across nine strata); post-stratifying on exact
flag counts from `dedup_pairs` (tighter, but changes the point estimates). The recall interval
would narrow most from more labels in the two large embedding bands.

<!-- Screening cascade decisions are numbered from D41. -->

### D41 — Gemini structured output via `generate_content` + `response_json_schema`
2026-12-02 · proposed · defensible
Of the two paths in `google-genai` (3.7.0 installed; 3.6.1 verified in docs/verification.md §4), the
screener uses `client.models.generate_content` with `response_mime_type="application/json"` and
`response_json_schema=Model.model_json_schema()`, not the Interactions API's `response_format`.
`generate_content` returns `usage_metadata` with prompt, candidate and thought token counts on every
response, which the trace needs (D11), and it is the path the Batch API takes, so a bulk eval run can
switch to Batch pricing without a second code path. Every request sets temperature 0, an explicit
thinking config (`thinking_budget=0` for gemini-2.5-flash-lite), and an output cap of 2,048 tokens.
A reply cut off at the cap fails to parse and is counted, not repaired. Transport errors (429, 5xx,
timeouts) are retried with jittered backoff; a reply that arrives and fails to parse is never retried.
The live smoke test (`tests/test_llm.py::test_live_gemini_smoke`) checks that the schema is accepted.

### D42 — The LLM cache key covers the schema and generation settings, and failed replies are cached
2026-12-02 · proposed · defensible
The key is sha256 over (model, prompt name, prompt version, rendered input, output JSON schema,
temperature/thinking/token cap). The planned key (model, prompt, version, input) would serve a stale
reply after a schema change made under the same prompt version; adding the schema costs nothing. Every
reply that came back from the API is cached, including ones that fail to parse, so a rerun replays the
same failure at no cost instead of asking again until it succeeds, which would quietly hide the
failure rate. Cache hits are traced with cost 0; the cache row keeps the original call's tokens,
latency and cost, so a cascade that reuses another run's replies can report what its calls cost.
Simpler alternative: cache only successes, which re-bills every failure on each rerun.

### D43 — OpenAI structured output via the Responses API with a strict JSON-schema format
2026-12-02 · proposed · defensible
Added after the live smoke test found `gemini-2.5-flash-lite` closed to new API keys (HTTP 404, "no longer
available to new users"), which left Gemini's cheapest working options at $0.25–0.30 in and $1.50–2.50
out per 1M tokens. I asked to use OpenAI if it costs less. `OpenAIProvider` calls `client.responses.create`
with `text.format = {"type": "json_schema", "strict": true, "schema": Model.model_json_schema()}`
and `store=False`. Strict mode decodes against the schema, but only accepts schemas where every
property is required and `additionalProperties` is false; `strict_schema` checks that before any request,
so a defaulted field fails once in code instead of as a 400 on every call. Reasoning models (gpt-5 family)
reject `temperature`, so they get an explicit `reasoning.effort` and no temperature, and their replies are
not deterministic; the cache (D42) is what makes reruns stable. Non-reasoning models get temperature 0.
`usage.output_tokens` includes reasoning tokens; the trace stores visible output and reasoning apart and
bills both at the output rate, which the pricing page does not state explicitly. The SDK's own retries are
off so that one retry policy, with the same rules as Gemini's, applies. Simpler alternative: Chat
Completions with `response_format`, which works too but is the older endpoint.

### D44 — Screening workhorse: gpt-5-nano at reasoning effort "minimal" (supersedes D8)
2026-12-02 · accepted (2026-12-04; I chose OpenAI if it costs less; the model is Claude's pick) · defensible
D8's `gemini-2.5-flash-lite` refuses new API keys (HTTP 404, "no longer available to new users", while
`models.list` still shows it). Smoke calls on 2026-12-02 (one structured call each, same prompt and schema):
gemini-3.1-flash-lite and gemini-3.5-flash-lite worked (3.5 rejects `thinking_budget=0` and needs
`thinking_level`); gpt-5-nano (effort `minimal`), gpt-6-luna (effort `none`; it rejects `minimal`) and
gpt-4o-mini (temperature 0) all returned schema-valid JSON. Per 1M tokens (configs/prices.yaml), gpt-5-nano
is the cheapest at $0.05 in / $0.40 out, against $0.10 / $0.50 for gpt-6-luna and $0.25 / $1.50 for the
cheapest working Gemini; its smoke call used 0 reasoning tokens. The risk is reasoning tokens on real
screening prompts, which bill as output; the trace records them per call, and if they make gpt-5-nano
cost more per call than gpt-6-luna on the criteria-parsing run, the choice is revisited before any dev
screening run. Cost: gpt-5-nano accepts no temperature, so replies are not deterministic and only the cache
makes reruns stable. The comparison model for the test run (D8 named gemini-3.5-flash-lite) is chosen in
the final step, after a priced estimate. Proposed by Claude from the smoke results; I asked for OpenAI.

### D45 — Stage A: rank-percentile features, out-of-fold threshold at macro recall 0.95
2026-12-02 · proposed · defensible
Features per (review, record) pair, from `score_pool` under the frozen retrieval config: the within-review
rank percentile of BM25, bge-small, MedCPT, the hybrid RRF score, and the reranked order (`hybrid+rerank`,
D27), plus an in-reranker-top-200 indicator, log of the hybrid rank, and log of the pool size. The model
uses only these; raw scores are not inputs, because their scales differ by review (BM25 grows with query
length, MedCPT dot products are unnormalized, D26) and a coefficient on them would not transfer to a new
review. The log rank and log pool size let the model tell "top 5% of 100 records" from "top 5% of 8,000".
Logistic regression, `class_weight="balanced"`, C = 1, standardized inputs, fit on all train reviews and
stored as plain coefficients in `configs/frozen/cascade.yaml`. Threshold: out-of-fold scores from 5 folds
grouped by review (seeded shuffle of review keys, seed 20261202); the highest threshold whose macro recall
over the 91 train reviews is at least 0.95. Records below it are auto-excluded. The threshold comes from
out-of-fold models but is applied to the model refit on all train; `results/stage_a_train.json` reports
both (out-of-fold and in-sample at the same threshold) so the gap is visible. Dev reviews are part of
train, so stage A's dev numbers are reported from out-of-fold scores only. Simpler alternative: threshold
the hybrid rank percentile alone; the stage-A score's macro WSS@95 as a ranking is close to the hybrid's
(both in the results), so the model mainly buys a threshold that transfers across pool sizes.
Macro recall 0.95 still leaves individual reviews well below it (worst review and the count below target
are in the results); the target is a macro average by design (the planned rule), not a per-review floor.

### D46 — Screener strategies, the criteria-by-criteria rule, the dev sample, and the selection rule
2026-12-02 · proposed · defensible
Fixed before any dev screening call. Three strategies, one call per record each, all returning per-criterion
verdicts for the review's abstract-decidable criteria only (D4; criteria flagged not decidable, such as
language or peer review, are left for full text). zero_shot: the model decides include/exclude/uncertain.
few_shot: the same prompt with four fixed examples (two expert includes, two title/abstract excludes), each
from a different train review outside dev, drawn with seed 20261202; the examples show the research
question, record, and expert decision only, because other reviews' criteria verdicts were never labeled.
criteria: the reply has no decision field; code decides. Rule: exclude if any inclusion criterion is
`not_met` or any exclusion criterion is `met`; include if every inclusion criterion is `met` and every
exclusion criterion is `not_met`; otherwise uncertain (counted as include, D10). A single clear failure
excludes, which is how human screeners work, and the prompt tells the model to use `not_met` only when the
text clearly supports it. Simpler alternative: let the model decide (that is zero_shot).
Dev sample: per dev review, every included record plus seeded random excluded records up to 400 total.
Recall is unaffected by the sampling; precision on the sample overstates precision on the full pool, so a
population-weighted precision (each sampled exclude weighted by pool excludes / sampled excludes) is
reported beside it. Selection: highest macro recall over the 8 dev reviews; strategies within 0.01 of the
best are treated as tied, and the tie goes to the higher macro precision against `label_abstract_included`
(all 8 dev reviews have it, D20). A strictly lexicographic rule would pick a strategy for a 0.001 recall
edge that is noise on 272 includes.

### D47 — A failed LLM call has no label; for recall it counts as sent to a human
2026-12-02 · proposed · defensible
A record whose call fails (empty reply, invalid JSON, schema or id-check failure, API error after retries)
gets no decision. Results report the failure count, rate, and kind per strategy and system. In confusion
matrices and recall it is counted as kept (not excluded): in a real pipeline a record the screener could
not judge goes to a human, and excluding it would be exactly the "parse failure becomes exclude" bug
CLAUDE.md rule 3 forbids. It still adds to the human workload, which `kept_share` shows. The alternative,
dropping failed records from the denominator, would hide included studies the screener missed.

### D48 — Criteria carry a role (required, any-of group, note); gpt-5-mini parses them
2026-12-02 · proposed · defensible (roles accepted by me after the dev spot-check, 2026-12-02)
The spot-check of the 8 dev reviews' v2 YAML found criteria that are not a list of conditions that must
all hold: Quevedo_2023's five inclusion criteria are alternatives; van_Hoorn_2020 widens its DCD criterion
with "probable DCD by questionnaire was also included"; Sanchez-Acedo_2023 and van_Hoorn_2020 contain a
process description and a definition. The criteria strategy's rule (every inclusion criterion met) would
exclude most records of such reviews. Prompt v3 gives each criterion one `role`: `required`, `any_of_1..3`
(inclusion alternatives, one per group suffices), or `note` (context shown to the screener without an id,
never judged). An exclusion "alternative" is stored as required, which means the same thing. The rule in
`decide_from_verdicts` becomes: exclude if a required inclusion is not_met, every member of an any-of group
is not_met, or an exclusion is met; include if every required inclusion is met, each group has a met
member, and every exclusion is not_met; otherwise uncertain.
Model: gpt-5-nano at reasoning effort minimal ignored the roles on v3 (every Quevedo criterion `required`)
and misflagged decidability (a "no restrictions on language" sentence became a required inclusion), so
criteria parsing uses gpt-5-mini at reasoning effort low with an 8,192-token output cap (at 2,048,
Bosch_2023's reply was cut off: reasoning tokens count against the cap): one call per review, about $0.002 each on dev
(`llm_calls`, model gpt-5-mini). The per-record screener stays on gpt-5-nano (D44). Known imperfections
left in the dev YAML, both recall-safe: Butink_2023 puts its design alternatives and its outcome
alternatives in one any-of group (a looser rule than the review's), and adds exclusions that restate its
inclusions. Simpler alternative: no roles and let the model decide (zero_shot), which the dev comparison
still includes.
Hand edit (2026-12-03, after the final dev spot-check): Monschau_2025's I10 "chronic physical conditions"
and I11 "acute physical conditions" were parsed as two required criteria; the review makes both eligible,
so they were changed to one any-of group (`any_of_2`). The edit is recorded in the file's `hand_edits`.
It is the only hand edit; test reviews' criteria are parsed in the --final run and not edited.

### D49 — Per-review reply schema with one key per criterion id (amends D4)
2026-12-03 · proposed · defensible
The first dev run used D4's `criteria: list[CriterionCheck]`. After 458 zero-shot calls, 224 had failed the
id check (`llm_calls`, run_label `screen:dev`, prompt `screen_zero_shot/v1`): the model added ids such as
"exclusion" or "Exclusion1", mostly for reviews whose exclusion criteria are all full-text-only and so are
not shown. The run was stopped there ($0.048 spent). The reply schema is now built per review:
`criteria` is an object whose properties are exactly that review's abstract-decidable criterion ids, all
required, `additionalProperties: false`. Strict decoding then cannot add, drop or repeat an id, and the
code check (D4) still runs on every reply. This is not the arbitrary-key `dict[str, X]` D4 rejected: every
key is named in the schema, which Gemini and OpenAI both support. The screening prompts went to v2 for the
wording change. Cost: the schema differs per review, so it is part of each request (and the cache key);
OpenAI caches a compiled schema per distinct schema, so the first call of each review may be slower.
Simpler alternative: an enum on `criterion_id` inside the list, which stops invented ids but not missing
or repeated ones.

### D50 — A sealed test run was started, then stopped before any metric existed
2026-12-03 · accepted · defensible
I said "Run the test now" after seeing the dev results, and `eval/screening.py --split test --final
--confirm-spend` started with the frozen config committed at `1607a9e` (criteria strategy, `gpt-5-nano`).
I then changed my answer to "Tune on dev first", and the run was stopped at 8,000 of 33,000 progress steps
(8,463 screening calls logged), before any test metric was computed or printed and before
`results/screening_test.json` existed. It made 8,463 `gpt-5-nano` screening calls ($1.0716, `llm_calls`
run_label `screen:test:criteria`) and 23 `gpt-5-mini` criteria parses of the test reviews ($0.0532,
`criteria_parse:test`). Nobody has looked at those replies or at any test number. Their cached replies
stay in `llm_cache`; a later `--final` run reuses them only if it sends the identical request (same model,
prompt version, schema and input). The 23 test criteria YAMLs it wrote were left untracked and untouched at
the time; they were committed later without edits (`6db88b6`).
Why I stopped: the frozen screener keeps about 90% of records on dev (`results/screening_dev.json`), so
the LLM step would add little, and dev is the place to fix that. Changing the strategy now is a dev
decision made before any test result was seen, recorded in D51.
Amendment 2026-12-04: the run that produced `results/screening_test.json` (frozen config at `7a6b312`,
`criteria@4`) was itself interrupted twice before it wrote anything, and resumed from the response cache
each time with the same frozen config: once on purpose at 1,000 of 33,000, to add a guard that stops a run
when OpenAI reports no credit (before, each refused call would have been counted as a failed record); once
when the laptop slept at 16,500 of 33,000 and every open HTTPS read hung (the stall guard did not fire,
because Python's timeouts do not count time the machine sleeps). The third start ran under `caffeinate`
and wrote the results. Test metrics were computed once, at the end of that start; no test number was seen
before it. Each record's reply is the one first received for its request and cached; calls that failed at
the API (no reply, so nothing cached) were sent again on each start, so their final count reflects the last
start.

### D51 — Screener selection: lowest share passed to a human among candidates with dev recall >= 0.90
2026-12-03 · accepted (floor 0.90 set by me) · defensible
Replaces D46's selection rule; D46's strategies, sample and criteria rule stand. D46's rule (highest macro
recall, near-ties to precision) chose the criteria strategy at `screen_criteria/v2`, which kept 90.1% of dev
records with an uncertain rate of 88.9% (`results/screening_dev.json` from that run), so it rewarded a
screener that rarely commits. New rule, fixed before any further dev call: a candidate is a strategy at a
prompt version (`criteria@3`). Among candidates whose macro recall over the 8 dev reviews is at least 0.90,
choose the lowest macro `kept_share` (share of records passed on to a human: include, uncertain, or a failed
call, D47); ties go to higher recall. If no candidate reaches 0.90, choose the highest recall and report
that the LLM step adds little beyond stage A. At most three new `gpt-5-nano` candidates are tried, each at
about $0.40 on the dev sample, each behind the cost gate; a stronger screening model needs my OK first,
because the test run would cost about five times as much. All candidates, including the earlier ones,
are reported in the dev results, so the tries are visible. Simpler alternative: keep D46's rule and the
criteria@2 screener, accepting an LLM step that passes almost everything.
Outcome (2026-12-03, `results/screening_dev.json`): three new `gpt-5-nano` candidates were tried.
`criteria@3` (verdicts made more decisive) fell to macro recall 0.673; `zero_shot@3` (recall-first wording)
reached 0.698; `criteria@4` (v2 plus "a record on a clearly different topic fails that inclusion criterion")
reached 0.914 with `kept_share` 0.804, against `criteria@2`'s 0.932 and 0.901. Both criteria candidates meet
the floor and the rule froze `criteria@4`. Caveat: `criteria@4` had 83 failed calls of 2,944 (81 refused by
OpenAI's API: "Invalid prompt", flagged under its usage policy, or "Request blocked", which gives no reason;
against 0 for `criteria@2`); failures count as passed to a human (D47), which lifts its recall a little and
raises its `kept_share`.

### D52 — No comparison-model run on test
2026-12-04 · accepted · defensible
The plan allowed one comparison run (D8 named gemini-3.5-flash-lite) on the 15,993 test records the
cascade sends to the LLM, if the budget allowed. Estimates at the test run's mean tokens per call: about
$3.75 for gpt-6-luna (needs more OpenAI credit; about $1 of my $10 was left) and about $15 plus thinking
tokens for gemini-3.5-flash-lite (close to the $16 left of the Phase budget). I chose to skip it. The
results therefore answer how one cheap model (gpt-5-nano, D44) does, not whether a stronger one closes the
dev-to-test recall gap.
