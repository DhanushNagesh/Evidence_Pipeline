# WP3: Live ingest and deduplication (L0)

You are the implementing session for **WP3**. Read `CLAUDE.md`, `docs/phase1-plan.md` (item 5 under "What changed"),
`docs/SPEC.md` §3.2–3.4 and L0, and `docs/verification.md` §5–6. WP0 is done. WP1/WP2 run in parallel in another
session, so touch only `ingest/pubmed.py`, `ingest/europepmc.py`, `ingest/rawstore.py`, `normalize/`, `dedup/`,
`eval/dedup.py`, your own tests, and a new `sql/` migration numbered to avoid collisions (use the `3xx` range).

## Build
1. `ingest/rawstore.py`: immutable raw store under `data/raw/<source>/<sha256 of canonical request>.{json,xml}`.
   An existing file means skip (resumable). Never overwrite.
2. `ingest/pubmed.py`: esearch with `usehistory=y`, then efetch in batches via WebEnv/query_key. Pass `api_key`, `tool`,
   and `email` from config. Use a token-bucket rate limiter (10/s with key, 3/s without), retry with exponential
   backoff and jitter on 429/5xx, and a date window parameter. `ingest/europepmc.py`: `resultType=core`,
   `format=json`, `cursorMark` paging; confirm the max `pageSize` by experiment.
3. Corpus query: start from `"robotic surgical procedures"[MeSH] OR "da Vinci"` (28K PubMed hits as of 2026-11-30) and
   narrow it, with a date window and/or topic, to about 5K records in each source. Record the final queries and counts
   in `decisions.md`.
4. `normalize/records.py` → `Record`. Strip HTML and JATS tags from titles/abstracts, normalize unicode (NFKC), parse
   the first author's surname.
5. Dedup passes, each writing candidate pairs with a score and pass name:
   exact (normalized DOI or PMID) → fuzzy (`rapidfuzz` on normalized title, blocked by year ±1 + first 3 title tokens,
   plus first-author surname) → embedding (bge-small on title+abstract; HNSW in pgvector for neighbors above a
   threshold). Union-find clusters; a documented canonical-record rule (e.g. prefer the record with a PMID, then the
   longer abstract, then the earliest source). Loading is idempotent; write a test that reruns it and asserts zero changes.
6. **Silver set:** Europe PMC records carry `pmid`. Pairs that share a PMID across sources are known duplicates. Run
   the fuzzy and embedding passes **ID-blind** against them to get recall at scale. Precision needs the hand labels.
7. `dedup/label_cli.py`: samples 200 candidate pairs stratified by pass and score band, with deliberate hard
   negatives (same first author and year but a different title; conference abstract vs. journal paper; erratum/comment
   vs. original). It shows both records side by side, records y/n/skip to `data/labels/dedup_pairs.jsonl`, and resumes.
   Dhanush does the labeling. Stop and hand back when the CLI is ready for him.
8. `eval/dedup.py` → `results/dedup.json`: precision/recall per pass and cumulative, on the silver set and the hand
   labels separately, plus a threshold sweep for the fuzzy and embedding passes.
9. Tests: mocked HTTP (`respx` or `responses`) for paging, retry, and the rate limiter; normalization edge cases
   (HTML entities, `<i>` tags, unicode dashes); union-find transitivity.

## Done when
- Corpus fetched once, and a second run makes zero network calls (raw store hits). Show both runs' logs.
- Labeling CLI is ready for Dhanush; after he labels, `results/dedup.json` exists.
- Worked examples for Dhanush on real corpus records: one fuzzy-title match with its rapidfuzz score, one
  blocking key, and one union-find merge of three records.

## Don't
- Fetch during NCBI peak hours for big pulls if avoidable (verification §5). Never exceed the rate limit.
- Put the NCBI email or key anywhere except `.env`.
- Push, or add a git remote. Commit locally after each logical unit (D13).

Finish with the hand-back note described in CLAUDE.md.
