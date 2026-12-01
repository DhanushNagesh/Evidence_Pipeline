# WP1: SYNERGY+ ingest, splits, dataset profile

You are the implementing session for **WP1**. Read `CLAUDE.md`, `docs/phase1-plan.md`, `decisions.md` (D1, D2, D9),
and `docs/verification.md` §1. WP0 is done: use its `db.py`, `schemas.py`, and `metrics.py`. Build only WP1.

## Before any download
`synergy get` shows a legal prompt about plaintext abstracts. **Do not pass `--ignore-legal`.** First find out from the
package source (`synergy_dataset/__main__.py`, `base.py`) what the prompt says, whether acceptance persists, and
whether the Python API (`Dataset.to_frame()` / `iter()`) also triggers it. Show Dhanush the prompt text and stop until
he has run the command and accepted it himself. Put the data under `data/synergy/` (gitignored).

## Build
1. `uv add synergy-dataset pandas`. Pin the dataset version (`SYNERGY_VERSION`) in config, so a silent upstream bump
   can't change results.
2. `src/evidence/ingest/synergy.py`: load reviews (key, title of the review paper, DOI, eligibility criteria text,
   official split, domain) and records into Postgres via a new `sql/` migration. The same OpenAlex work can appear in
   several reviews, so use `records` + `review_records(review_key, openalex_id, label_included, label_abstract_included)`.
   Upserts must be idempotent: a rerun changes zero rows. Write a test for this.
3. `eval/make_splits.py` → `data/splits.yaml`: `test` = the package's official `TEST_SPLIT` exactly; `train` = the rest;
   `dev` = a seeded subset of 8 train reviews, stratified by domain and size, for LLM prompt experiments. Prefer
   reviews whose `label_abstract_included` exists. Record the seed and rule in the file. Run it once and commit the output.
4. `tests/test_leakage.py`: test equals the package's `TEST_SPLIT`; train ∩ test = ∅; dev ⊆ train; every review in the
   DB has exactly one split; and a guard that the helper `load_reviews(split="test")` raises unless called with
   `final=True`.
5. `eval/profile_synergy.py` → `results/synergy_profile.json` + a markdown table. Per review and in total: records,
   included, inclusion rate, domain, has TA labels, labeled works vs exported works (the abstract/OA filter), **how
   many included works the filter dropped**, PMID coverage of included works, and the train/dev/test split.
6. Missing-abstract policy: given what the filter does, propose a policy as a new decision in `decisions.md`. Recall is
   computed over exported works only, and included works dropped by the filter are reported as a ceiling.

## Done when
- Leakage and idempotency tests pass; show the pytest summary.
- `results/synergy_profile.json` exists, and the hand-back note quotes the totals from it (not from memory or the
  package README).
- Worked example for Dhanush: one real review. Show its question (title), two of its criteria, one included and one
  excluded record, and its inclusion rate.

## Don't
- Read test-review records for anything except the profile counts.
- Push, or add a git remote. Commit locally after each logical unit (D13).

Finish with the hand-back note described in CLAUDE.md.
