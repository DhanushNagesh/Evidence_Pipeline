# WP5: Ship Phase 1 (README results, limitations, resume bullets, pre-public audit)

You are the implementing session for **WP5**. Read `CLAUDE.md`, `docs/SPEC.md` §0, §8, §9 and §10,
`docs/phase1-plan.md`, `docs/verification.md` §7, and all of `decisions.md` (especially D10, D17, D22, D28,
D39, D40 and D44–D52). WP0–WP4 are merged into `main`. Phase 1 is done when the README states what was measured
and what it does not show, every number traces to `results/*.json`, CI is green, and Dhanush has what he needs to
decide whether to make the repo public. Build only WP5, in the sub-steps below, in order.

Ground rules for this WP:
- **No paid LLM calls and no `--final` runs.** Don't rerun `eval/retrieval.py` or `eval/screening.py` on test;
  their results are final. `eval/render_readme.py` only reads `results/`. You may rerun `eval/dedup.py` and
  `eval/stage_a.py`, which read no test data, if a renderer needs a field they already compute.
- Work on a local branch `feat/phase1-readme` cut from `main`. Commit after each logical unit (D13). Never push,
  never open a PR, never change the repo's visibility or delete a branch. Dhanush does those.
- Tracked prose is Dhanush in the first person ("I chose", "my labels"), plain and direct, per CLAUDE.md
  "Writing and naming". Where Claude or an LLM produced something a result depends on, say so.

## 5a. Complete the results tables
- `results:dedup` is still all `TBD` because no renderer was registered. Add one in `eval/render_readme.py` from
  `results/dedup.json` and reshape the table around what was actually measured:
  - Silver set (PMID-linked pairs): per-pass and cumulative precision/recall, marked **in-sample**. The
    thresholds and the DOI veto were chosen on this set, and its positives are easy cases.
  - Labeled sample (out of sample): precision and recall of the final merge with 95% intervals (D40). State
    that the labels are "labeled by Claude, 50 checked by hand" with the agreement and kappa (D39). Show
    recall's low lower bound, don't hide it.
  - Cluster counts.
- Add renderers for `results/stage_a_train.json` (threshold, out-of-fold macro recall, worst review,
  auto-excluded share) and `results/screening_dev.json` (every candidate tried, including the ones that lost,
  with the selection rule). The dev table is the evidence that choices were made on dev.
- Polish the `screening_test` renderer. Write failures as "2,171 at the API, 16 on parsing", not a Python dict,
  and use thousands separators.
- Add `uv run python -m eval.render_readme --check` to `.github/workflows/ci.yml` so a hand edit between the
  markers fails CI.
- Update the README's status line ("Nothing is measured yet" is stale). Fix the L2 line of the architecture
  diagram to what was built: stage A auto-excludes below its threshold and the LLM screens the rest. Mark L3–L6
  as later phases.

## 5b. Limitations section
A `## Limitations` section in the README, first person, each point with its source (`results/*.json` path or
decision ID). At least:
- The recall ceiling: only about 41% of the experts' included studies are in the open-access pool (D17), so every
  recall figure is within the pool.
- On test, the LLM step lowered recall: cascade 0.748 against stage A alone at 0.971. Dev recall of the frozen
  screener (0.914 on 8 reviews) didn't predict test (0.766). On these results stage A alone is the recall-safe
  system.
- One cheap model (`gpt-5-nano`), with no comparison model (D52). The planned Gemini model was closed to new keys
  (D44).
- OpenAI refused 2,171 test calls, mostly in one review. Refused records count as passed to a human (D47), which
  lifts recall and the share passed on.
- Memorization: the model may have seen the published reviews (SPEC §9).
- Retrieval: on test, bge-small alone beat the frozen hybrid on WSS@95 and nDCG@100, and the reranker hurt on
  train and test (D28).
- Dedup: see 5a; the conference-abstract-vs-paper case is untested because the corpus has none.
- Small samples: 23 test and 8 dev reviews, macro averages, no intervals for retrieval or screening. Dev
  precision is on a sample of at most 400 records per review.
- The sealed screening run was started four times before it wrote results (D50).
- Criteria were parsed by `gpt-5-mini`, with the 8 dev reviews spot-checked by hand and one hand edit (D48).
- **WSS@95's citation:** `docs/verification.md` §7 says the formula was never checked against Cohen et al. 2006.
  Check it live (the paper is in PMC). If you can't confirm it, say "as commonly cited" and keep the
  `ceil(0.95 × includes)` rule stated. Record what you checked in `docs/verification.md`.

## 5c. Spend and compute, from a script
Add `eval/spend.py`, which writes `results/spend.json` from the `llm_calls` table (by model and run label, cache
hits at $0, total) and from the retrieval compute logs already in `results/retrieval_*.json`. Render a short cost
table in the README. No cost figure in the README may come from anywhere else.

## 5d. Resume bullets (draft for Dhanush; not tracked)
- Fill the SPEC §10 templates only with numbers from `results/*.json`, each followed by its path and JSON key.
  Write them to `private/resume-bullets.md`, and add `private/` to `.gitignore`.
- Correct the templates to what was built. The benchmark is SYNERGY+ with 23 held-out test reviews, not "26
  reviews (SYNERGY)". Every recall figure says "within the open-access pool". Don't present the cascade as a win:
  the defensible bullets are stage A's recall and workload saved on held-out reviews, the honest LLM finding, the
  retrieval comparison, and dedup with its labeling method.
- No bullets for unbuilt layers (agent, distillation, Snowflake). Offer 2–3 alternative wordings per bullet;
  Dhanush picks.

## 5e. Process words and voice in tracked text
Clean up WP numbers, "overseer", "implementing session" and "hand-back" in tracked files outside
`docs/prompts/` and `docs/phase1-plan.md`. Known spots:
- `decisions.md`: older entries name WPs; D51's status line says "relayed by the overseer session".
- `docs/verification.md`, `.env.example` comments, and `eval/dedup.py` docstrings.

Name the work instead ("the SYNERGY+ ingest", "the dedup work") without changing any meaning. Leave
`sql/003_retrieval.sql` alone: it is an applied migration, and editing it breaks the checksum. Leave JSON keys
and other identifiers too, but list any that name a person (for example
`estimates_claude_with_dhanush_overrides` in `results/dedup.json`) for 5f.

## 5f. Pre-public audit (report only)
Dhanush plans to make the repo public after this WP. Check the following and report; change nothing on GitHub.
- **Secrets** in the full history of every branch on `origin`, not just the tip: API-key patterns (OpenAI `sk-`,
  Google `AIza`, the NCBI key format), any `.env` ever committed, and database passwords other than the
  `.env.example` placeholder.
- **Third-party text:** which tracked files carry text from SYNERGY+ (criteria `source_text` in
  `data/criteria/*.yaml`), PubMed or Europe PMC (record titles and bibliographic fields in `data/labels/` and
  `results/*examples.json`), and whether any abstract text is tracked. Check live what the SYNERGY+ license and
  the NCBI and Europe PMC terms allow for redistribution, and quote the license name and URL. Dhanush decides.
- **Personal and process material:** `docs/SPEC.md` (career context and target postings), `docs/prompts/`
  (internal process), identifiers that name a person, and the remote branches whose commits carry pre-rewrite
  messages. List them neutrally for Dhanush to decide; don't recommend deleting branches.

## Done when
- `uv run pytest` passes (quote the line), ruff is clean, and `render_readme --check` passes locally and is in CI.
- The README has no `TBD` for anything Phase 1 measured, and every number in it maps to a `results/*.json` key.
- The hand-back note includes the audit findings, the resume-bullet file path, and the list of decisions
  still `proposed` (ID and title) for Dhanush to accept or reject.
- Worked example for Dhanush: one README number traced end to end (README cell → renderer function → JSON key →
  the `eval/` script and command that wrote it).

## Don't
- Edit numbers between `<!-- results:... -->` markers by hand, or round them in prose differently from the
  tables.
- Rerun anything that reads test reviews, or make any paid call.
- Push, open a PR, delete branches, or change repo settings.

Finish with the hand-back note described in CLAUDE.md.
