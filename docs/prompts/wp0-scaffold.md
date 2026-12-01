# WP0: Scaffold and shared core

You are the implementing session for **WP0** of the Evidence Pipeline. Read `CLAUDE.md`, then `docs/phase1-plan.md`,
`decisions.md`, and `docs/verification.md`. Build only WP0. WP1–WP4 will run in other sessions on top of this, so
keep interfaces small and stable.

## Build
1. **Project:** `pyproject.toml` for package `evidence` (src layout), Python pinned to 3.12 via `uv python pin 3.12`.
   Dependencies limited to what WP0 uses: pydantic, pydantic-settings, psycopg[binary] (v3), numpy, pyyaml.
   Dev: pytest, ruff. Later WPs add their own. Configure ruff (line length 100) and a pytest marker `live`
   (deselected by default).
2. **Postgres:** `docker-compose.yml` with service `db` using `pgvector/pgvector:0.8.7-pg18`, a named volume, a
   healthcheck, and credentials from `.env`. `sql/001_init.sql` runs `CREATE EXTENSION IF NOT EXISTS vector;` plus a
   `schema_migrations` table. `src/evidence/db.py`: a connection helper plus `migrate()`, which applies `sql/*.sql` in
   order, once each (idempotent).
3. **Config:** `src/evidence/config.py` (pydantic-settings, reads `.env`): DATABASE_URL, GEMINI_API_KEY, NCBI_API_KEY,
   NCBI_EMAIL, PHASE_BUDGET_USD (default 25). `.env.example` with placeholder values only.
4. **Schemas:** `src/evidence/schemas.py`: `Record` (ids: openalex_id, pmid, pmcid, doi; title, abstract, authors,
   year, journal, source), `Review` (key, title, doi, eligibility_criteria_text, split, domain), `Criterion`
   (id, kind: inclusion|exclusion, text). Normalize DOIs in a validator: lowercase, strip `https://doi.org/` and `doi:`.
5. **Metrics:** `src/evidence/metrics.py` with pure functions over ranked label lists or score/label arrays:
   `recall_at_k`, `wss_at_recall(ranked_labels, recall=0.95)`, `ndcg_at_k`, `confusion(y_true, y_pred)`, and
   `screening_summary`, which returns recall, precision, specificity, and the workload-saved fraction.
   WSS definition and the ceil rule: `docs/verification.md` §7. Unit tests must use **hand-computed** tiny examples,
   with the arithmetic written in each test's docstring (e.g. 10 records, 2 includes at ranks 2 and 7 → recall@5 = 0.5;
   WSS@95 needs both found → read 7 → (10−7)/10 − 0.05 = 0.25). Edge cases: zero includes (raise),
   k > N, ties (document what you do).
6. **CI:** `.github/workflows/ci.yml`: uv setup, `uv sync --frozen`, ruff check + format check, `pytest -m "not live"`.
   No secrets are needed.
7. **README skeleton:** problem, architecture (copy the spec's diagram), a "Results" section with one `TBD` table per
   layer, and placeholder markers that `eval/render_readme.py` (a later WP) will replace, e.g.
   `<!-- results:retrieval -->`.
8. `tests/test_leakage.py` as a placeholder module with a skipped test explaining that WP1 fills it in.

## Done when
- `uv run pytest` passes; show the summary line.
- `docker compose up -d db && uv run python -c "from evidence.db import migrate; migrate()"` runs twice without error;
  show `\dx` output listing `vector`.
- `uv run ruff check . && uv run ruff format --check .` are clean.

## Don't
- Add libraries for later WPs (torch, sentence-transformers, google-genai, etc.).
- Write anything that touches the network.
- Push, or add a git remote. Commit locally after each logical unit (D13).

Finish with the hand-back note described in CLAUDE.md.
