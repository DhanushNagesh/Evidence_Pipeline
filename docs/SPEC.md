# Evidence Pipeline: Project Spec (v2, Nov 30 2026)

> Stored verbatim as received on 2026-11-30. Where it conflicts with `docs/verification.md`
> (checked 2026-11-30) or a later entry in `decisions.md`, those win.

> Handoff document. Written to be picked up by an implementing agent in Claude Code.
> Everything marked **VERIFY** must be checked against current docs before use. Package names, model IDs, and API details can change.

---

## 0. Instructions for the implementing agent

- **Read this whole file before writing code.** Then propose a repo plan for Phase 1 only and confirm it with Dhanush before building.
- **Never invent results.** Every number in the README, the resume bullets, or a commit message must come from a script in `eval/` that anyone can re-run. If a metric hasn't been measured, write `TBD`.
- **Verify before you depend on it:** package names, Hugging Face model IDs, API endpoints, rate limits, and SDK signatures (especially the Gemini structured-output API). Check the current docs, don't rely on memory.
- **Ship in phases.** Each phase must end with: working code, passing tests, a filled-in results table in the README, and updated resume bullets. Don't start Phase N+1 until Phase N is shipped.
- **Prefer depth over breadth.** If time runs short, cut a layer (the agent goes first) before cutting evaluation.
- **Explain as you go.** Dhanush learns best from concrete examples. When you introduce a technique (BM25, cross-encoders, WSS@95, grouped CV), show a tiny worked example on real data from this project before the general explanation.

---

## 1. Context

### Who this is for
- **Dhanush Nagesh**, UC Davis B.S. Data Science (graduating Jun 2028), 2nd year. Targeting SWE, AI/ML engineering, and PM internships for Summer 2027.
- Goal: **one flagship applied-AI project** that matches the requirements in most AI/ML internship postings, with **measured** results on every component.
- Originally motivated by the **Intuitive Surgical GAVE AI/ML Engineer Intern** posting. GAVE (Global Access, Value and Economics) produces clinical evidence for robotic surgery. The internship builds a tool to "identify, deduplicate, validate, and ingest new publications" and integrate LLM pipelines. Preferred skills include LLM APIs with structured outputs, agentic workflows, Snowflake ETL, embeddings/semantic similarity, scikit-learn, R, and systematic literature review / meta-analysis.

### Existing projects to reuse patterns from (github.com/DhanushNagesh)
| Repo | Reusable pattern |
|---|---|
| `DataTrace` | AWS Lambda + Step Functions ETL; raw responses archived in S3; **idempotent loads** (reruns are no-ops); CloudWatch alarms; pytest with mocked AWS |
| `fair-lap` | **Leakage rules written before modeling and enforced as pytest tests in CI**; evaluation on held-out units (races) with clustered confidence intervals; honest reporting when the model loses to a baseline |
| `agriscout` | Gemini API + Google ADK agent; local **Gemma 3 4B via Ollama** running alongside the cloud model; human approval gates; FastAPI + SSE |
| `Opening_Finder` | Airflow + PySpark + dbt at scale (274M records); single-key deduplication |

**Lesson from agriscout to fix here:** agriscout used Gemini JSON mode (`response_mime_type="application/json"`) with no `response_schema`, and a parse failure silently became a default "negative" result. In this project, **every LLM call that returns data must use schema-enforced structured output, and parse failures must raise, never default to a label.**

### One-line framing
**Can an AI system reproduce a published systematic review?** Give it only the research question; measure how many of the studies the human experts included it finds, at what cost. Then apply it to robotic-surgery literature.

### Why this domain
Labeled ground truth exists (expert screening decisions from published reviews). Most student AI projects can't measure whether they work; this one can at every stage.

---

## 2. Background: how a systematic review works (simplified)

1. **Question**, often in PICO form (Population, Intervention, Comparator, Outcome). Example: "In adults undergoing inguinal hernia repair (P), does robotic surgery (I) vs. laparoscopic surgery (C) change length of stay (O)?"
2. **Search** several databases with a long boolean query → thousands of records.
3. **Deduplicate** records found in more than one database.
4. **Title/abstract screening** against inclusion criteria → most records excluded. *This is the most labor-intensive step and the main automation target.*
5. **Full-text screening** → final included studies.
6. **Data extraction** (design, sample size, outcomes) → evidence table → meta-analysis.

Key fact: **missing a relevant study (a false negative) costs far more than reading an extra irrelevant one.** Recall is the primary metric throughout.

---

## 3. Data sources

### 3.1 SYNERGY (ground truth)
- Open dataset of screening decisions: **169,288 works from 26 systematic reviews**, about **1.67% labeled included**. License CC0.
- Access: `pip install synergy-dataset` (**VERIFY** the package name and CLI; repo `github.com/asreview/synergy-dataset`). The package builds the dataset, likely by fetching metadata from OpenAlex.
- Per record (expected; **VERIFY**): OpenAlex ID, DOI, title, abstract, `label_included`.
- **VERIFY whether each review's inclusion criteria / research question ships with the dataset.** If not, pick **5–8 reviews** for LLM experiments and write their criteria by hand from each published review paper. Store them in `data/criteria/<review_id>.yaml` with a link to the source.
- Some records will be missing abstracts. Measure how many and report it; decide on a policy (title-only, or exclude from metrics) and document it.

### 3.2 PubMed E-utilities (live ingestion and agent search)
- Base: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/` with `esearch.fcgi` (query → PMIDs) and `efetch.fcgi` (PMIDs → records, XML).
- Rate limits: about 3 requests/s without an API key, 10/s with a free NCBI key (**VERIFY**). Use `api_key`, `tool`, and `email` params.
- Use the history server (`usehistory=y`, `WebEnv`, `query_key`) for large result sets.

### 3.3 Europe PMC REST API
- `https://www.ebi.ac.uk/europepmc/webservices/rest/search` (**VERIFY**); JSON output; cursor-based paging (`cursorMark`).
- Overlaps heavily with PubMed, which makes it the natural source of real duplicates for the dedup layer.

### 3.4 Robotic-surgery corpus (application domain)
- Query both sources for robotic-assisted surgery literature (e.g. `"robotic surgical procedures"[MeSH] OR "da Vinci"`, refined). Target about 5K records.
- No ground truth here beyond the 200 hand-labeled dedup pairs and 50 hand-labeled extraction abstracts. It's the demo / application corpus, not the benchmark.

---

## 4. Architecture

```
            ┌──────────────┐   ┌──────────────┐
            │ PubMed API   │   │ Europe PMC   │        SYNERGY (benchmark)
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

---

## 5. Layer specs

### L0: Ingest and deduplicate
**Build**
- Fetchers for PubMed and Europe PMC with retry/backoff, rate limiting, and resumability. Raw responses are stored immutably and keyed by request hash (same pattern as DataTrace).
- Normalizer into one `Record` schema (Pydantic): ids (pmid, pmcid, doi, openalex), title, abstract, authors, year, journal, source.
- Three-pass dedup:
  1. Exact match on normalized DOI or PMID.
  2. Fuzzy match: normalized title (lowercase, strip punctuation/HTML, unicode-normalize) + year ±1 + first-author surname, scored with `rapidfuzz`. Use **blocking** (e.g. by year + first 3 title tokens) so you don't compare every pair.
  3. Embedding similarity on title + abstract for the remainder. Candidate pairs come from approximate nearest neighbors above a threshold.
- Cluster duplicate pairs with union-find; pick a canonical record per cluster by a documented rule.
- Loads are idempotent: rerunning changes nothing.

**Evaluate**
- Hand-label **200 candidate pairs** (include hard negatives: same authors with different papers, conference abstract vs. journal version). Build a small labeling CLI.
- Report **precision and recall for each pass and cumulatively**, plus the threshold sweep.

### L1: Retrieval (ranking)
**Build**
- Sparse: BM25 (`rank_bm25` or Postgres full-text search; pick one and justify).
- Dense: embeddings stored in **pgvector**. Candidate models (**VERIFY** IDs, licenses, sizes): a scientific-paper embedder such as `allenai/specter2`, a general small embedder such as `BAAI/bge-small-en-v1.5`, and a biomedical BERT variant. Benchmark at least two.
- Hybrid fusion: reciprocal rank fusion (RRF) as the default.
- Reranker: a cross-encoder (e.g. a `bge-reranker` variant; **VERIFY**) over the top-k.

**Evaluate (on SYNERGY)**
- For each review: query = research question / criteria text; candidate pool = that review's records; ground truth = `label_included`.
- Metrics: **recall@k** (k = 50, 100, 500), **WSS@95** (work saved over sampling at 95% recall; standard in screening-automation literature; **VERIFY** the definition and cite it), and nDCG@k.
- Compare BM25 only, dense only, hybrid, and hybrid + rerank. Report per review and macro-averaged.

### L2: Screening cascade
**Build**
- **A, baseline classifier:** embeddings (or TF-IDF) + logistic regression, with class weighting for imbalance.
- **B, LLM screener:** given criteria + title + abstract, returns a structured object:
  ```python
  class ScreeningDecision(BaseModel):
      decision: Literal["include", "exclude", "uncertain"]
      criteria_met: dict[str, bool | None]   # one entry per criterion
      reason: str
  ```
  Schema enforced by the provider's structured-output feature. A parse failure raises and gets logged; it **never** defaults to exclude.
- **C, cascade:** A auto-excludes records below a low threshold; everything else goes to B. The threshold is **tuned on dev reviews** to hit a target recall (e.g. ≥0.95), then **frozen** before test.
- Compare prompting strategies: zero-shot, few-shot, criteria-by-criteria. Treat "uncertain" as include for recall purposes, and report that choice.

**Evaluate**
- Primary: **recall**. Also: precision, specificity, **% of records auto-excluded (workload saved)**, number of LLM calls, **$ per 1K abstracts**, and p50/p95 latency.
- Report the full **confusion matrix** per review, not just F1.
- LLM experiments run on the 5–8 reviews with criteria (subsample large reviews if needed for cost, using a stratified sample and documenting it).

### L3: Fine-tuning / distillation
**Build**
- Fine-tune a small biomedical encoder (BERT-base size, about 110M params; e.g. a BiomedBERT/PubMedBERT variant; **VERIFY**) as a binary screener.
- Training signal: (a) gold SYNERGY labels only; (b) gold + **LLM teacher labels** on extra unlabeled records (distillation). Compare both.
- Stretch goal only: LoRA fine-tune of a ~1B open model. Use free GPU quota (Kaggle / Colab; **VERIFY** current limits).

**Evaluate**
- **Split by review, not by record** (grouped k-fold or leave-one-review-out). Splitting by record leaks topic vocabulary and inflates scores. Enforce this with a pytest leakage test (the Fair Lap pattern).
- Compare to L2-A and L2-B/C: recall at a fixed threshold, WSS@95, cost per 1K, latency, and model size.
- Headline question: *Can a small fine-tuned model match the LLM's recall at a fraction of the cost?* Report the honest answer either way.

### L4: Agent (reproduce a review end to end)
**Build**
- Input: a research question (+ optional criteria). Tools:
  - `search_pubmed(query, date_max)` → PMIDs + count
  - `fetch_records(pmids)`
  - `retrieve(question, pool)` (L1)
  - `screen(records, criteria)` (L2/L3)
  - `extract(records)` (L5)
- Loop: draft a boolean query → check the result count and a sample → refine (too broad or too narrow) → screen → a **human approval checkpoint** before final extraction → output an evidence table with citations.
- Hard limits: max tool calls, max $ per run, a time budget. Log every step.
- Framework: plain tool-calling loop or Google ADK (Dhanush has ADK experience). Pick one and justify it; don't stack frameworks.

**Evaluate**
- Pick **3–5 SYNERGY reviews** whose topics are searchable in PubMed.
- **Date cutoff:** restrict searches to before each review's own search date, otherwise later papers pollute the results.
- **Ceiling:** the original reviews searched several databases. Compute what fraction of each review's included studies exist in PubMed at all (by PMID/DOI lookup), and report recall **both absolute and relative to that ceiling**.
- **Memorization caveat:** the LLM may have seen the published review. Note this as a limitation, and if feasible, compare against a review published after the model's training cutoff.
- Metrics: % of expert-included studies found, records the human still has to screen, total $ and wall-clock per review, number of agent steps.

### L5: Grounded extraction
**Build**
```python
class ExtractedField(BaseModel):
    value: str | int | None
    quote: str | None        # verbatim span from the abstract supporting the value

class StudyExtraction(BaseModel):
    study_design: ExtractedField   # RCT, cohort, case series, ...
    sample_size: ExtractedField
    procedure: ExtractedField
    comparator: ExtractedField
    primary_outcome: ExtractedField
```
- Grounding check in code: the quote must appear in the abstract after whitespace/case normalization. If it doesn't, the field is rejected (set to null and flagged).

**Evaluate**
- Hand-label **50 abstracts** (from the robotic-surgery corpus).
- Field-level accuracy; **unsupported-value rate with vs. without the grounding check**; fraction of fields rejected.

### L6: Production / LLMOps
**Build**
- FastAPI service exposing: run review (async job), job status, results, and an eval report.
- **Tracing** on every LLM call: model, prompt version, input/output tokens, latency, $ cost, cache hit, parse success. Store it in Postgres (or Langfuse/OpenTelemetry if it adds value; justify).
- Response cache keyed by (model, prompt version, input hash).
- Prompts versioned in files, not inline strings.
- **CI evals (GitHub Actions):** a small frozen eval subset runs on every PR that touches prompts, models, or thresholds. **The build fails if recall drops below the floor.** Use cached responses or a local model in CI to keep cost near zero.
- Final load of the deduplicated, screened, extracted robotic-surgery corpus into **Snowflake** (30-day trial; **build last**) using staging tables + `MERGE` so loads are idempotent.

---

## 6. Tech stack (defaults; deviations need a one-line justification in `decisions.md`)
- Python 3.11+, `uv` for env/deps, `ruff`, `pytest`
- Pydantic v2 for every schema
- Postgres + pgvector (Docker Compose) for dev storage; Snowflake for the final load
- `rapidfuzz`, `rank_bm25` (or Postgres FTS), `sentence-transformers`, `scikit-learn`, `transformers` + `torch` (+ `peft` for the LoRA stretch goal)
- LLMs: Gemini API (structured outputs via `response_schema`; **VERIFY** current SDK) as the primary; local Gemma via Ollama as the free/offline option. Wrap providers behind one interface so models are swappable and comparable.
- FastAPI, GitHub Actions
- Keep a `decisions.md` log (Dhanush already uses this pattern in Opening_Finder)

## 7. Suggested repo layout
```
evidence-pipeline/
  README.md                 # problem, architecture diagram, RESULTS TABLES, limitations
  decisions.md
  pyproject.toml / uv.lock
  docker-compose.yml        # postgres + pgvector
  data/
    criteria/               # hand-written review criteria (yaml, with source links)
    labels/                 # hand-labeled dedup pairs, extraction gold
    raw/                    # gitignored
  src/evidence/
    ingest/                 # pubmed.py, europepmc.py, synergy.py
    normalize/
    dedup/
    retrieval/
    screening/              # baseline.py, llm.py, cascade.py
    finetune/
    extraction/
    agent/
    llm/                    # provider interface, tracing, cache, prompts/
    load/                   # postgres.py, snowflake.py
    api/                    # FastAPI
  eval/                     # one script per layer → writes results/*.json + markdown tables
  results/
  tests/                    # unit + leakage tests + eval-gate tests
  .github/workflows/
```

## 8. Phases and acceptance criteria

| Phase | Scope | Done when | Est. |
|---|---|---|---|
| **1** | L0 + L1 + L2 on SYNERGY | Dedup P/R table; retrieval recall@k + WSS@95 table; cascade recall / workload / $ table; README with results; CI running tests | ~2 weekends |
| **2** | L3 | Grouped-split results vs. L2; leakage test in CI; cost/latency comparison | ~2 weekends |
| **3** | L4 + L5 | Agent reproduction results on 3–5 reviews (absolute + ceiling-relative recall); extraction accuracy + grounding table | ~2–3 weekends |
| **4** | L6 + Snowflake | API, tracing dashboard/table, CI eval gate failing on regression, Snowflake MERGE load | ~1 weekend |

**Phase 1 must be resume-ready on its own.** Most Summer 2027 deadlines fall during the build.

## 9. Pitfalls checklist
- [ ] Split by review, not by record (L2 tuning, L3 training)
- [ ] Cascade threshold tuned on dev reviews and frozen before test
- [ ] Parse failures raise; never default to "exclude"
- [ ] "Uncertain" handling stated explicitly in metrics
- [ ] Missing abstracts counted and the policy documented
- [ ] Agent search date-capped to before the review's search date
- [ ] PubMed-coverage ceiling reported alongside agent recall
- [ ] LLM memorization of published reviews noted as a limitation
- [ ] Every reported number reproducible from `eval/`
- [ ] Confusion matrices reported, not just F1
- [ ] Costs tracked per call from day one (needed for the "$ per 1K" metric)

## 10. Resume bullets (templates; fill only with measured numbers)
- Built an AI system that reproduces published systematic reviews, recovering **X% of expert-included studies** across **N reviews** via an agent that writes PubMed queries and calls retrieval, screening, and extraction tools
- Built an LLM screening cascade benchmarked on **26 expert-labeled reviews (SYNERGY)**, reaching **X% recall** while removing **Y%** of manual screening at **$Z per 1K abstracts**
- Distilled an LLM screener into a fine-tuned **110M-param encoder**, matching **Y% recall** at **Zx lower cost**, evaluated on held-out reviews to prevent leakage
- Built hybrid retrieval (BM25 + pgvector + cross-encoder reranker) reaching **recall@100 of R%**; traced every LLM call for cost and latency and blocked deploys on recall drops in CI
- Deduplicated **X papers** from PubMed and Europe PMC with DOI, fuzzy-title, and embedding passes at **P% precision / R% recall** on 200 hand-labeled pairs, loaded into **Snowflake** with idempotent MERGE

## 11. Postings this targets (coverage map)
| Requirement seen in AI/ML intern postings | Layer |
|---|---|
| LLM APIs, prompt engineering, structured outputs | L2, L5 |
| RAG, vector DBs, embeddings, reranking, semantic similarity | L0, L1 |
| Fine-tuning, PyTorch, Hugging Face | L3 |
| Agentic workflows, tool calling | L4 |
| LLM evaluation, hallucination detection | all; L5 |
| MLOps / LLMOps, deployment, monitoring | L6 |
| Classical ML (scikit-learn), imbalanced classification | L2, L3 |
| ETL, data ingestion, Snowflake, SQL | L0, L6 |
| Systematic literature review familiarity (Intuitive) | the whole project |

## 12. References to read (VERIFY links)
- SYNERGY dataset: github.com/asreview/synergy-dataset; DOI 10.34894/HE6NAQ
- ASReview (active-learning screening tool; good baseline ideas): github.com/asreview/asreview
- SESR-Eval (2025): LLM title-abstract screening benchmark; finds accuracy varies widely across reviews and doesn't recommend full automation. arxiv.org/abs/2507.19027
- Compact LLMs for title/abstract screening (Research Synthesis Methods, 2025, doi:10.1017/rsm.2025.10044): high sensitivity, imprecise
- Paper arguing for recall / "lost evidence" as the key screening metric: arxiv.org/abs/2511.12635
- Cohen et al. (2006): origin of the WSS metric for screening (**VERIFY** citation)
- NCBI E-utilities docs; Europe PMC REST docs; Gemini structured output docs; pgvector docs
