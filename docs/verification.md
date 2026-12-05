# Verification of spec VERIFY items (Phase 1 scope)

Checked 2026-11-30 by the overseer session. Method is noted per item: **live** means a real request or
install was made and its output read, **docs** means read from the official page, **secondhand** means
an aggregator or an unconfirmed source. Re-check anything marked secondhand before depending on it.

## 1. SYNERGY: replaced by SYNERGY+ (changes the spec)

| Spec said | Actual | How checked |
|---|---|---|
| 26 reviews, 169,288 works, ~1.67% included | **SYNERGY+** is now the package default: 114 reviews (119 in the manifest; reviews with <5 included records are skipped), 168,948 records, all open access | live: repo README, `datasets.toml` |
| `pip install synergy-dataset` | Correct. Latest version is **2.2** (2026-09-11), Python >=3.10. CLI: `synergy get` (or `python -m synergy_dataset get`), `synergy list`, `synergy show <name>` | live: PyPI JSON, package README |
| "Builds from OpenAlex" | v3.0 data is downloaded as prebuilt files from DataverseNL (no OpenAlex rebuild) | live: `synergy_dataset/base.py` |
| Criteria might not ship | **Eligibility criteria ship for all 119 reviews** (`datasets.toml` → `publication.eligibility_criteria`; also `review_metadata.csv` from `synergy get`). Lengths are 148–2,756 chars, median 926 | live: parsed `datasets.toml` |
| No split mentioned | **An official train/test split exists**: 23 test reviews in `synergy_dataset/splits.py`, the rest are train. It is stratified 80/20 by domain, size, and inclusion rate | live: `splits.py` |
| `label_included` | 1 = included **after full-text screening** (final inclusion, not the title/abstract decision). Some datasets also carry **`label_abstract_included`** (TA-stage label) via `Dataset.labels` | live: README, `base.py` |
| Missing abstracts | SYNERGY+ export already **drops works without a valid abstract** (<20 words and <100 chars) and non-OA works. `Dataset.labels` lists all labeled works, `Dataset.iter()` lists the filtered ones. The gap between them (especially dropped *included* records) must be measured | live: package README, `base.py` |
| — | Records carry `openalex_id`, `doi`, `lens_id`, `title`, `abstract`, `label_included`; `Dataset.labels` also has `pmid`. Extra fields via `-v` (e.g. `publication_year`, `primary_topic_domain`, `mesh`, `authorships`) | live: package README |
| — | **Not all medical.** Reviews include software engineering and business-process-management topics (e.g. `Abgaz_2023`, `Adamo_2021`). Per-domain reporting is needed, and biomedical-only models may underperform outside medicine | live: `datasets.toml` |
| Data DOI 10.34894/HE6NAQ | That is the original SYNERGY. SYNERGY+ data DOI: **10.34894/DDCVCV**; preprint: van der Kuil et al. (2026), doi:10.5281/zenodo.23687208 | live: README |

**Legal prompt:** `synergy get` shows a legal prompt about plaintext abstracts, and `--ignore-legal` skips it.
Accepting it is my call. No session should pass `--ignore-legal` until I have read and accepted it once myself.

The original 26-review SYNERGY is still available with `SYNERGY_SET=synergy`.

**Measured by WP1 (2026-11-30, data v3.0, package 2.2).** These replace the README-derived figures above wherever
they differ. Source: `results/synergy_profile.json` (`totals`, `anomalies`) and D17–D22. The overseer recounted the
export CSVs and the database independently, and the counts matched.
- 114 benchmark reviews after the package's `MIN_INCLUSIONS = 3` rule (not 5 as in the table above). Split: 91 train
  (8 of them dev), 23 test, with test identical to `synergy_dataset.TEST_SPLIT`.
- 478,478 labeled (review, work) pairs with 10,679 included. The export (open access + valid abstract) keeps 168,969
  pairs. The pool used for scoring has 168,951 pairs after dropping 18 untitled works (D22), and holds 4,399 included.
- **Recall ceiling 0.4119**: only 41% of the experts' included studies are in the pool. 6,220 of the 6,280 dropped
  includes are `not_open_access`. Every recall figure is recall within the pool and must be shown next to the
  ceiling (D17).
- `reviews.csv` has a **research question for all 114 reviews**, and it differs from the title in every one. This
  replaces "title as the question" (phase1-plan item 4).
- PMID coverage of included works is 0.2452 overall and 0.0 for all 8 dev reviews.

## 2. Embedding and reranker models (Hugging Face API, live)

| Model ID | Params | License | Notes |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 33M | MIT | sentence-transformers; fast general baseline |
| `BAAI/bge-base-en-v1.5` | 109M | MIT | |
| `allenai/specter2_base` + `allenai/specter2` | ~110M | base: Apache-2.0; adapter: no license tag | `specter2` is an **adapter** (library `adapter-transformers`), so it needs the `adapters` package on top of the base model. That is extra dependency friction |
| `ncbi/MedCPT-Query-Encoder` / `ncbi/MedCPT-Article-Encoder` | 109M each | "other" (read the card) | Asymmetric query→article encoders trained on PubMed search logs. Built for this exact task, but biomedical only |
| `ncbi/MedCPT-Cross-Encoder` | ~110M | "other" | Biomedical reranker |
| `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | ~110M | MIT | The current name for PubMedBERT. Phase 2 (L3) fine-tune base |
| `BAAI/bge-reranker-base` | 278M | MIT | |
| `BAAI/bge-reranker-v2-m3` | 568M | Apache-2.0 | Slow on CPU/MPS |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 23M | Apache-2.0 | Cheap reranker baseline |
| `pritamdeka/S-PubMedBert-MS-MARCO` | ~110M | **CC-BY-NC** | Avoid (non-commercial) |

## 3. pgvector (Docker Hub, live)
Pinned tags exist, e.g. `pgvector/pgvector:0.8.7-pg18` and `pgvector/pgvector:0.8.7-pg17`. Pin an exact one, not `latest`.

## 4. Gemini API
- **SDK (live install):** `google-genai` **3.6.1**. `types.GenerateContentConfig` has `response_mime_type`, `response_schema`, `response_json_schema`, and `thinking_config`. The client also has a newer `client.interactions` API.
- **Docs (docs):** `ai.google.dev/gemini-api/docs/*` now redirects to `aistudio.google.com/docs/*`. The structured-output page now documents the Interactions API: `response_format={"type": "text", "mime_type": "application/json", "schema": Model.model_json_schema()}` then `Model.model_validate_json(interaction.output_text)`. The Nov 2025 launch blog uses `generate_content` with `response_mime_type="application/json"` + `response_json_schema=Model.model_json_schema()`. **Both exist in 3.6.1.** The implementing session picks one, writes a live smoke test, and records the choice.
- **Schema support (docs, partly summarized):** enums/`Literal`, nullable (`X | None`), and `anyOf` are supported. `additionalProperties` is listed as supported, but arbitrary-key `dict[str, X]` is not documented. `minLength`/`maxLength` are silently not enforced, while `minItems`/`maxItems` are. Overly complex schemas return 400 `INVALID_ARGUMENT`.
- **Models and prices, USD per 1M text tokens, Standard (Batch) (docs):**

| Model ID | Input | Output | Status |
|---|---|---|---|
| `gemini-2.5-flash-lite` | $0.10 ($0.05) | $0.40 ($0.20) | stable, no shutdown announced; free tier |
| `gemini-3.1-flash-lite` | $0.25 ($0.125) | $1.50 ($0.75) | **shutdown 2027-05-07**, so avoid |
| `gemini-3.5-flash-lite` | $0.30 ($0.15) | $2.50 ($1.25) | stable; free tier |
| `gemini-3.6-flash` / `gemini-3.8-flash` | $0.75 → **$1.50 from 2027-01-01** | $3.75 → $7.50 | stable |
| `gemini-2.5-flash`, `gemini-2.5-pro` | — | — | **shut down 2026-12-01** (requests re-routed). Do not use |

  On 3.x models, thinking tokens bill as output, so set a thinking budget explicitly and record thinking tokens per call.
- The spec's "Gemma 3 4B via Ollama" path: **Ollama is not installed** on this Mac. It is not needed in Phase 1; it matters for zero-cost CI in Phase 4.

## 5. PubMed E-utilities
- **live:** `esearch.fcgi` with `usehistory=y` and `retmode=json` returns a count, IDs, and a WebEnv. `"robotic surgical procedures"[MeSH]` alone returns **28,172** records, so the spec's "about 5K" target needs a narrower query or a date window.
- **Rate limits (NCBI support pages via search; the docs page blocks automated fetches):** 3 req/s without a key, 10 req/s with a key. The limit is per key across machines. Run large jobs on weekends or 9pm–5am ET on weekdays.

## 6. Europe PMC REST
- **live:** `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=...&format=json&resultType=core&pageSize=...&cursorMark=*` works. The response includes `nextCursorMark`, `pmid`, `doi`, and `abstractText` (with `resultType=core`). `"da vinci" AND robotic` returns 13,494 hits. The documentation page returned 403 to automated fetching, so confirm the max `pageSize` (1000 in older docs) by experiment.

## 7. WSS and references
- **Cohen AM, Hersh WR, Peterson K, Yen PY.** Reducing workload in systematic review preparation using automated citation classification. *J Am Med Inform Assoc.* 2006;13(2):206–219. doi:10.1197/jamia.M1929. PMID 16357352. (Citation checked live via Crossref + esummary.)
- Formula as standardly cited: `WSS@R = (TN + FN) / N − (1 − R)`. For a ranking: `WSS@95 = (N − n_read) / N − 0.05`, where `n_read` is the rank position at which 95% of includes have been found. With few includes, "95% recall" means `ceil(0.95 × n_includes)` found; for a review with 5 includes that is all 5. State this rule.
- **Checked against the paper (live, 2026-12-05).** Europe PMC has no full text for it (not open access there;
  `fullTextXML` returns 500), so Claude read the PMC page, https://pmc.ncbi.nlm.nih.gov/articles/PMC1447545/, in a
  browser. Equation (4): `WSS = (TN + FN)/N − (1.0 − R) = (TN + FN)/N − 1 + TP/(TP + FN)`, where N is the total
  number of samples in the test set. Equation (5), with recall fixed at 0.95: `WSS@95% = (TN + FN)/N − 0.05`. The
  paper defines it for a classifier and reaches 0.95 recall by linearly interpolating WSS between classifier
  settings above and below it. `evidence.metrics.wss_at_recall` applies equation (5) at a ranking cutoff, where
  `TN + FN = N − n_read`; when the cutoff lands above 0.95 recall it still subtracts 0.05. The README states this.
- arXiv 2507.19027 = **SESR-Eval** (Huotala, Kuutila, Mäntylä, 2025). ✔ (live)
- arXiv 2511.12635 = **LLM4SCREENLIT**: recommendations on assessing LLM performance for screening (Madeyski, Kitchenham, Shepperd, 2025). ✔ (live)
- doi:10.1017/rsm.2025.10044 = "Compact large language models for title and abstract screening in systematic reviews…", *Research Synthesis Methods*, 2025-11. ✔ (live, Crossref)

## 8. Local machine
Apple M4, 16 GB RAM, arm64. Docker 29.5.3 running. System Python 3.14.7; uv 0.12.5 (it fetched 3.12 without trouble). `gh` installed. Git `user.name` is not set, so set it before the first commit.
