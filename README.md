# Evidence Pipeline

**Can an AI system reproduce a published systematic review?** Give it only the review's question and
eligibility criteria, then measure how many of the studies the human experts included it finds, and
at what cost. Benchmarked on SYNERGY+ expert screening decisions, then applied to robotic-surgery
literature from PubMed and Europe PMC.

Status: Phase 1 (dedup, retrieval, screening cascade) is built and measured, and the test reviews
have been run once with the frozen configuration. Later phases (a fine-tuned screener, an agent
that searches PubMed, grounded extraction, a service and a Snowflake load) are not started.

In short: on held-out test reviews, a cheap cross-review classifier (stage A) kept recall highest.
Adding a `gpt-5-nano` screener after it saved more reading but lost included studies, so the LLM
step does not pay for itself here. Every recall figure is within the open-access pool, which holds
well under half of the experts' included studies. See [Results](#results) and
[Limitations](#limitations).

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
     L1  Retrieval: bge-small + MedCPT (pgvector), fused by RRF
         (BM25 and a cross-encoder reranker were tested, not frozen)
                   │
                   ▼
     L2  Screening cascade: stage A (logistic regression on retrieval
         features) auto-excludes below its threshold → LLM screens the rest
         L3  Fine-tuned / distilled small model            [later phase]
                   │
                   ▼
     L5  Grounded extraction (schema + verbatim quote)     [later phase]
                   │
                   ▼
     Postgres (dev) ──► Snowflake (final load, MERGE)      [later phase]
                   │
     L4  Agent: L1→L2→L5 from a research question          [later phase]
     L6  FastAPI service, tracing, CI eval gates           [later phase]
```

Phase 1 covers L0, L1, and L2; L3 to L6 belong to later phases. Design decisions and their tradeoffs are in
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
Corpus: 4,410 PubMed and 3,922 Europe PMC records published in 2025 (D30), 8,332 in all.

**PMID silver set (in-sample).** 3,819 known duplicate pairs: a PubMed record and its Europe PMC copy share a PMID. Scored over the 8,311 records that carry a PMID, with the passes blind to PMIDs (the exact pass matches DOIs only). I chose the fuzzy and embedding thresholds (D35) and the DOI veto (D38) on this set, and its positives are the easy case, two database copies of one record, so these numbers are in-sample and optimistic.

| Pass | Threshold | Pairs flagged | Precision | Recall | Cumulative precision | Cumulative recall |
|---|---|---|---|---|---|---|
| Exact DOI | n/a | 3,773 | 1.000 | 0.988 | 1.000 | 0.988 |
| Fuzzy title | 0.92 | 3,850 | 0.992 | 1.000 | 0.990 | 1.000 |
| Embedding (bge-small) | 0.98 | 3,856 | 0.990 | 1.000 | 0.977 | 1.000 |
| All three with the DOI veto (as merged) | | 3,819 | | | 1.000 | 1.000 |

Cumulative columns count every pair inside a cluster after union-find, so they include pairs no pass flagged directly. The veto dropped 57 pairs. Blocking recall of the fuzzy pass: 1.000.

**Labeled sample (out of sample).** 150 candidate pairs drawn after the thresholds were fixed, from 9 strata (exact, and score bands of the fuzzy and embedding passes), and weighted back to all candidate pairs (D37). Labeled by Claude, 50 checked by hand: my labels agreed with Claude's on 49 of 50 pairs (98%, Cohen's kappa 0.93), and on 46 of the 47 I labeled blind (kappa 0.93); the other 3 were discussed while I labeled (D39). Intervals are 95% posterior intervals (D40). Each simulated draw gives the unlabeled pairs some chance of being a wrong merge or a missed duplicate, even in cells where every label agreed, so the simulated interval tends to sit below the weighted estimate; where it falls short, its end is widened to reach the estimate. That is why each estimate below sits at the top of its interval.

| Merge rule (cumulative) | Labeled pairs flagged | Precision | 95% interval | Recall | 95% interval |
|---|---|---|---|---|---|
| Exact (DOI or PMID) | 10 | 1.000 | 0.773–1.000 | 0.990 | 0.445–0.990 |
| + fuzzy title | 44 | 0.995 | 0.771–0.995 | 0.997 | 0.449–0.997 |
| + embedding | 70 | 0.988 | 0.773–0.988 | 0.999 | 0.453–0.999 |
| + DOI veto: **the final merge** | 24 | 1.000 | 0.777–1.000 | 0.997 | 0.446–0.997 |

Recall's lower bound is low because the two largest strata hold most candidate pairs and few labels: `embed [0.85,0.915)` has 36,935 pairs, 21 labeled, 0 of them duplicates; `embed [0.915,0.98)` has 8,974 pairs, 21 labeled, 0 of them duplicates. The sample cannot rule out duplicates hiding there, so the silver set and the hard cases below are the better recall evidence. In the sample the DOI veto removed 46 flagged pairs: 41 labeled not duplicates and 5 labeled duplicates (Portuguese and English versions of one article, and one article registered under two DOIs).

Hard cases (D37): every sampled pair that matches a hard-case rule, whichever design drew it, unweighted, scored against the final merge.

| Case | Pairs labeled | Duplicates | False merges | Duplicates missed |
|---|---|---|---|---|
| Preprint and published version | 20 | 20 | 0 | 0 |
| Same first author and year | 38 | 0 | 0 | 0 |
| Erratum or comment and its article | 6 | 0 | 0 | 0 |

The corpus has 0 conference-abstract and journal-paper pairs, so that case is untested.

Clusters: 8,332 records form 4,503 clusters, removing 3,829 records as duplicates. Cluster sizes: 684 of size 1, 3,809 of size 2, 10 of size 3.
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

### L2: Screening cascade

`uncertain` LLM decisions count as include (D10). Per-review confusion matrices are in
`results/stage_a_train.json`, `results/screening_dev.json`, and `results/screening_test.json`.

Stage A on train reviews (chooses the threshold):

<!-- results:stage_a_train -->
Stage A is a logistic regression on 8 rank features from the frozen retrieval (D45), trained on the 91 train reviews (135,951 records, 3,802 included) with no LLM. Its threshold, 0.2666, is the highest score at which out-of-fold macro recall reaches 0.95 (5 folds grouped by review, seed 20261202). Records below it are auto-excluded; the rest go to the LLM.

| Scores | Reviews | Macro recall | Pooled recall | Worst review | Reviews below 0.95 | Auto-excluded (macro) | Auto-excluded (pooled) |
|---|---|---|---|---|---|---|---|
| Out of fold, train (threshold chosen here) | 91 | 0.950 | 0.914 | Monschau_2025 (0.569) | 25 | 0.404 | 0.516 |
| Out of fold, dev reviews only | 8 | 0.926 | 0.893 | Monschau_2025 (0.569) | 3 | 0.422 | 0.531 |
| In sample, final model refit on all train | 91 | 0.958 | 0.939 | Monschau_2025 (0.569) | 25 | 0.403 | 0.513 |

Trade-off on out-of-fold scores (the threshold for each target recall):

| Target macro recall | Threshold | Macro recall | Worst review | Reviews below 0.95 | Auto-excluded (macro) |
|---|---|---|---|---|---|
| 0.9 | 0.4227 | 0.900 | Monschau_2025 (0.353) | 42 | 0.541 |
| 0.925 | 0.3521 | 0.925 | Monschau_2025 (0.451) | 35 | 0.482 |
| 0.95 **(frozen)** | 0.2666 | 0.950 | Monschau_2025 (0.569) | 25 | 0.404 |
| 0.97 | 0.1910 | 0.971 | Monschau_2025 (0.726) | 17 | 0.321 |
| 0.98 | 0.1515 | 0.980 | Giesen_2021 (0.727) | 12 | 0.270 |
| 0.99 | 0.1025 | 0.990 | Monschau_2025 (0.824) | 5 | 0.193 |
| 1.0 | 0.0169 | 1.000 | Adamo_2021 (1.000) | 0 | 0.005 |

The target is a macro average, not a per-review floor, so single reviews fall well below it. Used as a ranking, the out-of-fold stage-A score has macro WSS@95 0.531, close to the frozen hybrid's in the train retrieval table: the model mainly buys a threshold that transfers across pool sizes. Recall is within the pool (train recall ceiling 0.414, D17).
<!-- /results:stage_a_train -->

LLM screener on dev reviews (chooses the prompt):

<!-- results:screening_dev -->
Every screener candidate tried on the 8 dev reviews, in the order tried, with `gpt-5-nano` at reasoning effort `minimal` (D44). A candidate is a strategy at a prompt version. Dev sample: 2,944 records, every included record plus random excluded ones up to 400 per review (D46), so precision is shown population-weighted. Macro over reviews; recall is within the pool.

| Candidate | Prompt | Recall | Worst review | Workload saved | Uncertain | Failed calls | Precision (weighted) | Precision vs TA label (weighted) |
|---|---|---|---|---|---|---|---|---|
| `zero_shot@2` | `screen_zero_shot/v2` | 0.745 | Sanchez-Acedo_2023 (0.400) | 0.575 | 0.331 | 0 | 0.050 | 0.126 |
| `few_shot@2` | `screen_few_shot/v2` | 0.611 | Monschau_2025 (0.176) | 0.625 | 0.307 | 1 | 0.043 | 0.123 |
| `criteria@2` (met the floor) | `screen_criteria/v2` | 0.932 | Sanchez-Acedo_2023 (0.850) | 0.099 | 0.892 | 0 | 0.024 | 0.087 |
| `criteria@3` | `screen_criteria/v3` | 0.673 | Xu_2022 (0.333) | 0.524 | 0.242 | 2 | 0.038 | 0.131 |
| `zero_shot@3` | `screen_zero_shot/v3` | 0.698 | Monschau_2025 (0.392) | 0.675 | 0.164 | 1 | 0.064 | 0.151 |
| `criteria@4` **(frozen)** | `screen_criteria/v4` | 0.914 | Xu_2022 (0.762) | 0.196 | 0.763 | 83 | 0.026 | 0.096 |

Selection rule. D51: among candidates with macro recall >= 0.9 on dev, the lowest macro share of records passed to a human (kept_share); if none reaches the floor, the highest macro recall, reported as an LLM step that adds little. Workload saved = 1 − kept_share. Recall ceiling for the dev reviews: 0.428 (D17). The first three candidates were compared under an earlier rule (D46: highest recall, near-ties to precision), which chose `criteria@2`; it passed almost every record to a human, so I replaced the rule before trying the last three (D51).
<!-- /results:screening_dev -->

Test reviews (one `--final` run with the frozen cascade):

<!-- results:screening_test -->
Frozen configuration from `configs/frozen/cascade.yaml` at commit `7a6b312`, run once with `--final`. Screener: `gpt-5-nano`, `screen_criteria/v4` (criteria); stage A threshold 0.2666. Macro over reviews; recall is within the pool.

| Method | Recall | Worst review | Precision | Precision (TA label) | Specificity | Workload saved | LLM calls | $ per 1K abstracts | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Stage A only | 0.971 | 0.857 | 0.058 | 0.190 | 0.412 | 0.399 | 0 | 0 | n/a |
| LLM only | 0.766 | 0.333 | 0.046 | 0.152 | 0.336 | 0.332 | 33,000 | 0.1433 | 1,536 / 2,494 |
| Cascade | 0.748 | 0.333 | 0.066 | 0.205 | 0.594 | 0.581 | 15,993 | 0.0706 | 1,538 / 2,525 |

Recall ceiling for these reviews: 0.400 (D17). Workload saved = share of records not passed to a human. LLM failures (no label; counted as passed to a human, D47): 2,187 of the 33,000 LLM-only calls (6.63%), 2,171 at the API, 16 on parsing; 2,062 of them in one review (Walker_2018, 11,735 records). 684 of them fall among the 15,993 records the cascade sends to the LLM. Precision (TA label) is against title/abstract labels, where a review has them (D9).
<!-- /results:screening_test -->

### Cost and compute

<!-- results:spend -->
LLM spend, from the per-call trace. A cache hit costs $0, so rerunning an eval replays earlier replies for free (D42).

| Run | Model | Calls | Cache hits | Cost (USD) | Cost by prompt version |
|---|---|---|---|---|---|
| `criteria_parse:train` | `gpt-5-nano` | 273 | 0 | 0.0502 | `criteria_parse/v1` 0.0168, `criteria_parse/v2` 0.0155, `criteria_parse/v3` 0.0179 |
| `criteria_parse:dev` | `gpt-5-mini` | 8 | 0 | 0.0160 | `criteria_parse/v3` 0.0160 |
| `criteria_parse:train` | `gpt-5-mini` | 182 | 8 | 0.3626 | `criteria_parse/v3` 0.3626 |
| `screen:dev` | `gpt-5-nano` | 61,548 | 43,318 | 2.7190 | `screen_zero_shot/v1` 0.0480, `screen_zero_shot/v2` 0.4106, `screen_few_shot/v2` 0.6130, `screen_criteria/v2` 0.3771, `screen_criteria/v3` 0.4575, `screen_zero_shot/v3` 0.4134, `screen_criteria/v4` 0.3994 |
| `criteria_parse:test` | `gpt-5-mini` | 92 | 69 | 0.0532 | `criteria_parse/v3` 0.0532 |
| `screen:test:criteria` | `gpt-5-nano` | 59,276 | 17,554 | 5.7998 | `screen_criteria/v2` 1.0716, `screen_criteria/v4` 4.7282 |
| **Total** | | 121,379 | 60,949 | **9.0008** | |

Phase 1 budget $25.00 (D12): $9.0008 spent, $15.9992 left. `screen:test:criteria` includes the stopped first start of the sealed run under an earlier screener (D50). Not covered: the live smoke tests, which trace to memory.

API errors logged, by kind (attempts, not records: a call that failed at the API cached nothing, so each restart of a run sent it again):

- `screen:dev`: 182 refused: flagged under usage policy, 8 refused: request blocked
- `screen:test:criteria`: 2,094 refused: flagged under usage policy, 371 refused: request blocked

Local model compute (embedding and reranking on one machine, $0):

| Split | Job | Model | Device | Items | Hours | Items per second |
|---|---|---|---|---|---|---|
| train | embed | `BAAI/bge-small-en-v1.5` | mps | 131,923 | 0.62 | 58.9 |
| train | embed | `ncbi/MedCPT` | mps | 131,923 | 2.20 | 16.6 |
| train | rerank | `BAAI/bge-reranker-base` | mps | 69,811 | 1.36 | 14.3 |
| test | embed | `BAAI/bge-small-en-v1.5` | mps | 31,343 | 0.16 | 54.0 |
| test | embed | `ncbi/MedCPT` | mps | 31,343 | 0.51 | 17.2 |
| test | rerank | `BAAI/bge-reranker-base` | mps | 4,340 | 0.08 | 15.1 |

Hardware: Apple M4, 16 GB RAM, torch 2.15.0. Total logged model time: 4.93 hours.
<!-- /results:spend -->

### Metric definitions

- **recall@k**: share of a review's included records that appear in the top k of the ranking.
- **WSS@95** (work saved over sampling): Cohen et al. (2006, doi:10.1197/jamia.M1929) define
  `WSS = (TN + FN) / N − (1 − R)` for a classifier and fix recall at 0.95, giving
  `WSS@95% = (TN + FN) / N − 0.05`. For a ranking I cut the list at `n_read`, the rank at which
  `ceil(0.95 × includes)` included records have been found, so `TN + FN = N − n_read` and
  `WSS@95 = (N − n_read) / N − 0.05`. With few includes the ceiling decides: a review with 5
  includes needs all 5. Cohen et al. reach exactly 0.95 recall by interpolating between classifier
  settings; a ranking cutoff can land above 0.95, and I still subtract 0.05.
- **nDCG@k**: binary relevance, `1 / log2(rank + 1)` discount, normalized by the ideal ranking.
- **Workload saved**: share of records the system excludes, which a human never reads.

Implementations and hand-computed tests: [src/evidence/metrics.py](src/evidence/metrics.py),
[tests/test_metrics.py](tests/test_metrics.py).

## Limitations

What these results do not show, with the source of each point.

- **Recall is within the open-access pool.** Only 41.2% of the experts' included studies are in the
  pool I score (the SYNERGY+ export keeps open-access works with an abstract), so every recall
  figure above is recall of the studies an abstract screener could see, not of the published
  review. For the test reviews the ceiling is 0.400. Source: `results/synergy_profile.json`
  (`totals.all.recall_ceiling`), `results/screening_test.json` (`recall_ceiling.all`), D17.
- **On test, the LLM step lowered recall.** The cascade reached macro recall 0.748 against 0.971
  for stage A alone. It saved more reading (0.581 against 0.399), but the extra records it
  excluded took included studies with them.
  The frozen screener's dev recall (0.914 on 8 dev reviews) did not predict its test recall
  (0.766 as LLM only on 23 reviews). On these results stage A alone is the recall-safe system.
  Source: `results/screening_test.json` (`systems.*.macro`), `results/screening_dev.json`
  (`strategies["criteria@4"].macro.recall`).
- **One cheap model, no comparison model.** Every screening number comes from `gpt-5-nano` at
  reasoning effort `minimal`. I skipped the planned comparison run on budget grounds, so these
  results say nothing about whether a stronger model closes the dev-to-test gap (D52). The model
  the plan named, `gemini-2.5-flash-lite`, was closed to new API keys (D44).
- **OpenAI refused many test calls.** 2,171 test calls failed at the API, and 2,062 of the test
  failures are in one review (Walker_2018). Every API error the screening runs logged was a
  refusal: a prompt flagged under OpenAI's usage policy, or "Request blocked" with no reason given.
  Following D47, a record with no reply counts as passed to a human, which lifts both recall and
  the share passed on for the LLM rows. Source: `results/screening_test.json` (`llm_failures`,
  `systems.llm_only.per_review`), `results/spend.json` (`llm.api_errors_by_run`), D47, D51.
- **Memorization.** The model may have seen the published reviews or their included studies in
  training. I did not test for it ([spec §9](docs/SPEC.md)).
- **Retrieval: the frozen hybrid was not the best on test.** On the one test run, bge-small alone
  beat the frozen hybrid on WSS@95 (0.486 against 0.464) and nDCG@100 (0.399 against 0.372); the
  hybrid was higher on recall@100. The cross-encoder reranker lowered WSS@95 and nDCG@100 on both
  train and test. I kept the configuration chosen on train rather than switch after seeing test.
  Source: `results/retrieval_test.json` (`methods.*.macro`), `results/retrieval_train.json`, D28.
- **Dedup is measured weakly where it matters.** The silver-set numbers are in-sample (thresholds
  and the DOI veto were chosen there) and its positives are easy. On the out-of-sample labeled
  pairs, which Claude labeled and I checked 50 of, the final merge's recall interval reaches down
  to 0.446. The conference-abstract versus paper case is untested because the 2025 corpus has
  none. Source: `results/dedup.json` (`silver`, `hand_labels.estimates`,
  `hand_labels.hard_case_pool_sizes`), D35, D38, D39, D40.
- **Small samples, no intervals.** 23 test and 8 dev reviews, macro averages, and no confidence
  intervals for retrieval or screening. A macro average hides weak reviews (see the worst-review
  columns). Dev precision comes from a sample of at most 400 records per review, weighted back to
  the pool. Source: `data/splits.yaml`, `results/screening_dev.json` (`sample`), D46.
- **The sealed screening run was started four times before it wrote results.** The first start
  used an earlier frozen screener and was stopped before any test metric existed; the run with the
  final configuration was interrupted twice and resumed from the response cache. Test metrics were
  computed once, at the end. Source: D50.
- **Criteria were parsed by an LLM.** `gpt-5-mini` split each review's eligibility criteria into
  items. I spot-checked the 8 dev reviews by hand and made one hand edit; the test reviews'
  criteria were used as parsed, with no hand edits. Source: `data/criteria/*.yaml`, D48, D50.
- **Labels are final inclusion decisions.** Recall uses the experts' final (full-text) decision.
  Precision against the title/abstract decision is shown where a review has it (D9).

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
