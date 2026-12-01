# WP2: Retrieval (L1) on SYNERGY+

You are the implementing session for **WP2**. Read `CLAUDE.md`, `docs/phase1-plan.md`, `decisions.md` (D6, D7), and
`docs/verification.md` §2, §7. WP0 and WP1 are done: reviews, records, and splits are in Postgres and `data/splits.yaml`.
Build only WP2.

## Task
For each review, rank that review's own record pool given only the review's question (paper title) and criteria.
Measure how early the expert-included records appear.

## Build
1. `retrieval/queries.py`: query variants `title`, `title+criteria`. Variant choice is made on **train** only.
2. `retrieval/bm25.py` with `rank_bm25` (D6). Document the tokenizer (lowercase, stopwords, keep or drop numbers).
3. `retrieval/dense.py`: `BAAI/bge-small-en-v1.5` and the asymmetric `ncbi/MedCPT-Query-Encoder` /
   `ncbi/MedCPT-Article-Encoder` pair (read the model card for input format and license terms first). Embeddings go
   into pgvector via a migration, keyed by (model_id, openalex_id). Embedding is idempotent and resumable. Use MPS
   when available, and log throughput. Exact cosine within a pool (D7).
4. `retrieval/fusion.py`: RRF with k=60 (cite Cormack et al. 2009). `retrieval/rerank.py`: `BAAI/bge-reranker-base`
   over the top 200 of the hybrid list, keeping the rest of the order below it. Rerank depth is a parameter, so
   record it.
5. `eval/retrieval.py --split train|test [--final]`: for BM25, each dense model, hybrid, and hybrid+rerank, report
   recall@50/100/500, WSS@95, and nDCG@100 per review, macro-averaged, and per domain (SYNERGY+ mixes medical and
   non-medical reviews; expect MedCPT to differ by domain). Write `results/retrieval_{split}.json`. Choose the query
   variant and best configuration on train, write `configs/frozen/retrieval.yaml`, commit it,
   and only then run `--split test --final`.
6. Tests: metric wiring on a 10-record fake pool; RRF on a hand example; `--final` refuses to run without the frozen config.

## Done when
- Train and test tables exist, generated from the JSON, with test numbers clearly separated from train.
- Runtime and hardware are noted for embedding and reranking (needed later for cost comparisons).
- Worked examples for Dhanush on a real train review: (a) BM25 score of one record for a two-word query, term by
  term; (b) RRF combining one record's BM25 rank and dense rank; (c) WSS@95 read off that review's actual ranking.

## Don't
- Tune anything on test, or rerun `--final` after changing the frozen config without logging why in `decisions.md`.
- Add specter2 unless WP2 is otherwise done (it needs the `adapters` package; see verification §2).

Finish with the hand-back note described in CLAUDE.md.
