"""Worked examples of BM25, RRF, and WSS@95 on one real train review.

    uv run python -m eval.retrieval_examples

Writes results/retrieval_examples.json. Train data only. Uses the frozen configuration
(configs/frozen/retrieval.yaml, chosen on train) for the RRF and WSS examples.

Review choice (fixed rule, not picked by eye): among train reviews in Health Sciences with at
least 10 included records in the pool, the one with the smallest pool, so the example is easy to
follow and the 95% target is not "all of them".
The BM25 example uses a two-word query chosen by the rule in `bm25_example`, an illustration
rather than a variant used in the eval (BM25 there uses the frozen query variant).
"""

import json
import math
import sys

import numpy as np

from evidence import metrics
from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.retrieval import fusion
from evidence.retrieval.bm25 import PoolBM25, tokenize
from evidence.retrieval.pipeline import Models, frozen_specs, load_config, score_pool
from evidence.retrieval.queries import build_query, record_text
from evidence.splits import load_pool, load_reviews

OUT = PROJECT_ROOT / "results" / "retrieval_examples.json"


def pick_review(reviews):
    candidates = []
    for r in reviews:
        if r.domain != "Health Sciences":
            continue
        pool = load_pool(r.key)
        n_inc = sum(p.label_included for p in pool)
        if n_inc >= 10:
            candidates.append((len(pool), r.key, r, pool))
    _, _, review, pool = min(candidates, key=lambda c: (c[0], c[1]))
    return review, pool


def bm25_example(review, pool) -> dict:
    texts = [record_text(p.record) for p in pool]
    index = PoolBM25(texts)
    ix = index.index
    # Two-word query: the pair of research-question tokens with the highest summed pool IDF such
    # that some included record contains both (so both terms contribute). That record is the
    # example; if several qualify, the highest-scoring one.
    labels = np.array([p.label_included for p in pool])
    inc = np.flatnonzero(labels)
    q_tokens = [t for t in dict.fromkeys(tokenize(review.research_question)) if not t.isdigit()]
    pairs = [
        (a, b)
        for i, a in enumerate(q_tokens)
        for b in q_tokens[i + 1 :]
        if any(a in ix.doc_freqs[d] and b in ix.doc_freqs[d] for d in inc)
    ]
    a, b = max(pairs, key=lambda p: (ix.idf[p[0]] + ix.idf[p[1]], p))
    query = f"{a} {b}"
    scores = index.scores(query)
    both = [d for d in inc if a in ix.doc_freqs[d] and b in ix.doc_freqs[d]]
    doc = int(max(both, key=lambda d: (scores[d], -d)))
    terms = index.explain(query, doc)
    return {
        "query": query,
        "query_rule": "research-question token pair with the highest summed pool IDF"
        " that an included record contains",
        "N": ix.corpus_size,
        "avgdl": round(ix.avgdl, 3),
        "k1": ix.k1,
        "b": ix.b,
        "record": {
            "openalex_id": pool[doc].record.openalex_id,
            "title": pool[doc].record.title,
            "included": True,
            "doc_len_tokens": ix.doc_len[doc],
        },
        "terms": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in terms
        ],
        "score": round(float(scores[doc]), 4),
        "score_check": round(sum(t["contribution"] for t in terms), 4),
        "rank_in_pool": int(fusion.ranks(scores)[doc]),
    }


def main() -> int:
    cfg = load_config()
    reviews = load_reviews("train")
    review, pool = pick_review(reviews)
    records = [p.record for p in pool]
    labels = np.array([p.label_included for p in pool])

    bm25 = bm25_example(review, pool)

    with connect() as conn:
        models = Models(conn, label="train")
        scores = score_pool(review, records, models, cfg)

    # RRF for one record: the included record whose component ranks disagree the most.
    comps = cfg.hybrid.components
    ranks = {c: fusion.ranks(scores[c]) for c in comps}
    hybrid_rank = fusion.ranks(scores["hybrid"])
    inc = np.flatnonzero(labels)
    spread = [max(ranks[c][i] for c in comps) - min(ranks[c][i] for c in comps) for i in inc]
    i = int(inc[int(np.argmax(spread))])
    rrf = {
        "rule": "the included record whose component ranks disagree the most",
        "k": cfg.hybrid.rrf_k,
        "record": {"openalex_id": records[i].openalex_id, "title": records[i].title},
        "components": {
            c: {
                "spec": list(frozen_specs(cfg)[c]),
                "rank": float(ranks[c][i]),
                "term": round(1 / (cfg.hybrid.rrf_k + ranks[c][i]), 6),
            }
            for c in comps
        },
        "rrf_score": round(float(scores["hybrid"][i]), 6),
        "hybrid_rank": float(hybrid_rank[i]),
        "pool_size": len(pool),
    }

    final = scores[cfg.final]
    order = np.lexsort((labels, -final))  # rank_by_score's order: score desc, excludes first
    ranked = labels[order]
    include_ranks = (np.flatnonzero(ranked) + 1).tolist()
    n_inc = int(labels.sum())
    target = math.ceil(0.95 * n_inc)
    reads = metrics.reads_to_recall(ranked, 0.95)
    wss = {
        "method": cfg.final,
        "N": len(pool),
        "n_included": n_inc,
        "target_includes": target,
        "include_ranks": include_ranks,
        "reads_to_95": reads,
        "wss@95": round(metrics.wss_at_recall(ranked, 0.95), 4),
        "formula": f"({len(pool)} - {reads}) / {len(pool)} - 0.05",
    }

    out = {
        "generated_by": "eval/retrieval_examples.py",
        "review": {
            "key": review.key,
            "domain": review.domain,
            "title": review.title,
            "research_question": review.research_question,
            "frozen_query": build_query(review, cfg.bm25.variant)[:300],
        },
        "bm25": bm25,
        "rrf": rrf,
        "wss": wss,
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
