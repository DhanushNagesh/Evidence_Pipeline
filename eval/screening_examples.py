"""Worked example: one real dev record through the whole cascade, from cached replies only.

    uv run python -m eval.screening_examples

Picks, in one dev review, the included record with the lowest stage-A score that still clears the
threshold (the case the cascade nearly auto-excluded), and shows each step: its feature values,
the stage-A score against the frozen threshold, the frozen strategy's prompt inputs, the model's
JSON reply as cached, and the decision. Makes no LLM call: it raises if the reply is not cached.
Dev reviews are part of stage A's training data, so this score is in-sample; the out-of-fold
numbers are in results/stage_a_train.json.
"""

import json
from datetime import date

import numpy as np

from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.llm.cache import PostgresCache
from evidence.retrieval.pipeline import Models, load_config
from evidence.screening import criteria as cr
from evidence.screening.cascade_config import load_frozen
from evidence.screening.features import FEATURES, feature_matrix, review_scores
from evidence.screening.llm import decide_from_verdicts, request
from evidence.screening.runner import make_provider
from evidence.splits import load_pool, load_reviews

REVIEW = "van_Hoorn_2020"
OUT = PROJECT_ROOT / "results" / "screening_examples.json"


def main() -> int:
    frozen = load_frozen()
    sc = frozen.screener
    review = next(r for r in load_reviews("dev") if r.key == REVIEW)
    pool = load_pool(REVIEW)
    crit = cr.load(REVIEW)
    cfg = load_config()
    with connect(autocommit=True) as conn:
        X = feature_matrix(
            review_scores(review, [p.record for p in pool], Models(conn, "examples"), cfg),
            frozen.stage_a.rerank_depth,
        )
        score = frozen.stage_a.model.score(X)
        t = frozen.stage_a.threshold
        inc = [i for i, p in enumerate(pool) if p.label_included and score[i] >= t]
        i = min(inc, key=lambda j: score[j])
        lr = pool[i]
        provider = make_provider(
            conn, "examples", model=sc.model, reasoning_effort=sc.reasoning_effort, remaining=0.0
        )
        if sc.strategy == "few_shot":
            raise NotImplementedError("few-shot examples are not rebuilt here")
        name, version, variables, schema = request(
            provider, sc.strategy, review, crit, lr.record, version=sc.prompt_version
        )
        key = provider.request_key(name, version, variables, schema)[0]
        entry = PostgresCache(conn).get(key)
        if entry is None:
            raise LookupError("reply not cached; run eval/screening.py --split dev first")
    reply = json.loads(entry.response_text)
    decidable = crit.decidable()
    decision = (
        decide_from_verdicts(decidable, reply["criteria"])
        if sc.strategy == "criteria"
        else reply["decision"]
    )
    z = (X[i] - np.asarray(frozen.stage_a.model.mean)) / np.asarray(frozen.stage_a.model.scale)
    contrib = z * np.asarray(frozen.stage_a.model.coef)
    out = {
        "generated_by": "eval/screening_examples.py",
        "date": date.today().isoformat(),
        "review": REVIEW,
        "rule": "the included record with the lowest stage-A score at or above the threshold",
        "record": {"openalex_id": lr.record.openalex_id, "title": lr.record.title},
        "labels": {
            "label_included": lr.label_included,
            "label_abstract_included": lr.label_abstract_included,
        },
        "stage_a": {
            "features": {f: round(float(v), 4) for f, v in zip(FEATURES, X[i], strict=True)},
            "logit_contributions": {
                f: round(float(c), 4) for f, c in zip(FEATURES, contrib, strict=True)
            },
            "intercept": round(frozen.stage_a.model.intercept, 4),
            "score": round(float(score[i]), 4),
            "threshold": round(t, 4),
            "kept": bool(score[i] >= t),
            "rank_in_pool_by_score": int((score > score[i]).sum()) + 1,
            "pool_size": len(pool),
            "pool_auto_excluded": int((score < t).sum()),
            "note": "in-sample: dev reviews are in stage A's training data",
        },
        "llm": {
            "model": sc.model,
            "strategy": sc.strategy,
            "prompt": f"{name}/v{version}",
            "criteria_shown": variables["criteria"],
            "reply_json": reply,
            "tokens": {
                "input": entry.input_tokens,
                "output": entry.output_tokens,
                "thinking": entry.thinking_tokens,
            },
            "cost_usd": entry.cost_usd,
            "latency_ms": round(entry.latency_ms, 1),
        },
        "decision": decision,
        "counts_as": "include (sent to full text)" if decision != "exclude" else "exclude",
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
