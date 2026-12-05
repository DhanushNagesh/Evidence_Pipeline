"""Screening eval: LLM prompt strategies on dev, then the frozen cascade on test.

    uv run python -m eval.screening --split dev                          # estimate only
    uv run python -m eval.screening --split dev --confirm-spend          # run every candidate
    uv run python -m eval.screening --split dev --confirm-spend --freeze # + write screener block
    uv run python -m eval.screening --split test --final                 # estimate only
    uv run python -m eval.screening --split test --final --confirm-spend # the one test run

Dev (D46): per dev review, every included record plus seeded random excluded records up to 400,
each screened by every candidate (a strategy at a prompt version, DEV_CANDIDATES). Selection (D51,
replacing D46's rule): among candidates with macro recall >= 0.90, the lowest share of records
passed to a human; if none reaches 0.90, the highest recall, reported as an LLM step that adds
little. Few-shot examples come from train reviews that are not dev reviews.

Test (--final): refuses unless configs/frozen/cascade.yaml is committed and unmodified. Parses the
test reviews' criteria with the frozen criteria prompt, scores every test record with stage A,
screens every test record with the frozen strategy (LLM alone), and derives the cascade from those
same replies: stage A auto-excludes below its threshold, the LLM decides the rest. The cascade's
cost is the cost of the calls it would have made, read from the cache rows.

Prediction: include = "include" or "uncertain" (D10). A record whose call failed (parse error,
validation error, API error) gets no label; it is counted as failed and, for recall, as sent to a
human (D47). Recall is within the pool (D17), next to the recall ceiling.
"""

import argparse
import faulthandler
import json
import logging
import os
import random
import signal
import time
from collections import Counter
from datetime import date
from typing import Any

import numpy as np

from eval.retrieval import frozen_commit, recall_ceiling
from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.llm.base import LLMCallError, StructuredOutputError
from evidence.llm.budget import preflight
from evidence.llm.cache import PostgresCache
from evidence.retrieval.pipeline import Models, load_config
from evidence.screening import criteria as cr
from evidence.screening.cascade_config import (
    CASCADE_PATH,
    ScreenerConfig,
    load_cascade,
    load_frozen,
    write_cascade,
)
from evidence.screening.features import feature_matrix, review_scores
from evidence.screening.llm import (
    PROMPTS,
    FewShotExample,
    parse_candidate,
    request,
    screen,
)
from evidence.screening.runner import (
    WORKHORSE,
    StalledRunError,
    open_provider,
    run_many,
    spend_gate,
)
from evidence.splits import load_pool, load_reviews, load_splits, review_keys

log = logging.getLogger("eval.screening")
RESULTS = PROJECT_ROOT / "results"

SEED = 20261202
DEV_SAMPLE_MAX = 400
FEW_SHOT_INCLUDES = 2
FEW_SHOT_EXCLUDES = 2
FEW_SHOT_ABSTRACT_CHARS = 1200
RECALL_FLOOR = 0.90
SELECTION_RULE = (
    f"D51: among candidates with macro recall >= {RECALL_FLOOR} on dev, the lowest macro share of "
    "records passed to a human (kept_share); if none reaches the floor, the highest macro recall, "
    "reported as an LLM step that adds little"
)
WORKERS = 16
# Expected billed output tokens per call (visible + reasoning), for the pre-run estimate only.
# Dev measures the real figure; the test estimate uses dev's measured mean instead.
DEV_OUTPUT_TOKENS_GUESS = 350


# ---------- sampling and examples


def dev_sample(pool, rng: random.Random) -> tuple[list, float]:
    """All included records plus random excluded ones up to DEV_SAMPLE_MAX, in pool order.

    Returns (sample, exclude weight): each sampled excluded record stands for `weight` excluded
    records of the full pool, used for population-weighted precision.
    """
    inc = [p for p in pool if p.label_included]
    exc = [p for p in pool if not p.label_included]
    k = max(0, min(len(exc), DEV_SAMPLE_MAX - len(inc)))
    chosen = set(id(p) for p in rng.sample(exc, k))
    sample = [p for p in pool if p.label_included or id(p) in chosen]
    return sample, (len(exc) / k if k else 1.0)


def few_shot_examples(seed: int = SEED) -> list[FewShotExample]:
    """Includes and title/abstract excludes from train reviews outside dev, one per review."""
    sp = load_splits()
    candidates = sorted(set(sp.train) - set(sp.dev))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    reviews = {r.key: r for r in load_reviews("train")}
    out: list[FewShotExample] = []
    want = {"include": FEW_SHOT_INCLUDES, "exclude": FEW_SHOT_EXCLUDES}
    for key in candidates:
        if not any(want.values()):
            break
        pool = load_pool(key)
        if not any(p.label_abstract_included is not None for p in pool):
            continue
        kind = "include" if want["include"] >= want["exclude"] else "exclude"
        if kind == "include":
            options = [p for p in pool if p.label_included and p.record.abstract]
        else:
            options = [p for p in pool if p.label_abstract_included is False and p.record.abstract]
        if not options:
            continue
        p = rng.choice(options)
        abstract = p.record.abstract.strip()
        if len(abstract) > FEW_SHOT_ABSTRACT_CHARS:
            abstract = abstract[:FEW_SHOT_ABSTRACT_CHARS] + " [abstract cut]"
        out.append(
            FewShotExample(
                review_key=key,
                research_question=reviews[key].research_question.strip(),
                record_title=p.record.title.strip(),
                record_abstract=abstract,
                expert_decision=kind,
            )
        )
        want[kind] -= 1
    if any(want.values()):
        raise RuntimeError(f"not enough few-shot candidates: still need {want}")
    return out


# ---------- metrics


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def outcome_rows(items: list[dict]) -> dict[str, Any]:
    """Metrics for one review's records. Each item: label, label_abstract, weight, pred, failed.

    pred is True (include/uncertain), False (exclude), or None (failed: no label). For the
    confusion matrix and recall a failed record counts as sent to a human, i.e. kept (D47).
    """
    y = np.array([i["label"] for i in items], dtype=bool)
    failed = np.array([i["pred"] is None for i in items], dtype=bool)
    kept = np.array([True if i["pred"] is None else i["pred"] for i in items], dtype=bool)
    w = np.array([i.get("weight", 1.0) for i in items], dtype=float)
    tp = int((y & kept).sum())
    fp = int((~y & kept).sum())
    fn = int((y & ~kept).sum())
    tn = int((~y & ~kept).sum())
    row = {
        "n": len(items),
        "included": int(y.sum()),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "recall": _ratio(tp, tp + fn),
        "precision": _ratio(tp, tp + fp),
        "specificity": _ratio(tn, tn + fp),
        "kept_share": round(float(kept.mean()), 4),
        "failed": int(failed.sum()),
        "uncertain": sum(1 for i in items if i.get("decision") == "uncertain"),
    }
    row["uncertain_rate"] = round(row["uncertain"] / len(items), 4)
    if any(w != 1.0):
        wtp = float((w * (y & kept)).sum())
        wfp = float((w * (~y & kept)).sum())
        row["precision_population_weighted"] = _ratio(wtp, wtp + wfp)
    ta = [i["label_abstract"] for i in items]
    if all(t is not None for t in ta):
        t = np.array(ta, dtype=bool)
        ttp = int((t & kept).sum())
        tfp = int((~t & kept).sum())
        ttn = int((~t & ~kept).sum())
        row["vs_abstract_label"] = {
            "confusion": {"tp": ttp, "fp": tfp, "fn": int((t & ~kept).sum()), "tn": ttn},
            "precision": _ratio(ttp, ttp + tfp),
            "specificity": _ratio(ttn, ttn + tfp),
        }
        if any(w != 1.0):
            wtp = float((w * (t & kept)).sum())
            wfp = float((w * (~t & kept)).sum())
            row["vs_abstract_label"]["precision_population_weighted"] = _ratio(wtp, wtp + wfp)
    return row


def macro(rows: dict[str, dict]) -> dict:
    def mean(get) -> float | None:
        vals = [v for v in (get(r) for r in rows.values()) if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    out = {
        "recall": mean(lambda r: r["recall"]),
        "precision": mean(lambda r: r["precision"]),
        "specificity": mean(lambda r: r["specificity"]),
        "kept_share": mean(lambda r: r["kept_share"]),
        "uncertain_rate": mean(lambda r: r["uncertain_rate"]),
        "failure_rate": mean(lambda r: r["failed"] / r["n"]),
        "worst_recall": min(
            ({"key": k, "recall": r["recall"]} for k, r in rows.items()),
            key=lambda x: x["recall"],
        ),
    }
    if any("precision_population_weighted" in r for r in rows.values()):
        out["precision_population_weighted"] = mean(
            lambda r: r.get("precision_population_weighted")
        )
    if any("vs_abstract_label" in r for r in rows.values()):
        out["precision_vs_abstract_label"] = mean(
            lambda r: r.get("vs_abstract_label", {}).get("precision")
        )
        out["specificity_vs_abstract_label"] = mean(
            lambda r: r.get("vs_abstract_label", {}).get("specificity")
        )
        if any(
            "precision_population_weighted" in r.get("vs_abstract_label", {}) for r in rows.values()
        ):
            out["precision_vs_abstract_label_population_weighted"] = mean(
                lambda r: r.get("vs_abstract_label", {}).get("precision_population_weighted")
            )
    total = {k: sum(r["confusion"][k] for r in rows.values()) for k in ("tp", "fp", "fn", "tn")}
    out["pooled_confusion"] = total
    out["failed_total"] = sum(r["failed"] for r in rows.values())
    return out


def usage(conn, keys: list[str]) -> dict:
    """Tokens, $, and latency of the calls behind these cache keys, from the cache rows (the
    original call, whichever run made it)."""
    if not keys:
        return {"llm_calls": 0, "cost_usd": 0.0}
    entries = PostgresCache(conn).get_many(list(set(keys)))
    rows = [entries[k] for k in keys if k in entries]
    lat = np.array([e.latency_ms for e in rows])
    return {
        "llm_calls": len(keys),
        "calls_with_reply": len(rows),
        "input_tokens": int(sum(e.input_tokens for e in rows)),
        "output_tokens": int(sum(e.output_tokens for e in rows)),
        "thinking_tokens": int(sum(e.thinking_tokens for e in rows)),
        "mean_input_tokens": round(float(np.mean([e.input_tokens for e in rows])), 1),
        "mean_billed_output_tokens": round(
            float(np.mean([e.output_tokens + e.thinking_tokens for e in rows])), 1
        ),
        "cost_usd": round(float(sum(e.cost_usd for e in rows)), 6),
        "pricing_tiers": dict(Counter(e.pricing_tier for e in rows)),
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
    }


# ---------- running a strategy


def run_strategy(
    provider, strategy, jobs, examples, version: int | None = None
) -> dict[tuple[str, str], dict]:
    """jobs: (review, criteria, labeled record). Returns {(review key, openalex id): outcome}."""

    def one(job):
        review, crit, lr = job
        return screen(provider, strategy, review, crit, lr.record, examples, version)

    out = {}
    for (review, crit, lr), result, err in run_many(one, jobs, workers=WORKERS):
        key = (review.key, lr.record.openalex_id)
        name, v, variables, schema = request(
            provider, strategy, review, crit, lr.record, examples, version
        )
        cache_key = provider.request_key(name, v, variables, schema)[0]
        if err is None:
            res, _trace = result
            out[key] = {
                "decision": res.decision,
                "pred": res.decision != "exclude",
                "cache_key": cache_key,
                "error": None,
            }
        else:
            if not isinstance(err, StructuredOutputError | LLMCallError):
                raise err
            kind = getattr(getattr(err, "trace", None), "error_kind", None)
            out[key] = {
                "decision": None,
                "pred": None,
                "cache_key": cache_key,
                "error": f"{kind}: {str(err)[:300]}",
            }
    return out


def _items(jobs, outcomes, weights) -> dict[str, list[dict]]:
    by_review: dict[str, list[dict]] = {}
    for review, _crit, lr in jobs:
        o = outcomes[(review.key, lr.record.openalex_id)]
        by_review.setdefault(review.key, []).append(
            {
                "label": lr.label_included,
                "label_abstract": lr.label_abstract_included,
                "weight": 1.0 if lr.label_included else weights.get(review.key, 1.0),
                "pred": o["pred"],
                "decision": o["decision"],
            }
        )
    return by_review


# ---------- dev

# Every dev candidate tried, in order (D51). Replies of earlier candidates are cached, so rerunning
# the list costs only the new ones.
DEV_CANDIDATES = [
    "zero_shot@2",
    "few_shot@2",
    "criteria@2",
    "criteria@3",
    "zero_shot@3",
    "criteria@4",
]


def _sv(candidate: str):
    return parse_candidate(candidate)


def select(results: dict[str, dict], floor: float = RECALL_FLOOR) -> dict:
    """D51: among candidates with macro recall >= floor, the lowest macro kept_share (ties: higher
    recall, then name). If none reaches the floor, the highest recall, flagged."""
    ok = [c for c in results if results[c]["macro"]["recall"] >= floor]
    if ok:
        chosen = min(
            ok, key=lambda c: (results[c]["macro"]["kept_share"], -results[c]["macro"]["recall"], c)
        )
        return {"chosen": chosen, "meeting_floor": ok, "floor_met": True}
    chosen = max(results, key=lambda c: (results[c]["macro"]["recall"], c))
    return {
        "chosen": chosen,
        "meeting_floor": [],
        "floor_met": False,
        "note": f"no candidate reached macro recall {floor}; the highest-recall one is frozen, and "
        "the LLM step adds little beyond stage A",
    }


def run_dev(confirm_spend: bool, freeze: bool, candidates: list[str]) -> dict:
    reviews = load_reviews("dev")
    crits = {r.key: cr.load(r.key) for r in reviews}
    rng = random.Random(SEED)
    jobs, weights, sample_sizes = [], {}, {}
    for r in reviews:
        sample, w = dev_sample(load_pool(r.key), rng)
        weights[r.key] = w
        sample_sizes[r.key] = {
            "sampled": len(sample),
            "included": sum(p.label_included for p in sample),
            "exclude_weight": round(w, 4),
        }
        jobs.extend((r, crits[r.key], p) for p in sample)
    examples = few_shot_examples()

    with open_provider("screen:dev") as provider:
        reqs = [
            request(provider, _sv(cand)[0], r, c, lr.record, examples, _sv(cand)[1])
            for cand in candidates
            for r, c, lr in jobs
        ]
        spend_gate(
            provider, reqs, output_tokens=DEV_OUTPUT_TOKENS_GUESS, confirm_spend=confirm_spend
        )
        results = {}
        for s in candidates:
            t0 = time.perf_counter()
            strategy, version = parse_candidate(s)
            outcomes = run_strategy(provider, strategy, jobs, examples, version)
            by_review = _items(jobs, outcomes, weights)
            rows = {k: outcome_rows(v) for k, v in by_review.items()}
            with connect() as conn:
                u = usage(conn, [o["cache_key"] for o in outcomes.values()])
            errors = Counter(o["error"].split(":")[0] for o in outcomes.values() if o["error"])
            results[s] = {
                "prompt": f"{PROMPTS[strategy][0]}/v{version}",
                "macro": macro(rows),
                "per_review": rows,
                "usage": u,
                "failures_by_kind": dict(errors),
                "wall_seconds": round(time.perf_counter() - t0, 1),
            }
            log.info("dev %s macro %s", s, results[s]["macro"])

    selection = select(results)
    chosen = selection["chosen"]
    chosen_strategy, chosen_version = parse_candidate(chosen)
    out = {
        "generated_by": "eval/screening.py --split dev"
        + (" --confirm-spend" if confirm_spend else "")
        + (" --freeze" if freeze else ""),
        "split": "dev",
        "date": date.today().isoformat(),
        "model": WORKHORSE,
        "sample": {
            "rule": f"per dev review, every included record plus seeded random excluded records "
            f"up to {DEV_SAMPLE_MAX} in total (seed {SEED}); each sampled excluded record has "
            "weight (pool excluded / sampled excluded) for population-weighted precision",
            "per_review": sample_sizes,
            "records": len(jobs),
        },
        "few_shot_examples": [e.model_dump(exclude={"record_abstract"}) for e in examples],
        "selection_rule": SELECTION_RULE,
        "chosen_candidate": chosen,
        "selection": selection,
        "recall_ceiling": recall_ceiling(
            [r.key for r in reviews], {r.key: r.domain for r in reviews}
        ),
        "strategies": results,
    }
    if freeze:
        cascade = load_cascade()
        name = PROMPTS[chosen_strategy][0]
        cascade["screener"] = ScreenerConfig(
            chosen_on="dev split, 8 reviews (results/screening_dev.json)",
            selection_rule=out["selection_rule"],
            model=WORKHORSE["model"],
            reasoning_effort=WORKHORSE["reasoning_effort"],
            strategy=chosen_strategy,
            prompt_name=name,
            prompt_version=chosen_version,
            criteria_prompt_version=cr.PROMPT_VERSION,
            criteria_model=cr.CRITERIA_MODEL["model"],
            criteria_reasoning_effort=cr.CRITERIA_MODEL["reasoning_effort"],
            criteria_max_output_tokens=cr.CRITERIA_MODEL["max_output_tokens"],
            few_shot_seed=SEED if chosen_strategy == "few_shot" else None,
        ).model_dump()
        write_cascade(cascade)
    return out


# ---------- test


def run_test(final: bool, confirm_spend: bool) -> dict:
    commit = frozen_commit(CASCADE_PATH)
    frozen = load_frozen()
    sc = frozen.screener
    if sc.criteria_prompt_version != cr.PROMPT_VERSION or PROMPTS[sc.strategy][0] != sc.prompt_name:
        raise RuntimeError("code prompt names or versions differ from the frozen config")
    review_keys("test", final=final)  # the seal check, before anything else is read
    dev_results = json.loads((RESULTS / "screening_dev.json").read_text())
    dev_usage = dev_results["strategies"][f"{sc.strategy}@{sc.prompt_version}"]["usage"]
    t0 = time.perf_counter()
    reviews = load_reviews("test", final=final)
    pools = {r.key: load_pool(r.key, final=final) for r in reviews}
    examples = few_shot_examples(sc.few_shot_seed) if sc.strategy == "few_shot" else []

    settings = {"model": sc.model, "reasoning_effort": sc.reasoning_effort}
    n_records = sum(len(p) for p in pools.values())
    print(f"{len(reviews)} test reviews, {n_records} records")
    crit_settings = {
        "model": sc.criteria_model,
        "reasoning_effort": sc.criteria_reasoning_effort,
        "max_output_tokens": sc.criteria_max_output_tokens,
    }
    with open_provider("criteria_parse:test", **crit_settings) as provider:
        # One estimate for the whole run: the criteria parses plus one call per test record,
        # at dev's measured mean tokens per call for the frozen strategy.
        est_records = provider.prices.estimate(
            sc.model,
            n_records,
            dev_usage["mean_input_tokens"],
            dev_usage["mean_billed_output_tokens"],
            provider.tier,
        )
        # Criteria parses: dev's measured gpt-5-mini mean was about 1.2K input and 850 billed
        # output tokens per review; 1600 and 1500 err high.
        est_crit = provider.prices.estimate(
            sc.criteria_model, len(reviews), 1600, 1500, provider.tier
        )
        print(
            f"{sc.model}: {n_records} screening calls at dev's measured mean "
            f"{dev_usage['mean_input_tokens']} input and {dev_usage['mean_billed_output_tokens']} "
            f"billed output tokens, plus {len(reviews)} criteria parses"
        )
        preflight(est_records + est_crit, provider.budget.remaining, confirm_spend=confirm_spend)

        crit_failures = {}
        crits = {}
        for r in reviews:
            try:
                rc = cr.parse_review(provider, r)
            except (StructuredOutputError, LLMCallError) as exc:
                crit_failures[r.key] = str(exc)[:300]
                continue
            cr.save(rc)
            crits[r.key] = rc
        if crit_failures:
            raise RuntimeError(
                f"criteria parse failed for {sorted(crit_failures)}; their records cannot be "
                "screened. Nothing is written."
            )

    cfg = load_config()
    stage_a: dict[str, np.ndarray] = {}
    with connect() as conn:
        models = Models(conn, label="screening:test")
        for r in reviews:
            recs = [p.record for p in pools[r.key]]
            X = feature_matrix(review_scores(r, recs, models, cfg), frozen.stage_a.rerank_depth)
            stage_a[r.key] = frozen.stage_a.model.score(X)

    with open_provider(f"screen:test:{sc.strategy}", **settings) as provider:
        jobs = [(r, crits[r.key], lr) for r in reviews for lr in pools[r.key]]
        outcomes = run_strategy(provider, sc.strategy, jobs, examples, sc.prompt_version)

    llm_rows, a_rows, c_rows = {}, {}, {}
    llm_keys, cascade_keys = [], []
    sent = {}
    for r in reviews:
        pool = pools[r.key]
        a = stage_a[r.key]
        keep_a = a >= frozen.stage_a.threshold
        base = [
            {"label": lr.label_included, "label_abstract": lr.label_abstract_included}
            for lr in pool
        ]
        outs = [outcomes[(r.key, lr.record.openalex_id)] for lr in pool]
        a_rows[r.key] = outcome_rows(
            [{**b, "pred": bool(k), "decision": None} for b, k in zip(base, keep_a, strict=True)]
        )
        llm_rows[r.key] = outcome_rows(
            [
                {**b, "pred": o["pred"], "decision": o["decision"]}
                for b, o in zip(base, outs, strict=True)
            ]
        )
        c_items = []
        for b, k, o in zip(base, keep_a, outs, strict=True):
            if k:
                c_items.append({**b, "pred": o["pred"], "decision": o["decision"]})
                cascade_keys.append(o["cache_key"])
            else:
                c_items.append({**b, "pred": False, "decision": None})
        c_rows[r.key] = outcome_rows(c_items)
        c_rows[r.key]["auto_excluded_share"] = round(float((~keep_a).mean()), 4)
        a_rows[r.key]["auto_excluded_share"] = round(float((~keep_a).mean()), 4)
        sent[r.key] = int(keep_a.sum())
        llm_keys.extend(o["cache_key"] for o in outs)

    with connect() as conn:
        llm_usage = usage(conn, llm_keys)
        cascade_usage = usage(conn, cascade_keys)
    for u in (llm_usage, cascade_usage):
        u["usd_per_1k_abstracts"] = round(u["cost_usd"] / n_records * 1000, 4)
    errors = Counter(o["error"].split(":")[0] for o in outcomes.values() if o["error"])
    domains = {r.key: r.domain for r in reviews}

    def system(rows, u=None):
        d = {"macro": macro(rows), "per_review": rows}
        d["macro"]["auto_excluded_share"] = round(
            float(np.mean([r.get("auto_excluded_share", 0.0) for r in rows.values()])), 4
        )
        if u is not None:
            d["usage"] = u
        return d

    return {
        "generated_by": "eval/screening.py --split test --final --confirm-spend",
        "split": "test",
        "date": date.today().isoformat(),
        "n_reviews": len(reviews),
        "n_records": n_records,
        "frozen_config": {
            "path": str(CASCADE_PATH.relative_to(PROJECT_ROOT)),
            "commit": commit,
            "config": frozen.model_dump(),
        },
        "recall_ceiling": recall_ceiling(list(pools), domains),
        "prediction_rule": "include = include or uncertain (D10); a failed call has no label and "
        "counts as sent to a human (D47); stage A keeps records scoring >= its threshold",
        "llm_failures": {
            "total": sum(errors.values()),
            "rate": round(sum(errors.values()) / n_records, 6),
            "by_kind": dict(errors),
        },
        "systems": {
            "stage_a_only": system(a_rows),
            "llm_only": system(llm_rows, llm_usage),
            "cascade": system(c_rows, cascade_usage),
        },
        "records_sent_to_llm_by_cascade": sent,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }


def _f(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def test_table(d: dict) -> str:
    """README block for results/screening_test.json (macro over test reviews)."""
    fc = d["frozen_config"]
    sc = fc["config"]["screener"]
    labels = {"stage_a_only": "Stage A only", "llm_only": "LLM only", "cascade": "Cascade"}
    lines = [
        f"Frozen configuration from `{fc['path']}` at commit `{fc['commit'][:7]}`, run once with "
        f"`--final`. Screener: `{sc['model']}`, `{sc['prompt_name']}/v{sc['prompt_version']}` "
        f"({sc['strategy']}); stage A threshold {fc['config']['stage_a']['threshold']:.4f}. "
        "Macro over reviews; recall is within the pool.",
        "",
        "| Method | Recall | Worst review | Precision | Precision (TA label) | Specificity "
        "| Workload saved | LLM calls | $ per 1K abstracts | Latency p50 / p95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, label in labels.items():
        sysd = d["systems"][key]
        m = sysd["macro"]
        u = sysd.get("usage")
        calls = u["llm_calls"] if u else 0
        usd = f"{u['usd_per_1k_abstracts']:.4f}" if u else "0"
        lat = f"{u['latency_ms_p50']:,.0f} / {u['latency_ms_p95']:,.0f}" if u else "n/a"
        lines.append(
            f"| {label} | {_f(m['recall'])} | {_f(m['worst_recall']['recall'])} "
            f"| {_f(m['precision'])} | {_f(m.get('precision_vs_abstract_label'))} "
            f"| {_f(m['specificity'])} | {_f(1 - m['kept_share'])} | {calls:,} | {usd} | {lat} |"
        )
    f = d["llm_failures"]
    per = d["systems"]["llm_only"]["per_review"]
    worst = max(per, key=lambda k: per[k]["failed"])
    cascade_failed = d["systems"]["cascade"]["macro"]["failed_total"]
    lines += [
        "",
        f"Recall ceiling for these reviews: {d['recall_ceiling']['all']:.3f} (D17). Workload saved "
        "= share of records not passed to a human. LLM failures (no label; counted as passed to a "
        f"human, D47): {f['total']:,} of the {d['n_records']:,} LLM-only calls ({f['rate']:.2%}), "
        f"{_failure_kinds(f['by_kind'])}; {per[worst]['failed']:,} of them in one review "
        f"({worst}, {per[worst]['n']:,} records). {cascade_failed:,} of them fall among the "
        f"{d['systems']['cascade']['usage']['llm_calls']:,} records the cascade sends to the LLM. "
        "Precision (TA label) is against title/abstract labels, where a "
        "review has them (D9).",
    ]
    return "\n".join(lines) + "\n"


FAILURE_KIND_WORDS = {
    "api": "at the API",
    "parse": "on parsing",
    "validation": "on schema validation",
    "check": "on the criterion-id check",
    "empty": "as empty replies",
}


def _failure_kinds(by_kind: dict[str, int]) -> str:
    """{'api': 2171, 'parse': 16} -> '2,171 at the API, 16 on parsing'; {} -> 'none'."""
    if not by_kind:
        return "none"
    return ", ".join(
        f"{n:,} {FAILURE_KIND_WORDS.get(k, k)}"
        for k, n in sorted(by_kind.items(), key=lambda kv: -kv[1])
    )


def dev_table(d: dict) -> str:
    """README block for results/screening_dev.json: every candidate tried on dev, in order."""
    sample = d["sample"]
    chosen = d["selection"]["chosen"]
    floor = set(d["selection"]["meeting_floor"])
    lines = [
        f"Every screener candidate tried on the {len(sample['per_review'])} dev reviews, in the "
        f"order tried, with `{d['model']['model']}` at reasoning effort "
        f"`{d['model']['reasoning_effort']}` (D44). A candidate is a strategy at a prompt "
        f"version. Dev sample: {sample['records']:,} records, every included record plus random "
        "excluded ones up to 400 per review (D46), so precision is shown population-weighted. "
        "Macro over reviews; recall is within the pool.",
        "",
        "| Candidate | Prompt | Recall | Worst review | Workload saved | Uncertain | Failed calls "
        "| Precision (weighted) | Precision vs TA label (weighted) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in d["strategies"].items():
        m = s["macro"]
        w = m["worst_recall"]
        mark = " **(frozen)**" if name == chosen else (" (met the floor)" if name in floor else "")
        lines.append(
            f"| `{name}`{mark} | `{s['prompt']}` | {_f(m['recall'])} "
            f"| {w['key']} ({_f(w['recall'])}) | {_f(1 - m['kept_share'])} "
            f"| {_f(m['uncertain_rate'])} | {m['failed_total']:,} "
            f"| {_f(m.get('precision_population_weighted'))} "
            f"| {_f(m.get('precision_vs_abstract_label_population_weighted'))} |"
        )
    lines += [
        "",
        f"Selection rule. {d['selection_rule']}. Workload saved = 1 − kept_share. Recall ceiling "
        f"for the dev reviews: {d['recall_ceiling']['all']:.3f} (D17). The first three candidates "
        "were compared under an earlier rule (D46: highest recall, near-ties to precision), which "
        "chose `criteria@2`; it passed almost every record to a human, so I replaced the rule "
        "before trying the last three (D51).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Screening eval")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="unseal test (frozen config only)")
    parser.add_argument("--confirm-spend", action="store_true")
    parser.add_argument("--freeze", action="store_true", help="dev: write the screener block")
    parser.add_argument(
        "--candidates",
        default=",".join(DEV_CANDIDATES),
        help="strategy@prompt_version, comma-separated",
    )
    args = parser.parse_args(argv)
    if args.split == "test" and not args.final:
        parser.error("--split test needs --final (test reviews are sealed)")
    if args.split == "dev" and args.final:
        parser.error("--final applies to --split test only")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # `kill -USR1 <pid>` prints every thread's stack, for diagnosing a stalled run.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    try:
        return _run(args, parser)
    except StalledRunError as exc:
        log.error("%s", exc)
        # Stuck HTTP threads cannot be joined; exit hard so the rerun starts clean.
        logging.shutdown()
        os._exit(3)


def _run(args, parser) -> int:
    if args.split == "dev":
        candidates = [c for c in args.candidates.split(",") if c]
        out = run_dev(args.confirm_spend, args.freeze, candidates)
        path = RESULTS / "screening_dev.json"
    else:
        if (RESULTS / "screening_test.json").exists():
            parser.error("results/screening_test.json exists: the one test run has happened")
        out = run_test(final=args.final, confirm_spend=args.confirm_spend)
        path = RESULTS / "screening_test.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
