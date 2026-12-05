"""Stage A of the screening cascade on train: features, grouped CV, threshold, frozen model.

    uv run python -m eval.stage_a            # results/stage_a_train.json only
    uv run python -m eval.stage_a --freeze   # also write the stage_a block of cascade.yaml

Reads train reviews only (dev is a subset of train). Out-of-fold scores come from 5 folds grouped
by review, so no review's labels train the model that scores it. The threshold is the highest
score at which macro recall over the 91 train reviews, on out-of-fold scores, is at least 0.95;
records below it are auto-excluded. The frozen model is then refit on all train reviews and
stored as plain coefficients in configs/frozen/cascade.yaml.

Recall is within the pool (D17), shown next to the recall ceiling.
"""

import argparse
import json
import logging
import time
from datetime import date

import numpy as np

from eval.retrieval import recall_ceiling
from evidence import metrics
from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.retrieval.pipeline import Models, load_config
from evidence.screening import baseline
from evidence.screening.cascade_config import (
    CASCADE_PATH,
    StageAConfig,
    load_cascade,
    write_cascade,
)
from evidence.screening.features import FEATURES, feature_matrix, review_scores
from evidence.splits import load_pool, load_reviews, load_splits

log = logging.getLogger("eval.stage_a")
RESULTS = PROJECT_ROOT / "results"
TARGET = 0.95
N_SPLITS = 5
SEED = 20261202


def build(split: str = "train"):
    reviews = load_reviews(split)
    cfg = load_config()
    X, y, groups, per = [], [], [], {}
    with connect() as conn:
        models = Models(conn, label=f"stage_a:{split}")
        for i, r in enumerate(reviews, 1):
            pool = load_pool(r.key)
            recs = [p.record for p in pool]
            raw = review_scores(r, recs, models, cfg)
            Xr = feature_matrix(raw, cfg.rerank.depth)
            yr = np.array([p.label_included for p in pool], dtype=int)
            X.append(Xr)
            y.append(yr)
            groups.extend([r.key] * len(pool))
            per[r.key] = {
                "ids": [p.record.openalex_id for p in pool],
                "label_abstract": [p.label_abstract_included for p in pool],
            }
            log.info("%s %d/%d %s n=%d", split, i, len(reviews), r.key, len(pool))
    return reviews, np.vstack(X), np.concatenate(y), np.array(groups), per


def per_review_rows(scores, y, groups, threshold) -> dict[str, dict]:
    rows = {}
    for k in dict.fromkeys(groups):
        m = groups == k
        s, lab = scores[m], y[m]
        kept = s >= threshold
        c = metrics.confusion(lab.astype(bool), kept)
        rows[k] = {
            "n": int(m.sum()),
            "included": int(lab.sum()),
            "recall": baseline.recall_at(s, lab, threshold),
            "auto_excluded": float((~kept).mean()),
            "confusion": c.model_dump(),
        }
    return rows


def summarize(rows: dict[str, dict]) -> dict:
    recalls = {k: r["recall"] for k, r in rows.items()}
    worst = min(recalls, key=recalls.get)
    n = sum(r["n"] for r in rows.values())
    return {
        "macro_recall": round(float(np.mean(list(recalls.values()))), 4),
        "worst_review": {"key": worst, "recall": round(recalls[worst], 4)},
        "reviews_below_target": sum(v < TARGET for v in recalls.values()),
        "macro_auto_excluded": round(
            float(np.mean([r["auto_excluded"] for r in rows.values()])), 4
        ),
        "pooled_auto_excluded": round(
            sum(r["auto_excluded"] * r["n"] for r in rows.values()) / n, 4
        ),
        "pooled_recall": round(
            sum(r["recall"] * r["included"] for r in rows.values())
            / sum(r["included"] for r in rows.values()),
            4,
        ),
    }


def run(freeze: bool) -> dict:
    t0 = time.perf_counter()
    reviews, X, y, groups, _ = build("train")
    feats = list(FEATURES)
    oof, fold_of = baseline.out_of_fold(X, y, groups, feats, N_SPLITS, SEED)
    by_review = {k: oof[groups == k] for k in dict.fromkeys(groups)}
    labels = {k: y[groups == k] for k in by_review}
    threshold = baseline.choose_threshold(by_review, labels, TARGET)
    final = baseline.fit(X, y, feats)

    oof_rows = per_review_rows(oof, y, groups, threshold)
    in_sample_rows = per_review_rows(final.score(X), y, groups, threshold)
    domains = {r.key: r.domain for r in reviews}
    # Threshold sweep on out-of-fold scores, for the trade-off curve.
    sweep = []
    for target in (0.90, 0.925, 0.95, 0.97, 0.98, 0.99, 1.0):
        t = baseline.choose_threshold(by_review, labels, target)
        s = summarize(per_review_rows(oof, y, groups, t))
        sweep.append({"target_macro_recall": target, "threshold": t, **s})

    dev = set(load_splits().dev)
    out = {
        "generated_by": "eval/stage_a.py" + (" --freeze" if freeze else ""),
        "split": "train",
        "date": date.today().isoformat(),
        "n_reviews": len(reviews),
        "n_records": int(len(y)),
        "n_included": int(y.sum()),
        "features": feats,
        "cv": {"folds": N_SPLITS, "grouped_by": "review", "seed": SEED},
        "target_macro_recall": TARGET,
        "threshold": threshold,
        "recall_ceiling": recall_ceiling(list(by_review), domains),
        "out_of_fold": summarize(oof_rows),
        "out_of_fold_dev_reviews": summarize({k: v for k, v in oof_rows.items() if k in dev}),
        "in_sample_final_model": summarize(in_sample_rows),
        "sweep_out_of_fold": sweep,
        "model": final.model_dump(),
        "ranking_out_of_fold": {
            "macro_wss@95": round(
                float(
                    np.mean(
                        [
                            metrics.wss_at_recall(metrics.rank_by_score(by_review[k], labels[k]))
                            for k in by_review
                        ]
                    )
                ),
                4,
            ),
            "note": "WSS@95 of the stage-A score used as a ranking, for comparison with "
            "results/retrieval_train.json (hybrid macro WSS@95)",
        },
        "per_review_out_of_fold": {
            k: {**v, "recall": round(v["recall"], 4), "auto_excluded": round(v["auto_excluded"], 4)}
            for k, v in oof_rows.items()
        },
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    if freeze:
        cascade = load_cascade(missing_ok=True)
        cascade["stage_a"] = StageAConfig(
            chosen_on="train split, 91 reviews (results/stage_a_train.json)",
            selection_rule=f"highest threshold with out-of-fold macro recall >= {TARGET} over "
            f"train reviews, {N_SPLITS} folds grouped by review (seed {SEED})",
            threshold=threshold,
            model=final,
            rerank_depth=load_config().rerank.depth,
        ).model_dump()
        write_cascade(cascade)
    return out


def _f(x: float) -> str:
    return f"{x:.3f}"


def _row(label: str, n_reviews: str, s: dict) -> str:
    w = s["worst_review"]
    return (
        f"| {label} | {n_reviews} | {_f(s['macro_recall'])} | {_f(s['pooled_recall'])} "
        f"| {w['key']} ({_f(w['recall'])}) | {s['reviews_below_target']} "
        f"| {_f(s['macro_auto_excluded'])} | {_f(s['pooled_auto_excluded'])} |"
    )


def train_table(d: dict) -> str:
    """README block for results/stage_a_train.json.

    `reviews_below_target` counts reviews below TARGET in every row, including the sweep rows,
    whose own targets differ (summarize() uses the module constant), so the column says 0.95.
    """
    cv = d["cv"]
    lines = [
        f"Stage A is a logistic regression on {len(d['features'])} rank features from the frozen "
        f"retrieval (D45), trained on the {d['n_reviews']} train reviews "
        f"({d['n_records']:,} records, {d['n_included']:,} included) with no LLM. Its threshold, "
        f"{d['threshold']:.4f}, is the highest score at which out-of-fold macro recall reaches "
        f"{d['target_macro_recall']:.2f} ({cv['folds']} folds grouped by {cv['grouped_by']}, "
        f"seed {cv['seed']}). Records below it are auto-excluded; the rest go to the LLM.",
        "",
        f"| Scores | Reviews | Macro recall | Pooled recall | Worst review | Reviews below "
        f"{TARGET} | Auto-excluded (macro) | Auto-excluded (pooled) |",
        "|---|---|---|---|---|---|---|---|",
        _row("Out of fold, train (threshold chosen here)", str(d["n_reviews"]), d["out_of_fold"]),
        _row(
            "Out of fold, dev reviews only",
            str(len(load_splits().dev)),
            d["out_of_fold_dev_reviews"],
        ),
        _row(
            "In sample, final model refit on all train",
            str(d["n_reviews"]),
            d["in_sample_final_model"],
        ),
        "",
        "Trade-off on out-of-fold scores (the threshold for each target recall):",
        "",
        f"| Target macro recall | Threshold | Macro recall | Worst review | Reviews below {TARGET} "
        "| Auto-excluded (macro) |",
        "|---|---|---|---|---|---|",
    ]
    for r in d["sweep_out_of_fold"]:
        w = r["worst_review"]
        mark = " **(frozen)**" if r["threshold"] == d["threshold"] else ""
        lines.append(
            f"| {r['target_macro_recall']}{mark} | {r['threshold']:.4f} | {_f(r['macro_recall'])} "
            f"| {w['key']} ({_f(w['recall'])}) | {r['reviews_below_target']} "
            f"| {_f(r['macro_auto_excluded'])} |"
        )
    lines += [
        "",
        "The target is a macro average, not a per-review floor, so single reviews fall well "
        "below it. Used as a ranking, the out-of-fold stage-A score has macro WSS@95 "
        f"{_f(d['ranking_out_of_fold']['macro_wss@95'])}, close to the frozen hybrid's in the "
        "train retrieval table: the model mainly buys a threshold that transfers across pool "
        f"sizes. Recall is within the pool (train recall ceiling {_f(d['recall_ceiling']['all'])}, "
        "D17).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage A on train")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = run(args.freeze)
    path = RESULTS / "stage_a_train.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {k: out[k] for k in ("threshold", "out_of_fold", "in_sample_final_model")}, indent=2
        )
    )
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    if args.freeze:
        print(f"wrote {CASCADE_PATH.relative_to(PROJECT_ROOT)}; commit it before --final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
