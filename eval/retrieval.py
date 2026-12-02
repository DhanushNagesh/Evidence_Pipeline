"""L1 retrieval eval: rank each review's pool from its question/criteria, write results JSON.

    uv run python -m eval.retrieval --split train            # sweep variants, choose on train
    uv run python -m eval.retrieval --split train --freeze   # also write the frozen config
    uv run python -m eval.retrieval --split test --final     # frozen config only, once

Train: every query variant for each component (BM25, bge-small, MedCPT at query length 64 and
512), every RRF combination of the components, and the reranker over the chosen hybrid with each
variant. Selection rule (D24): highest macro WSS@95 over train reviews, ties broken by macro
nDCG@100. Test: refuses to run unless configs/frozen/retrieval.yaml is committed and unmodified,
then scores the five methods with the frozen settings.

Recall is within the open-access pool (D17); the matching recall ceiling from
results/synergy_profile.json is written next to it.
"""

import argparse
import itertools
import json
import logging
import subprocess
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from evidence import metrics
from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.retrieval import compute_log, dense, fusion
from evidence.retrieval.pipeline import (
    FROZEN_PATH,
    METHODS,
    BgeSettings,
    BM25Settings,
    HybridSettings,
    MedCPTSettings,
    Models,
    RerankSettings,
    RetrievalConfig,
    component_scores,
    load_config,
    rerank_pool,
    score_pool,
)
from evidence.retrieval.queries import VARIANTS
from evidence.splits import load_pool, load_reviews

log = logging.getLogger("eval.retrieval")

RESULTS = PROJECT_ROOT / "results"
PROFILE = RESULTS / "synergy_profile.json"
METRIC_KEYS = ("recall@50", "recall@100", "recall@500", "wss@95", "ndcg@100")
MEDCPT_QUERY_LENGTHS = (64, 512)
SELECTION_RULE = (
    "highest macro WSS@95 over train reviews, ties broken by macro nDCG@100 (D24); query "
    "variant chosen per component, then the RRF combination, then the reranker's variant"
)


class FrozenConfigError(RuntimeError):
    pass


def evaluate(scores, labels) -> dict:
    ranked = metrics.rank_by_score(scores, labels)
    return {
        "n": int(ranked.size),
        "n_included": int(ranked.sum()),
        "recall@50": metrics.recall_at_k(ranked, 50),
        "recall@100": metrics.recall_at_k(ranked, 100),
        "recall@500": metrics.recall_at_k(ranked, 500),
        "wss@95": metrics.wss_at_recall(ranked, 0.95),
        "ndcg@100": metrics.ndcg_at_k(ranked, 100),
        "reads_to_95": metrics.reads_to_recall(ranked, 0.95),
    }


def aggregate(per_review: dict[str, dict], domains: dict[str, str]) -> dict:
    """Macro averages over reviews, overall and per domain."""

    def mean(keys: list[str]) -> dict:
        return {
            "n_reviews": len(keys),
            **{m: round(float(np.mean([per_review[k][m] for k in keys])), 4) for m in METRIC_KEYS},
        }

    by_domain: dict[str, list[str]] = defaultdict(list)
    for k in per_review:
        by_domain[domains[k] or "unknown"].append(k)
    return {
        "macro": mean(list(per_review)),
        "by_domain": {d: mean(ks) for d, ks in sorted(by_domain.items())},
    }


def recall_ceiling(keys: list[str], domains: dict[str, str]) -> dict:
    """Pool included / all labeled included, from WP1's profile, for exactly these reviews."""
    profile = {r["key"]: r for r in json.loads(PROFILE.read_text())["reviews"]}

    def ceil(ks: list[str]) -> float:
        pool = sum(profile[k]["pool_included"] for k in ks)
        labeled = sum(profile[k]["labeled_included"] for k in ks)
        return round(pool / labeled, 4)

    by_domain: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_domain[domains[k] or "unknown"].append(k)
    return {
        "source": "results/synergy_profile.json",
        "all": ceil(keys),
        "by_domain": {d: ceil(ks) for d, ks in sorted(by_domain.items())},
    }


def _rows(per_review: dict[str, dict]) -> dict:
    return {
        k: {m: (round(v, 4) if isinstance(v, float) else v) for m, v in r.items()}
        for k, r in per_review.items()
    }


def _key(result: dict) -> tuple[float, float]:
    return (result["macro"]["wss@95"], result["macro"]["ndcg@100"])


def frozen_commit(path: Path | None = None) -> str:
    """Commit hash of the frozen config. Raises unless it exists, is tracked, and is unmodified."""
    path = path or FROZEN_PATH
    if not path.exists():
        raise FrozenConfigError(f"{path} does not exist; run --split train --freeze and commit it")
    rel = str(path.relative_to(PROJECT_ROOT))

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)

    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        raise FrozenConfigError(f"{rel} is not committed")
    if git("status", "--porcelain", "--", rel).stdout.strip():
        raise FrozenConfigError(f"{rel} has uncommitted changes")
    return git("log", "-1", "--format=%H", "--", rel).stdout.strip()


def _load(split: str, final: bool):
    reviews = load_reviews(split, final=final)
    pools = {r.key: load_pool(r.key, final=final) for r in reviews}
    return reviews, pools


def _embed(conn, models: Models, pools: dict, label: str) -> dict:
    records = [p.record for pool in pools.values() for p in pool]
    return {
        enc.model_id: dense.sync_embeddings(conn, enc, records, label=label)
        for enc in (models.bge, models.medcpt)
    }


def _runtime(conn, models: Models, label: str, sync: dict, wall: float) -> dict:
    return {
        "this_run": {"wall_seconds": round(wall, 1), "embedding_sync": sync},
        "logged_compute": compute_log.summarize(conn, label),
        "note": "logged_compute sums every batch of real model work done for this split, so it "
        "survives reruns that find embeddings and rerank scores already stored",
        "model_revisions": models.revisions(),
        "hardware": compute_log.hardware(),
    }


def run_train(freeze: bool) -> dict:
    t0 = time.perf_counter()
    reviews, pools = _load("train", final=False)
    domains = {r.key: r.domain for r in reviews}
    labels = {k: np.array([p.label_included for p in pool]) for k, pool in pools.items()}
    records = {k: [p.record for p in pool] for k, pool in pools.items()}

    with connect() as conn:
        models = Models(conn, label="train")
        sync = _embed(conn, models, pools, "train")

        specs = (
            [("bm25", v, None) for v in VARIANTS]
            + [("bge", v, None) for v in VARIANTS]
            + [("medcpt", v, q) for v in VARIANTS for q in MEDCPT_QUERY_LENGTHS]
        )
        comp: dict[str, dict] = {}
        for i, r in enumerate(reviews, 1):
            comp[r.key] = component_scores(r, records[r.key], models, specs)
            log.info("components %d/%d %s", i, len(reviews), r.key)

        def name(spec) -> str:
            c, v, q = spec
            return f"{c}@q{q}|{v}" if c == "medcpt" else f"{c}|{v}"

        sweep: dict[str, dict] = {}

        def record(cfg_name: str, scores_by_review: dict[str, np.ndarray]) -> dict:
            per = {k: evaluate(s, labels[k]) for k, s in scores_by_review.items()}
            sweep[cfg_name] = {**aggregate(per, domains), "per_review": _rows(per)}
            return sweep[cfg_name]

        for spec in specs:
            record(name(spec), {k: comp[k][spec] for k in comp})

        best = {
            c: max((s for s in specs if s[0] == c), key=lambda s: _key(sweep[name(s)]))
            for c in ("bm25", "bge", "medcpt")
        }

        combos = [
            list(cs) for n in (2, 3) for cs in itertools.combinations(("bm25", "bge", "medcpt"), n)
        ]
        hybrid_scores = {}
        for cs in combos:
            hname = f"hybrid[{'+'.join(cs)}]"
            hybrid_scores[hname] = {
                k: fusion.rrf([comp[k][best[c]] for c in cs], k=fusion.RRF_K) for k in comp
            }
            record(hname, hybrid_scores[hname])
        best_combo = max(combos, key=lambda cs: _key(sweep[f"hybrid[{'+'.join(cs)}]"]))
        best_hybrid = f"hybrid[{'+'.join(best_combo)}]"

        rerank_names = {}
        for v in VARIANTS:
            settings = RerankSettings(variant=v)
            rname = f"{best_hybrid}+rerank|{v}"
            scores = {}
            for i, r in enumerate(reviews, 1):
                scores[r.key] = rerank_pool(
                    r, records[r.key], hybrid_scores[best_hybrid][r.key], models, settings
                )
                log.info("rerank %s %d/%d", v, i, len(reviews))
            record(rname, scores)
            rerank_names[v] = rname
        best_rerank_variant = max(VARIANTS, key=lambda v: _key(sweep[rerank_names[v]]))

        chosen = {
            "bm25": name(best["bm25"]),
            "bge": name(best["bge"]),
            "medcpt": name(best["medcpt"]),
            "hybrid": best_hybrid,
            "hybrid+rerank": rerank_names[best_rerank_variant],
        }
        final = max(METHODS, key=lambda m: _key(sweep[chosen[m]]))
        cfg = RetrievalConfig(
            chosen_on=f"train split, {len(reviews)} reviews (results/retrieval_train.json)",
            selection_rule=SELECTION_RULE,
            bm25=BM25Settings(variant=best["bm25"][1]),
            bge=BgeSettings(variant=best["bge"][1]),
            medcpt=MedCPTSettings(variant=best["medcpt"][1], query_max_length=best["medcpt"][2]),
            hybrid=HybridSettings(components=best_combo),
            rerank=RerankSettings(variant=best_rerank_variant),
            final=final,
        )
        runtime = _runtime(conn, models, "train", sync, time.perf_counter() - t0)

    out = {
        "generated_by": "eval/retrieval.py --split train",
        "split": "train",
        "date": date.today().isoformat(),
        "n_reviews": len(reviews),
        "n_records": sum(len(p) for p in pools.values()),
        "metric_notes": _metric_notes(),
        "recall_ceiling": recall_ceiling(list(pools), domains),
        "selection_rule": SELECTION_RULE,
        "methods": {m: {"config": chosen[m], **sweep[chosen[m]]} for m in METHODS},
        "final": final,
        "proposed_frozen_config": cfg.model_dump(),
        "sweep": sweep,
        "runtime": runtime,
    }
    if freeze:
        write_frozen(cfg)
    return out


def _metric_notes() -> dict:
    return {
        "recall@k": "share of the review's pool-included records ranked in the top k; k larger "
        "than the pool means the whole pool (so recall@500 is 1.0 for pools under 500)",
        "wss@95": "(N - reads_to_95) / N - 0.05, Cohen et al. 2006; reads_to_95 is the rank at "
        "which ceil(0.95 x includes) are found",
        "ndcg@100": "binary relevance, log2 discount",
        "ties": "pessimistic: equal scores put excludes first (D14)",
        "macro": "unweighted mean over reviews",
    }


def write_frozen(cfg: RetrievalConfig) -> None:
    if (RESULTS / "retrieval_test.json").exists():
        raise FrozenConfigError(
            "results/retrieval_test.json exists: the test run used the current frozen config. "
            "Changing it needs a decisions.md entry and a deliberate rerun, not --freeze."
        )
    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Frozen L1 retrieval configuration. Written by `eval/retrieval.py --split train "
        "--freeze`;\n# chosen on train only. `--split test --final` reads it only once it is "
        "committed.\n"
    )
    FROZEN_PATH.write_text(header + yaml.safe_dump(cfg.model_dump(), sort_keys=False))


def run_test(final: bool) -> dict:
    commit = frozen_commit(FROZEN_PATH)
    cfg = load_config(FROZEN_PATH)
    t0 = time.perf_counter()
    reviews, pools = _load("test", final=final)
    domains = {r.key: r.domain for r in reviews}
    per: dict[str, dict[str, dict]] = {m: {} for m in METHODS}
    with connect() as conn:
        models = Models(conn, label="test")
        sync = _embed(conn, models, pools, "test")
        for i, r in enumerate(reviews, 1):
            recs = [p.record for p in pools[r.key]]
            labels = np.array([p.label_included for p in pools[r.key]])
            for m, s in score_pool(r, recs, models, cfg).items():
                per[m][r.key] = evaluate(s, labels)
            log.info("test %d/%d %s", i, len(reviews), r.key)
        runtime = _runtime(conn, models, "test", sync, time.perf_counter() - t0)
    return {
        "generated_by": "eval/retrieval.py --split test --final",
        "split": "test",
        "date": date.today().isoformat(),
        "n_reviews": len(reviews),
        "n_records": sum(len(p) for p in pools.values()),
        "frozen_config": {
            "path": str(FROZEN_PATH.relative_to(PROJECT_ROOT)),
            "commit": commit,
            "config": cfg.model_dump(),
        },
        "metric_notes": _metric_notes(),
        "recall_ceiling": recall_ceiling(list(pools), domains),
        "methods": {
            m: {
                "config": _describe(cfg, m),
                **aggregate(per[m], domains),
                "per_review": _rows(per[m]),
            }
            for m in METHODS
        },
        "final": cfg.final,
        "runtime": runtime,
    }


def _describe(cfg: RetrievalConfig, method: str) -> str:
    if method == "bm25":
        return f"bm25|{cfg.bm25.variant}"
    if method == "bge":
        return f"bge|{cfg.bge.variant}"
    if method == "medcpt":
        return f"medcpt@q{cfg.medcpt.query_max_length}|{cfg.medcpt.variant}"
    hybrid = f"hybrid[{'+'.join(cfg.hybrid.components)}]"
    return hybrid if method == "hybrid" else f"{hybrid}+rerank|{cfg.rerank.variant}"


# README rendering (eval/render_readme.py RENDERERS).

LABELS = {
    "bm25": "BM25",
    "bge": "Dense: bge-small",
    "medcpt": "Dense: MedCPT",
    "hybrid": "Hybrid (RRF)",
    "hybrid+rerank": "Hybrid + rerank",
}


def _f(x: float) -> str:
    return f"{x:.3f}"


def _method_table(d: dict) -> list[str]:
    lines = [
        "| Configuration | Settings | recall@50 | recall@100 | recall@500 | WSS@95 | nDCG@100 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in METHODS:
        r = d["methods"][m]
        mark = " **(frozen)**" if m == d["final"] else ""
        cells = " | ".join(_f(r["macro"][k]) for k in METRIC_KEYS)
        lines.append(f"| {LABELS[m]}{mark} | `{r['config']}` | {cells} |")
    return lines


def _domain_table(d: dict) -> list[str]:
    final = d["methods"][d["final"]]
    ceil = d["recall_ceiling"]["by_domain"]
    lines = [
        f"By domain, {LABELS[d['final']]} (macro over reviews):",
        "",
        "| Domain | Reviews | recall@100 | recall@500 | WSS@95 | nDCG@100 | Recall ceiling |",
        "|---|---|---|---|---|---|---|",
    ]
    for dom, r in final["by_domain"].items():
        cells = " | ".join(_f(r[k]) for k in ("recall@100", "recall@500", "wss@95", "ndcg@100"))
        lines.append(f"| {dom} | {r['n_reviews']} | {cells} | {_f(ceil[dom])} |")
    return lines


def _ceiling_note(d: dict) -> str:
    return (
        f"Macro averages over {d['n_reviews']} {d['split']} reviews ({d['n_records']:,} pool "
        "records). Recall is within the open-access pool: only "
        f"{d['recall_ceiling']['all']:.1%} of these reviews' expert-included studies are in it "
        "(recall ceiling, D17), so recall of the published review is at most that fraction "
        "of the number shown."
    )


def train_table(d: dict) -> str:
    variants = list(VARIANTS)
    sweep = d["sweep"]
    lines = _method_table(d) + ["", _ceiling_note(d), ""] + _domain_table(d) + [""]
    lines += [
        "Query variants on train (macro WSS@95):",
        "",
        "| Component | " + " | ".join(f"`{v}`" for v in variants) + " |",
        "|---|" + "---|" * len(variants),
    ]
    rows = [("BM25", "bm25|{}"), ("bge-small", "bge|{}")]
    rows += [(f"MedCPT, query {q} tokens", f"medcpt@q{q}|{{}}") for q in MEDCPT_QUERY_LENGTHS]
    hybrid = d["methods"]["hybrid"]["config"]
    rows.append((f"Reranker over `{hybrid}`", hybrid + "+rerank|{}"))
    for label, pattern in rows:
        cells = " | ".join(_f(sweep[pattern.format(v)]["macro"]["wss@95"]) for v in variants)
        lines.append(f"| {label} | {cells} |")
    lines += ["", f"Selection rule: {d['selection_rule']}."]
    return "\n".join(lines) + "\n"


def test_table(d: dict) -> str:
    fc = d["frozen_config"]
    lines = [
        f"Frozen configuration from `{fc['path']}` at commit `{fc['commit'][:7]}`, run once with "
        "`--final`. Nothing below was used to choose anything.",
        "",
    ]
    lines += _method_table(d) + ["", _ceiling_note(d), ""] + _domain_table(d)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--final", action="store_true", help="unseal test (frozen config only)")
    parser.add_argument("--freeze", action="store_true", help="train: write the frozen config")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.split == "test" and not args.final:
        parser.error("--split test needs --final (test reviews are sealed)")
    if args.split == "train" and args.final:
        parser.error("--final applies to --split test only")
    if args.freeze and args.split != "train":
        parser.error("--freeze applies to --split train only")

    out = run_train(args.freeze) if args.split == "train" else run_test(final=args.final)
    path = RESULTS / f"retrieval_{args.split}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    if args.freeze:
        print(f"wrote {FROZEN_PATH.relative_to(PROJECT_ROOT)}; commit it before --final")
    return 0


if __name__ == "__main__":
    sys.exit(main())
