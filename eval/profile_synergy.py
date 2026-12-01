"""Profile the SYNERGY+ benchmark: per review and in total, before and after the abstract/OA filter.

    uv run python eval/profile_synergy.py

Writes results/synergy_profile.json and results/synergy_profile.md. Counts come from a scan of the
raw files with the code ingest uses (evidence.ingest.synergy.read_review); every per-review count is
then checked against Postgres, so the profile also proves the database matches the source.
Test reviews are read here for counts only (CLAUDE.md rule 2 allows profile counts).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.ingest import synergy
from evidence.splits import load_splits

RESULTS = PROJECT_ROOT / "results"


def review_profile(key: str, split: str, rows: synergy.ReviewRows) -> dict:
    labeled = included = pool = pool_included = ta = 0
    included_pmid = pool_included_pmid = 0
    dropped_included, dropped_all = Counter(), Counter()
    pmids = {w[1]: w[3] for w in rows.works}
    for _, oid, inc, ta_label, in_pool, reason, _abstract in rows.labels:
        labeled += 1
        included += inc
        ta += ta_label is not None
        has_pmid = pmids[oid] is not None
        if inc:
            included_pmid += has_pmid
        if in_pool:
            pool += 1
            pool_included += inc
            pool_included_pmid += inc and has_pmid
        else:
            dropped_all[reason] += 1
            if inc:
                dropped_included[reason] += 1
    return {
        "key": key,
        "split": split,
        "domain": rows.review[6],
        "labeled": labeled,
        "labeled_included": included,
        "exported": rows.exported,
        "exported_included": rows.exported_included,
        "pool": pool,
        "pool_included": pool_included,
        "inclusion_rate": _rate(pool_included, pool),
        "dropped": labeled - pool,
        "dropped_included": included - pool_included,
        "dropped_included_by_reason": _reasons(dropped_included),
        "dropped_by_reason": _reasons(dropped_all),
        "recall_ceiling": _rate(pool_included, included),
        "has_ta_labels": ta > 0,
        "ta_labeled": ta,
        "included_with_pmid": included_pmid,
        "pmid_coverage_included": _rate(included_pmid, included),
        "pool_included_with_pmid": pool_included_pmid,
        "pmid_coverage_pool_included": _rate(pool_included_pmid, pool_included),
    }


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _reasons(counter: Counter) -> dict[str, int]:
    return {r: counter.get(r, 0) for r in synergy.DROP_REASONS}


def aggregate(reviews: list[dict]) -> dict:
    s = {
        k: sum(r[k] for r in reviews)
        for k in (
            "labeled",
            "labeled_included",
            "exported",
            "exported_included",
            "pool",
            "pool_included",
            "dropped",
            "dropped_included",
            "included_with_pmid",
            "pool_included_with_pmid",
        )
    }
    rates = [r["inclusion_rate"] for r in reviews if r["inclusion_rate"] is not None]
    return {
        "reviews": len(reviews),
        **s,
        "inclusion_rate": _rate(s["pool_included"], s["pool"]),
        "inclusion_rate_macro": round(sum(rates) / len(rates), 4) if rates else None,
        "recall_ceiling": _rate(s["pool_included"], s["labeled_included"]),
        "dropped_by_reason": {
            reason: sum(r["dropped_by_reason"][reason] for r in reviews)
            for reason in synergy.DROP_REASONS
        },
        "dropped_included_by_reason": {
            reason: sum(r["dropped_included_by_reason"][reason] for r in reviews)
            for reason in synergy.DROP_REASONS
        },
        "reviews_with_ta_labels": sum(r["has_ta_labels"] for r in reviews),
        "pmid_coverage_included": _rate(s["included_with_pmid"], s["labeled_included"]),
        "pmid_coverage_pool_included": _rate(s["pool_included_with_pmid"], s["pool_included"]),
    }


def check_against_db(reviews: list[dict], database_url: str | None = None) -> None:
    with connect(database_url) as conn:
        db = {
            row[0]: row[1:]
            for row in conn.execute(
                "SELECT review_key, count(*), count(*) FILTER (WHERE label_included),"
                " count(*) FILTER (WHERE in_pool),"
                " count(*) FILTER (WHERE in_pool AND label_included)"
                " FROM review_records GROUP BY review_key"
            ).fetchall()
        }
    mine = {
        r["key"]: (r["labeled"], r["labeled_included"], r["pool"], r["pool_included"])
        for r in reviews
    }
    if mine != db:
        diff = sorted(k for k in mine.keys() | db.keys() if mine.get(k) != db.get(k))
        raise SystemExit(f"database differs from the raw files for {diff[:5]}; rerun ingest")


def split_table(profile: dict) -> str:
    """Per-split totals. Also the README's synergy_profile block (eval/render_readme.py)."""
    t = profile["totals"]
    lines = [
        "| Split | Reviews | Records | Included | Inclusion rate"
        " | Included records dropped by the abstract/OA filter |",
        "|---|---|---|---|---|---|",
    ]
    for split in ("train", "dev", "test", "all"):
        a = t[split]
        lines.append(
            f"| {split} | {a['reviews']} | {a['pool']:,} | {a['pool_included']:,}"
            f" | {_pct(a['inclusion_rate'])} | {a['dropped_included']:,} of"
            f" {a['labeled_included']:,} ({_pct(1 - a['recall_ceiling'])}) |"
        )
    lines += [
        "",
        "Records and Included count the benchmark pool: works the SYNERGY+ export keeps (open "
        "access with a valid abstract) that also have a title (D22). dev is a subset of train; "
        "all = train + test. A dropped included record never reaches retrieval or screening, so "
        "recall measured on the pool is capped at the recall ceiling, pool included / all labeled "
        f"included = {_pct(t['all']['recall_ceiling'])} overall (D17).",
    ]
    return "\n".join(lines) + "\n"


def markdown(profile: dict) -> str:
    lines = [
        split_table(profile),
        "| Domain | Reviews | Records | Included | Inclusion rate | Recall ceiling |",
        "|---|---|---|---|---|---|",
    ]
    for domain, a in profile["domains"].items():
        lines.append(
            f"| {domain} | {a['reviews']} | {a['pool']:,} | {a['pool_included']:,}"
            f" | {_pct(a['inclusion_rate'])} | {_pct(a['recall_ceiling'])} |"
        )
    lines += [
        "",
        "| Review | Split | Domain | Labeled | Pool | Included (pool) | Inclusion rate"
        " | Included dropped | Recall ceiling | TA labels | PMID coverage (included) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in profile["reviews"]:
        lines.append(
            f"| {r['key']} | {r['split']} | {r['domain']} | {r['labeled']:,} | {r['pool']:,}"
            f" | {r['pool_included']:,} | {_pct(r['inclusion_rate'])}"
            f" | {r['dropped_included']} | {_pct(r['recall_ceiling'])}"
            f" | {'yes' if r['has_ta_labels'] else 'no'} | {_pct(r['pmid_coverage_included'])} |"
        )
    return "\n".join(lines) + "\n"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, default=synergy.DEFAULT_SOURCE_ROOT)
    parser.add_argument("--export-dir", type=Path, default=synergy.EXPORT_DIR)
    args = parser.parse_args(argv)

    synergy.check_package_version()
    expected = synergy.read_review_metadata(synergy.require_export(args.export_dir))
    src = synergy.source_dir(args.source_root)
    splits = load_splits()
    dev = set(splits.dev)
    anomalies = synergy.Anomalies()
    check = synergy.CrossReviewCheck()
    reviews = []
    for key in sorted(expected, key=str.lower):
        official = splits.official_split(key)
        rows = synergy.read_review(src / key, official, expected[key], anomalies)
        check.add(rows)
        reviews.append(review_profile(key, "dev" if key in dev else official, rows))
        print(f"{key}: {reviews[-1]['labeled']} labeled, {reviews[-1]['exported']} exported")
    check_against_db(reviews)

    by_split = {
        "train": [r for r in reviews if r["split"] in ("train", "dev")],
        "dev": [r for r in reviews if r["split"] == "dev"],
        "test": [r for r in reviews if r["split"] == "test"],
        "all": reviews,
    }
    domains = sorted({r["domain"] or "unknown" for r in reviews})
    profile = {
        "generated_by": "eval/profile_synergy.py",
        "synergy_package_version": synergy.SYNERGY_PACKAGE_VERSION,
        "synergy_data_version": synergy.SYNERGY_DATA_VERSION,
        "definitions": {
            "labeled": "rows in the review's labels.csv (every screened work)",
            "exported": "works Dataset.iter() yields: open access and a cleaned abstract of "
            ">= 20 words or >= 100 characters (the package's own counts)",
            "pool": "exported works that also have a title (D22); what WP2/WP4 score",
            "inclusion_rate": "pool_included / pool",
            "recall_ceiling": "pool_included / labeled_included (D17)",
            "train": "includes the dev reviews",
            "domain": "OpenAlex domain of the review paper's primary topic",
        },
        "totals": {split: aggregate(rs) for split, rs in by_split.items()},
        "domains": {
            d: aggregate([r for r in reviews if (r["domain"] or "unknown") == d]) for d in domains
        },
        "anomalies": anomalies.as_dict(check.counts()),
        "reviews": reviews,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "synergy_profile.json").write_text(json.dumps(profile, indent=1) + "\n")
    (RESULTS / "synergy_profile.md").write_text(markdown(profile))
    print(json.dumps(profile["totals"]["all"], indent=1))
    print(f"anomalies: {profile['anomalies']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
