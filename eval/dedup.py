"""Dedup evaluation -> results/dedup.json.

    uv run python eval/dedup.py

Reads the raw store (offline), corpus_records, dedup_pairs, dedup_clusters, corpus_embeddings,
and, when they exist, data/labels/dedup_sample.jsonl + dedup_pairs.jsonl. Writes:
  corpus      fetch and normalization counts, records per source
  silver      ID-blind precision/recall per pass and cumulative on PMID-linked pairs, threshold
              sweeps for fuzzy and embed, blocking recall, and the thresholds the selection rule
              picks (decisions.md D35)
  hnsw        how many exact nearest-neighbor pairs the HNSW index returned
  hand_labels weighted precision/recall per pass and cumulative, sweeps, bootstrap intervals,
              the hard-negative table; "TBD" until the hand labels exist
  clusters    cluster sizes after dedup
  examples    real records for worked examples of each dedup technique
"""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime

from evidence.config import PROJECT_ROOT
from evidence.db import connect
from evidence.dedup import evaluate as ev
from evidence.dedup.cluster import cluster, doi_conflict
from evidence.dedup.embed import ann_misses, exact_neighbors, hnsw_neighbors, load_vectors
from evidence.dedup.fuzzy import blocked_together, blocking_keys, title_score
from evidence.dedup.label_cli import (
    ADJUDICATED_PATH,
    CHECK_PATH,
    CLAUDE_LABELS_PATH,
    DISCUSSED_PATH,
    LABELS_PATH,
    SAMPLE_PATH,
    current_labels,
    read_check,
    read_jsonl,
)
from evidence.dedup.pipeline import EXACT_PASSES, load_config
from evidence.dedup.records import fetch_records
from evidence.dedup.sampling import hard_case_pools
from evidence.ingest import corpus
from evidence.ingest.rawstore import RawStore
from evidence.normalize.records import normalize_files

RESULTS = PROJECT_ROOT / "results" / "dedup.json"
ID_BLIND = ("exact_doi", "fuzzy", "embed")


def _pass_pairs(conn) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(dict)
    for a, b, p, s in conn.execute("SELECT record_a, record_b, pass, score FROM dedup_pairs"):
        out[p][(a, b)] = s
    return out


def corpus_section(records, store) -> dict:
    cfg = corpus.load_config()
    pm, ep = corpus.fetch(cfg, store, offline=True)
    _, report = normalize_files(pm.files, ep.files)
    by_source = Counter(r.source for r in records)

    def share(pred):
        return {s: sum(1 for r in records if r.source == s and pred(r)) for s in by_source}

    return {
        "queries": cfg.model_dump(),
        "fetch": {
            "pubmed_hits": pm.count,
            "pubmed_missing_pmids": len(pm.missing_pmids),
            "europepmc_hits": ep.hit_count,
            "europepmc_records_fetched": ep.records,
            "network_calls": pm.network_calls + ep.network_calls,
        },
        "normalize": report.summary(),
        "records": dict(by_source),
        "with_pmid": share(lambda r: r.pmid),
        "with_doi": share(lambda r: r.doi),
        "with_abstract": share(lambda r: r.abstract),
    }


def silver_section(records, passes, config, min_precision) -> dict:
    positives = ev.silver_positives(records)
    domain = ev.silver_domain(records)
    by_id = {r.id: r for r in records}
    fuzzy, embed = passes.get("fuzzy", {}), passes.get("embed", {})
    t_f, t_e = config.fuzzy.threshold, config.embed.threshold
    sweeps = {
        "fuzzy": ev.sweep(fuzzy, positives, domain, ev.grid(config.fuzzy.floor)),
        "embed": ev.sweep(embed, positives, domain, ev.grid(config.embed.floor)),
    }
    accepted = {
        "exact_doi": set(passes.get("exact_doi", {})),
        "fuzzy": ev.at_threshold(fuzzy, t_f),
        "embed": ev.at_threshold(embed, t_e),
    }
    cumulative, so_far = [], set()
    for name in ID_BLIND:
        so_far |= accepted[name]
        clusters = cluster(records, so_far)
        cumulative.append(
            {
                "passes": list(ID_BLIND[: ID_BLIND.index(name) + 1]),
                "pairwise": ev.pr(so_far, positives, domain),
                "after_union_find": ev.pr(ev.cluster_pairs(clusters), positives, domain),
            }
        )
    # As the pipeline merges (D38): fuzzy/embed pairs whose records have conflicting DOIs are
    # dropped. Not ID-blind (it reads DOIs), so reported separately from the passes above.
    similar = accepted["fuzzy"] | accepted["embed"]
    vetoed = {p for p in similar if doi_conflict(by_id[p[0]], by_id[p[1]])}
    deployed = accepted["exact_doi"] | (similar - vetoed)
    blocked = sum(blocked_together(by_id[a], by_id[b]) for a, b in positives)
    return {
        "domain_records": len(domain),
        "positive_pairs": len(positives),
        "thresholds_used": {"fuzzy": t_f, "embed": t_e},
        "per_pass": {
            "exact_doi": ev.pr(accepted["exact_doi"], positives, domain),
            "fuzzy": ev.pr(accepted["fuzzy"], positives, domain),
            "embed": ev.pr(accepted["embed"], positives, domain),
        },
        "candidates_at_floor": {
            "fuzzy": ev.pr(set(fuzzy), positives, domain),
            "embed": ev.pr(set(embed), positives, domain),
        },
        "blocking_recall": ev.ratio(blocked, len(positives)),
        "cumulative_id_blind": cumulative,
        "with_doi_veto": {
            "passes": ["exact_doi", "fuzzy", "embed"],
            "pairs_vetoed": len(vetoed),
            "pairwise": ev.pr(deployed, positives, domain),
            "after_union_find": ev.pr(
                ev.cluster_pairs(cluster(records, deployed)), positives, domain
            ),
        },
        "sweep": sweeps,
        "selection_rule": f"lowest threshold with precision >= {min_precision} there and above",
        "selected_thresholds": {
            k: ev.select_threshold(rows, min_precision) for k, rows in sweeps.items()
        },
    }


def hnsw_section(conn, passes, config) -> dict:
    ids, matrix = load_vectors(conn)
    if matrix is None:
        return {"status": "no embeddings"}
    k, floor = config.embed.k, config.embed.floor
    misses = ann_misses(
        exact_neighbors(ids, matrix, k), hnsw_neighbors(conn, k, config.embed.ef_search), floor
    )
    slots = misses["exact_slots"]
    return {
        "k": k,
        "floor": floor,
        "ef_search": config.embed.ef_search,
        **misses,
        "neighbor_recall_strict": ev.ratio(slots - misses["missed_strict"], slots),
        "neighbor_recall_naive": ev.ratio(
            slots - misses["missed_strict"] - misses["missed_tie"], slots
        ),
    }


def hand_label_section(config, records=None) -> dict:
    """Estimates from the labels of record, plus Claude-vs-human agreement (D39).

    The labels of record are the human labels if every sampled pair has one, else Claude's,
    with the human's final calls on disagreements (ADJUDICATED_PATH) applied on top. A second
    set of estimates also substitutes the blind human answers where they exist. Agreement is always
    computed on the blind answers, never the adjudicated ones.
    """
    sample = read_jsonl(SAMPLE_PATH)
    human = current_labels(LABELS_PATH)
    claude = current_labels(CLAUDE_LABELS_PATH)
    adjudicated = {row["pair_id"]: row["label"] for row in read_jsonl(ADJUDICATED_PATH)}
    check = read_check(CHECK_PATH)
    pools = {k: len(v) for k, v in hard_case_pools(records).items()} if records else None
    if not sample:
        return {"status": "TBD: no sample drawn", "hard_case_pool_sizes": pools}

    def counts(labels):
        answered = [labels[row["pair_id"]] for row in sample if row["pair_id"] in labels]
        return {"answered": len(answered)} | dict(Counter(answered))

    human_done = all(row["pair_id"] in human for row in sample)
    primary, base = ("dhanush", human) if human_done else ("claude", claude)
    labels = base | adjudicated
    discussed = [row["pair_id"] for row in read_jsonl(DISCUSSED_PATH)]

    def check_agreement(pairs):
        return (
            ev.agreement(
                {p: claude[p] for p in pairs if p in claude},
                {p: human[p] for p in pairs if p in human},
            )
            if pairs
            else None
        )

    out = {
        "sampled": len(sample),
        "labels_of_record": primary,
        "adjudications_applied": {p: a for p, a in adjudicated.items() if base.get(p) != a},
        "label_counts": {"claude": counts(claude), "dhanush": counts(human)},
        "check_subset": {
            "size": len(check),
            "answered_by_dhanush": sum(1 for p in check if p in human),
            "agreement_claude_vs_dhanush": check_agreement(check),
            "discussed_while_labeling": [p for p in check if p in discussed],
            "agreement_blind_pairs_only": check_agreement([p for p in check if p not in discussed]),
        },
        "hard_case_pool_sizes": pools,
    }
    if not any(row["pair_id"] in labels for row in sample):
        return {"status": "TBD: not labeled yet"} | out
    out["status"] = "complete" if all(row["pair_id"] in labels for row in sample) else "partial"
    out["estimates"] = _estimates(sample, labels, config)
    if primary == "claude" and human:
        merged = claude | {p: a for p, a in human.items() if a in ("y", "n")} | adjudicated
        out["estimates_claude_with_dhanush_overrides"] = _estimates(sample, merged, config)
    return out


def _estimates(sample, labels, config) -> dict:
    candidates = [row for row in sample if row["design"] == "candidates"]
    rows, skipped = ev.labeled_pairs(candidates, labels)
    t_f, t_e = config.fuzzy.threshold, config.embed.threshold
    exact = {p: None for p in EXACT_PASSES}
    rules = {
        "exact": ev.predicate(exact),
        "fuzzy": ev.predicate({"fuzzy": t_f}),
        "embed": ev.predicate({"embed": t_e}),
    }
    cumulative = {
        "exact": ev.predicate(exact),
        "exact+fuzzy": ev.predicate(exact | {"fuzzy": t_f}),
        "exact+fuzzy+embed": ev.predicate(exact | {"fuzzy": t_f, "embed": t_e}),
        # What the pipeline merges (D38).
        "exact+fuzzy+embed, DOI veto": ev.predicate(
            exact | {"fuzzy": t_f, "embed": t_e}, veto=True
        ),
    }
    per_stratum = defaultdict(Counter)
    population = {}
    for r in rows:
        per_stratum[r.stratum]["y" if r.duplicate else "n"] += 1
        population[r.stratum] = r.stratum_size
    return {
        "candidates_labeled": len(rows),
        "candidates_skipped": skipped,
        "interval95_method": "posterior_interval (D40): Jeffreys Beta per stratum and flag cell, "
        "unlabeled pairs simulated, 4000 draws, seed 0, ends widened to reach the estimate",
        "per_stratum": {
            k: dict(v) | {"candidate_pairs": population[k]} for k, v in sorted(per_stratum.items())
        },
        "per_pass": {
            k: ev.weighted_pr(rows, f) | {"interval95": ev.posterior_interval(rows, f)}
            for k, f in rules.items()
        },
        "cumulative": {
            k: ev.weighted_pr(rows, f) | {"interval95": ev.posterior_interval(rows, f)}
            for k, f in cumulative.items()
        },
        "sweep": {
            name: [
                {"threshold": t} | ev.weighted_pr(rows, ev.predicate({name: t}))
                for t in ev.grid(getattr(config, name).floor)
            ]
            for name in ("fuzzy", "embed")
        },
        "hard_cases": ev.hard_case_table(
            sample, labels, rules | {"any": cumulative["exact+fuzzy+embed, DOI veto"]}
        ),
    }


def clusters_section(conn, records) -> dict:
    rows = conn.execute("SELECT record_id, cluster_id FROM dedup_clusters").fetchall()
    members = defaultdict(list)
    for rid, cid in rows:
        members[cid].append(rid)
    sizes = Counter(len(v) for v in members.values())
    titles = {r.id: r.title for r in records}
    largest = sorted(members.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
    return {
        "records": len(rows),
        "clusters": len(members),
        "records_removed_as_duplicates": len(rows) - len(members),
        "size_distribution": {str(k): v for k, v in sorted(sizes.items())},
        "largest": [{"size": len(ids), "canonical_title": titles.get(cid)} for cid, ids in largest],
    }


def examples_section(conn, records, passes, config) -> dict:
    """Deterministic picks of real records for worked examples of the dedup techniques."""
    by_id = {r.id: r for r in records}
    out: dict = {}
    fuzzy = passes.get("fuzzy", {})
    near = sorted(
        (
            p
            for p, s in fuzzy.items()
            if 0.9 <= s < 1.0 and by_id[p[0]].source != by_id[p[1]].source
        ),
        key=lambda p: (-fuzzy[p], p),
    )
    if near:
        a, b = by_id[near[0][0]], by_id[near[0][1]]
        out["fuzzy_match"] = {
            "a": {"source_id": a.source_id, "title": a.title, "title_key": a.title_key},
            "b": {"source_id": b.source_id, "title": b.title, "title_key": b.title_key},
            "rapidfuzz_ratio": round(title_score(a, b), 4),
            "threshold": config.fuzzy.threshold,
            "first_authors": [a.first_author, b.first_author],
            "years": [a.year, b.year],
        }
        keys = blocking_keys(a)
        block = [r for r in records if keys[0] in blocking_keys(r)]
        out["blocking_key"] = {
            "record": a.source_id,
            "keys": keys,
            "block_size_for_first_key": len(block),
            "pairs_compared_in_block": len(block) * (len(block) - 1) // 2,
            "pairs_without_blocking": len(records) * (len(records) - 1) // 2,
        }
    cluster_rows = conn.execute(
        "SELECT cluster_id, array_agg(record_id ORDER BY record_id) FROM dedup_clusters"
        " GROUP BY cluster_id HAVING count(*) = 3 ORDER BY cluster_id LIMIT 1"
    ).fetchall()
    if cluster_rows:
        cid, ids = cluster_rows[0]
        members = set(ids)
        merges = [
            {"a": by_id[a].source_id, "b": by_id[b].source_id, "pass": name, "score": s}
            for name, pairs in sorted(passes.items())
            for (a, b), s in sorted(pairs.items())
            if a in members and b in members
        ]
        out["three_record_cluster"] = {
            "canonical": by_id[cid].source_id,
            "members": [
                {
                    "source_id": by_id[i].source_id,
                    "title": by_id[i].title,
                    "pmid": by_id[i].pmid,
                    "doi": by_id[i].doi,
                    "abstract_chars": len(by_id[i].abstract or ""),
                }
                for i in ids
            ],
            "pairs": merges,
        }
    return out


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _interval(iv: list[float]) -> str:
    return f"{iv[0]:.3f}–{iv[1]:.3f}"


def _interval_end_note(rows: list[dict]) -> str:
    """Why the point estimates sit at an interval end (evaluate.posterior_interval, D40).

    Compared at the three decimals the table shows: where the simulated end lands just past the
    estimate (0.9882 against 0.98814 for "+ embedding" precision), no widening happened, but the
    reader still sees the estimate at the top.
    """
    note = (
        "Each simulated draw gives the unlabeled pairs some chance of being a wrong merge or a "
        "missed duplicate, even in cells where every label agreed, so the simulated interval tends "
        "to sit below the weighted estimate; where it falls short, its end is widened to reach "
        "the estimate."
    )
    at_top = all(
        r[m] is not None and _f(r[m]) == _f(r["interval95"][m][1])
        for r in rows
        for m in ("precision", "recall")
    )
    if not at_top:
        return note
    return note + " That is why each estimate below sits at the top of its interval."


SILVER_LABELS = {"exact_doi": "Exact DOI", "fuzzy": "Fuzzy title", "embed": "Embedding (bge-small)"}
HAND_LABELS = {
    "exact": "Exact (DOI or PMID)",
    "exact+fuzzy": "+ fuzzy title",
    "exact+fuzzy+embed": "+ embedding",
    "exact+fuzzy+embed, DOI veto": "+ DOI veto: **the final merge**",
}


def readme_table(d: dict) -> str:
    """README block for results/dedup.json: silver set (in-sample), hand sample, clusters."""
    c, s, h = d["corpus"], d["silver"], d["hand_labels"]
    t = s["thresholds_used"]
    thresholds = {"exact_doi": "n/a", "fuzzy": f"{t['fuzzy']:.2f}", "embed": f"{t['embed']:.2f}"}
    n_records = sum(c["records"].values())
    lines = [
        f"Corpus: {c['records']['pubmed']:,} PubMed and {c['records']['europepmc']:,} Europe PMC "
        f"records published in 2025 (D30), {n_records:,} in all.",
        "",
        f"**PMID silver set (in-sample).** {s['positive_pairs']:,} known duplicate pairs: a PubMed "
        "record and its Europe PMC copy share a PMID. Scored over the "
        f"{s['domain_records']:,} records that carry a PMID, with the passes blind to PMIDs (the "
        "exact pass matches DOIs only). I chose the fuzzy and embedding thresholds (D35) and the "
        "DOI veto (D38) on this set, and its positives are the easy case, two database copies of "
        "one record, so these numbers are in-sample and optimistic.",
        "",
        "| Pass | Threshold | Pairs flagged | Precision | Recall | Cumulative precision "
        "| Cumulative recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for p, cum in zip(SILVER_LABELS, s["cumulative_id_blind"], strict=True):
        r, u = s["per_pass"][p], cum["after_union_find"]
        lines.append(
            f"| {SILVER_LABELS[p]} | {thresholds[p]} | {r['predicted']:,} | {_f(r['precision'])} "
            f"| {_f(r['recall'])} | {_f(u['precision'])} | {_f(u['recall'])} |"
        )
    v = s["with_doi_veto"]["after_union_find"]
    lines += [
        f"| All three with the DOI veto (as merged) | | {v['predicted']:,} | | "
        f"| {_f(v['precision'])} | {_f(v['recall'])} |",
        "",
        "Cumulative columns count every pair inside a cluster after union-find, so they include "
        f"pairs no pass flagged directly. The veto dropped {s['with_doi_veto']['pairs_vetoed']} "
        f"pairs. Blocking recall of the fuzzy pass: {_f(s['blocking_recall'])}.",
        "",
    ]

    e = h["estimates"]
    check = h["check_subset"]
    agree = check["agreement_claude_vs_dhanush"]
    blind = check["agreement_blind_pairs_only"]
    strata = e["per_stratum"]
    lines += [
        f"**Labeled sample (out of sample).** {e['candidates_labeled']} candidate pairs drawn "
        f"after the thresholds were fixed, from {len(strata)} strata (exact, and score bands of "
        "the fuzzy and embedding passes), and weighted back to all candidate pairs (D37). "
        f"Labeled by Claude, {check['size']} checked by hand: my labels agreed with Claude's on "
        f"{agree['agree']} of {agree['both_y_or_n']} pairs ({agree['percent_agreement']:.0%}, "
        f"Cohen's kappa {agree['cohens_kappa']:.2f}), and on {blind['agree']} of the "
        f"{blind['both_y_or_n']} I labeled blind (kappa {blind['cohens_kappa']:.2f}); the other "
        f"{len(check['discussed_while_labeling'])} were discussed while I labeled (D39). "
        "Intervals are 95% posterior intervals (D40). "
        + _interval_end_note([e["cumulative"][k] for k in HAND_LABELS]),
        "",
        "| Merge rule (cumulative) | Labeled pairs flagged | Precision | 95% interval | Recall "
        "| 95% interval |",
        "|---|---|---|---|---|---|",
    ]
    for k, label in HAND_LABELS.items():
        r = e["cumulative"][k]
        lines.append(
            f"| {label} | {r['labeled_flagged']} | {_f(r['precision'])} "
            f"| {_interval(r['interval95']['precision'])} | {_f(r['recall'])} "
            f"| {_interval(r['interval95']['recall'])} |"
        )
    full, final = (
        e["cumulative"]["exact+fuzzy+embed"],
        e["cumulative"]["exact+fuzzy+embed, DOI veto"],
    )
    vetoed = full["labeled_flagged"] - final["labeled_flagged"]
    vetoed_dup = full["labeled_flagged_duplicates"] - final["labeled_flagged_duplicates"]
    big = sorted(strata.items(), key=lambda kv: -kv[1]["candidate_pairs"])[:2]
    lines += [
        "",
        "Recall's lower bound is low because the two largest strata hold most candidate pairs "
        "and few labels: "
        + "; ".join(
            f"`{k}` has {v['candidate_pairs']:,} pairs, {v.get('y', 0) + v.get('n', 0)} labeled, "
            f"{v.get('y', 0)} of them duplicates"
            for k, v in big
        )
        + ". The sample cannot rule out duplicates hiding there, so the silver set and the hard "
        "cases below are the better recall evidence. In the sample the DOI veto "
        f"removed {vetoed} flagged pairs: {vetoed - vetoed_dup} labeled not duplicates and "
        f"{vetoed_dup} labeled duplicates (Portuguese and English versions of one article, and one "
        "article registered under two DOIs).",
        "",
        "Hard cases (D37): every sampled pair that matches a hard-case rule, whichever design "
        "drew it, unweighted, scored against the final merge.",
        "",
        "| Case | Pairs labeled | Duplicates | False merges | Duplicates missed |",
        "|---|---|---|---|---|",
    ]
    hard_labels = {
        "preprint_vs_published": "Preprint and published version",
        "same_author_year": "Same first author and year",
        "erratum_or_comment": "Erratum or comment and its article",
    }
    for k, label in hard_labels.items():
        r = e["hard_cases"][k]
        lines.append(
            f"| {label} | {r['sampled']} | {r['y']} | {r['false_merges']} "
            f"| {r['missed_duplicates']} |"
        )
    pools = h["hard_case_pool_sizes"]
    cl = d["clusters"]
    sizes = cl["size_distribution"]
    lines += [
        "",
        f"The corpus has {pools['conference_vs_journal']} conference-abstract and journal-paper "
        "pairs, so that case is untested.",
        "",
        f"Clusters: {cl['records']:,} records form {cl['clusters']:,} clusters, removing "
        f"{cl['records_removed_as_duplicates']:,} records as duplicates. Cluster sizes: "
        + ", ".join(f"{v:,} of size {k}" for k, v in sizes.items())
        + ".",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate dedup; write results/dedup.json.")
    parser.add_argument("--min-precision", type=float, default=0.99)
    args = parser.parse_args(argv)
    config = load_config()
    with connect() as conn:
        records = fetch_records(conn)
        if not records:
            print("corpus_records is empty; run evidence.ingest.corpus load first")
            return 1
        passes = _pass_pairs(conn)
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        result = {
            "generated_by": "eval/dedup.py",
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "config": config.model_dump(),
            "corpus": corpus_section(records, RawStore()),
            "pairs_stored": {k: len(v) for k, v in sorted(passes.items())},
            "silver": silver_section(records, passes, config, args.min_precision),
            "hnsw": hnsw_section(conn, passes, config),
            "hand_labels": hand_label_section(config, records),
            "clusters": clusters_section(conn, records),
            "examples": examples_section(conn, records, passes, config),
        }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
