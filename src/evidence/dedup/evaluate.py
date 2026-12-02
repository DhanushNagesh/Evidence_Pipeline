"""Precision and recall of the dedup passes on the silver set and on the hand labels.

Silver set. Only records that carry a PMID are in its domain. Two such records are a known
duplicate pair if their PMIDs match (in practice a PubMed record and its Europe PMC copy) and a
known non-duplicate pair if the PMIDs differ. The fuzzy and embedding passes never read PMIDs or
DOIs, so scoring them against this set is "ID-blind". Caveats: the positives are easy (both
copies come from the same MEDLINE metadata), preprints and other records without PMIDs are
outside it, and the rare PubMed record that duplicates another PubMed record counts as a false
positive here.

Hand labels. Pairs from the "candidates" design are weighted by stratum_size / labeled pairs in
the stratum (Hajek estimator), so each estimate is about all candidate pairs, not just the
sample. Skipped pairs are dropped before weighting, which assumes skips are random within a
stratum. Recall from hand labels is relative to the duplicates among stored candidate pairs:
a duplicate no pass ever proposed cannot be counted (the hard-case table reports those).
Intervals come from posterior_interval (D40).
"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from evidence.dedup.cluster import doi_conflict
from evidence.dedup.records import DedupRecord, Pair, pair

Scores = dict[str, float]


def silver_positives(records: list[DedupRecord]) -> set[Pair]:
    groups: dict[str, list[int]] = defaultdict(list)
    for r in records:
        if r.pmid:
            groups[r.pmid].append(r.id)
    return {pair(a, b) for ids in groups.values() for a, b in combinations(ids, 2)}


def silver_domain(records: list[DedupRecord]) -> set[int]:
    return {r.id for r in records if r.pmid}


def ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def pr(predicted: Iterable[Pair], positives: set[Pair], domain: set[int]) -> dict:
    """Pairwise precision and recall of `predicted` on the silver set."""
    pred = {p for p in predicted if p[0] in domain and p[1] in domain}
    tp = len(pred & positives)
    return {
        "predicted": len(pred),
        "tp": tp,
        "fp": len(pred) - tp,
        "fn": len(positives) - tp,
        "precision": ratio(tp, len(pred)),
        "recall": ratio(tp, len(positives)),
    }


def at_threshold(pairs: dict[Pair, float], threshold: float) -> set[Pair]:
    return {p for p, s in pairs.items() if s >= threshold}


def grid(floor: float, step: float = 0.01) -> list[float]:
    n = int(round((1.0 - floor) / step))
    return [round(floor + i * step, 4) for i in range(n + 1)]


def sweep(
    pairs: dict[Pair, float], positives: set[Pair], domain: set[int], thresholds: list[float]
) -> list[dict]:
    return [{"threshold": t} | pr(at_threshold(pairs, t), positives, domain) for t in thresholds]


def select_threshold(rows: list[dict], min_precision: float) -> float | None:
    """Lowest threshold at which precision, and precision at every higher threshold, is at
    least min_precision. A threshold with no predictions has no precision and does not break
    the run. None if even the highest threshold fails."""
    chosen = None
    for row in sorted(rows, key=lambda r: -r["threshold"]):
        p = row["precision"]
        if p is not None and p < min_precision:
            break
        chosen = row["threshold"]
    return chosen


def cluster_pairs(assignment: dict[int, tuple[int, bool]]) -> set[Pair]:
    """Every pair of records that share a cluster (the transitive closure of the merges)."""
    members: dict[int, list[int]] = defaultdict(list)
    for rid, (cid, _) in assignment.items():
        members[cid].append(rid)
    return {pair(a, b) for ids in members.values() for a, b in combinations(sorted(ids), 2)}


# Hand labels


@dataclass
class LabeledPair:
    pair_id: str
    design: str
    stratum: str
    stratum_size: int
    scores: Scores
    duplicate: bool
    doi_conflict: bool = False


def labeled_pairs(sample: list[dict], labels: dict[str, str]) -> tuple[list[LabeledPair], int]:
    """Sampled pairs answered y or n, and the number answered skip."""
    out, skipped = [], 0
    for row in sample:
        answer = labels.get(row["pair_id"])
        if answer == "skip":
            skipped += 1
        if answer not in ("y", "n"):
            continue
        out.append(
            LabeledPair(
                row["pair_id"],
                row["design"],
                row["stratum"],
                row["stratum_size"],
                row["scores"],
                answer == "y",
                doi_conflict(row["a"], row["b"]) if "a" in row else False,
            )
        )
    return out, skipped


def stratum_weights(rows: list[LabeledPair]) -> list[float]:
    n = defaultdict(int)
    for r in rows:
        n[r.stratum] += 1
    return [r.stratum_size / n[r.stratum] for r in rows]


def predicate(
    passes: dict[str, float | None], veto: bool = False
) -> Callable[[Scores, bool], bool]:
    """True if any listed pass accepts the pair. A None threshold means 'any score' (exact).

    With veto=True a pair whose records have conflicting DOIs (D38) is accepted only by an
    exact pass, matching how the pipeline builds clusters.
    """

    def accepts(scores: Scores, conflict: bool = False) -> bool:
        return any(
            p in scores and (t is None or scores[p] >= t) and (t is None or not (veto and conflict))
            for p, t in passes.items()
        )

    return accepts


def weighted_pr(rows: list[LabeledPair], accepts: Callable[..., bool]) -> dict:
    weights = stratum_weights(rows)
    flagged = [
        (w, r) for w, r in zip(weights, rows, strict=True) if accepts(r.scores, r.doi_conflict)
    ]
    w_flagged = sum(w for w, _ in flagged)
    w_flagged_dup = sum(w for w, r in flagged if r.duplicate)
    w_dup = sum(w for w, r in zip(weights, rows, strict=True) if r.duplicate)
    return {
        "labeled_flagged": len(flagged),
        "labeled_flagged_duplicates": sum(r.duplicate for _, r in flagged),
        "est_pairs_flagged": round(w_flagged, 1),
        "precision": w_flagged_dup / w_flagged if w_flagged else None,
        "recall": w_flagged_dup / w_dup if w_dup else None,
    }


def posterior_interval(
    rows: list[LabeledPair],
    accepts: Callable[..., bool],
    draws: int = 4000,
    seed: int = 0,
) -> dict:
    """95% equal-tailed interval for weighted precision and recall over all candidate pairs.

    Each draw fills in the pairs nobody labeled, stratum by stratum. They split into flagged and
    unflagged in proportions drawn from a Dirichlet over the cells the labeled pairs occupy, and
    each cell's duplicate rate is drawn from Beta(dups + 0.5, non-dups + 0.5) (Jeffreys prior).
    Resampling only the labeled pairs (a bootstrap) gives a stratum where every label agrees no
    uncertainty at all: 21 "n" out of 8,974 pairs would pin that stratum at 0 duplicates. Here
    it still allows some, and a stratum labeled in full adds none.

    A Jeffreys draw is never exactly 0 or 1, so when every label in a cell agrees the
    equal-tailed interval can exclude the point estimate (weighted_pr). Each end is therefore
    widened to reach the point estimate, as the modified Jeffreys interval for one binomial sets
    its lower limit to 0 when x = 0 (Brown, Cai and DasGupta 2001).
    """
    rng = np.random.default_rng(seed)
    tp, flagged, dups = np.zeros(draws), np.zeros(draws), np.zeros(draws)
    by_stratum: dict[str, list[LabeledPair]] = defaultdict(list)
    for r in rows:
        by_stratum[r.stratum].append(r)
    for group in by_stratum.values():
        cells: dict[bool, list[int]] = defaultdict(lambda: [0, 0])  # flagged -> [y, n]
        for r in group:
            cells[accepts(r.scores, r.doi_conflict)][0 if r.duplicate else 1] += 1
        keys = list(cells)
        unseen = max(group[0].stratum_size - len(group), 0)
        shares = rng.dirichlet([sum(cells[k]) for k in keys], size=draws)
        unseen_by_cell = rng.multinomial(unseen, shares)
        for j, key in enumerate(keys):
            y, n = cells[key]
            rate = rng.beta(y + 0.5, n + 0.5, size=draws)
            cell_dups = y + rng.binomial(unseen_by_cell[:, j], rate)
            dups += cell_dups
            if key:
                tp += cell_dups
                flagged += y + n + unseen_by_cell[:, j]

    point = weighted_pr(rows, accepts)

    def interval(num, den, estimate):
        ok = den > 0
        if not ok.any():
            return None
        lo, hi = np.quantile(num[ok] / den[ok], [0.025, 0.975])
        if estimate is not None:
            lo, hi = min(lo, estimate), max(hi, estimate)
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "precision": interval(tp, flagged, point["precision"]),
        "recall": interval(tp, dups, point["recall"]),
    }


def agreement(first: dict[str, str], second: dict[str, str]) -> dict:
    """Agreement between two labelers on the pairs both answered y or n.

    Cohen's kappa corrects raw agreement for chance: if both said "y" to 70% of pairs at
    random they would agree 0.7*0.7 + 0.3*0.3 = 58% of the time, so kappa = (observed - 0.58) /
    (1 - 0.58). It is None when chance agreement is 1 (both gave one answer to everything).
    """
    both = [p for p in first if p in second]
    yn = [p for p in both if first[p] in ("y", "n") and second[p] in ("y", "n")]
    cells = {f"{a}{b}": 0 for a in "yn" for b in "yn"}
    for p in yn:
        cells[first[p] + second[p]] += 1
    n = len(yn)
    observed = (cells["yy"] + cells["nn"]) / n if n else None
    kappa = None
    if n:
        p1 = (cells["yy"] + cells["yn"]) / n
        p2 = (cells["yy"] + cells["ny"]) / n
        chance = p1 * p2 + (1 - p1) * (1 - p2)
        kappa = (observed - chance) / (1 - chance) if chance < 1 else None
    return {
        "both_answered": len(both),
        "both_y_or_n": n,
        "skipped_by_either": len(both) - n,
        "agree": cells["yy"] + cells["nn"],
        "percent_agreement": observed,
        "cohens_kappa": kappa,
        "confusion": {
            "first_y_second_y": cells["yy"],
            "first_y_second_n": cells["yn"],
            "first_n_second_y": cells["ny"],
            "first_n_second_n": cells["nn"],
        },
        "disagreements": sorted(p for p in yn if first[p] != second[p]),
    }


def hard_case_table(
    sample: list[dict], labels: dict[str, str], accepts: dict[str, Callable[..., bool]]
) -> dict:
    """Per hard-negative kind: answers, which passes would merge them, and what that costs.

    Counts every sampled pair matching a hard-negative rule (its `hard_kinds`), whether the
    hard-negative design or the candidate design drew it. Unweighted counts.
    """
    out: dict[str, dict] = {}
    any_pass = accepts["any"]
    for row in sample:
        kinds = row.get("hard_kinds") or ([row["stratum"]] if row["design"] == "hard_case" else [])
        for kind in kinds:
            _tally(out, kind, row, labels, accepts, any_pass)
    for t in out.values():
        t["flagged_by"] = dict(t["flagged_by"])
    return out


def _tally(out, kind, row, labels, accepts, any_pass) -> None:
    t = out.setdefault(
        kind,
        {
            "sampled": 0,
            "drawn_as_hard_case": 0,
            "y": 0,
            "n": 0,
            "skip": 0,
            "unlabeled": 0,
            "flagged_by": defaultdict(int),
            "false_merges": 0,
            "missed_duplicates": 0,
        },
    )
    t["sampled"] += 1
    t["drawn_as_hard_case"] += row["design"] == "hard_case"
    answer = labels.get(row["pair_id"], "unlabeled")
    t[answer] += 1
    conflict = doi_conflict(row["a"], row["b"]) if "a" in row else False
    for name, fn in accepts.items():
        if name != "any" and fn(row["scores"], conflict):
            t["flagged_by"][name] += 1
    merged = any_pass(row["scores"], conflict)
    t["false_merges"] += merged and answer == "n"
    t["missed_duplicates"] += (not merged) and answer == "y"
