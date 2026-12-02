"""Stratified sample of candidate pairs for hand labeling, plus deliberate hard cases.

Two designs, kept apart because they answer different questions:

- "candidates": every pair any pass stored (the union U of dedup_pairs) is put in exactly one
  stratum: "exact" if an exact pass found it, else a fuzzy score band if fuzzy found it, else
  an embedding score band. Each stratum is sampled uniformly. A labeled pair then stands for
  stratum_size / labeled_in_stratum pairs of U, which is its weight in the precision and recall
  estimates (eval/dedup.py), so a 20-pair sample of a 3,000-pair band counts 150x.
- "hard_case": pairs picked by rule because they are easy to get wrong. Three kinds are hard
  negatives (usually not the same paper): same first author and year with a different title, a
  conference abstract and a journal paper by the same first author, and an erratum, comment, or
  retraction notice and the article it concerns. One kind is a hard positive under D33: a
  preprint and its published version, linked by Europe PMC ("Preprint of"). These pairs may lie
  outside U; they test whether the passes merge what they should not, and any real duplicate
  among them that no pass proposed is a recall miss.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import psycopg
from rapidfuzz import fuzz

from evidence.dedup.records import DedupRecord, Pair, pair

EXACT_PASSES = ("exact_doi", "exact_pmid")
HARD_KINDS = (
    "same_author_year",
    "conference_vs_journal",
    "erratum_or_comment",
    "preprint_vs_published",
)
# Publication types that mark a conference abstract (PubMed "Congress"; Europe PMC and
# publisher-supplied variants).
CONFERENCE_TYPES = {"congress", "meeting abstract", "conference paper", "conference abstract"}
# Relations (PubMed CommentsCorrections, Europe PMC commentCorrectionList) between a notice
# (erratum, comment, retraction, expression of concern) and its article, in either direction:
# the article carries "ErratumIn -> notice", the notice "ErratumFor -> article". In this corpus
# almost all links are the "In" kind, because the notices themselves rarely match the query.
NOTICE_RELATIONS = {
    f"{kind}{sep}{direction}"
    for kind in ("erratum", "comment", "retraction", "expressionofconcern", "expression of concern")
    for direction in ("in", "for", "on", "of")
    for sep in ("", " ")
}
PREPRINT_RELATIONS = {"preprint of", "preprintof", "preprint in", "preprintin"}


def band_edges(floor: float, threshold: float) -> list[float]:
    """Two bands below the decision threshold and two above, so the sample brackets it."""
    return sorted(
        {
            round(floor, 4),
            round((floor + threshold) / 2, 4),
            round(threshold, 4),
            round((threshold + 1) / 2, 4),
        }
    )


def band(score: float, edges: list[float]) -> str:
    """'[lo,hi)' label for a score; the last band is closed at 1."""
    for lo, hi in zip(edges, edges[1:], strict=False):
        if lo <= score < hi:
            return f"[{lo:.4g},{hi:.4g})"
    if score >= edges[-1]:
        return f"[{edges[-1]:.4g},1]"
    raise ValueError(f"score {score} is below the lowest edge {edges[0]}")


def candidate_scores(conn: psycopg.Connection) -> dict[Pair, dict[str, float]]:
    out: dict[Pair, dict[str, float]] = defaultdict(dict)
    for a, b, p, s in conn.execute("SELECT record_a, record_b, pass, score FROM dedup_pairs"):
        out[(a, b)][p] = s
    return dict(out)


def stratum(scores: dict[str, float], fuzzy_edges: list[float], embed_edges: list[float]) -> str:
    if any(p in scores for p in EXACT_PASSES):
        return "exact"
    if "fuzzy" in scores:
        return "fuzzy " + band(scores["fuzzy"], fuzzy_edges)
    return "embed " + band(scores["embed"], embed_edges)


def allocate(sizes: dict[str, int], total: int, fixed: dict[str, int] | None = None) -> dict:
    """Split `total` across strata as evenly as possible, never more than a stratum holds.

    `fixed` pins some strata to a set count (capped by size). What a small stratum cannot use
    is handed to the others, one at a time in name order, so the result is deterministic.
    """
    fixed = fixed or {}
    alloc = {s: min(n, fixed[s]) for s, n in sizes.items() if s in fixed}
    rest = sorted(s for s in sizes if s not in fixed)
    remaining = total - sum(alloc.values())
    alloc |= {s: 0 for s in rest}
    while remaining > 0:
        open_strata = [s for s in rest if alloc[s] < sizes[s]]
        if not open_strata:
            break
        for s in open_strata:
            if remaining == 0:
                break
            alloc[s] += 1
            remaining -= 1
    return alloc


@dataclass
class SampledPair:
    pair: Pair
    design: str  # "candidates" or "hard_case"
    stratum: str
    stratum_size: int
    scores: dict[str, float]


def sample_candidates(
    scores: dict[Pair, dict[str, float]],
    fuzzy_edges: list[float],
    embed_edges: list[float],
    total: int,
    exact_n: int,
    rng: random.Random,
) -> list[SampledPair]:
    by_stratum: dict[str, list[Pair]] = defaultdict(list)
    for p in sorted(scores):
        by_stratum[stratum(scores[p], fuzzy_edges, embed_edges)].append(p)
    sizes = {s: len(ps) for s, ps in by_stratum.items()}
    alloc = allocate(sizes, total, fixed={"exact": exact_n})
    out = []
    for s in sorted(by_stratum):
        for p in rng.sample(by_stratum[s], alloc[s]):
            out.append(SampledPair(p, "candidates", s, sizes[s], scores[p]))
    return out


def _is_conference(r: DedupRecord) -> bool:
    return any(t.casefold() in CONFERENCE_TYPES for t in r.pub_types)


def hard_case_pools(records: list[DedupRecord]) -> dict[str, list[Pair]]:
    """All pairs matching each hard-negative rule (before sampling)."""
    pools: dict[str, set[Pair]] = {k: set() for k in HARD_KINDS}
    by_author_year: dict[tuple, list[DedupRecord]] = defaultdict(list)
    by_author: dict[str, list[DedupRecord]] = defaultdict(list)
    for r in records:
        if r.surname_key:
            by_author[r.surname_key].append(r)
            if r.year is not None:
                by_author_year[(r.surname_key, r.year)].append(r)
    for group in by_author_year.values():
        for a, b in combinations(group, 2):
            if fuzz.ratio(a.title_key, b.title_key) < 60:
                pools["same_author_year"].add(pair(a.id, b.id))
    for group in by_author.values():
        for a, b in combinations(group, 2):
            if _is_conference(a) == _is_conference(b):
                continue
            if a.year is not None and b.year is not None and abs(a.year - b.year) > 1:
                continue
            if fuzz.token_set_ratio(a.title_key, b.title_key) >= 50:
                pools["conference_vs_journal"].add(pair(a.id, b.id))
    by_pmid = defaultdict(list)
    for r in records:
        if r.pmid:
            by_pmid[r.pmid].append(r)
    for r in records:
        for relation, target in r.links or []:
            rel = relation.casefold()
            kind = (
                "erratum_or_comment"
                if rel in NOTICE_RELATIONS
                else "preprint_vs_published"
                if rel in PREPRINT_RELATIONS
                else None
            )
            if kind is None:
                continue
            for t in by_pmid.get(str(target), []):
                if t.id != r.id:
                    pools[kind].add(pair(r.id, t.id))
    return {k: sorted(v) for k, v in pools.items()}


def sample_hard_cases(
    pools: dict[str, list[Pair]],
    scores: dict[Pair, dict[str, float]],
    total: int,
    rng: random.Random,
    exclude: set[Pair],
) -> list[SampledPair]:
    """Up to `total` pairs from the hard-negative pools, skipping pairs already sampled."""
    pools = {k: [p for p in v if p not in exclude] for k, v in pools.items()}
    alloc = allocate({k: len(v) for k, v in pools.items()}, total)
    out, taken = [], set()
    for kind in HARD_KINDS:
        available = [p for p in pools[kind] if p not in taken]
        for p in rng.sample(available, min(alloc[kind], len(available))):
            taken.add(p)
            out.append(SampledPair(p, "hard_case", kind, len(pools[kind]), scores.get(p, {})))
    return out
