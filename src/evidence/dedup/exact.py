"""Pass 1: exact match on normalized DOI or PMID (both normalized by `Record`, D16)."""

from collections import defaultdict
from itertools import combinations

from evidence.dedup.records import DedupRecord, Pair, pair


def exact_pairs(records: list[DedupRecord], field: str) -> dict[Pair, float]:
    """Every pair of records sharing a non-empty `field` ('doi' or 'pmid'), scored 1.0.

    A key shared by n records yields n(n-1)/2 pairs. Fragile: a DOI reused across distinct
    items (a supplement DOI on every abstract in it) links them all; such groups show up as
    large clusters in the eval's cluster-size table.
    """
    if field not in ("doi", "pmid"):
        raise ValueError(f"exact match is on doi or pmid, not {field!r}")
    groups: dict[str, list[int]] = defaultdict(list)
    for r in records:
        key = getattr(r, field)
        if key:
            groups[key].append(r.id)
    return {pair(a, b): 1.0 for ids in groups.values() for a, b in combinations(ids, 2)}
