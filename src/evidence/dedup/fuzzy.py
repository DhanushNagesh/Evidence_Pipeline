"""Pass 2: fuzzy title match with blocking, year +-1, and first-author surname.

Comparing every pair of ~10K records is 50M comparisons; blocking compares only records that
share a block key. Two keys per record, and a pair is a candidate if it shares either:
  - "t:" + the first three title tokens ("robotic assisted radical"), and
  - "s:" + the first author's surname key ("obrien"), which catches retitled versions.
Within a block a pair is scored only if the years are within 1 (or either is missing) and the
surnames agree (or either is missing). The score is rapidfuzz `ratio` on the title keys,
scaled to [0, 1]: 1 - (Indel distance / total length).
"""

from collections import defaultdict
from itertools import combinations

from rapidfuzz import fuzz

from evidence.dedup.records import DedupRecord, Pair, pair

TITLE_TOKENS = 3


def blocking_keys(record: DedupRecord) -> list[str]:
    keys = []
    tokens = record.title_key.split()
    if tokens:
        keys.append("t:" + " ".join(tokens[:TITLE_TOKENS]))
    if record.surname_key:
        keys.append("s:" + record.surname_key)
    return keys


def compatible(a: DedupRecord, b: DedupRecord) -> bool:
    if a.year is not None and b.year is not None and abs(a.year - b.year) > 1:
        return False
    sa, sb = a.surname_key, b.surname_key
    return sa is None or sb is None or sa == sb


def title_score(a: DedupRecord, b: DedupRecord) -> float:
    return fuzz.ratio(a.title_key, b.title_key) / 100.0


def fuzzy_pairs(records: list[DedupRecord], floor: float) -> dict[Pair, float]:
    """Candidate pairs with title score >= floor. The floor only limits storage; the decision
    threshold is applied later, so the sweep can see scores below it."""
    blocks: dict[str, list[DedupRecord]] = defaultdict(list)
    for r in records:
        for key in blocking_keys(r):
            blocks[key].append(r)
    scored: dict[Pair, float] = {}
    for members in blocks.values():
        for a, b in combinations(members, 2):
            p = pair(a.id, b.id)
            if p in scored or not compatible(a, b):
                continue
            score = title_score(a, b)
            if score >= floor:
                scored[p] = round(score, 6)
    return scored


def blocked_together(a: DedupRecord, b: DedupRecord) -> bool:
    """Whether the blocking step would ever compare a and b (for measuring blocking recall)."""
    return bool(set(blocking_keys(a)) & set(blocking_keys(b))) and compatible(a, b)
