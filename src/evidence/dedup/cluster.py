"""Union-find clustering of accepted duplicate pairs, and the canonical-record rule.

Union-find makes duplication transitive: if A~B and B~C are accepted, A, B, C form one cluster
even if A and C were never compared. That is what lets three records found by different passes
merge, and also how a single bad pair can chain two unrelated clusters together; the eval
reports cluster sizes so long chains are visible.
"""

from collections import defaultdict
from collections.abc import Iterable

from evidence.dedup.records import DedupRecord, Pair

SOURCE_PRIORITY = {"pubmed": 0, "europepmc": 1}
# DOI prefixes of preprint servers: bioRxiv/medRxiv, Research Square, SSRN, Preprints.org,
# OSF, arXiv, Authorea. A preprint has its own DOI, so a DOI mismatch says nothing about it
# (D33, D38).
PREPRINT_DOI_PREFIXES = (
    "10.1101/",
    "10.21203/",
    "10.2139/",
    "10.20944/",
    "10.31219/",
    "10.48550/",
    "10.22541/",
)


def is_preprint(source_id: str, pub_types: list[str], doi: str | None) -> bool:
    return (
        source_id.startswith("europepmc:PPR:")
        or any(t.casefold() == "preprint" for t in pub_types or [])
        or bool(doi and doi.startswith(PREPRINT_DOI_PREFIXES))
    )


def doi_conflict(a: dict | DedupRecord, b: dict | DedupRecord) -> bool:
    """Both records have DOIs, the DOIs differ, and neither is a preprint (D38).

    A DOI names one article, so two different DOIs mean two articles: this vetoes merges like
    "Segmentectomies Made Easy: left S3" vs "... right S3" (two papers, titles 0.99 alike).
    Accepts DedupRecords or label-sample snapshots (dicts with the same field names).
    """

    def get(r, field):
        return r[field] if isinstance(r, dict) else getattr(r, field)

    da, db = get(a, "doi"), get(b, "doi")
    if not da or not db or da == db:
        return False
    return not (
        is_preprint(get(a, "source_id"), get(a, "pub_types"), da)
        or is_preprint(get(b, "source_id"), get(b, "pub_types"), db)
    )


class UnionFind:
    def __init__(self, items: Iterable[int] = ()):
        self.parent: dict[int, int] = {}
        self.size: dict[int, int] = {}
        for item in items:
            self.add(item)

    def add(self, item: int) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = 1

    def find(self, item: int) -> int:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        # Path compression: point every node on the walk straight at the root.
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge the sets of a and b. Returns False if they were already one set."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True

    def groups(self) -> list[list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return [sorted(g) for g in out.values()]


def canonical_key(r: DedupRecord) -> tuple:
    """Sort key; the smallest record in a cluster is its canonical one.

    1. Has a PMID (MEDLINE metadata is curated, and PMIDs join to everything else).
    2. Longer abstract (more text for screening).
    3. Source priority: PubMed before Europe PMC (the primary source for MEDLINE records).
    4. source_id, so ties break the same way on every run.
    """
    return (
        r.pmid is None,
        -len(r.abstract or ""),
        SOURCE_PRIORITY.get(r.source, 99),
        r.source_id,
    )


def cluster(records: list[DedupRecord], pairs: Iterable[Pair]) -> dict[int, tuple[int, bool]]:
    """record id -> (cluster id, is canonical). The cluster id is the canonical record's id.

    Every record gets a row; a record with no accepted pair is its own one-member cluster.
    """
    by_id = {r.id: r for r in records}
    uf = UnionFind(by_id)
    for a, b in pairs:
        uf.union(a, b)
    out: dict[int, tuple[int, bool]] = {}
    for group in uf.groups():
        canon = min((by_id[i] for i in group), key=canonical_key).id
        for i in group:
            out[i] = (canon, i == canon)
    return out
