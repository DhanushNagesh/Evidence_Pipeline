"""A tiny synthetic SYNERGY+ source tree in the package's on-disk layout, for ingest tests.

Two reviews: `Abgaz_2023` (an official test review key) and `Fake_2020` (train). W1 is screened by
both. Between them, works cover every drop reason: not open access, too-short abstract, a labeled
work missing from the works files, and an exported work without a title.
"""

import csv
import json
import zipfile
from pathlib import Path

LONG_ABSTRACT = (
    "Robotic assisted surgery was compared with laparoscopic surgery in a randomized trial of "
    "adults with rectal cancer and outcomes were measured at one year"
)

TEST_KEY = "Abgaz_2023"
TRAIN_KEY = "Fake_2020"


def inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, word in enumerate(text.split()):
        index.setdefault(word, []).append(i)
    return index


def work(oid: str, title: str | None, *, oa: bool = True, abstract: str | None = LONG_ABSTRACT):
    return {
        "id": f"https://openalex.org/{oid}",
        "title": title,
        "publication_year": 2020,
        "open_access": {"is_oa": oa},
        "abstract_inverted_index_cleaned": inverted(abstract) if abstract else None,
        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
        "primary_location": {"source": {"display_name": "J Test"}},
    }


def label(oid: str, included: int, *, doi="", pmid="", ta=""):
    return {
        "openalex_id": f"https://openalex.org/{oid.lower()}",
        "doi": doi,
        "pmid": pmid,
        "lens_id": "",
        "label_included": str(included),
        "label_abstract_included": ta,
    }


REVIEWS = {
    TEST_KEY: {
        "labels": [
            label(
                "W1",
                1,
                doi="https://doi.org/10.1000/ABC",
                pmid="https://pubmed.ncbi.nlm.nih.gov/111",
                ta="1",
            ),
            label("W2", 0, doi="not-a-doi", ta="0"),
            label("W3", 1, ta="1"),
            label("W4", 0, ta="0"),
        ],
        "works": [
            work("W1", "Shared included study"),
            work("W2", "Excluded study with a broken DOI"),
            work("W3", "Included but paywalled", oa=False),
        ],
        # W4 is labeled but absent from the works files.
    },
    TRAIN_KEY: {
        "labels": [
            label(
                "W1",
                1,
                doi="https://doi.org/10.1000/ABC",
                pmid="https://pubmed.ncbi.nlm.nih.gov/111",
            ),
            label("W5", 0),
            label("W6", 1),
            label("W7", 0),
            label("W8", 0),
        ],
        "works": [
            work("W1", "Shared included study"),
            work("W5", "Excluded study"),
            work("W6", "Included study"),
            work("W7", "Short abstract", abstract="Too short."),
            work("W8", None),  # exported by the package, but untitled: D22 drops it
        ],
    },
}


def build(root: Path, reviews: dict = REVIEWS) -> tuple[Path, Path]:
    """Write the source tree and a matching export. Returns (source_root, export_dir)."""
    source_root = root / "source"
    export_dir = root / "export"
    rows = []
    for key, spec in reviews.items():
        d = source_root / "synergy-dataset-plus" / key
        d.mkdir(parents=True)
        with open(d / "labels.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(spec["labels"][0]))
            writer.writeheader()
            writer.writerows(spec["labels"])
        # The raw JSON's criteria differ from review_metadata.csv's; ingest must use the latter.
        (d / "metadata.json").write_text(
            json.dumps(
                {
                    "key": key,
                    "publication": {"eligibility_criteria": "Raw JSON criteria, flattened."},
                    "data": {},
                }
            )
        )
        (d / "metadata_publication.json").write_text(
            json.dumps(
                {
                    "title": f"A review of robots ({key})",
                    "doi": "https://doi.org/10.9999/REVIEW",
                    "primary_topic": {"domain": {"display_name": "Health Sciences"}},
                }
            )
        )
        with zipfile.ZipFile(d / "works_1.zip", "w") as z:
            z.writestr("works_1.json", json.dumps(spec["works"]))
        labels = {lab["openalex_id"].rsplit("/", 1)[1].upper(): lab for lab in spec["labels"]}
        exported = [w for w in spec["works"] if _exported(w)]
        n_inc = sum(int(labels[w["id"].rsplit("/", 1)[1]]["label_included"]) for w in exported)
        rows.append(
            {
                "key": key,
                "split": "test" if key == TEST_KEY else "train",
                "n_records": len(exported),
                "n_records_included": n_inc,
                "eligibility_criteria": f"Include RCTs.\n1. Adults ({key})",
                "title": f"A review of robots: a systematic review ({key})",
                "research_question": "Does robotic surgery reduce complications?",
            }
        )
    (export_dir / "metadata").mkdir(parents=True)
    with open(export_dir / "metadata" / "review_metadata.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return source_root, export_dir


def _exported(w: dict) -> bool:
    """The package's filter, restated independently so the test checks ingest against it."""
    index = w["abstract_inverted_index_cleaned"] or {}
    text = " ".join(word for _, word in sorted((p, word) for word, ps in index.items() for p in ps))
    return w["open_access"]["is_oa"] and (len(text.split()) >= 20 or len(text) >= 100)


def meta_rows(export_dir: Path) -> dict[str, dict]:
    from evidence.ingest.synergy import read_review_metadata

    return read_review_metadata(export_dir / "metadata" / "review_metadata.csv")
