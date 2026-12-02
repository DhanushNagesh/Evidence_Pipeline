"""Mocked fetch -> raw store -> normalize -> load -> dedup -> eval sections -> label sample."""

import importlib.util
import json
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from evidence.db import connect, migrate
from evidence.dedup import label_cli, pipeline
from evidence.dedup.records import fetch_records
from evidence.ingest import corpus
from evidence.ingest.europepmc import SEARCH_URL
from evidence.ingest.pubmed import EUTILS
from evidence.ingest.rawstore import RawStore
from evidence.normalize.load import load_records
from evidence.normalize.records import normalize_files
from tests.test_dedup_db import CONFIG, CountingFactory

_spec = importlib.util.spec_from_file_location("eval_dedup", corpus.PROJECT_ROOT / "eval/dedup.py")
eval_dedup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_dedup)

ARTICLES = {
    "101": ("Robotic versus laparoscopic sleeve gastrectomy: a cohort study.", "Lee", "10.1/a"),
    "102": ("Single-port robotic cholecystectomy outcomes.", "Kim", "10.1/b"),
    "103": ("Erratum: Single-port robotic cholecystectomy outcomes.", "Kim", None),
    "104": ("Costs of robotic hernia repair in rural hospitals.", "Diaz", "10.1/d"),
    "105": ("Learning curve of the da Vinci Xi in colorectal surgery.", "Rossi", "10.1/e"),
}


def _xml(pmids):
    parts = []
    for p in pmids:
        title, author, doi = ARTICLES[p]
        ids = f'<ArticleId IdType="doi">{doi}</ArticleId>' if doi else ""
        links = (
            '<CommentsCorrectionsList><CommentsCorrections RefType="ErratumFor"><PMID>102</PMID>'
            "</CommentsCorrections></CommentsCorrectionsList>"
            if p == "103"
            else ""
        )
        parts.append(
            f"<PubmedArticle><MedlineCitation><PMID>{p}</PMID><Article><Journal><JournalIssue>"
            f"<PubDate><Year>2024</Year></PubDate></JournalIssue><Title>J Robot Surg</Title>"
            f"</Journal><ArticleTitle>{title}</ArticleTitle><Abstract><AbstractText>{title} "
            f"We studied 100 patients.</AbstractText></Abstract><AuthorList><Author>"
            f"<LastName>{author}</LastName><Initials>A</Initials></Author></AuthorList>"
            f"</Article>{links}</MedlineCitation><PubmedData><ArticleIdList>{ids}</ArticleIdList>"
            f"</PubmedData></PubmedArticle>"
        )
    return ("<PubmedArticleSet>" + "".join(parts) + "</PubmedArticleSet>").encode()


def _epmc(request):
    results = [
        {
            "id": p,
            "source": "MED",
            "pmid": p,
            "doi": doi,
            "title": title.replace("versus", "<i>versus</i>"),
            "abstractText": f"{title} We studied 100 patients.",
            "authorList": {"author": [{"lastName": author, "initials": "A"}]},
            "pubYear": "2024",
            "journalInfo": {"journal": {"title": "J Robot Surg"}},
        }
        for p, (title, author, doi) in ARTICLES.items()
        if p != "105"
    ] + [
        {
            "id": "PPR1",
            "source": "PPR",
            "doi": "10.1101/2023.1",
            "title": "Robotic vs laparoscopic sleeve gastrectomy: cohort study",
            "authorString": "Lee A.",
            "pubYear": "2023",
            "pubTypeList": {"pubType": ["Preprint"]},
        }
    ]
    return httpx.Response(
        200, json={"hitCount": 5, "nextCursorMark": "*", "resultList": {"result": results}}
    )


@pytest.fixture
def config():
    return corpus.CorpusConfig.model_validate(
        {
            "pubmed": {"term": "robot", "mindate": "2024", "maxdate": "2024"},
            "europepmc": {"query": "robot", "page_size": 1000},
        }
    )


@respx.mock
def test_end_to_end_on_synthetic_corpus(fresh_database, tmp_path, config, monkeypatch):
    ids = list(ARTICLES)
    respx.get(EUTILS + "esearch.fcgi").mock(
        return_value=httpx.Response(
            200,
            json={"esearchresult": {"count": "5", "querykey": "1", "webenv": "W", "idlist": ids}},
        )
    )
    respx.get(EUTILS + "efetch.fcgi").mock(
        side_effect=lambda r: httpx.Response(
            200, content=_xml(ids[int(parse_qs(r.url.query.decode())["retstart"][0]) :])
        )
    )
    respx.get(SEARCH_URL).mock(side_effect=_epmc)
    store = RawStore(tmp_path / "raw")
    pm, ep = corpus.fetch(config, store)
    assert (pm.network_calls, ep.network_calls) == (2, 1)
    pm2, ep2 = corpus.fetch(config, store, offline=True)
    assert (pm2.network_calls, ep2.network_calls, pm2.store_hits, ep2.store_hits) == (0, 0, 2, 1)

    records, report = normalize_files(pm2.files, ep2.files)
    assert report.summary()["kept"] == {"pubmed": 5, "europepmc": 5}
    migrate(fresh_database)
    with connect(fresh_database) as conn:
        load_records(conn, records)
        result = pipeline.run(conn, CONFIG, CountingFactory())
        assert result["clusters"]["clusters"] < 10
        recs = fetch_records(conn)
        passes = eval_dedup._pass_pairs(conn)

        monkeypatch.setattr(corpus, "load_config", lambda: config)
        section = eval_dedup.corpus_section(recs, store)
        assert section["fetch"]["network_calls"] == 0
        assert section["records"] == {"pubmed": 5, "europepmc": 5}

        silver = eval_dedup.silver_section(recs, passes, CONFIG, 0.99)
        assert silver["positive_pairs"] == 4  # PMIDs 101-104 in both sources
        assert silver["per_pass"]["fuzzy"]["recall"] == 1.0
        assert silver["blocking_recall"] == 1.0
        assert len(silver["cumulative_id_blind"]) == 3

        hnsw = eval_dedup.hnsw_section(conn, passes, CONFIG)
        assert hnsw["missed_strict"] == 0 and hnsw["neighbor_recall_strict"] == 1.0
        clusters = eval_dedup.clusters_section(conn, recs)
        assert clusters["records"] == 10
        examples = eval_dedup.examples_section(conn, recs, passes, CONFIG)
        assert examples["three_record_cluster"]["canonical"] == "pubmed:101"

        rows = label_cli.draw_sample(conn, CONFIG.fuzzy, CONFIG.embed, seed=1)
    # The erratum/article pair is a fuzzy candidate here, so the candidate design draws it and
    # tags it with the hard-negative rule it matches.
    assert {r["design"] for r in rows} == {"candidates"}
    tagged = [r for r in rows if "erratum_or_comment" in r["hard_kinds"]]
    assert {r["pair_id"] for r in tagged} == {
        "pubmed:102|pubmed:103",
        "europepmc:MED:102|pubmed:103",
    }
    assert len({r["pair_id"] for r in rows}) == len(rows)
    json.dumps(rows)  # the sample file must serialize


def _write_labels(path, rows, answers):
    path.write_text(
        "".join(
            json.dumps({"pair_id": r["pair_id"], "label": a}) + "\n"
            for r, a in zip(rows, answers, strict=True)
            if a is not None
        )
    )


def test_hand_label_section_claude_labels_and_blind_check(tmp_path, monkeypatch):
    paths = {
        "SAMPLE_PATH": tmp_path / "s.jsonl",
        "LABELS_PATH": tmp_path / "human.jsonl",
        "CLAUDE_LABELS_PATH": tmp_path / "claude.jsonl",
        "CHECK_PATH": tmp_path / "check.txt",
        "DISCUSSED_PATH": tmp_path / "discussed.jsonl",
        "ADJUDICATED_PATH": tmp_path / "adjudicated.jsonl",
    }
    for name, path in paths.items():
        monkeypatch.setattr(eval_dedup, name, path)
    assert eval_dedup.hand_label_section(CONFIG)["status"] == "TBD: no sample drawn"
    rows = [
        {
            "pair_id": f"p{i}",
            "design": "candidates",
            "stratum": "fuzzy [0.9,0.95)",
            "stratum_size": 40,
            "scores": {"fuzzy": 0.92, "embed": 0.99},
            "a": {"source_id": f"pubmed:{i}", "doi": None, "pub_types": []},
            "b": {"source_id": f"europepmc:MED:{i}", "doi": None, "pub_types": []},
        }
        for i in range(4)
    ] + [
        {
            "pair_id": "h",
            "design": "hard_case",
            "stratum": "same_author_year",
            "stratum_size": 7,
            "scores": {},
        }
    ]
    paths["SAMPLE_PATH"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert eval_dedup.hand_label_section(CONFIG)["status"] == "TBD: not labeled yet"

    # Claude labels everything; the human labels the 3-pair check subset and disagrees once.
    _write_labels(paths["CLAUDE_LABELS_PATH"], rows, ["y", "y", "n", "skip", "n"])
    paths["CHECK_PATH"].write_text("p0\np2\nh\n")
    _write_labels(paths["LABELS_PATH"], rows, ["y", None, "y", None, "n"])
    out = eval_dedup.hand_label_section(CONFIG)
    assert out["status"] == "complete" and out["labels_of_record"] == "claude"
    est = out["estimates"]
    assert est["candidates_labeled"] == 3 and est["candidates_skipped"] == 1
    assert est["per_pass"]["fuzzy"]["precision"] == pytest.approx(2 / 3)
    assert est["hard_cases"]["same_author_year"]["n"] == 1
    agree = out["check_subset"]["agreement_claude_vs_dhanush"]
    assert (agree["both_y_or_n"], agree["agree"], agree["disagreements"]) == (3, 2, ["p2"])
    assert out["check_subset"]["discussed_while_labeling"] == []
    assert out["check_subset"]["agreement_blind_pairs_only"]["both_y_or_n"] == 3

    # A pair whose answer was given away during labeling drops out of the blind-only figure.
    paths["DISCUSSED_PATH"].write_text(json.dumps({"pair_id": "p0", "reason": "x"}) + "\n")
    check = eval_dedup.hand_label_section(CONFIG)["check_subset"]
    assert check["discussed_while_labeling"] == ["p0"]
    blind = check["agreement_blind_pairs_only"]
    assert (blind["both_y_or_n"], blind["agree"], blind["disagreements"]) == (2, 1, ["p2"])
    assert check["agreement_claude_vs_dhanush"]["both_y_or_n"] == 3

    # The human's final call "y" on the disagreement replaces Claude's label of record, but the
    # agreement figures still use the blind human answers.
    paths["ADJUDICATED_PATH"].write_text(json.dumps({"pair_id": "p2", "label": "y"}) + "\n")
    out = eval_dedup.hand_label_section(CONFIG)
    assert out["adjudications_applied"] == {"p2": "y"}
    assert out["labels_of_record"] == "claude"
    assert out["estimates"]["per_pass"]["fuzzy"]["precision"] == pytest.approx(1.0)
    assert out["check_subset"]["agreement_claude_vs_dhanush"]["disagreements"] == ["p2"]
    # The human "y" on p2 replaces Claude's "n": all three labeled fuzzy pairs become duplicates.
    merged = out["estimates_claude_with_dhanush_overrides"]
    assert merged["per_pass"]["fuzzy"]["precision"] == pytest.approx(1.0)
    assert out["label_counts"]["dhanush"]["answered"] == 3

    # Once the human has answered every pair, those labels are the labels of record.
    _write_labels(paths["LABELS_PATH"], rows, ["y", "y", "y", "n", "n"])
    assert eval_dedup.hand_label_section(CONFIG)["labels_of_record"] == "dhanush"
