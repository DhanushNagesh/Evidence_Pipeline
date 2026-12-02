import json

import pytest

from evidence.normalize.records import (
    NormalizeReport,
    clean_text,
    normalize_files,
    parse_europepmc,
    parse_pubmed,
    surname_key,
    title_key,
)


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("Outcomes of <i>da Vinci</i> Xi surgery", "Outcomes of da Vinci Xi surgery"),
        ("CO<sub>2</sub> insufflation", "CO2 insufflation"),
        ("Line one<br/>line two<p>para</p>", "Line one line two para"),
        ("<jats:p>Robotic <jats:italic>vs</jats:italic> open</jats:p>", "Robotic vs open"),
        ("<h4>Background</h4>Robotic surgery", "Background Robotic surgery"),
        ("Cost &amp; outcomes", "Cost & outcomes"),
        ("p &lt; 0.05 and p&lt;0.01", "p < 0.05 and p<0.01"),
        ("p < 0.05 and p<0.01", "p < 0.05 and p<0.01"),
        ("&lt;i&gt;double&lt;/i&gt; escaped", "double escaped"),
        ("Robot&#8211;assisted", "Robot–assisted"),
        ("eﬃcacy of １２ cases", "efficacy of 12 cases"),  # ligature, full-width
        ("  spread\n\tout  ", "spread out"),
        ("   ", None),
        ("<i></i>", None),
        (None, None),
    ],
)
def test_clean_text(raw, clean):
    assert clean_text(raw) == clean


def test_clean_text_known_fragility():
    # A letter right after "<" with a ">" later reads as a tag. Documented in _TAG.
    assert clean_text("a<b and c>d") == "ad"


@pytest.mark.parametrize(
    "a, b",
    [
        ("Robot-assisted surgery.", "Robot‐assisted surgery"),  # hyphen vs U+2010
        ("Robot–assisted surgery", "Robot—assisted   surgery"),  # en vs em dash
        ("Robot‑assisted surgery", "robot assisted SURGERY"),  # non-breaking hyphen
        ("Outcomes of <i>da Vinci</i>&reg; surgery", "Outcomes of da Vinci® surgery"),
        ("[Robotic surgery in urology].", "Robotic surgery in urology"),
        ("Cirugía robótica", "Cirugia robotica"),
    ],
)
def test_title_key_equates_variants(a, b):
    assert title_key(a) == title_key(b)


def test_title_key_keeps_words_and_digits():
    assert title_key("The da Vinci Xi: 1,000 cases!") == "the da vinci xi 1 000 cases"


@pytest.mark.parametrize(
    "raw, key",
    [
        ("O'Brien", "obrien"),
        ("García-López", "garcialopez"),
        ("van der Berg", "vanderberg"),
        ("Müller", "muller"),
        ("", None),
        (None, None),
    ],
)
def test_surname_key(raw, key):
    assert surname_key(raw) == key


PUBMED_XML = b"""<?xml version="1.0"?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2025//EN" "x.dtd">
<PubmedArticleSet>
<PubmedArticle>
  <MedlineCitation>
    <PMID Version="1">38000001</PMID>
    <Article>
      <Journal><JournalIssue><PubDate><MedlineDate>2023 Nov-Dec</MedlineDate></PubDate>
      </JournalIssue><Title>Journal of Robotic Surgery</Title></Journal>
      <ArticleTitle>Single-port <i>da Vinci</i> SP versus Xi: CO<sub>2</sub> use.</ArticleTitle>
      <ELocationID EIdType="doi" ValidYN="Y">10.1007/S11701-023-01234-5</ELocationID>
      <Abstract>
        <AbstractText Label="BACKGROUND">Robotic &amp; laparoscopic.</AbstractText>
        <AbstractText Label="RESULTS">p &lt; 0.05 for <b>blood loss</b>.</AbstractText>
      </Abstract>
      <AuthorList>
        <Author ValidYN="Y"><LastName>O'Brien</LastName><Initials>JA</Initials></Author>
        <Author ValidYN="N"><LastName>Wrong</LastName><Initials>X</Initials></Author>
        <Author ValidYN="Y"><LastName>Garc\xc3\xada</LastName><Initials>M</Initials></Author>
      </AuthorList>
      <PublicationTypeList><PublicationType>Journal Article</PublicationType>
      <PublicationType>Comparative Study</PublicationType></PublicationTypeList>
    </Article>
    <CommentsCorrectionsList>
      <CommentsCorrections RefType="ErratumIn"><RefSource>x</RefSource><PMID>38000002</PMID>
      </CommentsCorrections>
      <CommentsCorrections RefType="Cites"><RefSource>y</RefSource><PMID>1</PMID>
      </CommentsCorrections>
    </CommentsCorrectionsList>
  </MedlineCitation>
  <PubmedData><ArticleIdList>
    <ArticleId IdType="pubmed">38000001</ArticleId><ArticleId IdType="pmc">PMC1234</ArticleId>
  </ArticleIdList></PubmedData>
</PubmedArticle>
<PubmedArticle>
  <MedlineCitation><PMID>38000002</PMID>
    <Article><Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
    <Title>J</Title></Journal>
    <ArticleTitle></ArticleTitle><VernacularTitle>Chirurgie robotique.</VernacularTitle>
    <AuthorList><Author><CollectiveName>Robotic Surgery Group</CollectiveName></Author>
    <Author><LastName>Smith</LastName><Initials>A</Initials></Author></AuthorList>
    <PublicationTypeList><PublicationType>Published Erratum</PublicationType>
    </PublicationTypeList></Article>
  </MedlineCitation>
  <PubmedData><ArticleIdList><ArticleId IdType="doi">not-a-doi</ArticleId>
  </ArticleIdList></PubmedData>
</PubmedArticle>
<PubmedArticle>
  <MedlineCitation><PMID>38000003</PMID>
    <Article><Journal><Title>J</Title></Journal><ArticleTitle> </ArticleTitle></Article>
  </MedlineCitation>
</PubmedArticle>
<PubmedBookArticle><BookDocument><PMID>38000004</PMID>
  <ArticleTitle>Robotic Surgery</ArticleTitle>
  <Book><BookTitle>StatPearls</BookTitle><PubDate><Year>2025</Year></PubDate></Book>
</BookDocument></PubmedBookArticle>
</PubmedArticleSet>
"""


def test_parse_pubmed_fields_and_d16_handling():
    report = NormalizeReport()
    records = list(parse_pubmed(PUBMED_XML, "batch.xml", report))
    assert [r.pmid for r in records] == ["38000001", "38000002", "38000004"]
    first, erratum, book = records

    assert first.source_id == "pubmed:38000001"
    assert first.title == "Single-port da Vinci SP versus Xi: CO2 use."
    assert first.abstract == "BACKGROUND: Robotic & laparoscopic. RESULTS: p < 0.05 for blood loss."
    assert first.doi == "10.1007/s11701-023-01234-5"  # from ELocationID, lowercased (D16)
    assert first.pmcid == "PMC1234"
    assert first.year == 2023  # from MedlineDate
    assert first.authors == ["O'Brien JA", "García M"]  # ValidYN="N" skipped
    assert first.first_author == "O'Brien"
    assert first.links == [("ErratumIn", "38000002")]  # "Cites" dropped
    assert first.pub_types == ["Journal Article", "Comparative Study"]
    assert first.raw_file == "batch.xml"

    assert erratum.title == "Chirurgie robotique."  # VernacularTitle fallback
    assert erratum.doi is None  # bad DOI dropped, record kept
    assert erratum.first_author is None  # collective first author has no surname
    assert erratum.authors == ["Robotic Surgery Group", "Smith A"]

    assert book.journal == "StatPearls" and book.year == 2025

    assert report.rejected == [
        {"source_id": "pubmed:38000003", "raw_file": "batch.xml", "reason": "no title"}
    ]
    assert report.doi_dropped == [
        {"source_id": "pubmed:38000002", "raw_file": "batch.xml", "doi": "not-a-doi"}
    ]
    assert [t["source_id"] for t in report.title_from_fallback] == ["pubmed:38000002"]
    assert report.seen["pubmed"] == 4


def _epmc_page(results):
    return json.dumps({"hitCount": len(results), "resultList": {"result": results}}).encode()


EPMC_RESULTS = [
    {
        "id": "38000001",
        "source": "MED",
        "pmid": "38000001",
        "pmcid": "PMC1234",
        "doi": "10.1007/s11701-023-01234-5",
        "title": "Single-port <i>da Vinci</i> SP versus Xi: CO<sub>2</sub> use.",
        "authorList": {
            "author": [
                {"fullName": "O'Brien JA", "lastName": "O'Brien", "initials": "JA"},
                {"fullName": "García M", "lastName": "García", "initials": "M"},
            ]
        },
        "journalInfo": {"journal": {"title": "Journal of Robotic Surgery"}},
        "pubYear": "2023",
        "abstractText": "<h4>Background</h4>Robotic &amp; laparoscopic.",
        "pubTypeList": {"pubType": ["research-article", "Journal Article"]},
        "commentCorrectionList": {
            "commentCorrection": [{"id": "38000002", "source": "MED", "type": "Erratum in"}]
        },
    },
    {
        "id": "PPR800001",
        "source": "PPR",
        "doi": "https://doi.org/10.1101/2023.01.01.23280000",
        "title": "Single port robotic surgery: a preprint",
        "authorString": "Smith J, Doe A.",
        "pubYear": "2023",
        "pubTypeList": {"pubType": ["Preprint"]},
    },
    {"id": "1", "source": "MED", "pmid": "1", "title": "", "doi": "10.1/x"},
    {"id": "2", "source": "MED", "pmid": "2", "title": "Bad DOI", "doi": "ISBN 978-0"},
    {"id": "3", "source": "MED", "pmid": "3x", "title": "Bad PMID"},
]


def test_parse_europepmc_fields_and_rejections():
    report = NormalizeReport()
    records = list(parse_europepmc(_epmc_page(EPMC_RESULTS), "page.json", report))
    assert [r.source_id for r in records] == [
        "europepmc:MED:38000001",
        "europepmc:PPR:PPR800001",
        "europepmc:MED:2",
    ]
    med, preprint, bad_doi = records
    assert med.title == "Single-port da Vinci SP versus Xi: CO2 use."
    assert med.abstract == "Background Robotic & laparoscopic."
    assert med.first_author == "O'Brien" and med.year == 2023
    assert med.links == [("Erratum in", "38000002")]
    assert preprint.doi == "10.1101/2023.01.01.23280000"
    assert preprint.first_author == "Smith" and preprint.authors == ["Smith J", "Doe A"]
    assert preprint.pmid is None
    assert bad_doi.doi is None
    assert [r["reason"] for r in report.rejected] == [
        "no title",
        "invalid: pmid: Value error, PMID must be digits: '3x'",
    ]
    assert [d["doi"] for d in report.doi_dropped] == ["ISBN 978-0"]


def test_normalize_files_counts_and_keeps_first_of_a_repeated_source_id(tmp_path):
    pm = tmp_path / "a.xml"
    pm.write_bytes(PUBMED_XML)
    p1, p2 = tmp_path / "p1.json", tmp_path / "p2.json"
    p1.write_bytes(_epmc_page(EPMC_RESULTS[:2]))
    p2.write_bytes(_epmc_page(EPMC_RESULTS[1:2]))  # the preprint again
    records, report = normalize_files([pm], [p1, p2])
    assert len(records) == 5
    assert report.duplicate_source_id == ["europepmc:PPR:PPR800001"]
    summary = report.summary()
    assert summary["seen"] == {"pubmed": 4, "europepmc": 3}
    assert summary["kept"] == {"pubmed": 3, "europepmc": 2}
    assert summary["rejected_by_reason"] == {"no title": 1}
