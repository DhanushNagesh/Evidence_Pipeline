-- SYNERGY+ benchmark (WP1): reviews, the OpenAlex works they screened, and the expert labels.

CREATE TABLE reviews (
    key                  text PRIMARY KEY,
    title                text NOT NULL,
    -- From reviews.csv. docs/phase1-plan.md assumed SYNERGY+ had no research-question field.
    research_question    text,
    doi                  text CHECK (doi LIKE '10.%'),
    eligibility_criteria text NOT NULL,
    -- The package's official assignment. dev membership lives only in data/splits.yaml.
    official_split       text NOT NULL CHECK (official_split IN ('train', 'test')),
    domain               text
);

-- Every labeled work, once, however many reviews screened it. Title and other metadata are the
-- same in every review's copy; DOI/PMID can differ between reviews' labels.csv, and the copy with
-- the most identifiers is kept (D21).
CREATE TABLE records (
    openalex_id text PRIMARY KEY CHECK (openalex_id ~ '^W[0-9]+$'),
    doi         text CHECK (doi LIKE '10.%'),
    pmid        text CHECK (pmid ~ '^[0-9]+$'),
    title       text,
    authors     text[] NOT NULL DEFAULT '{}',
    year        integer,
    journal     text
);

-- One row per (review, labeled work). in_pool = the package exports it (open access, valid
-- abstract) and it has a title (D22). Per pair, because the package decides export from the copy
-- of the work in that review's own files. The abstract is per pair for the same reason: copies of
-- one work differ between reviews. It is stored only for pool pairs; the dataset's legal note asks
-- that plaintext abstracts not be redistributed.
CREATE TABLE review_records (
    review_key              text NOT NULL REFERENCES reviews (key) ON DELETE CASCADE,
    openalex_id             text NOT NULL REFERENCES records (openalex_id),
    label_included          boolean NOT NULL,
    label_abstract_included boolean,
    in_pool                 boolean NOT NULL,
    drop_reason             text,
    abstract                text,
    PRIMARY KEY (review_key, openalex_id),
    CHECK (
        (in_pool AND drop_reason IS NULL AND abstract IS NOT NULL)
        OR (NOT in_pool AND abstract IS NULL AND drop_reason IN
            ('not_in_works', 'not_open_access', 'no_valid_abstract', 'no_title'))
    )
);

CREATE INDEX review_records_openalex_id_idx ON review_records (openalex_id);

-- What retrieval and screening see: pool pairs only, with the record's text.
CREATE VIEW benchmark_pool AS
SELECT rr.review_key,
       rr.openalex_id,
       rr.label_included,
       rr.label_abstract_included,
       r.doi,
       r.pmid,
       r.title,
       rr.abstract,
       r.authors,
       r.year,
       r.journal
FROM review_records rr
JOIN records r USING (openalex_id)
WHERE rr.in_pool;
