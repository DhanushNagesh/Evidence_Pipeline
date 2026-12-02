-- WP3: robotic-surgery corpus (PubMed + Europe PMC) and its dedup results.
-- Tables are prefixed corpus_/dedup_ so they cannot collide with WP1's SYNERGY+ tables.

CREATE TABLE corpus_records (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source        text NOT NULL CHECK (source IN ('pubmed', 'europepmc')),
    -- 'pubmed:<pmid>' or 'europepmc:<SRC>:<id>'; the stable key every rerun upserts on.
    source_id     text NOT NULL UNIQUE,
    pmid          text,
    pmcid         text,
    doi           text,
    title         text NOT NULL,
    abstract      text,
    authors       text[] NOT NULL DEFAULT '{}',
    first_author  text,
    year          integer,
    journal       text,
    pub_types     text[] NOT NULL DEFAULT '{}',
    links         jsonb NOT NULL DEFAULT '[]',
    raw_file      text NOT NULL,
    -- sha256 of the normalized fields: an upsert whose hash is unchanged writes nothing.
    content_hash  text NOT NULL
);
CREATE INDEX corpus_records_pmid ON corpus_records (pmid);
CREATE INDEX corpus_records_doi ON corpus_records (doi);

-- One row per candidate pair per pass. Pairs below a pass's decision threshold are kept too,
-- so the threshold sweep and the labeling sample can see them.
CREATE TABLE dedup_pairs (
    record_a  bigint NOT NULL REFERENCES corpus_records (id) ON DELETE CASCADE,
    record_b  bigint NOT NULL REFERENCES corpus_records (id) ON DELETE CASCADE,
    pass      text NOT NULL CHECK (pass IN ('exact_doi', 'exact_pmid', 'fuzzy', 'embed')),
    score     double precision NOT NULL,
    PRIMARY KEY (record_a, record_b, pass),
    CHECK (record_a < record_b)
);

-- bge-small-en-v1.5 is 384-dimensional.
CREATE TABLE corpus_embeddings (
    record_id  bigint PRIMARY KEY REFERENCES corpus_records (id) ON DELETE CASCADE,
    model      text NOT NULL,
    -- sha256 of model name + embedded text: a record is re-embedded only when this changes.
    text_hash  text NOT NULL,
    embedding  vector(384) NOT NULL
);
CREATE INDEX corpus_embeddings_hnsw ON corpus_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE dedup_clusters (
    record_id     bigint PRIMARY KEY REFERENCES corpus_records (id) ON DELETE CASCADE,
    -- id of the cluster's canonical record, so the cluster id is stable across reruns.
    cluster_id    bigint NOT NULL,
    is_canonical  boolean NOT NULL
);
