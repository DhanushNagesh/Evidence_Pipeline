-- WP2 retrieval: stored document embeddings and cross-encoder scores, keyed by the exact text
-- the model saw (D23). A work whose abstract differs between two reviews (D21) gets two rows, and
-- identical text shared by many reviews is embedded once.

-- No HNSW index: retrieval scores every record in one review's pool exactly (D7). The column has
-- no fixed dimension because bge-small (384) and MedCPT (768) share the table; the CHECK ties
-- each row's length to its model.
CREATE TABLE retrieval_embeddings (
    model_id    text NOT NULL,
    text_sha256 text NOT NULL CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    dim         integer NOT NULL,
    embedding   vector NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_id, text_sha256),
    CHECK (vector_dims(embedding) = dim)
);

-- Cross-encoder scores for (query, document) pairs, so rerunning the eval does not rerun the
-- reranker. max_length is part of the key because truncation changes the score.
CREATE TABLE rerank_scores (
    model_id     text NOT NULL,
    max_length   integer NOT NULL,
    query_sha256 text NOT NULL CHECK (query_sha256 ~ '^[0-9a-f]{64}$'),
    text_sha256  text NOT NULL CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    score        double precision NOT NULL,
    PRIMARY KEY (model_id, max_length, query_sha256, text_sha256)
);

-- One row per batch of real model work (embedding or reranking), so the eval can report runtime
-- and hardware even on a rerun where everything was already stored. `label` is the split the work
-- was done for.
CREATE TABLE retrieval_compute_log (
    id        bigserial PRIMARY KEY,
    kind      text NOT NULL CHECK (kind IN ('embed', 'rerank')),
    model_id  text NOT NULL,
    label     text NOT NULL,
    device    text NOT NULL,
    n_items   integer NOT NULL CHECK (n_items > 0),
    seconds   double precision NOT NULL,
    hardware  jsonb NOT NULL,
    logged_at timestamptz NOT NULL DEFAULT now()
);
