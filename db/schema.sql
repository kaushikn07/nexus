-- Nexus schema: relational facts + dense vectors live together in Postgres.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        SERIAL PRIMARY KEY,
    company       TEXT NOT NULL,
    fiscal_year   INTEGER,
    doc_type      TEXT DEFAULT '10-K',
    filename      TEXT NOT NULL,
    sha256        TEXT UNIQUE,
    page_count    INTEGER DEFAULT 0,
    section_count INTEGER DEFAULT 0,
    chunk_count   INTEGER DEFAULT 0,
    metric_count  INTEGER DEFAULT 0,
    stage         TEXT DEFAULT 'uploaded',   -- uploaded|parsed|chunked|embedded|extracted|graph|indexed|failed
    stage_detail  TEXT,
    error         TEXT,
    ingested_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sections (
    section_id   SERIAL PRIMARY KEY,
    doc_id       INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    heading      TEXT,
    heading_level INTEGER DEFAULT 1,
    seq          INTEGER NOT NULL,
    content_type TEXT DEFAULT 'text',        -- text|table
    page_start   INTEGER,
    page_end     INTEGER,
    text         TEXT NOT NULL,
    token_count  INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS sections_doc ON sections(doc_id, seq);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        SERIAL PRIMARY KEY,
    doc_id          INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_id      INTEGER REFERENCES sections(section_id) ON DELETE CASCADE,
    level           INTEGER DEFAULT 1,        -- 0 parent, 1 child
    parent_chunk_id INTEGER REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    ordinal         INTEGER DEFAULT 0,
    text            TEXT NOT NULL,
    token_count     INTEGER DEFAULT 0,
    page            INTEGER,
    heading         TEXT,
    embedding       vector(384),
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(text,''))) STORED
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_parent ON chunks(parent_chunk_id);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS hypothetical_questions (
    hq_id      SERIAL PRIMARY KEY,
    chunk_id   INTEGER NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    doc_id     INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    question   TEXT NOT NULL,
    embedding  vector(384)
);
CREATE INDEX IF NOT EXISTS hq_doc ON hypothetical_questions(doc_id);
CREATE INDEX IF NOT EXISTS hq_embedding ON hypothetical_questions USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS financial_metrics (
    metric_id   SERIAL PRIMARY KEY,
    doc_id      INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_id  INTEGER REFERENCES sections(section_id) ON DELETE SET NULL,
    company     TEXT NOT NULL,
    fiscal_year INTEGER,
    period      TEXT DEFAULT 'FY',
    metric      TEXT NOT NULL,               -- normalised: revenue, net_income, ...
    label       TEXT,                        -- as printed in the filing
    value       NUMERIC,
    unit        TEXT DEFAULT 'USD',
    scale       BIGINT DEFAULT 1,            -- 1, 1e3, 1e6, 1e9
    page        INTEGER,
    method      TEXT,                        -- table|regex|llm
    snippet     TEXT
);
CREATE INDEX IF NOT EXISTS metrics_doc ON financial_metrics(doc_id);
CREATE INDEX IF NOT EXISTS metrics_key ON financial_metrics(metric, company, fiscal_year);

CREATE TABLE IF NOT EXISTS query_logs (
    query_id     SERIAL PRIMARY KEY,
    ts           TIMESTAMPTZ DEFAULT now(),
    question     TEXT,
    redacted     TEXT,
    route        TEXT,
    paths        TEXT[],
    cache_level  TEXT,
    latency_ms   INTEGER,
    faithfulness REAL,
    guardrail    TEXT,
    answer_chars INTEGER,
    doc_scope    INTEGER[]
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id        SERIAL PRIMARY KEY,
    ts            TIMESTAMPTZ DEFAULT now(),
    label         TEXT,
    n_cases       INTEGER,
    faithfulness  REAL,
    answer_relevancy REAL,
    context_recall   REAL,
    answer_correctness REAL,
    gate_passed   BOOLEAN,
    detail        JSONB
);
