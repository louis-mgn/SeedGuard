-- Enable UUID extension for unique identifiers
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1. Specs Table: Stores the user's experiment configuration as raw JSONB
CREATE TABLE specs (
    spec_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    adapter_name TEXT NOT NULL,
    backbone_name TEXT NOT NULL,
    -- Full raw YAML spec stored as JSONB for absolute flexibility
    raw_config JSONB NOT NULL,
    config_hash TEXT UNIQUE NOT NULL
);

-- Indexing JSONB keys for fast searching/filtering
CREATE INDEX idx_specs_config ON specs USING gin (raw_config);


-- 2. Jobs / Results Table: Stores individual training/evaluation outputs
CREATE TABLE job_results (
    job_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    spec_id UUID NOT NULL REFERENCES specs(spec_id) ON DELETE CASCADE,
    train_seed INT NOT NULL,
    status TEXT NOT NULL, -- e.g., 'completed', 'failed'
    checkpoint_hash TEXT,
    split_hash TEXT,
    -- Metrics and learning curves stored flexibly in JSONB
    metrics_blob JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_jobs_spec ON job_results(spec_id);
CREATE INDEX idx_jobs_metrics ON job_results USING gin (metrics_blob);


-- 3. Ledger Table: Stores the hash-chain fields. Continuity is computed and
-- verified by the application, not enforced here.
CREATE TABLE ledger_entries (
    sequence_id BIGSERIAL PRIMARY KEY,
    entry_id UUID DEFAULT uuid_generate_v4() UNIQUE,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    event_type TEXT NOT NULL, -- e.g., 'REGISTER_SPEC', 'RECORD_JOB_RESULT'
    payload JSONB NOT NULL,   -- The actual data being recorded
    prev_hash TEXT NOT NULL,  -- Cryptographic hash of the previous row
    current_hash TEXT NOT NULL -- Cryptographic hash of (prev_hash + payload + timestamp)
);

-- Index to ensure hash-chain continuity checks are fast
CREATE INDEX idx_ledger_sequence ON ledger_entries(sequence_id);

CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    adapters JSONB NOT NULL DEFAULT '[]'::jsonb,
    checkpoints JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_agents_last_seen ON agents (last_seen_at DESC);

-- One row per queued/running experiment the agent can lease.
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    spec_id UUID NOT NULL REFERENCES specs(spec_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    stopping JSONB DEFAULT '{}'::jsonb,
    resources JSONB DEFAULT '{}'::jsonb,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    lease_holder TEXT,
    lease_expires_at TIMESTAMPTZ,
    stop_info JSONB,
    target_agent TEXT REFERENCES agents(agent_id) ON UPDATE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_experiments_status_created
    ON experiments (status, created_at);
CREATE INDEX IF NOT EXISTS idx_experiments_lease_expires
    ON experiments (lease_expires_at)
    WHERE status = 'running';

-- Stopping decisions posted by the agent after each batch.
CREATE TABLE IF NOT EXISTS experiment_decisions (
    decision_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    experiment_id UUID NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_experiment_decisions_exp
    ON experiment_decisions (experiment_id, created_at);

-- Per-seed results (keeps attempt history; leaves job_results alone).
CREATE TABLE IF NOT EXISTS experiment_jobs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    experiment_id UUID NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
    train_seed INT NOT NULL,
    attempt INT NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    result_blob JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (experiment_id, train_seed, attempt)
);

CREATE INDEX IF NOT EXISTS idx_experiment_jobs_exp
    ON experiment_jobs (experiment_id, train_seed);

CREATE INDEX IF NOT EXISTS idx_experiments_target_agent
    ON experiments (target_agent)
    WHERE status = 'queued';
