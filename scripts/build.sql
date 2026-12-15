CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS specs (
    spec_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    adapter_name TEXT NOT NULL,
    backbone_name TEXT NOT NULL,
    raw_config JSONB NOT NULL,
    config_hash TEXT UNIQUE NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_specs_config ON specs USING gin (raw_config);

CREATE TABLE IF NOT EXISTS ledger_entries (
    sequence_id BIGSERIAL PRIMARY KEY,
    entry_id UUID DEFAULT uuid_generate_v4() UNIQUE,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL,
    prev_hash TEXT NOT NULL,
    current_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_sequence ON ledger_entries(sequence_id);

CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    adapters JSONB NOT NULL DEFAULT '[]'::jsonb,
    checkpoints JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_agents_last_seen ON agents (last_seen_at DESC);

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    spec_id UUID NOT NULL REFERENCES specs(spec_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    stopping JSONB NOT NULL,
    resources JSONB NOT NULL,
    lease_holder TEXT,
    lease_expires_at TIMESTAMPTZ,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    stop_reason TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    target_agent TEXT,
    CONSTRAINT fk_agent FOREIGN KEY (target_agent) REFERENCES agents(agent_id)
);

CREATE INDEX IF NOT EXISTS idx_experiments_status_created
    ON experiments (status, created_at);
CREATE INDEX IF NOT EXISTS idx_experiments_lease_expires
    ON experiments (lease_expires_at)
    WHERE status = 'running';
CREATE INDEX IF NOT EXISTS idx_experiments_target_agent
    ON experiments (target_agent)
    WHERE status = 'queued';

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
