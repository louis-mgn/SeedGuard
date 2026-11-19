-- Option 2 additive schema (does not alter existing specs / job_results / ledger_entries).
-- Apply after scripts/build.sql.
-- Proves: experiment queue + agent lease without rewriting the sync /experiment/run path.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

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

-- Per-seed results for Option 2 (keeps attempt history; leaves job_results alone).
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
