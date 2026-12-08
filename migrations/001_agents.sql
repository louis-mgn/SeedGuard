CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    adapters JSONB NOT NULL DEFAULT '[]'::jsonb,
    checkpoints JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_agents_last_seen ON agents (last_seen_at DESC);

ALTER TABLE experiments ADD COLUMN IF NOT EXISTS target_agent TEXT;

CREATE INDEX IF NOT EXISTS idx_experiments_target_agent
    ON experiments (target_agent)
    WHERE status = 'queued';
