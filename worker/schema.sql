-- RTI Control-Plane & MCP Server schema for Cloudflare D1 (SQLite)

CREATE TABLE IF NOT EXISTS runners (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  uid TEXT NOT NULL,
  name TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'online',
  capabilities_json TEXT NOT NULL DEFAULT '{}',
  inventory_json TEXT NOT NULL DEFAULT '[]',
  auto_unload_models INTEGER NOT NULL DEFAULT 0,
  last_seen_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runners_tenant ON runners(tenant_id, status);

CREATE TABLE IF NOT EXISTS takes (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  uid TEXT NOT NULL,
  label TEXT NOT NULL,
  prompt TEXT NOT NULL,
  model_id TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  stage TEXT,
  progress INTEGER NOT NULL DEFAULT 0,
  image TEXT,
  error_message TEXT,
  elapsed_seconds REAL,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_takes_tenant ON takes(tenant_id, created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  runner_id TEXT,
  take_id TEXT NOT NULL,
  job_type TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  priority INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_poll ON jobs(tenant_id, status, runner_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_take_id ON jobs(take_id);

CREATE TABLE IF NOT EXISTS outbound_messages (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  runner_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  acked INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbound_runner_acked ON outbound_messages(tenant_id, runner_id, acked, created_at ASC);

CREATE TABLE IF NOT EXISTS runner_messages (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  runner_id TEXT NOT NULL,
  client_message_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL,
  UNIQUE(runner_id, client_message_id)
);
CREATE INDEX IF NOT EXISTS idx_runner_messages_tenant ON runner_messages(tenant_id, runner_id, created_at DESC);

CREATE TABLE IF NOT EXISTS profiles (
  id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  name TEXT NOT NULL,
  data_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profiles_tenant ON profiles(tenant_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS rate_limits (
  key TEXT PRIMARY KEY,
  count INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL
);
