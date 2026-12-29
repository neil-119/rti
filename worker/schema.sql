-- RTI Auth, Runner Discovery, and Ephemeral WebRTC Signaling schema (Cloudflare D1)
-- Zero MCP sessions, zero jobs, zero takes, zero prompts, zero profiles, zero media bytes.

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

CREATE TABLE IF NOT EXISTS rate_limits (
  key TEXT PRIMARY KEY,
  count INTEGER NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS user_terms_acceptances (
  uid TEXT NOT NULL,
  terms_version TEXT NOT NULL,
  email TEXT,
  accepted_at INTEGER NOT NULL,
  accepted_at_iso TEXT NOT NULL,
  user_agent TEXT,
  ip_hash TEXT,
  PRIMARY KEY (uid, terms_version)
);

CREATE TABLE IF NOT EXISTS runner_auth_codes (
  code_hash TEXT PRIMARY KEY,
  uid TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  id_token TEXT NOT NULL,
  refresh_token TEXT NOT NULL,
  code_challenge TEXT NOT NULL,
  state TEXT,
  expires_at INTEGER NOT NULL,
  used_at INTEGER,
  created_at INTEGER NOT NULL
);
