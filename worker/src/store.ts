import type {
  QuotaResult,
  RtiStore,
  RunnerAuthCodeRecord,
  RunnerRecord,
  TermsAcceptanceRecord
} from './types.ts';

const RUNNER_ONLINE_TTL_SEC = 90;

function nowSec(): number {
  return Math.floor(Date.now() / 1000);
}

function safeJson<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export class D1RtiStore implements RtiStore {
  private readonly db: D1Database;
  constructor(db: D1Database) {
    this.db = db;
  }

  private mapRunner(row: Record<string, unknown>, now = nowSec()): RunnerRecord {
    const lastSeen = Number(row.last_seen_at || 0);
    const effectiveStatus = now - lastSeen <= RUNNER_ONLINE_TTL_SEC ? String(row.status || 'online') : 'offline';
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      uid: String(row.uid),
      name: String(row.name),
      status: effectiveStatus,
      capabilities: safeJson<Record<string, unknown>>(String(row.capabilities_json || '{}'), {}),
      inventory: safeJson<Array<Record<string, unknown>>>(String(row.inventory_json || '[]'), []),
      auto_unload_models: Boolean(row.auto_unload_models),
      last_seen_at: lastSeen,
      created_at: Number(row.created_at || 0),
      updated_at: Number(row.updated_at || 0)
    };
  }

  async listRunners(tenantId: string): Promise<RunnerRecord[]> {
    const res = await this.db
      .prepare('SELECT * FROM runners WHERE tenant_id = ? ORDER BY updated_at DESC')
      .bind(tenantId)
      .all<Record<string, unknown>>();
    const now = nowSec();
    return (res.results || []).map((row) => this.mapRunner(row, now));
  }

  async getRunner(id: string, tenantId: string): Promise<RunnerRecord | null> {
    const row = await this.db
      .prepare('SELECT * FROM runners WHERE id = ? AND tenant_id = ?')
      .bind(id, tenantId)
      .first<Record<string, unknown>>();
    return row ? this.mapRunner(row) : null;
  }

  async registerRunner(input: {
    id?: string;
    tenant_id: string;
    uid: string;
    name: string;
    capabilities: Record<string, unknown>;
    inventory: Array<Record<string, unknown>>;
    auto_unload_models?: boolean;
  }): Promise<RunnerRecord> {
    const now = nowSec();
    return this.upsertRunner({
      id: input.id || crypto.randomUUID(),
      tenant_id: input.tenant_id,
      uid: input.uid,
      name: input.name,
      status: 'online',
      capabilities: input.capabilities,
      inventory: input.inventory,
      auto_unload_models: Boolean(input.auto_unload_models),
      last_seen_at: now,
      created_at: now,
      updated_at: now
    });
  }

  async upsertRunner(runner: RunnerRecord): Promise<RunnerRecord> {
    const existing = await this.db
      .prepare('SELECT tenant_id FROM runners WHERE id = ?')
      .bind(runner.id)
      .first<{ tenant_id: string }>();
    if (existing && existing.tenant_id !== runner.tenant_id) {
      throw new Error(`Runner '${runner.id}' belongs to another tenant`);
    }

    await this.db
      .prepare(
        `INSERT INTO runners (id, tenant_id, uid, name, status, capabilities_json, inventory_json, auto_unload_models, last_seen_at, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           name = excluded.name,
           status = excluded.status,
           capabilities_json = excluded.capabilities_json,
           inventory_json = excluded.inventory_json,
           auto_unload_models = excluded.auto_unload_models,
           last_seen_at = excluded.last_seen_at,
           updated_at = excluded.updated_at
         WHERE runners.tenant_id = excluded.tenant_id`
      )
      .bind(
        runner.id,
        runner.tenant_id,
        runner.uid,
        runner.name,
        runner.status,
        JSON.stringify(runner.capabilities),
        JSON.stringify(runner.inventory),
        runner.auto_unload_models ? 1 : 0,
        runner.last_seen_at,
        runner.created_at,
        runner.updated_at
      )
      .run();
    return runner;
  }

  async updateRunner(
    id: string,
    tenantId: string,
    patch: {
      name?: string;
      status?: string;
      capabilities?: Record<string, unknown>;
      inventory?: Array<Record<string, unknown>>;
      auto_unload_models?: boolean;
    }
  ): Promise<RunnerRecord | null> {
    const existing = await this.getRunner(id, tenantId);
    if (!existing) return null;
    const now = nowSec();
    const name = patch.name ?? existing.name;
    const status = patch.status ?? existing.status;
    const capabilities = patch.capabilities ?? existing.capabilities;
    const inventory = patch.inventory ?? existing.inventory;
    const autoUnload = patch.auto_unload_models ?? existing.auto_unload_models;

    await this.db
      .prepare(
        `UPDATE runners
         SET name = ?,
             status = ?,
             capabilities_json = ?,
             inventory_json = ?,
             auto_unload_models = ?,
             last_seen_at = ?,
             updated_at = ?
         WHERE id = ? AND tenant_id = ?`
      )
      .bind(
        name,
        status,
        JSON.stringify(capabilities),
        JSON.stringify(inventory),
        autoUnload ? 1 : 0,
        now,
        now,
        id,
        tenantId
      )
      .run();
    return this.getRunner(id, tenantId);
  }

  async heartbeatRunner(
    id: string,
    tenantId: string,
    inventory?: Array<Record<string, unknown>>,
    capabilities?: Record<string, unknown>,
    status = 'online'
  ): Promise<RunnerRecord | null> {
    const now = nowSec();
    const res = await this.db
      .prepare(
        `UPDATE runners
         SET status = ?,
             last_seen_at = ?,
             updated_at = ?,
             inventory_json = COALESCE(?, inventory_json),
             capabilities_json = COALESCE(?, capabilities_json)
         WHERE id = ? AND tenant_id = ?`
      )
      .bind(
        status,
        now,
        now,
        inventory ? JSON.stringify(inventory) : null,
        capabilities ? JSON.stringify(capabilities) : null,
        id,
        tenantId
      )
      .run();
    if ((res.meta?.changes || 0) === 0) return null;
    return this.getRunner(id, tenantId);
  }

  async deleteRunner(id: string, tenantId: string): Promise<boolean> {
    const res = await this.db
      .prepare('DELETE FROM runners WHERE id = ? AND tenant_id = ?')
      .bind(id, tenantId)
      .run();
    return (res.meta?.changes || 0) > 0;
  }

  async incrementDailyQuota(key: string, limit: number): Promise<QuotaResult> {
    const now = nowSec();
    const row = await this.db
      .prepare(
        `INSERT INTO rate_limits (key, count, updated_at)
         VALUES (?, 1, ?)
         ON CONFLICT(key) DO UPDATE SET count = count + 1, updated_at = excluded.updated_at
         RETURNING count`
      )
      .bind(key, now)
      .first<{ count: number }>();
    const count = Number(row?.count || 1);
    return {
      allowed: count <= limit,
      count,
      limit,
      remaining: Math.max(0, limit - count)
    };
  }

  async recordTermsAcceptance(rec: TermsAcceptanceRecord): Promise<TermsAcceptanceRecord> {
    const existing = await this.getTermsAcceptance(rec.uid, rec.terms_version);
    if (existing) {
      return existing;
    }
    await this.db
      .prepare(
        `INSERT INTO user_terms_acceptances (uid, terms_version, email, accepted_at, accepted_at_iso, user_agent, ip_hash)
         VALUES (?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(uid, terms_version) DO NOTHING`
      )
      .bind(
        rec.uid,
        rec.terms_version,
        rec.email,
        rec.accepted_at,
        rec.accepted_at_iso,
        rec.user_agent,
        rec.ip_hash
      )
      .run();
    return (await this.getTermsAcceptance(rec.uid, rec.terms_version)) || rec;
  }

  async getTermsAcceptance(uid: string, termsVersion: string): Promise<TermsAcceptanceRecord | null> {
    const row = await this.db
      .prepare('SELECT * FROM user_terms_acceptances WHERE uid = ? AND terms_version = ?')
      .bind(uid, termsVersion)
      .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      uid: String(row.uid),
      terms_version: String(row.terms_version),
      email: row.email ? String(row.email) : null,
      accepted_at: Number(row.accepted_at || 0),
      accepted_at_iso: String(row.accepted_at_iso || ''),
      user_agent: row.user_agent ? String(row.user_agent) : null,
      ip_hash: row.ip_hash ? String(row.ip_hash) : null
    };
  }

  async createRunnerAuthCode(code: RunnerAuthCodeRecord): Promise<void> {
    const now = nowSec();
    await this.db.batch([
      this.db.prepare('DELETE FROM runner_auth_codes WHERE expires_at <= ? OR used_at IS NOT NULL').bind(now),
      this.db
        .prepare(
          `INSERT INTO runner_auth_codes (code_hash, uid, tenant_id, id_token, refresh_token, code_challenge, state, expires_at, used_at, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          code.code_hash,
          code.uid,
          code.tenant_id,
          code.id_token,
          code.refresh_token,
          code.code_challenge,
          code.state,
          code.expires_at,
          code.used_at,
          code.created_at
        )
    ]);
  }

  async consumeRunnerAuthCode(codeHash: string): Promise<RunnerAuthCodeRecord | null> {
    const now = nowSec();
    const row = await this.db
      .prepare(
        'DELETE FROM runner_auth_codes WHERE code_hash = ? AND used_at IS NULL AND expires_at > ? RETURNING *'
      )
      .bind(codeHash, now)
      .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      code_hash: String(row.code_hash),
      uid: String(row.uid),
      tenant_id: String(row.tenant_id),
      id_token: String(row.id_token),
      refresh_token: String(row.refresh_token),
      code_challenge: String(row.code_challenge),
      state: row.state ? String(row.state) : null,
      expires_at: Number(row.expires_at || 0),
      used_at: now,
      created_at: Number(row.created_at || 0)
    };
  }
}

export class MemoryRtiStore implements RtiStore {
  private runners = new Map<string, RunnerRecord>();
  private quotas = new Map<string, number>();
  private termsAcceptances = new Map<string, TermsAcceptanceRecord>();
  private runnerAuthCodes = new Map<string, RunnerAuthCodeRecord>();

  async listRunners(tenantId: string): Promise<RunnerRecord[]> {
    return [...this.runners.values()].filter((r) => r.tenant_id === tenantId);
  }

  async getRunner(id: string, tenantId: string): Promise<RunnerRecord | null> {
    const r = this.runners.get(id);
    return r && r.tenant_id === tenantId ? { ...r } : null;
  }

  async registerRunner(input: {
    id?: string;
    tenant_id: string;
    uid: string;
    name: string;
    capabilities: Record<string, unknown>;
    inventory: Array<Record<string, unknown>>;
    auto_unload_models?: boolean;
  }): Promise<RunnerRecord> {
    const now = nowSec();
    return this.upsertRunner({
      id: input.id || crypto.randomUUID(),
      tenant_id: input.tenant_id,
      uid: input.uid,
      name: input.name,
      status: 'online',
      capabilities: input.capabilities,
      inventory: input.inventory,
      auto_unload_models: Boolean(input.auto_unload_models),
      last_seen_at: now,
      created_at: now,
      updated_at: now
    });
  }

  async upsertRunner(runner: RunnerRecord): Promise<RunnerRecord> {
    const existing = this.runners.get(runner.id);
    if (existing && existing.tenant_id !== runner.tenant_id) {
      throw new Error(`Runner '${runner.id}' belongs to another tenant`);
    }
    this.runners.set(runner.id, { ...runner });
    return runner;
  }

  async updateRunner(
    id: string,
    tenantId: string,
    patch: {
      name?: string;
      status?: string;
      capabilities?: Record<string, unknown>;
      inventory?: Array<Record<string, unknown>>;
      auto_unload_models?: boolean;
    }
  ): Promise<RunnerRecord | null> {
    const existing = this.runners.get(id);
    if (!existing || existing.tenant_id !== tenantId) return null;
    const now = nowSec();
    const updated: RunnerRecord = {
      ...existing,
      name: patch.name ?? existing.name,
      status: patch.status ?? existing.status,
      capabilities: patch.capabilities ?? existing.capabilities,
      inventory: patch.inventory ?? existing.inventory,
      auto_unload_models: patch.auto_unload_models ?? existing.auto_unload_models,
      last_seen_at: now,
      updated_at: now
    };
    this.runners.set(id, updated);
    return { ...updated };
  }

  async heartbeatRunner(
    id: string,
    tenantId: string,
    inventory?: Array<Record<string, unknown>>,
    capabilities?: Record<string, unknown>,
    status = 'online'
  ): Promise<RunnerRecord | null> {
    const existing = this.runners.get(id);
    if (!existing || existing.tenant_id !== tenantId) return null;
    existing.status = status;
    existing.last_seen_at = nowSec();
    existing.updated_at = nowSec();
    if (inventory) existing.inventory = inventory;
    if (capabilities) existing.capabilities = capabilities;
    return { ...existing };
  }

  async deleteRunner(id: string, tenantId: string): Promise<boolean> {
    const existing = this.runners.get(id);
    if (!existing || existing.tenant_id !== tenantId) return false;
    this.runners.delete(id);
    return true;
  }

  async incrementDailyQuota(key: string, limit: number): Promise<QuotaResult> {
    const count = (this.quotas.get(key) || 0) + 1;
    this.quotas.set(key, count);
    return {
      allowed: count <= limit,
      count,
      limit,
      remaining: Math.max(0, limit - count)
    };
  }

  async recordTermsAcceptance(rec: TermsAcceptanceRecord): Promise<TermsAcceptanceRecord> {
    const k = `${rec.uid}:${rec.terms_version}`;
    const existing = this.termsAcceptances.get(k);
    if (existing) return { ...existing };
    const copy = { ...rec };
    this.termsAcceptances.set(k, copy);
    return { ...copy };
  }

  async getTermsAcceptance(uid: string, termsVersion: string): Promise<TermsAcceptanceRecord | null> {
    const rec = this.termsAcceptances.get(`${uid}:${termsVersion}`);
    return rec ? { ...rec } : null;
  }

  async createRunnerAuthCode(code: RunnerAuthCodeRecord): Promise<void> {
    const now = nowSec();
    for (const [k, v] of this.runnerAuthCodes.entries()) {
      if (v.expires_at <= now || v.used_at !== null) this.runnerAuthCodes.delete(k);
    }
    this.runnerAuthCodes.set(code.code_hash, { ...code });
  }

  async consumeRunnerAuthCode(codeHash: string): Promise<RunnerAuthCodeRecord | null> {
    const now = nowSec();
    const rec = this.runnerAuthCodes.get(codeHash);
    if (!rec || rec.used_at !== null || rec.expires_at <= now) {
      return null;
    }
    this.runnerAuthCodes.delete(codeHash);
    return { ...rec, used_at: now };
  }
}
