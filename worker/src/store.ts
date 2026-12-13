import type { JobRecord, ProfileRecord, RtiStore, RunnerRecord, TakeRecord, UserRecord } from './types.ts';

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

  async createUser(user: UserRecord): Promise<{ created: boolean; user?: Omit<UserRecord, 'password_hash'> }> {
    const existing = await this.db
      .prepare('SELECT id FROM users WHERE email = ?')
      .bind(user.email)
      .first();
    if (existing) return { created: false };
    await this.db
      .prepare('INSERT INTO users (id, email, name, gpu, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)')
      .bind(user.id, user.email, user.name, user.gpu, user.password_hash, user.created_at)
      .run();
    const { password_hash: _ignored, ...pub } = user;
    return { created: true, user: pub };
  }

  async listRunners(tenantId: string): Promise<RunnerRecord[]> {
    const res = await this.db
      .prepare('SELECT * FROM runners WHERE tenant_id = ? ORDER BY updated_at DESC')
      .bind(tenantId)
      .all<Record<string, unknown>>();
    const now = nowSec();
    return (res.results || []).map((row) => {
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
    });
  }

  async upsertRunner(runner: RunnerRecord): Promise<RunnerRecord> {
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
           updated_at = excluded.updated_at`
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

  async heartbeatRunner(
    id: string,
    tenantId: string,
    inventory?: Array<Record<string, unknown>>,
    capabilities?: Record<string, unknown>
  ): Promise<boolean> {
    const now = nowSec();
    const res = await this.db
      .prepare(
        `UPDATE runners
         SET status = 'online',
             last_seen_at = ?,
             updated_at = ?,
             inventory_json = COALESCE(?, inventory_json),
             capabilities_json = COALESCE(?, capabilities_json)
         WHERE id = ? AND tenant_id = ?`
      )
      .bind(
        now,
        now,
        inventory ? JSON.stringify(inventory) : null,
        capabilities ? JSON.stringify(capabilities) : null,
        id,
        tenantId
      )
      .run();
    return (res.meta?.changes || 0) > 0;
  }

  async createTakeAndJob(take: TakeRecord, job: JobRecord): Promise<void> {
    await this.db.batch([
      this.db
        .prepare(
          `INSERT INTO takes (id, tenant_id, uid, label, prompt, model_id, status, stage, progress, image, error_message, elapsed_seconds, metadata_json, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          take.id,
          take.tenant_id,
          take.uid,
          take.label,
          take.prompt,
          take.model_id,
          take.status,
          take.stage,
          take.progress,
          take.image,
          take.error_message,
          take.elapsed_seconds,
          JSON.stringify(take.metadata),
          take.created_at,
          take.updated_at
        ),
      this.db
        .prepare(
          `INSERT INTO jobs (id, tenant_id, runner_id, take_id, job_type, status, priority, payload_json, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          job.id,
          job.tenant_id,
          job.runner_id,
          job.take_id,
          job.job_type,
          job.status,
          job.priority,
          JSON.stringify(job.payload),
          job.created_at,
          job.updated_at
        )
    ]);
  }

  async getTake(id: string, tenantId: string): Promise<TakeRecord | null> {
    const row = await this.db
      .prepare('SELECT * FROM takes WHERE id = ? AND tenant_id = ?')
      .bind(id, tenantId)
      .first<Record<string, unknown>>();
    return row ? this.mapTake(row) : null;
  }

  async listTakes(tenantId: string, limit = 50): Promise<TakeRecord[]> {
    const res = await this.db
      .prepare('SELECT * FROM takes WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?')
      .bind(tenantId, Math.min(Math.max(limit, 1), 200))
      .all<Record<string, unknown>>();
    return (res.results || []).map((r) => this.mapTake(r));
  }

  async pollJobForRunner(tenantId: string, runnerId: string): Promise<JobRecord | null> {
    const row = await this.db
      .prepare(
        `SELECT * FROM jobs
         WHERE tenant_id = ? AND status = 'queued' AND (runner_id IS NULL OR runner_id = ?)
         ORDER BY priority DESC, created_at ASC
         LIMIT 1`
      )
      .bind(tenantId, runnerId)
      .first<Record<string, unknown>>();
    if (!row) return null;

    const now = nowSec();
    const claim = await this.db
      .prepare(`UPDATE jobs SET status = 'running', runner_id = ?, updated_at = ? WHERE id = ? AND status = 'queued'`)
      .bind(runnerId, now, String(row.id))
      .run();
    if ((claim.meta?.changes || 0) === 0) return null;

    await this.db
      .prepare(`UPDATE takes SET status = 'generating', stage = 'Claimed by runner', updated_at = ? WHERE id = ?`)
      .bind(now, String(row.take_id))
      .run();

    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      runner_id: runnerId,
      take_id: String(row.take_id),
      job_type: String(row.job_type),
      status: 'running',
      priority: Number(row.priority || 0),
      payload: safeJson<Record<string, unknown>>(String(row.payload_json || '{}'), {}),
      created_at: Number(row.created_at || 0),
      updated_at: now
    };
  }

  async updateJobProgress(jobId: string, tenantId: string, progress: number, stage?: string): Promise<boolean> {
    const job = await this.db
      .prepare('SELECT take_id FROM jobs WHERE id = ? AND tenant_id = ?')
      .bind(jobId, tenantId)
      .first<{ take_id: string }>();
    if (!job) return false;
    const now = nowSec();
    await this.db
      .prepare('UPDATE takes SET progress = ?, stage = COALESCE(?, stage), updated_at = ? WHERE id = ?')
      .bind(Math.min(100, Math.max(0, Math.round(progress))), stage || null, now, job.take_id)
      .run();
    return true;
  }

  async completeJob(
    jobId: string,
    tenantId: string,
    status: 'completed' | 'failed',
    asset?: string,
    errorMessage?: string,
    elapsedSeconds?: number
  ): Promise<boolean> {
    const job = await this.db
      .prepare('SELECT take_id FROM jobs WHERE id = ? AND tenant_id = ?')
      .bind(jobId, tenantId)
      .first<{ take_id: string }>();
    if (!job) return false;
    const now = nowSec();
    await this.db.batch([
      this.db.prepare('UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?').bind(status, now, jobId),
      this.db
        .prepare(
          `UPDATE takes
           SET status = ?, progress = ?, stage = ?, image = COALESCE(?, image), error_message = ?, elapsed_seconds = COALESCE(?, elapsed_seconds), updated_at = ?
           WHERE id = ?`
        )
        .bind(
          status,
          status === 'completed' ? 100 : 0,
          status === 'completed' ? 'Completed' : errorMessage || 'Failed',
          asset || null,
          errorMessage || null,
          elapsedSeconds ?? null,
          now,
          job.take_id
        )
    ]);
    return true;
  }

  async cancelJobOrTake(id: string, tenantId: string): Promise<boolean> {
    const now = nowSec();
    const res1 = await this.db
      .prepare(`UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE (id = ? OR take_id = ?) AND tenant_id = ?`)
      .bind(now, id, id, tenantId)
      .run();
    const res2 = await this.db
      .prepare(`UPDATE takes SET status = 'cancelled', stage = 'Cancelled', updated_at = ? WHERE id = ? AND tenant_id = ?`)
      .bind(now, id, tenantId)
      .run();
    return (res1.meta?.changes || 0) + (res2.meta?.changes || 0) > 0;
  }

  async upsertProfile(profile: ProfileRecord): Promise<ProfileRecord> {
    await this.db
      .prepare(
        `INSERT INTO profiles (id, tenant_id, name, data_json, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET name = excluded.name, data_json = excluded.data_json, updated_at = excluded.updated_at`
      )
      .bind(profile.id, profile.tenant_id, profile.name, JSON.stringify(profile.data), profile.created_at, profile.updated_at)
      .run();
    return profile;
  }

  async getProfile(id: string, tenantId: string): Promise<ProfileRecord | null> {
    const row = await this.db
      .prepare('SELECT * FROM profiles WHERE id = ? AND tenant_id = ?')
      .bind(id, tenantId)
      .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      name: String(row.name),
      data: safeJson<Record<string, unknown>>(String(row.data_json || '{}'), {}),
      created_at: Number(row.created_at || 0),
      updated_at: Number(row.updated_at || 0)
    };
  }

  async listProfiles(tenantId: string): Promise<ProfileRecord[]> {
    const res = await this.db
      .prepare('SELECT * FROM profiles WHERE tenant_id = ? ORDER BY updated_at DESC')
      .bind(tenantId)
      .all<Record<string, unknown>>();
    return (res.results || []).map((row) => ({
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      name: String(row.name),
      data: safeJson<Record<string, unknown>>(String(row.data_json || '{}'), {}),
      created_at: Number(row.created_at || 0),
      updated_at: Number(row.updated_at || 0)
    }));
  }

  private mapTake(row: Record<string, unknown>): TakeRecord {
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      uid: String(row.uid),
      label: String(row.label),
      prompt: String(row.prompt),
      model_id: String(row.model_id),
      status: String(row.status) as TakeRecord['status'],
      stage: row.stage ? String(row.stage) : null,
      progress: Number(row.progress || 0),
      image: row.image ? String(row.image) : null,
      error_message: row.error_message ? String(row.error_message) : null,
      elapsed_seconds: row.elapsed_seconds !== null && row.elapsed_seconds !== undefined ? Number(row.elapsed_seconds) : null,
      metadata: safeJson<Record<string, unknown>>(String(row.metadata_json || '{}'), {}),
      created_at: Number(row.created_at || 0),
      updated_at: Number(row.updated_at || 0)
    };
  }
}

export class MemoryRtiStore implements RtiStore {
  private runners = new Map<string, RunnerRecord>();
  private takes = new Map<string, TakeRecord>();
  private jobs = new Map<string, JobRecord>();
  private profiles = new Map<string, ProfileRecord>();
  private users = new Map<string, UserRecord>();

  async createUser(user: UserRecord): Promise<{ created: boolean; user?: Omit<UserRecord, 'password_hash'> }> {
    if (this.users.has(user.email)) return { created: false };
    this.users.set(user.email, { ...user });
    const { password_hash: _ignored, ...pub } = user;
    return { created: true, user: pub };
  }

  async listRunners(tenantId: string): Promise<RunnerRecord[]> {
    return [...this.runners.values()].filter((r) => r.tenant_id === tenantId);
  }

  async upsertRunner(runner: RunnerRecord): Promise<RunnerRecord> {
    this.runners.set(runner.id, { ...runner });
    return runner;
  }

  async heartbeatRunner(
    id: string,
    tenantId: string,
    inventory?: Array<Record<string, unknown>>,
    capabilities?: Record<string, unknown>
  ): Promise<boolean> {
    const existing = this.runners.get(id);
    if (!existing || existing.tenant_id !== tenantId) return false;
    existing.status = 'online';
    existing.last_seen_at = nowSec();
    existing.updated_at = nowSec();
    if (inventory) existing.inventory = inventory;
    if (capabilities) existing.capabilities = capabilities;
    return true;
  }

  async createTakeAndJob(take: TakeRecord, job: JobRecord): Promise<void> {
    this.takes.set(take.id, { ...take });
    this.jobs.set(job.id, { ...job });
  }

  async getTake(id: string, tenantId: string): Promise<TakeRecord | null> {
    const t = this.takes.get(id);
    return t && t.tenant_id === tenantId ? { ...t } : null;
  }

  async listTakes(tenantId: string, limit = 50): Promise<TakeRecord[]> {
    return [...this.takes.values()]
      .filter((t) => t.tenant_id === tenantId)
      .sort((a, b) => b.created_at - a.created_at)
      .slice(0, limit);
  }

  async pollJobForRunner(tenantId: string, runnerId: string): Promise<JobRecord | null> {
    const queued = [...this.jobs.values()]
      .filter((j) => j.tenant_id === tenantId && j.status === 'queued' && (!j.runner_id || j.runner_id === runnerId))
      .sort((a, b) => b.priority - a.priority || a.created_at - b.created_at);
    const next = queued[0];
    if (!next) return null;
    next.status = 'running';
    next.runner_id = runnerId;
    next.updated_at = nowSec();
    const take = this.takes.get(next.take_id);
    if (take) {
      take.status = 'generating';
      take.stage = 'Claimed by runner';
      take.updated_at = nowSec();
    }
    return { ...next };
  }

  async updateJobProgress(jobId: string, tenantId: string, progress: number, stage?: string): Promise<boolean> {
    const job = this.jobs.get(jobId);
    if (!job || job.tenant_id !== tenantId) return false;
    const take = this.takes.get(job.take_id);
    if (take) {
      take.progress = progress;
      if (stage) take.stage = stage;
      take.updated_at = nowSec();
    }
    return true;
  }

  async completeJob(
    jobId: string,
    tenantId: string,
    status: 'completed' | 'failed',
    asset?: string,
    errorMessage?: string,
    elapsedSeconds?: number
  ): Promise<boolean> {
    const job = this.jobs.get(jobId);
    if (!job || job.tenant_id !== tenantId) return false;
    job.status = status;
    job.updated_at = nowSec();
    const take = this.takes.get(job.take_id);
    if (take) {
      take.status = status;
      take.progress = status === 'completed' ? 100 : 0;
      take.stage = status === 'completed' ? 'Completed' : errorMessage || 'Failed';
      if (asset) take.image = asset;
      take.error_message = errorMessage || null;
      if (elapsedSeconds !== undefined) take.elapsed_seconds = elapsedSeconds;
      take.updated_at = nowSec();
    }
    return true;
  }

  async cancelJobOrTake(id: string, tenantId: string): Promise<boolean> {
    let changed = false;
    for (const j of this.jobs.values()) {
      if (j.tenant_id === tenantId && (j.id === id || j.take_id === id)) {
        j.status = 'cancelled';
        changed = true;
      }
    }
    const t = this.takes.get(id);
    if (t && t.tenant_id === tenantId) {
      t.status = 'cancelled';
      t.stage = 'Cancelled';
      changed = true;
    }
    return changed;
  }

  async upsertProfile(profile: ProfileRecord): Promise<ProfileRecord> {
    this.profiles.set(profile.id, { ...profile });
    return profile;
  }

  async getProfile(id: string, tenantId: string): Promise<ProfileRecord | null> {
    const p = this.profiles.get(id);
    return p && p.tenant_id === tenantId ? { ...p } : null;
  }

  async listProfiles(tenantId: string): Promise<ProfileRecord[]> {
    return [...this.profiles.values()].filter((p) => p.tenant_id === tenantId);
  }
}
