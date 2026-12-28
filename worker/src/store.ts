import { isJobCompatibleWithRunner } from '@rti/core';
import type {
  JobRecord,
  OAuthClientRecord,
  OAuthCodeRecord,
  OAuthTokenRecord,
  OutboundMessageRecord,
  ProfileRecord,
  QuotaResult,
  RtiStore,
  RunnerAuthCodeRecord,
  RunnerMessageReceiptRecord,
  RunnerRecord,
  TakeRecord,
  TermsAcceptanceRecord
} from './types.ts';

const RUNNER_ONLINE_TTL_SEC = 90;
const CAS_POLL_MAX_ATTEMPTS = 5;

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

  private mapJob(row: Record<string, unknown>): JobRecord {
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      runner_id: row.runner_id ? String(row.runner_id) : null,
      take_id: String(row.take_id),
      job_type: String(row.job_type),
      status: String(row.status) as JobRecord['status'],
      priority: Number(row.priority || 0),
      payload: safeJson<Record<string, unknown>>(String(row.payload_json || '{}'), {}),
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

  async listTakes(
    tenantId: string,
    limitOrOpts: number | { status?: string; limit?: number } = 50
  ): Promise<TakeRecord[]> {
    const limit = typeof limitOrOpts === 'number' ? limitOrOpts : limitOrOpts.limit ?? 50;
    const statusFilter = typeof limitOrOpts === 'object' ? limitOrOpts.status : undefined;
    const bounded = Math.min(Math.max(limit, 1), 200);
    const res = statusFilter
      ? await this.db
          .prepare('SELECT * FROM takes WHERE tenant_id = ? AND status = ? ORDER BY created_at DESC LIMIT ?')
          .bind(tenantId, statusFilter, bounded)
          .all<Record<string, unknown>>()
      : await this.db
          .prepare('SELECT * FROM takes WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?')
          .bind(tenantId, bounded)
          .all<Record<string, unknown>>();
    return (res.results || []).map((r) => this.mapTake(r));
  }

  async pollJobForRunner(tenantId: string, runnerId: string): Promise<JobRecord | null> {
    for (let attempt = 0; attempt < CAS_POLL_MAX_ATTEMPTS; attempt += 1) {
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
        .prepare(
          `UPDATE jobs SET status = 'running', runner_id = ?, updated_at = ?
           WHERE id = ? AND tenant_id = ? AND status = 'queued'`
        )
        .bind(runnerId, now, String(row.id), tenantId)
        .run();
      if ((claim.meta?.changes || 0) === 0) {
        continue;
      }

      await this.db
        .prepare(`UPDATE takes SET status = 'generating', stage = 'Claimed by runner', updated_at = ? WHERE id = ? AND tenant_id = ?`)
        .bind(now, String(row.take_id), tenantId)
        .run();

      return {
        ...this.mapJob(row),
        runner_id: runnerId,
        status: 'running',
        updated_at: now
      };
    }
    return null;
  }

  async fetchRunnerInbox(
    tenantId: string,
    runnerId: string
  ): Promise<{ jobs: JobRecord[]; messages: OutboundMessageRecord[] }> {
    const jobRes = await this.db
      .prepare(
        `SELECT * FROM jobs
         WHERE tenant_id = ? AND status = 'queued' AND (runner_id IS NULL OR runner_id = ?)
         ORDER BY priority DESC, created_at ASC`
      )
      .bind(tenantId, runnerId)
      .all<Record<string, unknown>>();

    const msgRes = await this.db
      .prepare(
        `SELECT * FROM outbound_messages
         WHERE tenant_id = ? AND runner_id = ? AND acked = 0
         ORDER BY created_at ASC`
      )
      .bind(tenantId, runnerId)
      .all<Record<string, unknown>>();

    const runner = await this.getRunner(runnerId, tenantId);
    const allJobs = (jobRes.results || []).map((r) => this.mapJob(r));
    const compatibleJobs = runner
      ? allJobs.filter((job) => job.runner_id === runnerId || isJobCompatibleWithRunner(runner, job))
      : allJobs;

    return {
      jobs: compatibleJobs,
      messages: (msgRes.results || []).map((m) => ({
        id: String(m.id),
        tenant_id: String(m.tenant_id),
        runner_id: String(m.runner_id),
        kind: String(m.kind),
        payload: safeJson<Record<string, unknown>>(String(m.payload_json || '{}'), {}),
        acked: Boolean(m.acked),
        created_at: Number(m.created_at || 0)
      }))
    };
  }

  async ackRunnerInbox(
    tenantId: string,
    runnerId: string,
    jobIds: string[],
    messageIds: string[]
  ): Promise<{ jobs_acked: number; messages_acked: number }> {
    const now = nowSec();
    let jobsAcked = 0;
    let messagesAcked = 0;

    for (const jobId of jobIds) {
      const job = await this.db
        .prepare(`SELECT take_id FROM jobs WHERE id = ? AND tenant_id = ? AND (runner_id IS NULL OR runner_id = ?)`)
        .bind(jobId, tenantId, runnerId)
        .first<{ take_id: string }>();
      if (!job) continue;

      const claim = await this.db
        .prepare(
          `UPDATE jobs SET status = 'running', runner_id = ?, updated_at = ?
           WHERE id = ? AND tenant_id = ? AND status = 'queued' AND (runner_id IS NULL OR runner_id = ?)`
        )
        .bind(runnerId, now, jobId, tenantId, runnerId)
        .run();
      if ((claim.meta?.changes || 0) > 0) {
        jobsAcked += 1;
        await this.db
          .prepare(`UPDATE takes SET status = 'generating', stage = 'Starting...', updated_at = ? WHERE id = ? AND tenant_id = ?`)
          .bind(now, job.take_id, tenantId)
          .run();
      }
    }

    for (const msgId of messageIds) {
      const ack = await this.db
        .prepare(`UPDATE outbound_messages SET acked = 1 WHERE id = ? AND runner_id = ? AND tenant_id = ? AND acked = 0`)
        .bind(msgId, runnerId, tenantId)
        .run();
      if ((ack.meta?.changes || 0) > 0) {
        messagesAcked += 1;
      }
    }

    return { jobs_acked: jobsAcked, messages_acked: messagesAcked };
  }

  async enqueueOutboundMessage(params: {
    tenant_id: string;
    runner_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): Promise<OutboundMessageRecord> {
    const id = crypto.randomUUID();
    const now = nowSec();
    await this.db
      .prepare(
        `INSERT INTO outbound_messages (id, tenant_id, runner_id, kind, payload_json, acked, created_at)
         VALUES (?, ?, ?, ?, ?, 0, ?)`
      )
      .bind(id, params.tenant_id, params.runner_id, params.kind, JSON.stringify(params.payload), now)
      .run();
    return {
      id,
      tenant_id: params.tenant_id,
      runner_id: params.runner_id,
      kind: params.kind,
      payload: params.payload,
      acked: false,
      created_at: now
    };
  }

  async recordRunnerMessage(params: {
    tenant_id: string;
    runner_id: string;
    client_message_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): Promise<{ id: string; client_message_id: string; created: boolean }> {
    const ownedRunner = await this.db
      .prepare('SELECT id FROM runners WHERE id = ? AND tenant_id = ?')
      .bind(params.runner_id, params.tenant_id)
      .first<{ id: string }>();
    if (!ownedRunner) {
      throw new Error('Runner not found');
    }

    const existing = await this.db
      .prepare(
        `SELECT id, client_message_id, tenant_id FROM runner_messages WHERE runner_id = ? AND tenant_id = ? AND client_message_id = ?`
      )
      .bind(params.runner_id, params.tenant_id, params.client_message_id)
      .first<{ id: string; client_message_id: string; tenant_id: string }>();

    if (existing) {
      return { id: existing.id, client_message_id: existing.client_message_id, created: false };
    }

    const id = crypto.randomUUID();
    const now = nowSec();
    await this.db
      .prepare(
        `INSERT INTO runner_messages (id, tenant_id, runner_id, client_message_id, kind, payload_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .bind(id, params.tenant_id, params.runner_id, params.client_message_id, params.kind, JSON.stringify(params.payload), now)
      .run();

    await this.heartbeatRunner(params.runner_id, params.tenant_id);

    const p = params.payload;
    const jobId = typeof p.job_id === 'string' ? p.job_id : null;
    if (jobId) {
      if (params.kind === 'job_progress') {
        const progress = typeof p.progress === 'number' ? p.progress : 0;
        const stage = typeof p.stage === 'string' ? p.stage : undefined;
        await this.updateJobProgress(jobId, params.tenant_id, progress, stage);
      } else if (params.kind === 'job_complete') {
        const asset = typeof p.asset_id === 'string' ? p.asset_id : typeof p.image === 'string' ? p.image : undefined;
        await this.completeJob(
          jobId,
          params.tenant_id,
          'completed',
          asset,
          undefined,
          typeof p.elapsed_seconds === 'number' ? p.elapsed_seconds : undefined
        );
      } else if (params.kind === 'job_failed') {
        const errMsg = typeof p.error === 'string' ? p.error : 'Failed';
        await this.completeJob(jobId, params.tenant_id, 'failed', undefined, errMsg);
      }
    }

    return { id, client_message_id: params.client_message_id, created: true };
  }

  async listRunnerReceipts(tenantId: string, runnerId: string): Promise<RunnerMessageReceiptRecord[]> {
    const res = await this.db
      .prepare(
        `SELECT * FROM runner_messages
         WHERE tenant_id = ? AND runner_id = ?
         ORDER BY created_at DESC LIMIT 100`
      )
      .bind(tenantId, runnerId)
      .all<Record<string, unknown>>();
    return (res.results || []).map((r) => ({
      id: String(r.id),
      tenant_id: String(r.tenant_id),
      runner_id: String(r.runner_id),
      client_message_id: String(r.client_message_id),
      kind: String(r.kind),
      payload: safeJson<Record<string, unknown>>(String(r.payload_json || '{}'), {}),
      created_at: Number(r.created_at || 0)
    }));
  }

  async updateJobProgress(jobId: string, tenantId: string, progress: number, stage?: string): Promise<boolean> {
    const job = await this.db
      .prepare('SELECT take_id FROM jobs WHERE id = ? AND tenant_id = ?')
      .bind(jobId, tenantId)
      .first<{ take_id: string }>();
    if (!job) return false;
    const now = nowSec();
    await this.db
      .prepare('UPDATE takes SET progress = ?, stage = COALESCE(?, stage), updated_at = ? WHERE id = ? AND tenant_id = ?')
      .bind(Math.min(100, Math.max(0, Math.round(progress))), stage || null, now, job.take_id, tenantId)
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
      this.db
        .prepare('UPDATE jobs SET status = ?, updated_at = ? WHERE id = ? AND tenant_id = ?')
        .bind(status, now, jobId, tenantId),
      this.db
        .prepare(
          `UPDATE takes
           SET status = ?, progress = ?, stage = ?, image = COALESCE(?, image), error_message = ?, elapsed_seconds = COALESCE(?, elapsed_seconds), updated_at = ?
           WHERE id = ? AND tenant_id = ?`
        )
        .bind(
          status,
          status === 'completed' ? 100 : 0,
          status === 'completed' ? 'Completed' : errorMessage || 'Failed',
          asset || null,
          errorMessage || null,
          elapsedSeconds ?? null,
          now,
          job.take_id,
          tenantId
        )
    ]);
    return true;
  }

  async cancelJobOrTake(id: string, tenantId: string): Promise<boolean> {
    const now = nowSec();
    const jobRow = await this.db
      .prepare(`SELECT id, runner_id, take_id FROM jobs WHERE (id = ? OR take_id = ?) AND tenant_id = ? LIMIT 1`)
      .bind(id, id, tenantId)
      .first<{ id: string; runner_id: string | null; take_id: string }>();
    const res1 = await this.db
      .prepare(`UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE (id = ? OR take_id = ?) AND tenant_id = ?`)
      .bind(now, id, id, tenantId)
      .run();
    const res2 = await this.db
      .prepare(`UPDATE takes SET status = 'cancelled', stage = 'Cancelled', updated_at = ? WHERE id = ? AND tenant_id = ?`)
      .bind(now, id, tenantId)
      .run();
    if (jobRow?.runner_id) {
      await this.enqueueOutboundMessage({
        tenant_id: tenantId,
        runner_id: jobRow.runner_id,
        kind: 'cancel_job',
        payload: { job_id: jobRow.id, take_id: jobRow.take_id }
      });
    }
    return (res1.meta?.changes || 0) + (res2.meta?.changes || 0) > 0;
  }

  async upsertProfile(profile: ProfileRecord): Promise<ProfileRecord> {
    const existing = await this.db
      .prepare('SELECT tenant_id FROM profiles WHERE id = ?')
      .bind(profile.id)
      .first<{ tenant_id: string }>();
    if (existing && existing.tenant_id !== profile.tenant_id) {
      throw new Error(`Profile '${profile.id}' belongs to another tenant`);
    }

    await this.db
      .prepare(
        `INSERT INTO profiles (id, tenant_id, name, data_json, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET name = excluded.name, data_json = excluded.data_json, updated_at = excluded.updated_at
         WHERE profiles.tenant_id = excluded.tenant_id`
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

  async createOAuthClient(client: OAuthClientRecord): Promise<OAuthClientRecord> {
    await this.db
      .prepare(
        `INSERT INTO oauth_clients (client_id, client_name, redirect_uris_json, grant_types_json, response_types_json, token_endpoint_auth_method, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .bind(
        client.client_id,
        client.client_name,
        JSON.stringify(client.redirect_uris),
        JSON.stringify(client.grant_types),
        JSON.stringify(client.response_types),
        client.token_endpoint_auth_method,
        client.created_at
      )
      .run();
    return client;
  }

  async getOAuthClient(clientId: string): Promise<OAuthClientRecord | null> {
    const row = await this.db
      .prepare('SELECT * FROM oauth_clients WHERE client_id = ?')
      .bind(clientId)
      .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      client_id: String(row.client_id),
      client_name: String(row.client_name),
      redirect_uris: safeJson<string[]>(String(row.redirect_uris_json || '[]'), []),
      grant_types: safeJson<string[]>(String(row.grant_types_json || '[]'), []),
      response_types: safeJson<string[]>(String(row.response_types_json || '[]'), []),
      token_endpoint_auth_method: String(row.token_endpoint_auth_method || 'none'),
      created_at: Number(row.created_at || 0)
    };
  }

  async createOAuthCode(code: OAuthCodeRecord): Promise<void> {
    const now = nowSec();
    await this.db.batch([
      this.db.prepare('DELETE FROM oauth_codes WHERE expires_at <= ? OR used_at IS NOT NULL').bind(now),
      this.db
        .prepare(
          `INSERT INTO oauth_codes (code_hash, client_id, uid, tenant_id, redirect_uri, code_challenge, code_challenge_method, scope, resource, state, expires_at, used_at, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          code.code_hash,
          code.client_id,
          code.uid,
          code.tenant_id,
          code.redirect_uri,
          code.code_challenge,
          code.code_challenge_method,
          code.scope,
          code.resource,
          code.state,
          code.expires_at,
          code.used_at,
          code.created_at
        )
    ]);
  }

  async consumeOAuthCode(codeHash: string): Promise<OAuthCodeRecord | null> {
    const now = nowSec();
    const row = await this.db
      .prepare('SELECT * FROM oauth_codes WHERE code_hash = ? AND used_at IS NULL AND expires_at > ?')
      .bind(codeHash, now)
      .first<Record<string, unknown>>();
    if (!row) return null;
    const upd = await this.db
      .prepare('UPDATE oauth_codes SET used_at = ? WHERE code_hash = ? AND used_at IS NULL AND expires_at > ?')
      .bind(now, codeHash, now)
      .run();
    if ((upd.meta?.changes || 0) !== 1) return null;
    return {
      code_hash: String(row.code_hash),
      client_id: String(row.client_id),
      uid: String(row.uid),
      tenant_id: String(row.tenant_id),
      redirect_uri: String(row.redirect_uri),
      code_challenge: String(row.code_challenge),
      code_challenge_method: String(row.code_challenge_method),
      scope: String(row.scope),
      resource: row.resource ? String(row.resource) : null,
      state: row.state ? String(row.state) : null,
      expires_at: Number(row.expires_at || 0),
      used_at: now,
      created_at: Number(row.created_at || 0)
    };
  }

  async createOAuthToken(token: OAuthTokenRecord): Promise<void> {
    const now = nowSec();
    await this.db.batch([
      this.db.prepare('DELETE FROM oauth_tokens WHERE expires_at <= ?').bind(now),
      this.db
        .prepare(
          `INSERT INTO oauth_tokens (token_hash, token_type, client_id, uid, tenant_id, scope, resource, expires_at, revoked_at, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .bind(
          token.token_hash,
          token.token_type,
          token.client_id,
          token.uid,
          token.tenant_id,
          token.scope,
          token.resource,
          token.expires_at,
          token.revoked_at,
          token.created_at
        )
    ]);
  }

  async consumeRefreshToken(tokenHash: string, clientId: string): Promise<OAuthTokenRecord | null> {
    const now = nowSec();
    const row = await this.db
      .prepare(
        `UPDATE oauth_tokens
         SET revoked_at = ?
         WHERE token_hash = ? AND token_type = 'refresh' AND client_id = ? AND revoked_at IS NULL AND expires_at > ?
         RETURNING *`
      )
      .bind(now, tokenHash, clientId, now)
      .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      token_hash: String(row.token_hash),
      token_type: 'refresh',
      client_id: String(row.client_id),
      uid: String(row.uid),
      tenant_id: String(row.tenant_id),
      scope: String(row.scope),
      resource: row.resource ? String(row.resource) : null,
      expires_at: Number(row.expires_at || 0),
      revoked_at: now,
      created_at: Number(row.created_at || 0)
    };
  }

  async getActiveOAuthToken(tokenHash: string, expectedType?: 'access' | 'refresh'): Promise<OAuthTokenRecord | null> {
    const now = nowSec();
    const row = expectedType
      ? await this.db
          .prepare(
            'SELECT * FROM oauth_tokens WHERE token_hash = ? AND token_type = ? AND revoked_at IS NULL AND expires_at > ?'
          )
          .bind(tokenHash, expectedType, now)
          .first<Record<string, unknown>>()
      : await this.db
          .prepare('SELECT * FROM oauth_tokens WHERE token_hash = ? AND revoked_at IS NULL AND expires_at > ?')
          .bind(tokenHash, now)
          .first<Record<string, unknown>>();
    if (!row) return null;
    return {
      token_hash: String(row.token_hash),
      token_type: String(row.token_type) as 'access' | 'refresh',
      client_id: String(row.client_id),
      uid: String(row.uid),
      tenant_id: String(row.tenant_id),
      scope: String(row.scope),
      resource: row.resource ? String(row.resource) : null,
      expires_at: Number(row.expires_at || 0),
      revoked_at: row.revoked_at !== null && row.revoked_at !== undefined ? Number(row.revoked_at) : null,
      created_at: Number(row.created_at || 0)
    };
  }

  async revokeOAuthToken(tokenHash: string): Promise<boolean> {
    const now = nowSec();
    const res = await this.db
      .prepare('UPDATE oauth_tokens SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL')
      .bind(now, tokenHash)
      .run();
    return (res.meta?.changes || 0) > 0;
  }

  async revokeAllOAuthTokensForUser(uid: string): Promise<number> {
    const now = nowSec();
    const res = await this.db
      .prepare('UPDATE oauth_tokens SET revoked_at = ? WHERE uid = ? AND revoked_at IS NULL')
      .bind(now, uid)
      .run();
    return Number(res.meta?.changes || 0);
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
      elapsed_seconds:
        row.elapsed_seconds !== null && row.elapsed_seconds !== undefined ? Number(row.elapsed_seconds) : null,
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
  private outboundMessages = new Map<string, OutboundMessageRecord>();
  private runnerMessages = new Map<string, RunnerMessageReceiptRecord>();
  private profiles = new Map<string, ProfileRecord>();
  private quotas = new Map<string, number>();
  private termsAcceptances = new Map<string, TermsAcceptanceRecord>();
  private oauthClients = new Map<string, OAuthClientRecord>();
  private oauthCodes = new Map<string, OAuthCodeRecord>();
  private oauthTokens = new Map<string, OAuthTokenRecord>();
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

  async createTakeAndJob(take: TakeRecord, job: JobRecord): Promise<void> {
    this.takes.set(take.id, { ...take });
    this.jobs.set(job.id, { ...job });
  }

  async getTake(id: string, tenantId: string): Promise<TakeRecord | null> {
    const t = this.takes.get(id);
    return t && t.tenant_id === tenantId ? { ...t } : null;
  }

  async listTakes(
    tenantId: string,
    limitOrOpts: number | { status?: string; limit?: number } = 50
  ): Promise<TakeRecord[]> {
    const limit = typeof limitOrOpts === 'number' ? limitOrOpts : limitOrOpts.limit ?? 50;
    const statusFilter = typeof limitOrOpts === 'object' ? limitOrOpts.status : undefined;
    return [...this.takes.values()]
      .filter((t) => t.tenant_id === tenantId && (!statusFilter || t.status === statusFilter))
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
    if (take && take.tenant_id === tenantId) {
      take.status = 'generating';
      take.stage = 'Claimed by runner';
      take.updated_at = nowSec();
    }
    return { ...next };
  }

  async fetchRunnerInbox(
    tenantId: string,
    runnerId: string
  ): Promise<{ jobs: JobRecord[]; messages: OutboundMessageRecord[] }> {
    const jobs = [...this.jobs.values()]
      .filter((j) => j.tenant_id === tenantId && j.status === 'queued' && (!j.runner_id || j.runner_id === runnerId))
      .sort((a, b) => b.priority - a.priority || a.created_at - b.created_at)
      .map((j) => ({ ...j }));

    const messages = [...this.outboundMessages.values()]
      .filter((m) => m.tenant_id === tenantId && m.runner_id === runnerId && !m.acked)
      .sort((a, b) => a.created_at - b.created_at)
      .map((m) => ({ ...m }));

    return { jobs, messages };
  }

  async ackRunnerInbox(
    tenantId: string,
    runnerId: string,
    jobIds: string[],
    messageIds: string[]
  ): Promise<{ jobs_acked: number; messages_acked: number }> {
    let jobsAcked = 0;
    let messagesAcked = 0;
    const now = nowSec();

    for (const jobId of jobIds) {
      const job = this.jobs.get(jobId);
      if (!job || job.tenant_id !== tenantId || job.status !== 'queued') continue;
      if (job.runner_id && job.runner_id !== runnerId) continue;
      job.status = 'running';
      job.runner_id = runnerId;
      job.updated_at = now;
      jobsAcked += 1;
      const take = this.takes.get(job.take_id);
      if (take && take.tenant_id === tenantId) {
        take.status = 'generating';
        take.stage = 'Starting...';
        take.updated_at = now;
      }
    }

    for (const msgId of messageIds) {
      const msg = this.outboundMessages.get(msgId);
      if (msg && msg.tenant_id === tenantId && msg.runner_id === runnerId && !msg.acked) {
        msg.acked = true;
        messagesAcked += 1;
      }
    }

    return { jobs_acked: jobsAcked, messages_acked: messagesAcked };
  }

  async enqueueOutboundMessage(params: {
    tenant_id: string;
    runner_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): Promise<OutboundMessageRecord> {
    const rec: OutboundMessageRecord = {
      id: crypto.randomUUID(),
      tenant_id: params.tenant_id,
      runner_id: params.runner_id,
      kind: params.kind,
      payload: params.payload,
      acked: false,
      created_at: nowSec()
    };
    this.outboundMessages.set(rec.id, rec);
    return { ...rec };
  }

  async recordRunnerMessage(params: {
    tenant_id: string;
    runner_id: string;
    client_message_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): Promise<{ id: string; client_message_id: string; created: boolean }> {
    const runner = this.runners.get(params.runner_id);
    if (!runner || runner.tenant_id !== params.tenant_id) {
      throw new Error('Runner not found');
    }
    const dedupKey = `${params.tenant_id}:${params.runner_id}:${params.client_message_id}`;
    const existing = this.runnerMessages.get(dedupKey);
    if (existing) {
      return { id: existing.id, client_message_id: existing.client_message_id, created: false };
    }

    const rec: RunnerMessageReceiptRecord = {
      id: crypto.randomUUID(),
      tenant_id: params.tenant_id,
      runner_id: params.runner_id,
      client_message_id: params.client_message_id,
      kind: params.kind,
      payload: params.payload,
      created_at: nowSec()
    };
    this.runnerMessages.set(dedupKey, rec);
    await this.heartbeatRunner(params.runner_id, params.tenant_id);

    const p = params.payload;
    const jobId = typeof p.job_id === 'string' ? p.job_id : null;
    if (jobId) {
      if (params.kind === 'job_progress') {
        const progress = typeof p.progress === 'number' ? p.progress : 0;
        const stage = typeof p.stage === 'string' ? p.stage : undefined;
        await this.updateJobProgress(jobId, params.tenant_id, progress, stage);
      } else if (params.kind === 'job_complete') {
        const asset = typeof p.asset_id === 'string' ? p.asset_id : typeof p.image === 'string' ? p.image : undefined;
        await this.completeJob(
          jobId,
          params.tenant_id,
          'completed',
          asset,
          undefined,
          typeof p.elapsed_seconds === 'number' ? p.elapsed_seconds : undefined
        );
      } else if (params.kind === 'job_failed') {
        const errMsg = typeof p.error === 'string' ? p.error : 'Failed';
        await this.completeJob(jobId, params.tenant_id, 'failed', undefined, errMsg);
      }
    }

    return { id: rec.id, client_message_id: rec.client_message_id, created: true };
  }

  async listRunnerReceipts(tenantId: string, runnerId: string): Promise<RunnerMessageReceiptRecord[]> {
    return [...this.runnerMessages.values()]
      .filter((r) => r.tenant_id === tenantId && r.runner_id === runnerId)
      .sort((a, b) => b.created_at - a.created_at)
      .slice(0, 100)
      .map((r) => ({ ...r }));
  }

  async updateJobProgress(jobId: string, tenantId: string, progress: number, stage?: string): Promise<boolean> {
    const job = this.jobs.get(jobId);
    if (!job || job.tenant_id !== tenantId) return false;
    const take = this.takes.get(job.take_id);
    if (take && take.tenant_id === tenantId) {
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
    if (take && take.tenant_id === tenantId) {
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
        if (j.runner_id) {
          await this.enqueueOutboundMessage({
            tenant_id: tenantId,
            runner_id: j.runner_id,
            kind: 'cancel_job',
            payload: { job_id: j.id, take_id: j.take_id }
          });
        }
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
    const existing = this.profiles.get(profile.id);
    if (existing && existing.tenant_id !== profile.tenant_id) {
      throw new Error(`Profile '${profile.id}' belongs to another tenant`);
    }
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

  async createOAuthClient(client: OAuthClientRecord): Promise<OAuthClientRecord> {
    const copy: OAuthClientRecord = {
      ...client,
      redirect_uris: [...client.redirect_uris],
      grant_types: [...client.grant_types],
      response_types: [...client.response_types]
    };
    this.oauthClients.set(client.client_id, copy);
    return copy;
  }

  async getOAuthClient(clientId: string): Promise<OAuthClientRecord | null> {
    const client = this.oauthClients.get(clientId);
    if (!client) return null;
    return {
      ...client,
      redirect_uris: [...client.redirect_uris],
      grant_types: [...client.grant_types],
      response_types: [...client.response_types]
    };
  }

  async createOAuthCode(code: OAuthCodeRecord): Promise<void> {
    this.oauthCodes.set(code.code_hash, { ...code });
  }

  async consumeOAuthCode(codeHash: string): Promise<OAuthCodeRecord | null> {
    const now = nowSec();
    const rec = this.oauthCodes.get(codeHash);
    if (!rec || rec.used_at !== null || rec.expires_at <= now) {
      return null;
    }
    rec.used_at = now;
    return { ...rec };
  }

  async createOAuthToken(token: OAuthTokenRecord): Promise<void> {
    this.oauthTokens.set(token.token_hash, { ...token });
  }

  async getActiveOAuthToken(tokenHash: string, expectedType?: 'access' | 'refresh'): Promise<OAuthTokenRecord | null> {
    const now = nowSec();
    const rec = this.oauthTokens.get(tokenHash);
    if (!rec || rec.revoked_at !== null || rec.expires_at <= now) return null;
    if (expectedType && rec.token_type !== expectedType) return null;
    return { ...rec };
  }

  async consumeRefreshToken(tokenHash: string, clientId: string): Promise<OAuthTokenRecord | null> {
    const now = nowSec();
    const rec = this.oauthTokens.get(tokenHash);
    if (!rec || rec.token_type !== 'refresh' || rec.client_id !== clientId || rec.revoked_at !== null || rec.expires_at <= now) {
      return null;
    }
    rec.revoked_at = now;
    return { ...rec };
  }

  async revokeOAuthToken(tokenHash: string): Promise<boolean> {
    const rec = this.oauthTokens.get(tokenHash);
    if (!rec || rec.revoked_at !== null) return false;
    rec.revoked_at = nowSec();
    return true;
  }

  async revokeAllOAuthTokensForUser(uid: string): Promise<number> {
    const now = nowSec();
    let count = 0;
    for (const rec of this.oauthTokens.values()) {
      if (rec.uid === uid && rec.revoked_at === null) {
        rec.revoked_at = now;
        count += 1;
      }
    }
    return count;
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
