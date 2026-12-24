import { isJobCompatibleWithRunner } from '@rti/core';
import {
  ALLOWED_TAKE_STATUSES,
  TakeStatus,
  validateSafetensorsPolicy as assertSafetensorsPolicy,
  validateSafetensorsWeightPath
} from '@rti/protocol';
import { DatabaseSync } from 'node:sqlite';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export interface RunnerInventoryItem {
  model_id: string;
  quantization: string;
  size_bytes: number;
  status: string;
  weights_format?: string;
}

export interface RunnerRecord {
  id: string;
  tenant_id: string;
  firebase_uid: string;
  name: string;
  status: string;
  capabilities: Record<string, unknown>;
  inventory: RunnerInventoryItem[];
  auto_unload_models: boolean;
  last_seen_at: number;
  created_at: number;
  updated_at: number;
}

export interface TakeRecord {
  id: string;
  tenant_id: string;
  scene_id: string | null;
  character_id: string | null;
  label: string;
  prompt: string;
  action: string;
  status: string;
  image: string | null;
  latent_tail_asset_id: string | null;
  progress: number;
  step: number | null;
  total_steps: number | null;
  chunk: number | null;
  total_chunks: number | null;
  stage: string | null;
  eta_seconds: number | null;
  elapsed_seconds: number;
  created_at: number;
  updated_at: number;
}

export interface JobRecord {
  id: string;
  tenant_id: string;
  runner_id: string | null;
  take_id: string | null;
  job_type: string;
  status: string;
  priority: number;
  payload: Record<string, unknown>;
  created_at: number;
  updated_at: number;
}

export interface OutboundMessageRecord {
  id: string;
  tenant_id: string;
  runner_id: string;
  kind: string;
  payload: Record<string, unknown>;
  acked: boolean;
  created_at: number;
}

export interface RunnerMessageReceiptRecord {
  id: string;
  tenant_id: string;
  runner_id: string;
  client_message_id: string;
  kind: string;
  payload: Record<string, unknown>;
  created_at: number;
}

export interface MembershipRecord {
  id: string;
  tenant_id: string;
  firebase_uid: string;
  role: string;
  tenant_name: string;
}

export type AudioPolicyMode = 'default' | 'diegetic_only';

export interface ContinuityProfileRecord {
  id: string;
  tenant_id: string;
  name: string;
  character_bible: string;
  set_bible: string;
  audio_policy: AudioPolicyMode;
  forbidden_terms: string[];
  reference_image_paths: string[];
  voice_ref_audio: string | null;
  default_seed: number | null;
  created_at: number;
  updated_at: number;
}

function escapeRegexLiteral(term: string): string {
  return term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Validates a take prompt against a Continuity Profile's forbidden_terms list
 * (word-boundary, case-insensitive matching so e.g. banning "cockpit" or "pilot"
 * prevents character/set drift).
 */
export function validatePromptAgainstProfile(
  prompt: string,
  profile: ContinuityProfileRecord
): { valid: boolean; violations: string[]; reason?: string } {
  const violations: string[] = [];
  for (const rawTerm of profile.forbidden_terms) {
    const term = rawTerm.trim();
    if (!term) continue;
    const regex = new RegExp(`(?<![a-z0-9])${escapeRegexLiteral(term)}(?![a-z0-9])`, 'i');
    if (regex.test(prompt)) {
      violations.push(term);
    }
  }
  if (violations.length > 0) {
    return {
      valid: false,
      violations,
      reason: `Continuity Profile '${profile.id}' rejected prompt due to forbidden term(s): ${violations
        .map((v) => `'${v}'`)
        .join(', ')}`
    };
  }
  return { valid: true, violations: [] };
}

/**
 * Enforces diegetic-only audio when a Continuity Profile sets `audio_policy = 'diegetic_only'`,
 * using MiniMax-H3's official `non_diegetic_music: N/A` syntax (from `VIDEO_PROMPT_WRITING_GUIDE_base_en.md`)
 * so individual video takes never invent colliding background music.
 */
export function applyProfileAudioPolicy(prompt: string, profile: ContinuityProfileRecord): string {
  if (profile.audio_policy !== 'diegetic_only') {
    return prompt;
  }
  if (/^\s*non_diegetic_music\s*:\s*N\/A\s*$/im.test(prompt)) {
    return prompt;
  }
  if (/^\s*non_diegetic_music\s*:.*$/im.test(prompt)) {
    return prompt.replace(/^\s*non_diegetic_music\s*:.*$/im, 'non_diegetic_music: N/A');
  }
  return `${prompt.trim()}\n\nnon_diegetic_music: N/A`;
}

/**
 * Enforces the RTI Model Weight File Format Policy via `@rti/protocol` allowlists:
 * ONLY `.safetensors` is permitted across all model discovery, quantization catalogs,
 * runner downloads, and runtime model loading.
 */
export function validateSafetensorsPolicy(input: unknown): { valid: boolean; reason?: string } {
  try {
    if (typeof input === 'string') {
      validateSafetensorsWeightPath(input);
    } else if (Array.isArray(input)) {
      assertSafetensorsPolicy({ inventory: input });
    } else {
      assertSafetensorsPolicy(input);
    }
    return { valid: true };
  } catch (err) {
    return {
      valid: false,
      reason: err instanceof Error ? err.message : String(err)
    };
  }
}

export class RtiDatabase {
  public readonly db: DatabaseSync;
  private inboxListeners = new Map<string, Set<() => void>>();
  private txDepth = 0;

  constructor(sqlitePath?: string) {
    const resolvedPath = sqlitePath || process.env.RTI_SQLITE_PATH || ':memory:';
    if (resolvedPath !== ':memory:') {
      fs.mkdirSync(path.dirname(resolvedPath), { recursive: true });
    }
    this.db = new DatabaseSync(resolvedPath);
    this.db.exec('PRAGMA journal_mode = WAL;');
    this.db.exec('PRAGMA synchronous = NORMAL;');
    this.db.exec('PRAGMA foreign_keys = ON;');
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS tenants (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS memberships (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        firebase_uid TEXT NOT NULL,
        role TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        UNIQUE(tenant_id, firebase_uid)
      );

      CREATE TABLE IF NOT EXISTS runner_codes (
        code TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        firebase_uid TEXT NOT NULL,
        code_challenge TEXT,
        state TEXT,
        expires_at INTEGER NOT NULL,
        used INTEGER NOT NULL DEFAULT 0
      );

      CREATE TABLE IF NOT EXISTS runners (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        firebase_uid TEXT NOT NULL,
        name TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'online',
        capabilities_json TEXT NOT NULL DEFAULT '{}',
        inventory_json TEXT NOT NULL DEFAULT '[]',
        auto_unload_models INTEGER NOT NULL DEFAULT 0,
        last_seen_at INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS takes (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        scene_id TEXT,
        character_id TEXT,
        label TEXT NOT NULL,
        prompt TEXT NOT NULL,
        action TEXT NOT NULL DEFAULT 'Generate',
        status TEXT NOT NULL DEFAULT 'pending',
        image TEXT,
        latent_tail_asset_id TEXT,
        progress INTEGER NOT NULL DEFAULT 0,
        step INTEGER,
        total_steps INTEGER,
        chunk INTEGER,
        total_chunks INTEGER,
        stage TEXT,
        eta_seconds INTEGER,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        runner_id TEXT,
        take_id TEXT,
        job_type TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        priority INTEGER NOT NULL DEFAULT 0,
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS outbound_messages (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        runner_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        acked INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL
      );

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

      CREATE TABLE IF NOT EXISTS signal_messages (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        from_peer TEXT NOT NULL,
        to_peer TEXT NOT NULL,
        msg_type TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS continuity_profiles (
        id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        name TEXT NOT NULL,
        character_bible TEXT NOT NULL DEFAULT '',
        set_bible TEXT NOT NULL DEFAULT '',
        audio_policy TEXT NOT NULL DEFAULT 'default',
        forbidden_terms_json TEXT NOT NULL DEFAULT '[]',
        reference_image_paths_json TEXT NOT NULL DEFAULT '[]',
        voice_ref_audio TEXT,
        default_seed INTEGER,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
    `);

    // Idempotent column migration for existing SQLite databases
    const takeCols = this.db.prepare(`PRAGMA table_info(takes)`).all() as Array<{ name: string }>;
    if (!takeCols.some((c) => c.name === 'latent_tail_asset_id')) {
      this.db.exec(`ALTER TABLE takes ADD COLUMN latent_tail_asset_id TEXT`);
    }

    this.db.exec(`
      CREATE INDEX IF NOT EXISTS idx_jobs_tenant_runner_status
        ON jobs (tenant_id, runner_id, status, priority DESC, created_at ASC);
      CREATE INDEX IF NOT EXISTS idx_jobs_take_id
        ON jobs (take_id);
      CREATE INDEX IF NOT EXISTS idx_takes_tenant_status_created
        ON takes (tenant_id, status, created_at DESC);
      CREATE INDEX IF NOT EXISTS idx_outbound_runner_acked
        ON outbound_messages (runner_id, acked, created_at ASC);
      CREATE INDEX IF NOT EXISTS idx_runners_tenant_updated
        ON runners (tenant_id, updated_at DESC);
      CREATE INDEX IF NOT EXISTS idx_signal_tenant_peer_created
        ON signal_messages (tenant_id, to_peer, created_at ASC);
      CREATE INDEX IF NOT EXISTS idx_profiles_tenant_updated
        ON continuity_profiles (tenant_id, updated_at DESC);
    `);
  }

  public withTransaction<T>(fn: () => T): T {
    const isOuter = this.txDepth === 0;
    const savepointName = `rti_sp_${this.txDepth}`;
    this.db.exec(isOuter ? 'BEGIN IMMEDIATE;' : `SAVEPOINT ${savepointName};`);
    this.txDepth += 1;
    try {
      const result = fn();
      this.db.exec(isOuter ? 'COMMIT;' : `RELEASE SAVEPOINT ${savepointName};`);
      return result;
    } catch (err) {
      try {
        this.db.exec(
          isOuter
            ? 'ROLLBACK;'
            : `ROLLBACK TO SAVEPOINT ${savepointName}; RELEASE SAVEPOINT ${savepointName};`
        );
      } catch {
        // Ignore rollback cleanup failure if SQLite already rolled back
      }
      throw err;
    } finally {
      this.txDepth -= 1;
    }
  }

  public nowEpochSeconds(): number {
    return Math.floor(Date.now() / 1000);
  }

  public notifyRunnerInbox(runnerId?: string | null): void {
    const callbacks = new Set<() => void>();
    if (runnerId) {
      const targeted = this.inboxListeners.get(runnerId);
      if (targeted) {
        for (const fn of targeted) callbacks.add(fn);
      }
      const wildcard = this.inboxListeners.get('*');
      if (wildcard) {
        for (const fn of wildcard) callbacks.add(fn);
      }
    } else {
      for (const set of this.inboxListeners.values()) {
        for (const fn of set) callbacks.add(fn);
      }
    }
    for (const fn of callbacks) {
      fn();
    }
  }

  public subscribeRunnerInbox(runnerId: string, cb: () => void): () => void {
    const key = runnerId || '*';
    let set = this.inboxListeners.get(key);
    if (!set) {
      set = new Set();
      this.inboxListeners.set(key, set);
    }
    set.add(cb);
    return () => {
      set?.delete(cb);
      if (set && set.size === 0) {
        this.inboxListeners.delete(key);
      }
    };
  }

  public getMembership(uid: string, tenantId: string): MembershipRecord | null {
    const row = this.db
      .prepare(
        `SELECT m.id, m.tenant_id, m.firebase_uid, m.role, t.name AS tenant_name
         FROM memberships m
         JOIN tenants t ON t.id = m.tenant_id
         WHERE m.tenant_id = ? AND m.firebase_uid = ?`
      )
      .get(tenantId, uid) as unknown as MembershipRecord | undefined;
    return row ?? null;
  }

  public ensureUserSession(uid: string, preferredTenantId?: string): MembershipRecord[] {
    return this.withTransaction(() => {
      const rows = this.db
        .prepare(
          `SELECT m.id, m.tenant_id, m.firebase_uid, m.role, t.name AS tenant_name
           FROM memberships m
           JOIN tenants t ON t.id = m.tenant_id
           WHERE m.firebase_uid = ?`
        )
        .all(uid) as unknown as MembershipRecord[];

      if (rows.length > 0) {
        if (preferredTenantId && !rows.some((r) => r.tenant_id === preferredTenantId)) {
          return [this.ensureTenantMembership(uid, preferredTenantId), ...rows];
        }
        return rows;
      }

      const defaultTenantId = preferredTenantId || 'default-tenant';
      return [this.ensureTenantMembership(uid, defaultTenantId)];
    });
  }

  public ensureTenantMembership(uid: string, tenantId: string, tenantName = 'RTI Local Workspace'): MembershipRecord {
    return this.withTransaction(() => {
      const now = this.nowEpochSeconds();
      this.db
        .prepare(`INSERT OR IGNORE INTO tenants (id, name, created_at) VALUES (?, ?, ?)`)
        .run(tenantId, tenantName, now);

      const existing = this.getMembership(uid, tenantId);
      if (existing) {
        return existing;
      }

      const id = crypto.randomUUID();
      this.db
        .prepare(`INSERT INTO memberships (id, tenant_id, firebase_uid, role, created_at) VALUES (?, ?, ?, 'owner', ?)`)
        .run(id, tenantId, uid, now);

      return {
        id,
        tenant_id: tenantId,
        firebase_uid: uid,
        role: 'owner',
        tenant_name: tenantName
      };
    });
  }

  public createRunnerCode(
    tenantId: string,
    uid: string,
    codeChallenge?: string,
    state?: string
  ): string {
    const code = crypto.randomBytes(24).toString('base64url');
    const expiresAt = this.nowEpochSeconds() + 600;
    this.db
      .prepare(
        `INSERT INTO runner_codes (code, tenant_id, firebase_uid, code_challenge, state, expires_at, used)
         VALUES (?, ?, ?, ?, ?, ?, 0)`
      )
      .run(code, tenantId, uid, codeChallenge ?? null, state ?? null, expiresAt);
    return code;
  }

  public exchangeRunnerCode(
    code: string,
    codeVerifier?: string,
    state?: string
  ): { tenant_id: string; firebase_uid: string } | null {
    return this.withTransaction(() => {
      const row = this.db
        .prepare(`SELECT * FROM runner_codes WHERE code = ?`)
        .get(code) as
        | {
            code: string;
            tenant_id: string;
            firebase_uid: string;
            code_challenge: string | null;
            state: string | null;
            expires_at: number;
            used: number;
          }
        | undefined;

      if (!row || row.used !== 0 || row.expires_at < this.nowEpochSeconds()) {
        return null;
      }

      if (row.state && state && row.state !== state) {
        return null;
      }

      if (row.code_challenge) {
        if (!codeVerifier) return null;
        const computedChallenge = crypto.createHash('sha256').update(codeVerifier).digest('base64url');
        if (computedChallenge !== row.code_challenge && codeVerifier !== row.code_challenge) {
          return null;
        }
      }

      const res = this.db
        .prepare(`UPDATE runner_codes SET used = 1 WHERE code = ? AND used = 0`)
        .run(code);
      if (Number(res.changes) === 0) {
        return null;
      }
      return {
        tenant_id: row.tenant_id,
        firebase_uid: row.firebase_uid
      };
    });
  }

  private mapRunnerRow(row: Record<string, unknown>, nowSec = this.nowEpochSeconds()): RunnerRecord {
    const rawStatus = String(row.status);
    const lastSeenAt = Number(row.last_seen_at);
    const effectiveStatus = rawStatus === 'online' && nowSec - lastSeenAt > 120 ? 'offline' : rawStatus;
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      firebase_uid: String(row.firebase_uid),
      name: String(row.name),
      status: effectiveStatus,
      capabilities: JSON.parse(String(row.capabilities_json || '{}')),
      inventory: JSON.parse(String(row.inventory_json || '[]')),
      auto_unload_models: Boolean(row.auto_unload_models),
      last_seen_at: lastSeenAt,
      created_at: Number(row.created_at),
      updated_at: Number(row.updated_at)
    };
  }

  public listRunners(tenantId?: string): RunnerRecord[] {
    const rows = tenantId
      ? (this.db
          .prepare(`SELECT * FROM runners WHERE tenant_id = ? ORDER BY updated_at DESC`)
          .all(tenantId) as Record<string, unknown>[])
      : (this.db.prepare(`SELECT * FROM runners ORDER BY updated_at DESC`).all() as Record<string, unknown>[]);
    return rows.map((r) => this.mapRunnerRow(r));
  }

  public getRunner(id: string, tenantId?: string): RunnerRecord | null {
    const row = (
      tenantId
        ? this.db.prepare(`SELECT * FROM runners WHERE id = ? AND tenant_id = ?`).get(id, tenantId)
        : this.db.prepare(`SELECT * FROM runners WHERE id = ?`).get(id)
    ) as Record<string, unknown> | undefined;
    return row ? this.mapRunnerRow(row) : null;
  }

  public registerRunner(params: {
    tenant_id: string;
    firebase_uid: string;
    name: string;
    capabilities?: Record<string, unknown>;
    inventory?: RunnerInventoryItem[];
  }): RunnerRecord {
    const check = validateSafetensorsPolicy(params.inventory ?? []);
    if (!check.valid) {
      throw new Error(check.reason);
    }

    return this.withTransaction(() => {
      const now = this.nowEpochSeconds();
      const existing = this.db
        .prepare(`SELECT * FROM runners WHERE tenant_id = ? AND name = ?`)
        .get(params.tenant_id, params.name) as Record<string, unknown> | undefined;

      if (existing) {
        const id = String(existing.id);
        const capabilities = params.capabilities ?? JSON.parse(String(existing.capabilities_json || '{}'));
        const inventory = (params.inventory ?? JSON.parse(String(existing.inventory_json || '[]'))).map(
          (item: RunnerInventoryItem) => ({
            ...item,
            weights_format: 'safetensors'
          })
        );
        this.db
          .prepare(
            `UPDATE runners
             SET status = 'online',
                 capabilities_json = ?,
                 inventory_json = ?,
                 last_seen_at = ?,
                 updated_at = ?
             WHERE id = ? AND tenant_id = ?`
          )
          .run(JSON.stringify(capabilities), JSON.stringify(inventory), now, now, id, params.tenant_id);
        return this.getRunner(id, params.tenant_id)!;
      }

      const id = crypto.randomUUID();
      const capabilities = params.capabilities ?? {};
      const inventory = (params.inventory ?? []).map((item) => ({
        ...item,
        weights_format: 'safetensors'
      }));

      this.db
        .prepare(
          `INSERT INTO runners (
            id, tenant_id, firebase_uid, name, status,
            capabilities_json, inventory_json, auto_unload_models,
            last_seen_at, created_at, updated_at
          ) VALUES (?, ?, ?, ?, 'online', ?, ?, 0, ?, ?, ?)`
        )
        .run(
          id,
          params.tenant_id,
          params.firebase_uid,
          params.name,
          JSON.stringify(capabilities),
          JSON.stringify(inventory),
          now,
          now,
          now
        );

      return this.getRunner(id, params.tenant_id)!;
    });
  }

  public updateRunner(
    id: string,
    patch: {
      name?: string;
      status?: string;
      capabilities?: Record<string, unknown>;
      inventory?: RunnerInventoryItem[];
      auto_unload_models?: boolean;
    },
    tenantId?: string
  ): RunnerRecord | null {
    if (patch.inventory) {
      const check = validateSafetensorsPolicy(patch.inventory);
      if (!check.valid) {
        throw new Error(check.reason);
      }
    }

    return this.withTransaction(() => {
      const existing = this.getRunner(id, tenantId);
      if (!existing) return null;

      const now = this.nowEpochSeconds();
      const name = patch.name ?? existing.name;
      const status = patch.status ?? existing.status;
      const capabilities = patch.capabilities ?? existing.capabilities;
      const inventory = (patch.inventory ?? existing.inventory).map((item) => ({
        ...item,
        weights_format: 'safetensors'
      }));
      const autoUnload = patch.auto_unload_models ?? existing.auto_unload_models;

      this.db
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
        .run(
          name,
          status,
          JSON.stringify(capabilities),
          JSON.stringify(inventory),
          autoUnload ? 1 : 0,
          now,
          now,
          id,
          existing.tenant_id
        );

      return this.getRunner(id, existing.tenant_id);
    });
  }

  public touchRunnerHeartbeat(id: string, status = 'online', tenantId?: string): RunnerRecord | null {
    const now = this.nowEpochSeconds();
    if (tenantId) {
      this.db
        .prepare(`UPDATE runners SET status = ?, last_seen_at = ?, updated_at = ? WHERE id = ? AND tenant_id = ?`)
        .run(status, now, now, id, tenantId);
    } else {
      this.db
        .prepare(`UPDATE runners SET status = ?, last_seen_at = ?, updated_at = ? WHERE id = ?`)
        .run(status, now, now, id);
    }
    return this.getRunner(id, tenantId);
  }

  public deleteRunner(id: string, tenantId?: string): boolean {
    const res = tenantId
      ? this.db.prepare(`DELETE FROM runners WHERE id = ? AND tenant_id = ?`).run(id, tenantId)
      : this.db.prepare(`DELETE FROM runners WHERE id = ?`).run(id);
    return Number(res.changes) > 0;
  }

  private mapTakeRow(row: Record<string, unknown>): TakeRecord {
    const status = String(row.status);
    const progress = Number(row.progress ?? 0);
    const createdAt = Number(row.created_at);
    const updatedAt = Number(row.updated_at);
    const now = this.nowEpochSeconds();
    const isTerminal = status === 'completed' || status === 'failed' || status === 'cancelled';
    const elapsedSeconds = Math.max(0, (isTerminal ? updatedAt : now) - createdAt);

    let etaSeconds: number | null = row.eta_seconds != null ? Number(row.eta_seconds) : null;
    if (isTerminal) {
      etaSeconds = status === 'completed' ? 0 : etaSeconds;
    } else if (etaSeconds != null && etaSeconds > 0) {
      const sinceUpdate = Math.max(0, now - updatedAt);
      etaSeconds = Math.max(1, Math.round(etaSeconds - sinceUpdate));
    } else if (status === 'generating' && progress >= 3 && progress < 100 && elapsedSeconds > 0) {
      etaSeconds = Math.max(1, Math.round((elapsedSeconds * (100 - progress)) / progress));
    }

    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      scene_id: row.scene_id ? String(row.scene_id) : null,
      character_id: row.character_id ? String(row.character_id) : null,
      label: String(row.label),
      prompt: String(row.prompt),
      action: String(row.action),
      status,
      image: row.image ? String(row.image) : null,
      latent_tail_asset_id: row.latent_tail_asset_id ? String(row.latent_tail_asset_id) : null,
      progress,
      step: row.step != null ? Number(row.step) : null,
      total_steps: row.total_steps != null ? Number(row.total_steps) : null,
      chunk: row.chunk != null ? Number(row.chunk) : null,
      total_chunks: row.total_chunks != null ? Number(row.total_chunks) : null,
      stage: row.stage != null ? String(row.stage) : null,
      eta_seconds: etaSeconds,
      elapsed_seconds: elapsedSeconds,
      created_at: createdAt,
      updated_at: updatedAt
    };
  }

  public listTakes(tenantId?: string, statusFilter?: string): TakeRecord[] {
    let sql = `SELECT * FROM takes`;
    const conditions: string[] = [];
    const args: (string | number)[] = [];
    if (tenantId) {
      conditions.push(`tenant_id = ?`);
      args.push(tenantId);
    }
    if (statusFilter) {
      conditions.push(`status = ?`);
      args.push(statusFilter);
    }
    if (conditions.length > 0) {
      sql += ` WHERE ` + conditions.join(' AND ');
    }
    sql += ` ORDER BY created_at DESC`;
    const rows = this.db.prepare(sql).all(...args) as Record<string, unknown>[];
    return rows.map((r) => this.mapTakeRow(r));
  }

  public getTake(id: string, tenantId?: string): TakeRecord | null {
    const row = (
      tenantId
        ? this.db.prepare(`SELECT * FROM takes WHERE id = ? AND tenant_id = ?`).get(id, tenantId)
        : this.db.prepare(`SELECT * FROM takes WHERE id = ?`).get(id)
    ) as Record<string, unknown> | undefined;
    return row ? this.mapTakeRow(row) : null;
  }

  public createTakeAndJob(params: {
    tenant_id: string;
    label: string;
    prompt: string;
    action?: string;
    runner_id?: string | null;
    priority?: number;
    payload?: Record<string, unknown>;
  }): { take: TakeRecord; job: JobRecord } {
    const check = validateSafetensorsPolicy(params.payload ?? {});
    if (!check.valid) {
      throw new Error(check.reason);
    }

    const created = this.withTransaction(() => {
      if (params.runner_id) {
        const targetRunner = this.getRunner(params.runner_id, params.tenant_id);
        if (!targetRunner) {
          throw new Error(`Runner '${params.runner_id}' not found in tenant '${params.tenant_id}'`);
        }
      }

      const now = this.nowEpochSeconds();
      const takeId = crypto.randomUUID();
      const jobId = crypto.randomUUID();
      const action = params.action || 'Generate';

      this.db
        .prepare(
          `INSERT INTO takes (
            id, tenant_id, scene_id, character_id, label, prompt, action,
            status, image, progress, created_at, updated_at
          ) VALUES (?, ?, NULL, NULL, ?, ?, ?, 'pending', NULL, 0, ?, ?)`
        )
        .run(takeId, params.tenant_id, params.label, params.prompt, action, now, now);

      const jobPayload: Record<string, unknown> = {
        ...(params.payload ?? {}),
        take_id: takeId,
        label: params.label,
        prompt: params.prompt,
        action,
        weights_format: 'safetensors'
      };

      this.db
        .prepare(
          `INSERT INTO jobs (
            id, tenant_id, runner_id, take_id, job_type, status, priority,
            payload_json, created_at, updated_at
          ) VALUES (?, ?, ?, ?, 'generate_take', 'queued', ?, ?, ?, ?)`
        )
        .run(
          jobId,
          params.tenant_id,
          params.runner_id ?? null,
          takeId,
          params.priority ?? 0,
          JSON.stringify(jobPayload),
          now,
          now
        );

      return {
        take: this.getTake(takeId, params.tenant_id)!,
        job: this.getJob(jobId, params.tenant_id)!
      };
    });

    this.notifyRunnerInbox(params.runner_id);
    return created;
  }

  public createCompletedTake(params: {
    tenant_id: string;
    label: string;
    prompt: string;
    action?: string;
    image: string;
  }): TakeRecord {
    const now = this.nowEpochSeconds();
    const takeId = crypto.randomUUID();
    this.db
      .prepare(
        `INSERT INTO takes (
          id, tenant_id, scene_id, character_id, label, prompt, action,
          status, image, progress, stage, created_at, updated_at
        ) VALUES (?, ?, NULL, NULL, ?, ?, ?, 'completed', ?, 100, 'Complete', ?, ?)`
      )
      .run(takeId, params.tenant_id, params.label, params.prompt, params.action || 'Stitch', params.image, now, now);
    return this.getTake(takeId, params.tenant_id)!;
  }

  public updateTake(
    id: string,
    patch: Partial<{
      label: string;
      prompt: string;
      action: string;
      status: string;
      image: string | null;
      latent_tail_asset_id: string | null;
      progress: number;
      step: number | null;
      total_steps: number | null;
      chunk: number | null;
      total_chunks: number | null;
      stage: string | null;
      eta_seconds: number | null;
    }>,
    tenantId?: string
  ): TakeRecord | null {
    if (patch.status !== undefined && !ALLOWED_TAKE_STATUSES.includes(patch.status as TakeStatus)) {
      throw new Error(`Invalid take status '${patch.status}'`);
    }
    return this.withTransaction(() => {
      const existing = this.getTake(id, tenantId);
      if (!existing) return null;
      const now = this.nowEpochSeconds();
      this.db
        .prepare(
          `UPDATE takes
           SET label = ?,
               prompt = ?,
               action = ?,
               status = ?,
               image = ?,
               latent_tail_asset_id = ?,
               progress = ?,
               step = ?,
               total_steps = ?,
               chunk = ?,
               total_chunks = ?,
               stage = ?,
               eta_seconds = ?,
               updated_at = ?
           WHERE id = ? AND tenant_id = ?`
        )
        .run(
          patch.label ?? existing.label,
          patch.prompt ?? existing.prompt,
          patch.action ?? existing.action,
          patch.status ?? existing.status,
          patch.image !== undefined ? patch.image : existing.image,
          patch.latent_tail_asset_id !== undefined ? patch.latent_tail_asset_id : existing.latent_tail_asset_id,
          patch.progress ?? existing.progress,
          patch.step !== undefined ? patch.step : existing.step,
          patch.total_steps !== undefined ? patch.total_steps : existing.total_steps,
          patch.chunk !== undefined ? patch.chunk : existing.chunk,
          patch.total_chunks !== undefined ? patch.total_chunks : existing.total_chunks,
          patch.stage !== undefined ? patch.stage : existing.stage,
          patch.eta_seconds !== undefined ? patch.eta_seconds : existing.eta_seconds,
          now,
          id,
          existing.tenant_id
        );
      return this.getTake(id, existing.tenant_id);
    });
  }

  public deleteTake(id: string, tenantId?: string): boolean {
    return this.withTransaction(() => {
      const existing = this.getTake(id, tenantId);
      if (!existing) return false;
      this.db.prepare(`DELETE FROM jobs WHERE take_id = ? AND tenant_id = ?`).run(id, existing.tenant_id);
      const res = this.db.prepare(`DELETE FROM takes WHERE id = ? AND tenant_id = ?`).run(id, existing.tenant_id);
      return Number(res.changes) > 0;
    });
  }

  private mapJobRow(row: Record<string, unknown>): JobRecord {
    return {
      id: String(row.id),
      tenant_id: String(row.tenant_id),
      runner_id: row.runner_id ? String(row.runner_id) : null,
      take_id: row.take_id ? String(row.take_id) : null,
      job_type: String(row.job_type),
      status: String(row.status),
      priority: Number(row.priority ?? 0),
      payload: JSON.parse(String(row.payload_json || '{}')),
      created_at: Number(row.created_at),
      updated_at: Number(row.updated_at)
    };
  }

  public getJob(id: string, tenantId?: string): JobRecord | null {
    const row = (
      tenantId
        ? this.db.prepare(`SELECT * FROM jobs WHERE id = ? AND tenant_id = ?`).get(id, tenantId)
        : this.db.prepare(`SELECT * FROM jobs WHERE id = ?`).get(id)
    ) as Record<string, unknown> | undefined;
    return row ? this.mapJobRow(row) : null;
  }

  public getJobByIdOrTakeId(idOrTakeId: string, tenantId?: string): { job: JobRecord | null; take: TakeRecord | null } {
    const job = this.getJob(idOrTakeId, tenantId);
    if (job) {
      const take = job.take_id ? this.getTake(job.take_id, job.tenant_id) : null;
      return { job, take };
    }
    const take = this.getTake(idOrTakeId, tenantId);
    if (take) {
      const jobRow = this.db
        .prepare(`SELECT * FROM jobs WHERE take_id = ? AND tenant_id = ? ORDER BY created_at DESC LIMIT 1`)
        .get(take.id, take.tenant_id) as Record<string, unknown> | undefined;
      return { job: jobRow ? this.mapJobRow(jobRow) : null, take };
    }
    return { job: null, take: null };
  }

  public listRunnerJobs(runnerId: string, tenantId?: string): JobRecord[] {
    const runner = this.getRunner(runnerId, tenantId);
    if (!runner) return [];
    const rows = this.db
      .prepare(
        `SELECT * FROM jobs
         WHERE tenant_id = ? AND (runner_id = ? OR runner_id IS NULL)
         ORDER BY priority DESC, created_at ASC`
      )
      .all(runner.tenant_id, runnerId) as Record<string, unknown>[];
    return rows.map((r) => this.mapJobRow(r));
  }

  public fetchRunnerInbox(runnerId: string, tenantId?: string): { jobs: JobRecord[]; messages: OutboundMessageRecord[] } {
    const runner = this.getRunner(runnerId, tenantId);
    if (!runner) {
      return { jobs: [], messages: [] };
    }
    const jobRows = this.db
      .prepare(
        `SELECT * FROM jobs
         WHERE status = 'queued' AND tenant_id = ? AND (runner_id = ? OR runner_id IS NULL)
         ORDER BY priority DESC, created_at ASC`
      )
      .all(runner.tenant_id, runnerId) as Record<string, unknown>[];

    const msgRows = this.db
      .prepare(
        `SELECT * FROM outbound_messages
         WHERE runner_id = ? AND tenant_id = ? AND acked = 0
         ORDER BY created_at ASC`
      )
      .all(runnerId, runner.tenant_id) as Record<string, unknown>[];

    const allJobs = jobRows.map((r) => this.mapJobRow(r));
    const compatibleJobs = allJobs.filter(
      (job) => job.runner_id === runnerId || isJobCompatibleWithRunner(runner, job)
    );

    return {
      jobs: compatibleJobs,
      messages: msgRows.map((m) => ({
        id: String(m.id),
        tenant_id: String(m.tenant_id),
        runner_id: String(m.runner_id),
        kind: String(m.kind),
        payload: JSON.parse(String(m.payload_json || '{}')),
        acked: Boolean(m.acked),
        created_at: Number(m.created_at)
      }))
    };
  }

  public ackRunnerInbox(
    runnerId: string,
    jobIds: string[],
    messageIds: string[],
    tenantId?: string
  ): { jobs_acked: number; messages_acked: number } {
    return this.withTransaction(() => {
      const runner = this.getRunner(runnerId, tenantId);
      if (!runner) {
        return { jobs_acked: 0, messages_acked: 0 };
      }

      const now = this.nowEpochSeconds();
      let jobsAcked = 0;
      let messagesAcked = 0;

      for (const jobId of jobIds) {
        const job = this.getJob(jobId, runner.tenant_id);
        if (!job) continue;
        if (job.runner_id && job.runner_id !== runnerId) continue;
        const res = this.db
          .prepare(
            `UPDATE jobs
             SET status = 'running', runner_id = ?, updated_at = ?
             WHERE id = ? AND tenant_id = ? AND status = 'queued' AND (runner_id IS NULL OR runner_id = ?)`
          )
          .run(runnerId, now, jobId, runner.tenant_id, runnerId);
        if (Number(res.changes) > 0) {
          jobsAcked++;
          if (job.take_id) {
            this.updateTake(job.take_id, { status: 'generating', stage: 'Starting...' }, runner.tenant_id);
          }
        }
      }

      for (const msgId of messageIds) {
        const res = this.db
          .prepare(`UPDATE outbound_messages SET acked = 1 WHERE id = ? AND runner_id = ? AND tenant_id = ?`)
          .run(msgId, runnerId, runner.tenant_id);
        if (Number(res.changes) > 0) {
          messagesAcked++;
        }
      }

      return { jobs_acked: jobsAcked, messages_acked: messagesAcked };
    });
  }

  public enqueueOutboundMessage(params: {
    tenant_id: string;
    runner_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): OutboundMessageRecord {
    const id = crypto.randomUUID();
    const now = this.nowEpochSeconds();
    this.db
      .prepare(
        `INSERT INTO outbound_messages (id, tenant_id, runner_id, kind, payload_json, acked, created_at)
         VALUES (?, ?, ?, ?, ?, 0, ?)`
      )
      .run(id, params.tenant_id, params.runner_id, params.kind, JSON.stringify(params.payload), now);
    this.notifyRunnerInbox(params.runner_id);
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

  public cancelJobOrTake(
    idOrTakeId: string,
    tenantId?: string
  ): { cancelled: boolean; job: JobRecord | null; take: TakeRecord | null } {
    let notifiedRunnerId: string | null = null;
    const outcome = this.withTransaction(() => {
      const { job, take } = this.getJobByIdOrTakeId(idOrTakeId, tenantId);
      if (!job && !take) {
        return { cancelled: false, job: null, take: null };
      }
      const effectiveTenantId = job?.tenant_id ?? take!.tenant_id;
      const now = this.nowEpochSeconds();
      if (job) {
        this.db
          .prepare(`UPDATE jobs SET status = 'cancelled', updated_at = ? WHERE id = ? AND tenant_id = ?`)
          .run(now, job.id, effectiveTenantId);
        if (job.runner_id) {
          const msgId = crypto.randomUUID();
          this.db
            .prepare(
              `INSERT INTO outbound_messages (id, tenant_id, runner_id, kind, payload_json, acked, created_at)
               VALUES (?, ?, ?, 'cancel_job', ?, 0, ?)`
            )
            .run(msgId, effectiveTenantId, job.runner_id, JSON.stringify({ job_id: job.id, take_id: job.take_id }), now);
          notifiedRunnerId = job.runner_id;
        }
      }
      if (take) {
        this.updateTake(take.id, { status: 'cancelled', stage: 'Cancelled' }, effectiveTenantId);
      }
      return {
        cancelled: true,
        job: job ? this.getJob(job.id, effectiveTenantId) : null,
        take: take ? this.getTake(take.id, effectiveTenantId) : null
      };
    });
    if (notifiedRunnerId) {
      this.notifyRunnerInbox(notifiedRunnerId);
    }
    return outcome;
  }

  public recordRunnerMessage(params: {
    runner_id: string;
    tenant_id?: string;
    client_message_id: string;
    kind: string;
    payload: Record<string, unknown>;
  }): { id: string; client_message_id: string; created: boolean } {
    return this.withTransaction(() => {
      const existing = this.db
        .prepare(`SELECT id, client_message_id, tenant_id FROM runner_messages WHERE runner_id = ? AND client_message_id = ?`)
        .get(params.runner_id, params.client_message_id) as
        | { id: string; client_message_id: string; tenant_id: string }
        | undefined;

      if (existing) {
        if (params.tenant_id && existing.tenant_id !== params.tenant_id) {
          throw new Error(`Runner '${params.runner_id}' does not belong to tenant '${params.tenant_id}'`);
        }
        return {
          id: existing.id,
          client_message_id: existing.client_message_id,
          created: false
        };
      }

      const runner = this.getRunner(params.runner_id, params.tenant_id);
      if (!runner) {
        throw new Error(`Runner '${params.runner_id}' not found`);
      }
      const tenantId = runner.tenant_id;
      const id = crypto.randomUUID();
      const now = this.nowEpochSeconds();

      this.db
        .prepare(
          `INSERT INTO runner_messages (id, tenant_id, runner_id, client_message_id, kind, payload_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)`
        )
        .run(id, tenantId, params.runner_id, params.client_message_id, params.kind, JSON.stringify(params.payload), now);

      this.touchRunnerHeartbeat(params.runner_id, 'online', tenantId);

      // Side-effects on job & take state matching `archive/backend/src/api/runners.rs`
      const p = params.payload;
      const jobId = typeof p.job_id === 'string' ? p.job_id : null;
      const jobRecord = jobId ? this.getJob(jobId, tenantId) : null;
      const takeIdFromJob = jobRecord?.take_id ?? null;
      const takeId = typeof p.take_id === 'string' ? p.take_id : takeIdFromJob;

      if (params.kind === 'job_progress') {
        if (jobRecord) {
          this.db
            .prepare(`UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ? AND tenant_id = ?`)
            .run(now, jobRecord.id, tenantId);
        }
        if (takeId) {
          const clampedProgress =
            typeof p.progress === 'number' ? Math.max(0, Math.min(99, Math.round(p.progress))) : undefined;
          let computedEta: number | undefined =
            typeof p.eta_seconds === 'number' && Number.isFinite(p.eta_seconds) && p.eta_seconds >= 0
              ? Math.round(p.eta_seconds)
              : undefined;
          if (computedEta === undefined && clampedProgress !== undefined && clampedProgress >= 3 && clampedProgress < 100) {
            const existingTake = this.getTake(takeId, tenantId);
            if (existingTake) {
              const elapsed = Math.max(1, now - existingTake.created_at);
              computedEta = Math.max(1, Math.round((elapsed * (100 - clampedProgress)) / clampedProgress));
            }
          }
          this.updateTake(
            takeId,
            {
              status: 'generating',
              progress: clampedProgress,
              step: typeof p.step === 'number' ? p.step : undefined,
              total_steps: typeof p.total_steps === 'number' ? p.total_steps : undefined,
              chunk: typeof p.chunk === 'number' ? p.chunk : undefined,
              total_chunks: typeof p.total_chunks === 'number' ? p.total_chunks : undefined,
              stage: typeof p.stage === 'string' ? p.stage : undefined,
              eta_seconds: computedEta
            },
            tenantId
          );
        }
      } else if (params.kind === 'job_complete') {
        if (jobRecord) {
          this.db
            .prepare(`UPDATE jobs SET status = 'completed', updated_at = ? WHERE id = ? AND tenant_id = ?`)
            .run(now, jobRecord.id, tenantId);
        }
        if (takeId) {
          const assetId = typeof p.asset_id === 'string' ? p.asset_id : typeof p.image === 'string' ? p.image : null;
          const latentTailId =
            typeof p.latent_tail_asset_id === 'string' && p.latent_tail_asset_id.trim()
              ? p.latent_tail_asset_id.trim()
              : undefined;
          this.updateTake(
            takeId,
            {
              status: 'completed',
              image: assetId,
              latent_tail_asset_id: latentTailId,
              progress: 100,
              stage: 'Complete',
              eta_seconds: 0
            },
            tenantId
          );
        }
      } else if (params.kind === 'job_failed') {
        if (jobRecord) {
          this.db
            .prepare(`UPDATE jobs SET status = 'failed', updated_at = ? WHERE id = ? AND tenant_id = ?`)
            .run(now, jobRecord.id, tenantId);
        }
        if (takeId) {
          const errStage = typeof p.error === 'string' ? `Failed: ${p.error}` : 'Failed';
          this.updateTake(
            takeId,
            {
              status: 'failed',
              stage: errStage
            },
            tenantId
          );
        }
      }

      return {
        id,
        client_message_id: params.client_message_id,
        created: true
      };
    });
  }

  public listRunnerReceipts(runnerId: string, tenantId?: string): RunnerMessageReceiptRecord[] {
    const rows = (
      tenantId
        ? this.db
            .prepare(`SELECT * FROM runner_messages WHERE runner_id = ? AND tenant_id = ? ORDER BY created_at DESC LIMIT 100`)
            .all(runnerId, tenantId)
        : this.db
            .prepare(`SELECT * FROM runner_messages WHERE runner_id = ? ORDER BY created_at DESC LIMIT 100`)
            .all(runnerId)
    ) as Record<string, unknown>[];
    return rows.map((r) => ({
      id: String(r.id),
      tenant_id: String(r.tenant_id),
      runner_id: String(r.runner_id),
      client_message_id: String(r.client_message_id),
      kind: String(r.kind),
      payload: JSON.parse(String(r.payload_json || '{}')),
      created_at: Number(r.created_at)
    }));
  }

  private mapProfileRow(r: Record<string, unknown>): ContinuityProfileRecord {
    const rawPolicy = String(r.audio_policy || 'default');
    const audio_policy: AudioPolicyMode = rawPolicy === 'diegetic_only' ? 'diegetic_only' : 'default';
    return {
      id: String(r.id),
      tenant_id: String(r.tenant_id),
      name: String(r.name),
      character_bible: String(r.character_bible || ''),
      set_bible: String(r.set_bible || ''),
      audio_policy,
      forbidden_terms: JSON.parse(String(r.forbidden_terms_json || '[]')),
      reference_image_paths: JSON.parse(String(r.reference_image_paths_json || '[]')),
      voice_ref_audio: r.voice_ref_audio ? String(r.voice_ref_audio) : null,
      default_seed: typeof r.default_seed === 'number' ? r.default_seed : r.default_seed != null ? Number(r.default_seed) : null,
      created_at: Number(r.created_at),
      updated_at: Number(r.updated_at)
    };
  }

  public upsertProfile(params: {
    id: string;
    tenant_id: string;
    name?: string;
    character_bible?: string;
    set_bible?: string;
    audio_policy?: AudioPolicyMode;
    forbidden_terms?: string[];
    reference_image_paths?: string[];
    voice_ref_audio?: string | null;
    default_seed?: number | null;
  }): ContinuityProfileRecord {
    const cleanId = params.id.trim().replace(/[^a-zA-Z0-9._-]/g, '-');
    if (!cleanId) {
      throw new Error('profile id is required');
    }
    return this.withTransaction(() => {
      const existing = this.getProfile(cleanId);
      if (existing && existing.tenant_id !== params.tenant_id) {
        throw new Error(`Continuity Profile '${cleanId}' belongs to another tenant`);
      }
      const now = this.nowEpochSeconds();
      const name = params.name?.trim() || existing?.name || cleanId;
      const character_bible = params.character_bible !== undefined ? params.character_bible : existing?.character_bible ?? '';
      const set_bible = params.set_bible !== undefined ? params.set_bible : existing?.set_bible ?? '';
      const audio_policy: AudioPolicyMode =
        params.audio_policy === 'diegetic_only'
          ? 'diegetic_only'
          : params.audio_policy === 'default'
            ? 'default'
            : existing?.audio_policy ?? 'default';
      const forbidden_terms =
        params.forbidden_terms !== undefined
          ? params.forbidden_terms.map((t) => String(t).trim()).filter(Boolean)
          : existing?.forbidden_terms ?? [];
      const reference_image_paths =
        params.reference_image_paths !== undefined
          ? params.reference_image_paths.map((p) => String(p).trim()).filter(Boolean)
          : existing?.reference_image_paths ?? [];
      const voice_ref_audio =
        params.voice_ref_audio !== undefined ? params.voice_ref_audio : existing?.voice_ref_audio ?? null;
      const default_seed =
        params.default_seed !== undefined ? params.default_seed : existing?.default_seed ?? null;

      if (existing) {
        this.db
          .prepare(
            `UPDATE continuity_profiles
             SET name = ?, character_bible = ?, set_bible = ?, audio_policy = ?,
                 forbidden_terms_json = ?, reference_image_paths_json = ?,
                 voice_ref_audio = ?, default_seed = ?, updated_at = ?
             WHERE id = ? AND tenant_id = ?`
          )
          .run(
            name,
            character_bible,
            set_bible,
            audio_policy,
            JSON.stringify(forbidden_terms),
            JSON.stringify(reference_image_paths),
            voice_ref_audio,
            default_seed,
            now,
            cleanId,
            params.tenant_id
          );
      } else {
        this.db
          .prepare(
            `INSERT INTO continuity_profiles
             (id, tenant_id, name, character_bible, set_bible, audio_policy,
              forbidden_terms_json, reference_image_paths_json, voice_ref_audio,
              default_seed, created_at, updated_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
          )
          .run(
            cleanId,
            params.tenant_id,
            name,
            character_bible,
            set_bible,
            audio_policy,
            JSON.stringify(forbidden_terms),
            JSON.stringify(reference_image_paths),
            voice_ref_audio,
            default_seed,
            now,
            now
          );
      }
      return this.getProfile(cleanId, params.tenant_id)!;
    });
  }

  public getProfile(id: string, tenantId?: string): ContinuityProfileRecord | null {
    const row = (
      tenantId
        ? this.db
            .prepare(`SELECT * FROM continuity_profiles WHERE id = ? AND tenant_id = ?`)
            .get(id, tenantId)
        : this.db.prepare(`SELECT * FROM continuity_profiles WHERE id = ?`).get(id)
    ) as Record<string, unknown> | undefined;
    return row ? this.mapProfileRow(row) : null;
  }

  public listProfiles(tenantId?: string): ContinuityProfileRecord[] {
    const rows = (
      tenantId
        ? this.db
            .prepare(`SELECT * FROM continuity_profiles WHERE tenant_id = ? ORDER BY updated_at DESC`)
            .all(tenantId)
        : this.db.prepare(`SELECT * FROM continuity_profiles ORDER BY updated_at DESC`).all()
    ) as Record<string, unknown>[];
    return rows.map((r) => this.mapProfileRow(r));
  }

  public deleteProfile(id: string, tenantId?: string): boolean {
    const res = tenantId
      ? this.db.prepare(`DELETE FROM continuity_profiles WHERE id = ? AND tenant_id = ?`).run(id, tenantId)
      : this.db.prepare(`DELETE FROM continuity_profiles WHERE id = ?`).run(id);
    return Number(res.changes ?? 0) > 0;
  }
}
