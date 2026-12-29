import type { CoreRegisterRunnerInput } from '@rti/core';
import type { AuthContext } from '@rti/protocol';

export type { AuthContext };

export interface WorkerAuthContext extends AuthContext {
  email?: string;
  authMethod?: 'test' | 'api_key' | 'firebase';
}

export interface Env {
  ASSETS?: { fetch(request: Request): Promise<Response> };
  RTI_DB?: D1Database;
  RUNNER_HUB?: DurableObjectNamespace;
  RTI_PUBLIC_BASE_URL?: string;
  RTI_ALLOW_TEST_AUTH?: string;
  RTI_DAILY_RATE_LIMIT?: string;
  RTI_API_KEY?: string;
  RTI_FIREBASE_PROJECT_ID?: string;
  RTI_FIREBASE_AUTH_DOMAIN?: string;
  RTI_FIREBASE_API_KEY?: string;
}

export interface QuotaResult {
  allowed: boolean;
  count: number;
  limit: number;
  remaining: number;
}

export interface RunnerRecord {
  id: string;
  tenant_id: string;
  uid: string;
  name: string;
  status: string;
  capabilities: Record<string, unknown>;
  inventory: Array<Record<string, unknown>>;
  auto_unload_models: boolean;
  last_seen_at: number;
  created_at: number;
  updated_at: number;
}

export interface TermsAcceptanceRecord {
  uid: string;
  terms_version: string;
  email: string | null;
  accepted_at: number;
  accepted_at_iso: string;
  user_agent: string | null;
  ip_hash: string | null;
}

export interface RunnerAuthCodeRecord {
  code_hash: string;
  uid: string;
  tenant_id: string;
  id_token: string;
  refresh_token: string;
  code_challenge: string;
  state: string | null;
  expires_at: number;
  used_at: number | null;
  created_at: number;
}

export interface RtiStore {
  listRunners(tenantId: string): Promise<RunnerRecord[]>;
  getRunner(id: string, tenantId: string): Promise<RunnerRecord | null>;
  registerRunner(input: CoreRegisterRunnerInput): Promise<RunnerRecord>;
  upsertRunner(runner: RunnerRecord): Promise<RunnerRecord>;
  updateRunner(
    id: string,
    tenantId: string,
    patch: {
      name?: string;
      status?: string;
      capabilities?: Record<string, unknown>;
      inventory?: Array<Record<string, unknown>>;
      auto_unload_models?: boolean;
    }
  ): Promise<RunnerRecord | null>;
  heartbeatRunner(
    id: string,
    tenantId: string,
    inventory?: Array<Record<string, unknown>>,
    capabilities?: Record<string, unknown>,
    status?: string
  ): Promise<RunnerRecord | null>;
  deleteRunner(id: string, tenantId: string): Promise<boolean>;
  incrementDailyQuota(key: string, limit: number): Promise<QuotaResult>;
  recordTermsAcceptance(rec: TermsAcceptanceRecord): Promise<TermsAcceptanceRecord>;
  getTermsAcceptance(uid: string, termsVersion: string): Promise<TermsAcceptanceRecord | null>;
  createRunnerAuthCode(code: RunnerAuthCodeRecord): Promise<void>;
  consumeRunnerAuthCode(codeHash: string): Promise<RunnerAuthCodeRecord | null>;
}
