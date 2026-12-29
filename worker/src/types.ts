import type { OAuthHelpers } from '@cloudflare/workers-oauth-provider';
import type { CoreRegisterRunnerInput } from '@rti/core';
import type { AuthContext } from '@rti/protocol';

export type { AuthContext };

export interface WorkerAuthContext extends AuthContext {
  email?: string;
  authMethod?: 'test' | 'api_key' | 'firebase' | 'oauth';
  scopes?: string[];
}

export interface Env {
  ASSETS?: { fetch(request: Request): Promise<Response> };
  RTI_DB?: D1Database;
  RTI_ASSETS?: R2Bucket;
  OAUTH_KV?: KVNamespace;
  OAUTH_PROVIDER?: OAuthHelpers;
  RUNNER_HUB?: DurableObjectNamespace;
  RTI_PUBLIC_BASE_URL?: string;
  RTI_ALLOW_TEST_AUTH?: string;
  RTI_ALLOW_CLOUD_MEDIA_UPLOAD?: string;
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

export interface OAuthClientRecord {
  client_id: string;
  client_name: string;
  redirect_uris: string[];
  grant_types: string[];
  response_types: string[];
  token_endpoint_auth_method: string;
  created_at: number;
}

export interface OAuthCodeRecord {
  code_hash: string;
  client_id: string;
  uid: string;
  tenant_id: string;
  redirect_uri: string;
  code_challenge: string;
  code_challenge_method: string;
  scope: string;
  resource: string | null;
  state: string | null;
  expires_at: number;
  used_at: number | null;
  created_at: number;
}

export interface OAuthTokenRecord {
  token_hash: string;
  token_type: 'access' | 'refresh';
  client_id: string;
  uid: string;
  tenant_id: string;
  scope: string;
  resource: string | null;
  expires_at: number;
  revoked_at: number | null;
  created_at: number;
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
  createOAuthClient(client: OAuthClientRecord): Promise<OAuthClientRecord>;
  getOAuthClient(clientId: string): Promise<OAuthClientRecord | null>;
  createOAuthCode(code: OAuthCodeRecord): Promise<void>;
  consumeOAuthCode(codeHash: string): Promise<OAuthCodeRecord | null>;
  createOAuthToken(token: OAuthTokenRecord): Promise<void>;
  getActiveOAuthToken(tokenHash: string, expectedType?: 'access' | 'refresh'): Promise<OAuthTokenRecord | null>;
  consumeRefreshToken(tokenHash: string, clientId: string): Promise<OAuthTokenRecord | null>;
  revokeOAuthToken(tokenHash: string): Promise<boolean>;
  revokeAllOAuthTokensForUser(uid: string): Promise<number>;
  createRunnerAuthCode(code: RunnerAuthCodeRecord): Promise<void>;
  consumeRunnerAuthCode(codeHash: string): Promise<RunnerAuthCodeRecord | null>;
}
