import { insufficientScope, OAuthProvider, type OAuthResourceContext } from '@cloudflare/workers-oauth-provider';
import {
  clearFirebaseJwksCacheForTest,
  contentTypeForAsset,
  parseByteRange,
  safeDecodeSegment,
  setJwksForceRefreshCooldownForTest,
  sha256Base64Url,
  sha256Hex,
  timingSafeEqualStr,
  verifyFirebaseIdToken
} from '@rti/core';
import { validateAssetFilename, validateSafetensorsPolicy } from '@rti/protocol';
import { type Context, Hono } from 'hono';
import { RunnerHubDO } from './hub.ts';
import {
  createHubRpcBridge,
  getRequiredScopeForMcpMethod,
  getTakeFromRunners,
  handleMcpJsonRpc,
  listTakesFromRunners
} from './mcp.ts';
import {
  AUTH_HTML_SECURITY_HEADERS,
  decryptWithCode,
  encryptWithCode,
  handleAuthServerMetadata,
  handleOAuthApprove,
  handleOAuthAuthorizeGet,
  handleOAuthRegister,
  handleOAuthRevoke,
  handleOAuthRevokeAll,
  handleOAuthToken,
  handleProtectedResourceMetadata,
  isValidPkceS256Challenge,
  randomToken,
  readLimitedBody
} from './oauth.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import { CURRENT_TERMS_VERSION, TERMS_TEXT, TERMS_TITLE } from './terms.ts';
import type { Env, RtiStore, WorkerAuthContext } from './types.ts';

export { RunnerHubDO, setJwksForceRefreshCooldownForTest };

export function clearWorkerJwksCacheForTest(): void {
  clearFirebaseJwksCacheForTest();
}

const DEFAULT_DAILY_RATE_LIMIT = 1000;
const IDLE_POLL_RETRY_AFTER_MS = 60_000;
const FALLBACK_STORE = new MemoryRtiStore();
const ALLOWED_STATIC_HOSTS = new Set(['https://rti.ai', 'https://www.rti.ai', 'https://mcp.rti.ai']);
const DEFAULT_PUBLIC_BASE_URL = 'https://mcp.rti.ai';
const MAX_OAUTH_PROVIDERS_CACHE = 8;
const MAX_OAUTH_DCR_BODY_BYTES = 16 * 1024;
const COMPACT_JWS_REGEX = /^[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/;

function isLoopbackOrigin(parsed: URL): boolean {
  return (
    parsed.protocol === 'http:' &&
    (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]')
  );
}

function isAllowedBrowserOrigin(origin: string, baseUrl: string, allowTestAuth: boolean): boolean {
  if (!origin) return false;
  const norm = origin.replace(/\/+$/, '');
  const normBase = baseUrl.replace(/\/+$/, '');
  if (ALLOWED_STATIC_HOSTS.has(norm) || norm === normBase) return true;
  let baseIsLoopback = false;
  try {
    baseIsLoopback = isLoopbackOrigin(new URL(normBase));
  } catch {
    baseIsLoopback = false;
  }
  if (!allowTestAuth && !baseIsLoopback) return false;
  try {
    return isLoopbackOrigin(new URL(norm));
  } catch {
    return false;
  }
}

function isSensitiveAuthRoute(path: string): boolean {
  return (
    path === '/oauth/approve' ||
    path === '/oauth/revoke-all' ||
    path.startsWith('/auth/') ||
    path === '/api/terms/status' ||
    path === '/api/terms/accept'
  );
}

function corsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept, Range, x-rti-tenant-id, Mcp-Session-Id',
    'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, ETag, WWW-Authenticate, Retry-After',
    ...extra
  };
}

function corsHeadersForRequest(
  req: Request,
  path: string,
  baseUrl: string,
  allowTestAuth: boolean,
  extra: Record<string, string> = {}
): Record<string, string> {
  if (path === '/oauth/authorize') {
    return { ...extra };
  }
  if (isSensitiveAuthRoute(path)) {
    const origin = (req.headers.get('origin') || '').trim();
    const hdrs: Record<string, string> = {
      Vary: 'Origin',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept',
      ...extra
    };
    if (isAllowedBrowserOrigin(origin, baseUrl, allowTestAuth)) {
      hdrs['Access-Control-Allow-Origin'] = origin;
    }
    return hdrs;
  }
  return corsHeaders(extra);
}

type WorkerHonoEnv = {
  Bindings: Env & { __storeOverride?: RtiStore };
  Variables: {
    store: RtiStore;
    baseUrl: string;
    path: string;
    auth: WorkerAuthContext;
    bearer: string;
  };
};

function jsonResponse(data: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: corsHeaders({ 'Content-Type': 'application/json; charset=utf-8', ...extraHeaders })
  });
}

function jsonForReq(
  req: Request,
  path: string,
  baseUrl: string,
  allowTestAuth: boolean,
  data: unknown,
  status = 200,
  extraHeaders: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: corsHeadersForRequest(req, path, baseUrl, allowTestAuth, {
      'Content-Type': 'application/json; charset=utf-8',
      ...extraHeaders
    })
  });
}

async function readJsonBody(
  req: Request,
  maxBytes = 64 * 1024
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; response: Response }> {
  const read = await readLimitedBody(req, maxBytes);
  if (!read.ok) return read;
  try {
    const parsed = JSON.parse(read.text) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return { ok: false, response: jsonResponse({ error: 'Request JSON body must be an object' }, 400) };
    }
    return { ok: true, data: parsed as Record<string, unknown> };
  } catch {
    return { ok: false, response: jsonResponse({ error: 'Invalid JSON body' }, 400) };
  }
}

async function enforceUnauthIpLimit(
  req: Request,
  env: Env,
  store: RtiStore,
  bucket: string,
  limit: number
): Promise<Response | null> {
  if (env.RTI_ALLOW_TEST_AUTH === 'true') return null;
  const rawIp = (req.headers.get('cf-connecting-ip') || 'unknown').trim();
  const ipHash = (await sha256Hex(rawIp)).slice(0, 24);
  const hourKey = new Date().toISOString().slice(0, 13);
  const quota = await store.incrementDailyQuota(`rl:${bucket}:${ipHash}:${hourKey}`, limit);
  if (!quota.allowed) {
    return jsonResponse(
      { error: 'Too many requests; please try again later.' },
      429,
      { 'Retry-After': '3600' }
    );
  }
  return null;
}

async function enforceUidHourlyLimit(
  env: Env,
  store: RtiStore,
  uid: string,
  bucket: string,
  limit: number
): Promise<Response | null> {
  if (env.RTI_ALLOW_TEST_AUTH === 'true') return null;
  const uidHash = (await sha256Hex(uid)).slice(0, 24);
  const hourKey = new Date().toISOString().slice(0, 13);
  const quota = await store.incrementDailyQuota(`rl_uid:${bucket}:${uidHash}:${hourKey}`, limit);
  if (!quota.allowed) {
    return jsonResponse(
      { error: 'Too many requests; please try again later.' },
      429,
      { 'Retry-After': '3600' }
    );
  }
  return null;
}
function resolveDailyLimit(env: Env): number {
  const parsed = Number(env.RTI_DAILY_RATE_LIMIT);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : DEFAULT_DAILY_RATE_LIMIT;
}

function utcDayKey(): string {
  return new Date().toISOString().slice(0, 10);
}

function validateRunnerInventory(raw: unknown): void {
  if (raw === undefined) return;
  if (!Array.isArray(raw)) {
    throw new Error('inventory must be an array');
  }
  for (const item of raw) {
    validateSafetensorsPolicy(item);
  }
}

async function resolveAuth(
  req: Request,
  env: Env,
  store: RtiStore,
  baseUrl: string
): Promise<{ auth: WorkerAuthContext; bearer: string } | Response> {
  const requestedTenant = (req.headers.get('x-rti-tenant-id') || 'default-tenant').trim() || 'default-tenant';
  const authHeader = (req.headers.get('authorization') || '').trim();
  const url = new URL(req.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  // Only permit ?token= in explicit test auth mode so real credentials never ride in query strings.
  const queryToken =
    env.RTI_ALLOW_TEST_AUTH === 'true' && url.pathname.startsWith('/assets/')
      ? (url.searchParams.get('token') || '').trim()
      : '';
  const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : queryToken;

  const buildWwwAuthHeaders = (invalidToken: boolean): Record<string, string> =>
    path === '/mcp'
      ? {
          'WWW-Authenticate': `Bearer realm="rti-mcp", resource_metadata="${baseUrl}/.well-known/oauth-protected-resource"${
            invalidToken ? ', error="invalid_token"' : ''
          }`
        }
      : {};

  if (env.RTI_API_KEY && env.RTI_API_KEY.trim().length > 0 && bearer) {
    if (await timingSafeEqualStr(bearer, env.RTI_API_KEY.trim())) {
      return {
        auth: { uid: 'api-key-user', tenantId: requestedTenant, isTestAuth: false, authMethod: 'api_key' },
        bearer
      };
    }
  }

  if (env.RTI_ALLOW_TEST_AUTH === 'true') {
    const uid = bearer.startsWith('test-token:') ? bearer.slice(11).trim() || 'local-user' : bearer || 'local-user';
    return {
      auth: { uid, tenantId: requestedTenant, isTestAuth: true, authMethod: 'test' },
      bearer
    };
  }

  if (!bearer) {
    return jsonForReq(
      req,
      path,
      baseUrl,
      env.RTI_ALLOW_TEST_AUTH === 'true',
      { error: 'Unauthorized: Authorization Bearer token required' },
      401,
      buildWwwAuthHeaders(false)
    );
  }

  if (bearer.startsWith('rti_at_')) {
    if (env.OAUTH_KV) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        env.RTI_ALLOW_TEST_AUTH === 'true',
        { error: 'Unauthorized: legacy D1 OAuth access tokens are disabled when OAUTH_KV is configured' },
        401,
        buildWwwAuthHeaders(true)
      );
    }
    const tokenRec = await store.getActiveOAuthToken(await sha256Hex(bearer), 'access');
    if (tokenRec) {
      return {
        auth: {
          uid: tokenRec.uid,
          tenantId: tokenRec.tenant_id,
          isTestAuth: false,
          authMethod: 'oauth',
          scopes: tokenRec.scope.split(/\s+/).filter(Boolean)
        },
        bearer
      };
    }
    return jsonForReq(
      req,
      path,
      baseUrl,
      env.RTI_ALLOW_TEST_AUTH === 'true',
      { error: 'Unauthorized: invalid or expired OAuth access token' },
      401,
      buildWwwAuthHeaders(true)
    );
  }

  const fbProject = (env.RTI_FIREBASE_PROJECT_ID || '').trim();
  if (fbProject) {
    const verified = await verifyFirebaseIdToken(bearer, fbProject);
    if (verified) {
      // Scope tenant to verified Firebase UID (prevents cross-tenant spoofing via x-rti-tenant-id)
      return {
        auth: {
          uid: verified.uid,
          email: verified.email,
          tenantId: `user:${verified.uid}`,
          isTestAuth: false,
          authMethod: 'firebase'
        },
        bearer
      };
    }
  }

  return jsonForReq(
    req,
    path,
    baseUrl,
    env.RTI_ALLOW_TEST_AUTH === 'true',
    { error: 'Unauthorized: invalid or expired bearer token' },
    401,
    buildWwwAuthHeaders(true)
  );
}

function normalizeCanonicalOrigin(raw: string): string | null {
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol === 'https:' && parsed.hostname) {
      return parsed.origin.toLowerCase();
    }
    if (isLoopbackOrigin(parsed)) {
      return parsed.origin.toLowerCase();
    }
    return null;
  } catch {
    return null;
  }
}

function getBaseUrl(req: Request, env: Env): string {
  if (env.RTI_PUBLIC_BASE_URL && env.RTI_PUBLIC_BASE_URL.trim()) {
    const configured = normalizeCanonicalOrigin(env.RTI_PUBLIC_BASE_URL);
    if (configured) return configured;
  }
  const fromReq = normalizeCanonicalOrigin(req.url);
  if (fromReq) return fromReq;
  return DEFAULT_PUBLIC_BASE_URL;
}

function resolveStore(env: Env): RtiStore {
  return env.RTI_DB ? new D1RtiStore(env.RTI_DB) : FALLBACK_STORE;
}

function withCorsHeaders(res: Response, req: Request, path: string, baseUrl: string, allowTestAuth: boolean): Response {
  if (path === '/oauth/authorize') return res;
  const headers = new Headers(res.headers);
  if (isSensitiveAuthRoute(path)) {
    const origin = (req.headers.get('origin') || '').trim();
    headers.set('Vary', 'Origin');
    if (isAllowedBrowserOrigin(origin, baseUrl, allowTestAuth)) {
      headers.set('Access-Control-Allow-Origin', origin);
    } else {
      headers.delete('Access-Control-Allow-Origin');
    }
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }
  if (!headers.has('Access-Control-Allow-Origin')) {
    const cors = corsHeaders();
    for (const [k, v] of Object.entries(cors)) {
      if (!headers.has(k)) headers.set(k, v);
    }
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }
  return res;
}

function createWorkerApp(): Hono<WorkerHonoEnv> {
  const app = new Hono<WorkerHonoEnv>({ strict: false });

  app.use('*', async (c, next) => {
    const req = c.req.raw;
    const url = new URL(req.url);
    const path = url.pathname.replace(/\/+$/, '') || '/';
    const baseUrl = getBaseUrl(req, c.env);
    c.set('store', c.env.__storeOverride || resolveStore(c.env));
    c.set('path', path);
    c.set('baseUrl', baseUrl);

    if (req.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: corsHeadersForRequest(req, path, baseUrl, c.env.RTI_ALLOW_TEST_AUTH === 'true')
      });
    }

    await next();

    // Do not mutate WebSocket 101 upgrade responses or static asset HTML headers.
    if (c.res.status === 101) return;
    if (c.res.headers.has('X-Frame-Options') && c.req.method === 'GET' && (path === '/' || path === '/index.html' || path.startsWith('/assets/'))) {
      return;
    }
    c.res = withCorsHeaders(c.res, req, path, baseUrl, c.env.RTI_ALLOW_TEST_AUTH === 'true');
  });

  const requireTermsAuth = async (c: Context<WorkerHonoEnv>): Promise<WorkerAuthContext | Response> => {
    const existing = c.get('auth');
    const authRes = existing
      ? { auth: existing, bearer: c.get('bearer') }
      : await resolveAuth(c.req.raw, c.env, c.get('store'), c.get('baseUrl'));
    if (authRes instanceof Response) return authRes;
    c.set('auth', authRes.auth);
    c.set('bearer', authRes.bearer);

    if (authRes.auth.authMethod === 'firebase' || authRes.auth.authMethod === 'oauth') {
      const termsRec = await c.get('store').getTermsAcceptance(authRes.auth.uid, CURRENT_TERMS_VERSION);
      if (!termsRec) {
        return jsonForReq(
          c.req.raw,
          c.get('path'),
          c.get('baseUrl'),
          c.env.RTI_ALLOW_TEST_AUTH === 'true',
          {
            error:
              'You must accept the RTI Terms of Service and Zero-Liability Agreement before using the cloud MCP service.',
            code: 'terms_not_accepted',
            terms_version: CURRENT_TERMS_VERSION,
            accept_url: 'https://rti.ai/#signup'
          },
          403
        );
      }
    }
    return authRes.auth;
  };

  // Health & root
  const healthHandler = (c: Context<WorkerHonoEnv>) => {
    const env = c.env;
    const baseUrl = c.get('baseUrl');
    return jsonResponse({
      status: 'ok',
      service: 'rti-mcp-worker',
      storage: env.RTI_DB ? 'd1' : 'memory',
      assets: env.RTI_ALLOW_CLOUD_MEDIA_UPLOAD === 'true' && env.RTI_ASSETS ? 'r2' : 'lan-only',
      signaling: env.RUNNER_HUB ? 'ws-hibernation' : 'http-poll',
      job_storage: 'runner-local-rpc',
      daily_rate_limit: resolveDailyLimit(env),
      auth: env.RTI_FIREBASE_PROJECT_ID ? 'firebase' : 'bearer',
      oauth_provider: env.OAUTH_KV ? 'cloudflare-kv' : 'd1-fallback',
      terms_version: CURRENT_TERMS_VERSION,
      oauth_metadata: `${baseUrl}/.well-known/oauth-protected-resource`,
      endpoints: { mcp: `${baseUrl}/mcp`, auth_config: `${baseUrl}/api/auth-config`, health: `${baseUrl}/healthz` }
    });
  };
  app.get('/healthz', healthHandler);
  app.get('/', async (c) => {
    if (c.env.ASSETS) {
      const assetRes = await c.env.ASSETS.fetch(c.req.raw);
      if (assetRes.status !== 404) {
        const hdrs = new Headers(assetRes.headers);
        for (const [k, v] of Object.entries(AUTH_HTML_SECURITY_HEADERS)) {
          if (k !== 'Cache-Control') hdrs.set(k, v);
        }
        return new Response(assetRes.body, { status: assetRes.status, headers: hdrs });
      }
    }
    return healthHandler(c);
  });

  // OAuth 2.1 Discovery & Endpoints (D1 fallback only when OAUTH_KV is not bound)
  app.get('/.well-known/oauth-protected-resource', (c) =>
    c.env.OAUTH_KV ? jsonResponse({ error: 'Not found' }, 404) : handleProtectedResourceMetadata(c.get('baseUrl'))
  );
  app.get('/.well-known/oauth-protected-resource/mcp', (c) =>
    c.env.OAUTH_KV ? jsonResponse({ error: 'Not found' }, 404) : handleProtectedResourceMetadata(c.get('baseUrl'))
  );
  app.get('/.well-known/oauth-authorization-server', (c) =>
    c.env.OAUTH_KV ? jsonResponse({ error: 'Not found' }, 404) : handleAuthServerMetadata(c.get('baseUrl'))
  );
  app.get('/.well-known/openid-configuration', (c) =>
    c.env.OAUTH_KV ? jsonResponse({ error: 'Not found' }, 404) : handleAuthServerMetadata(c.get('baseUrl'))
  );
  app.all('/.well-known/*', (c) => {
    if (c.env.OAUTH_KV) return jsonResponse({ error: 'Not found' }, 404);
    return jsonResponse({ error: `Not found: ${c.req.method} ${c.get('path')}` }, 404);
  });

  app.post('/oauth/register', async (c) => {
    if (c.env.OAUTH_KV) return jsonResponse({ error: 'Not found' }, 404);
    const rlErr = await enforceUnauthIpLimit(c.req.raw, c.env, c.get('store'), 'oauth_reg', 20);
    if (rlErr) return rlErr;
    return handleOAuthRegister(c.req.raw, c.get('store'));
  });
  app.get('/oauth/authorize', (c) =>
    handleOAuthAuthorizeGet(new URL(c.req.raw.url), c.get('store'), c.get('baseUrl'), c.req.raw, c.env.OAUTH_PROVIDER)
  );
  app.post('/oauth/token', async (c) => {
    if (c.env.OAUTH_KV) return jsonResponse({ error: 'Not found' }, 404);
    const rlErr = await enforceUnauthIpLimit(c.req.raw, c.env, c.get('store'), 'oauth_tok', 120);
    if (rlErr) return rlErr;
    return handleOAuthToken(c.req.raw, c.get('store'));
  });
  app.post('/oauth/revoke', async (c) => {
    if (c.env.OAUTH_KV) return jsonResponse({ error: 'Not found' }, 404);
    const rlErr = await enforceUnauthIpLimit(c.req.raw, c.env, c.get('store'), 'oauth_rev', 60);
    if (rlErr) return rlErr;
    return handleOAuthRevoke(c.req.raw, c.get('store'));
  });

  // Public Terms & Firebase config
  app.get('/api/terms', () =>
    jsonResponse({
      version: CURRENT_TERMS_VERSION,
      title: TERMS_TITLE,
      text: TERMS_TEXT
    })
  );
  app.get('/api/auth-config', (c) => {
    const env = c.env;
    const projectId = (env.RTI_FIREBASE_PROJECT_ID || '').trim();
    const authDomain = (env.RTI_FIREBASE_AUTH_DOMAIN || (projectId ? `${projectId}.firebaseapp.com` : '')).trim();
    const apiKey = (env.RTI_FIREBASE_API_KEY || '').trim();
    const configured = Boolean(projectId && authDomain && apiKey);
    return jsonResponse({
      provider: 'firebase',
      configured,
      firebase: configured ? { projectId, authDomain, apiKey } : null
    });
  });

  // Browser login redirect for `rti-runner login`
  app.get('/login', (c) => {
    const url = new URL(c.req.raw.url);
    const safeQs = new URLSearchParams();
    const rawCb = (url.searchParams.get('runner_callback') || '').trim();
    if (rawCb) {
      try {
        const parsedCb = new URL(rawCb);
        const isLoopback =
          parsedCb.protocol === 'http:' &&
          (parsedCb.hostname === '127.0.0.1' || parsedCb.hostname === 'localhost' || parsedCb.hostname === '[::1]') &&
          parsedCb.pathname === '/auth/callback' &&
          !parsedCb.username &&
          !parsedCb.password &&
          !parsedCb.hash;
        if (isLoopback) safeQs.set('runner_callback', parsedCb.toString());
      } catch {
        // drop unsafe callback parameter
      }
    }
    const cc = (url.searchParams.get('code_challenge') || '').trim();
    const st = (url.searchParams.get('state') || '').trim();
    if (isValidPkceS256Challenge(cc)) safeQs.set('code_challenge', cc);
    if (st && st.length <= 256) safeQs.set('state', st);
    const qsStr = safeQs.toString();
    return Response.redirect(`${url.origin}/${qsStr ? `?${qsStr}` : ''}#signup`, 302);
  });

  // Unauthenticated PKCE runner code exchange
  app.post('/auth/runner-exchange', async (c) => {
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');
    const store = c.get('store');
    const allowTestAuth = c.env.RTI_ALLOW_TEST_AUTH === 'true';

    const rlErr = await enforceUnauthIpLimit(req, c.env, store, 'runner_ex', 60);
    if (rlErr) return rlErr;

    const bodyRes = await readJsonBody(req, 16 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;

    const code = typeof body.code === 'string' ? body.code.trim() : '';
    const codeVerifier = typeof body.code_verifier === 'string' ? body.code_verifier.trim() : '';
    const state = typeof body.state === 'string' ? body.state.trim() : '';
    if (!code || !codeVerifier || !state) {
      return jsonForReq(req, path, baseUrl, allowTestAuth, { error: 'code, code_verifier, and state are required' }, 400);
    }

    const rec = await store.consumeRunnerAuthCode(await sha256Hex(code));
    if (!rec) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        { error: 'Invalid, expired, or already used runner authorization code' },
        401
      );
    }
    if (!rec.state || !(await timingSafeEqualStr(rec.state, state))) {
      return jsonForReq(req, path, baseUrl, allowTestAuth, { error: 'OAuth/runner state mismatch' }, 401);
    }
    const computedChallenge = await sha256Base64Url(codeVerifier);
    if (!(await timingSafeEqualStr(computedChallenge, rec.code_challenge))) {
      return jsonForReq(req, path, baseUrl, allowTestAuth, { error: 'PKCE code_verifier verification failed' }, 401);
    }

    const termsRec = await store.getTermsAcceptance(rec.uid, CURRENT_TERMS_VERSION);
    if (!termsRec) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        {
          error: 'You must accept the RTI Terms of Service and Zero-Liability Agreement before connecting a runner.',
          code: 'terms_not_accepted',
          terms_version: CURRENT_TERMS_VERSION,
          accept_url: 'https://rti.ai/#signup'
        },
        403
      );
    }

    const decryptedIdToken = await decryptWithCode(code, rec.id_token);
    const decryptedRefreshToken = await decryptWithCode(code, rec.refresh_token);
    if (!decryptedIdToken || !decryptedRefreshToken) {
      return jsonForReq(req, path, baseUrl, allowTestAuth, { error: 'Failed to decrypt runner authorization payload' }, 500);
    }

    return jsonForReq(
      req,
      path,
      baseUrl,
      allowTestAuth,
      {
        id_token: decryptedIdToken,
        refresh_token: decryptedRefreshToken,
        user_uid: rec.uid,
        tenant_id: rec.tenant_id
      },
      200,
      { 'Cache-Control': 'no-store' }
    );
  });

  // Static index.html for Cloudflare Static Assets
  app.get('/index.html', async (c) => {
    if (c.env.ASSETS) {
      const assetRes = await c.env.ASSETS.fetch(c.req.raw);
      if (assetRes.status !== 404) {
        const hdrs = new Headers(assetRes.headers);
        for (const [k, v] of Object.entries(AUTH_HTML_SECURITY_HEADERS)) {
          if (k !== 'Cache-Control') hdrs.set(k, v);
        }
        return new Response(assetRes.body, { status: assetRes.status, headers: hdrs });
      }
    }
    return jsonResponse({ error: 'Not found: GET /index.html' }, 404);
  });

  // Authenticated routes accessible BEFORE Terms acceptance
  app.get('/api/terms/status', async (c) => {
    const authRes = await resolveAuth(c.req.raw, c.env, c.get('store'), c.get('baseUrl'));
    if (authRes instanceof Response) return authRes;
    const rec = await c.get('store').getTermsAcceptance(authRes.auth.uid, CURRENT_TERMS_VERSION);
    return jsonForReq(c.req.raw, c.get('path'), c.get('baseUrl'), c.env.RTI_ALLOW_TEST_AUTH === 'true', {
      accepted: Boolean(rec),
      current_version: CURRENT_TERMS_VERSION,
      acceptance: rec
        ? {
            terms_version: rec.terms_version,
            accepted_at: rec.accepted_at,
            accepted_at_iso: rec.accepted_at_iso
          }
        : null
    });
  });

  app.post('/api/terms/accept', async (c) => {
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');
    const store = c.get('store');
    const allowTestAuth = c.env.RTI_ALLOW_TEST_AUTH === 'true';
    const authRes = await resolveAuth(req, c.env, store, baseUrl);
    if (authRes instanceof Response) return authRes;
    const { auth } = authRes;

    if (auth.authMethod !== 'firebase') {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        { error: 'Interactive Firebase authentication is required to accept Terms.' },
        403
      );
    }
    const bodyRes = await readJsonBody(req, 16 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    if (body.accepted !== true) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        { error: 'Explicit acceptance (accepted: true) of the Zero-Liability Agreement is required.' },
        400
      );
    }
    const version = typeof body.terms_version === 'string' ? body.terms_version.trim() : '';
    if (version !== CURRENT_TERMS_VERSION) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        {
          error: `terms_version must match current version '${CURRENT_TERMS_VERSION}'.`,
          current_version: CURRENT_TERMS_VERSION
        },
        400
      );
    }

    const nowMs = Date.now();
    const rawIp = (req.headers.get('cf-connecting-ip') || '').trim();
    const rawUa = (req.headers.get('user-agent') || '').trim();
    const saved = await store.recordTermsAcceptance({
      uid: auth.uid,
      terms_version: CURRENT_TERMS_VERSION,
      email: auth.email || null,
      accepted_at: Math.floor(nowMs / 1000),
      accepted_at_iso: new Date(nowMs).toISOString(),
      user_agent: rawUa ? rawUa.slice(0, 256) : null,
      ip_hash: rawIp ? await sha256Hex(rawIp) : null
    });

    return jsonForReq(req, path, baseUrl, allowTestAuth, {
      accepted: true,
      uid: saved.uid,
      terms_version: saved.terms_version,
      accepted_at: saved.accepted_at,
      accepted_at_iso: saved.accepted_at_iso
    });
  });

  app.get('/auth/session', async (c) => {
    const authRes = await resolveAuth(c.req.raw, c.env, c.get('store'), c.get('baseUrl'));
    if (authRes instanceof Response) return authRes;
    const { auth } = authRes;
    const termsRec = await c.get('store').getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
    return jsonForReq(c.req.raw, c.get('path'), c.get('baseUrl'), c.env.RTI_ALLOW_TEST_AUTH === 'true', {
      uid: auth.uid,
      email: auth.email || null,
      memberships: [{ tenant_id: auth.tenantId, role: 'owner' }],
      terms_accepted: Boolean(termsRec) || auth.authMethod === 'api_key' || auth.authMethod === 'test',
      terms_version: CURRENT_TERMS_VERSION
    });
  });

  app.post('/oauth/approve', async (c) => {
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');
    const store = c.get('store');
    const allowTestAuth = c.env.RTI_ALLOW_TEST_AUTH === 'true';
    const authRes = await resolveAuth(req, c.env, store, baseUrl);
    if (authRes instanceof Response) return authRes;
    const rlErr = await enforceUidHourlyLimit(c.env, store, authRes.auth.uid, 'oauth_approve', 30);
    if (rlErr) return rlErr;
    return handleOAuthApprove(
      req,
      store,
      authRes.auth,
      baseUrl,
      corsHeadersForRequest(req, path, baseUrl, allowTestAuth),
      c.env.OAUTH_PROVIDER
    );
  });

  app.post('/oauth/revoke-all', async (c) => {
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');
    const store = c.get('store');
    const allowTestAuth = c.env.RTI_ALLOW_TEST_AUTH === 'true';
    const authRes = await resolveAuth(req, c.env, store, baseUrl);
    if (authRes instanceof Response) return authRes;
    const rlErr = await enforceUidHourlyLimit(c.env, store, authRes.auth.uid, 'oauth_revoke_all', 30);
    if (rlErr) return rlErr;
    return handleOAuthRevokeAll(
      store,
      authRes.auth,
      c.env.OAUTH_PROVIDER,
      corsHeadersForRequest(req, path, baseUrl, allowTestAuth)
    );
  });

  app.post('/auth/runner-code', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');
    const allowTestAuth = c.env.RTI_ALLOW_TEST_AUTH === 'true';

    if (auth.authMethod !== 'firebase') {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        { error: 'Interactive Firebase authentication is required to mint a runner code.' },
        403
      );
    }
    const bodyRes = await readJsonBody(req, 16 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;

    const codeChallenge = typeof body.code_challenge === 'string' ? body.code_challenge.trim() : '';
    const refreshToken = typeof body.refresh_token === 'string' ? body.refresh_token.trim() : '';
    const state = typeof body.state === 'string' ? body.state.trim() : '';
    if (!isValidPkceS256Challenge(codeChallenge) || !refreshToken || !state || state.length > 256) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        allowTestAuth,
        { error: 'Valid S256 code_challenge, state, and refresh_token are required' },
        400
      );
    }
    const code = randomToken('rti_rc_', 24);
    const now = Math.floor(Date.now() / 1000);
    const [codeHash, encIdToken, encRefreshToken] = await Promise.all([
      sha256Hex(code),
      encryptWithCode(code, c.get('bearer')),
      encryptWithCode(code, refreshToken)
    ]);
    await c.get('store').createRunnerAuthCode({
      code_hash: codeHash,
      uid: auth.uid,
      tenant_id: auth.tenantId,
      id_token: encIdToken,
      refresh_token: encRefreshToken,
      code_challenge: codeChallenge,
      state,
      expires_at: now + 300,
      used_at: null,
      created_at: now
    });
    return jsonForReq(req, path, baseUrl, allowTestAuth, { code }, 200, { 'Cache-Control': 'no-store' });
  });

  // Assets: serve public website/assets/* when bound & unauthenticated; otherwise tenant-prefixed R2 with Range support
  const handleAssetRead = async (c: Context<WorkerHonoEnv>) => {
    const req = c.req.raw;
    const path = c.get('path');
    if (req.method === 'GET' && c.env.ASSETS) {
      const staticRes = await c.env.ASSETS.fetch(req);
      if (staticRes.status !== 404) {
        const hdrs = new Headers(staticRes.headers);
        for (const [k, v] of Object.entries(AUTH_HTML_SECURITY_HEADERS)) {
          if (k !== 'Cache-Control') hdrs.set(k, v);
        }
        return new Response(staticRes.body, { status: staticRes.status, headers: hdrs });
      }
    }

    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (!c.env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }
    const rawName = safeDecodeSegment(path.slice('/assets/'.length));
    if (!rawName) return jsonResponse({ error: 'Invalid asset filename encoding' }, 400);
    let safeName: string;
    try {
      safeName = validateAssetFilename(rawName);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    let r2Key = `${auth.tenantId}/${safeName}`;
    let headObj = await c.env.RTI_ASSETS.head(r2Key);
    if (!headObj && c.env.RTI_ALLOW_TEST_AUTH === 'true') {
      r2Key = safeName;
      headObj = await c.env.RTI_ASSETS.head(r2Key);
    }
    if (!headObj) {
      return jsonResponse({ error: 'Asset not found' }, 404);
    }

    const headers = new Headers(corsHeaders());
    headers.set('Content-Type', contentTypeForAsset(safeName));
    headers.set('X-Content-Type-Options', 'nosniff');
    headers.set('Referrer-Policy', 'no-referrer');
    headers.set('Cache-Control', 'private, no-store');
    headers.set('Content-Security-Policy', "default-src 'none'; sandbox");
    headers.set('Accept-Ranges', 'bytes');
    if (headObj.httpEtag) headers.set('ETag', headObj.httpEtag);

    const rangeHeader = req.headers.get('range');
    if (rangeHeader) {
      const parsedRange = parseByteRange(rangeHeader, headObj.size);
      if (parsedRange === 'unsatisfiable' || parsedRange === null) {
        headers.set('Content-Range', `bytes */${headObj.size}`);
        return new Response(null, { status: 416, headers });
      }
      headers.set('Content-Range', `bytes ${parsedRange.start}-${parsedRange.end}/${headObj.size}`);
      headers.set('Content-Length', String(parsedRange.length));
      if (req.method === 'HEAD') {
        return new Response(null, { status: 206, headers });
      }
      const obj = await c.env.RTI_ASSETS.get(r2Key, {
        range: { offset: parsedRange.offset, length: parsedRange.length }
      });
      if (!obj) return jsonResponse({ error: 'Asset not found' }, 404);
      return new Response(obj.body, { status: 206, headers });
    }

    headers.set('Content-Length', String(headObj.size));
    if (req.method === 'HEAD') {
      return new Response(null, { status: 200, headers });
    }
    const obj = await c.env.RTI_ASSETS.get(r2Key);
    if (!obj) return jsonResponse({ error: 'Asset not found' }, 404);
    return new Response(obj.body, { status: 200, headers });
  };
  app.get('/assets/*', handleAssetRead);
  app.on('HEAD', '/assets/*', handleAssetRead);

  // Streamable HTTP MCP JSON-RPC endpoint (with per-user daily rate limit)
  app.post('/mcp', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const store = c.get('store');
    const baseUrl = c.get('baseUrl');

    const bodyRes = await readJsonBody(c.req.raw, 256 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;

    const limit = resolveDailyLimit(c.env);
    const quotaKey = `${auth.tenantId}:${auth.uid}:${utcDayKey()}`;
    const quota = await store.incrementDailyQuota(quotaKey, limit);
    const rateHeaders = {
      'X-RateLimit-Limit': String(quota.limit),
      'X-RateLimit-Remaining': String(quota.remaining)
    };
    if (!quota.allowed) {
      return jsonResponse(
        {
          error: `Daily MCP rate limit exceeded (${quota.limit} requests/day). Self-host the RTI MCP server or retry tomorrow UTC.`
        },
        429,
        { ...rateHeaders, 'Retry-After': '3600' }
      );
    }

    if (auth.authMethod === 'oauth') {
      const requiredScope = getRequiredScopeForMcpMethod(String(body.method || ''));
      const grantedScopes = Array.isArray(auth.scopes) ? auth.scopes : [];
      if (requiredScope && !grantedScopes.includes(requiredScope)) {
        return jsonResponse(
          {
            error: 'insufficient_scope',
            error_description: `Insufficient OAuth scope: requires ${requiredScope}`
          },
          403,
          {
            ...rateHeaders,
            'WWW-Authenticate': `Bearer error="insufficient_scope", scope="${requiredScope}", resource_metadata="${baseUrl}/.well-known/oauth-protected-resource"`
          }
        );
      }
    }

    const rpcRes = await handleMcpJsonRpc(store, createHubRpcBridge(c.env), auth, baseUrl, body);

    return jsonResponse(rpcRes, 200, rateHeaders);
  });

  // Runner-only REST routes (zero D1 job/take/profile storage)
  app.get('/runners', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const rpc = createHubRpcBridge(c.env);
    const [runners, connectedIds] = await Promise.all([
      c.get('store').listRunners(auth.tenantId),
      rpc.listConnectedRunnerIds(auth.tenantId)
    ]);
    const connectedSet = new Set(connectedIds);
    const annotated = runners.map((r) => ({ ...r, ws_connected: connectedSet.has(r.id) }));
    return jsonResponse({ runners: annotated, count: annotated.length });
  });

  app.post('/runners/register', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const bodyRes = await readJsonBody(c.req.raw, 64 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    try {
      validateRunnerInventory(body.inventory);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
    const runnerId = typeof body.id === 'string' && body.id.trim() ? body.id.trim() : undefined;
    const name = typeof body.name === 'string' && body.name.trim() ? body.name.trim() : runnerId || 'gpu-runner';
    const capabilities =
      body.capabilities && typeof body.capabilities === 'object' && !Array.isArray(body.capabilities)
        ? (body.capabilities as Record<string, unknown>)
        : {};
    const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : [];
    try {
      const runner = await c.get('store').registerRunner({
        id: runnerId,
        tenant_id: auth.tenantId,
        uid: auth.uid,
        name,
        capabilities,
        inventory,
        auto_unload_models: Boolean(body.auto_unload_models)
      });
      return jsonResponse({ runner }, 201);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: msg }, msg.includes('another tenant') ? 403 : 400);
    }
  });

  app.get('/runners/:id', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const runner = await c.get('store').getRunner(runnerId, auth.tenantId);
    if (!runner) return jsonResponse({ error: 'Runner not found' }, 404);
    const connectedIds = await createHubRpcBridge(c.env).listConnectedRunnerIds(auth.tenantId);
    return jsonResponse({ runner: { ...runner, ws_connected: connectedIds.includes(runner.id) } });
  });

  app.patch('/runners/:id', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const bodyRes = await readJsonBody(c.req.raw, 64 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    try {
      validateRunnerInventory(body.inventory);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
    const updated = await c.get('store').updateRunner(runnerId, auth.tenantId, {
      name: typeof body.name === 'string' && body.name.trim() ? body.name.trim() : undefined,
      status: typeof body.status === 'string' && body.status.trim() ? body.status.trim() : undefined,
      capabilities:
        body.capabilities && typeof body.capabilities === 'object' && !Array.isArray(body.capabilities)
          ? (body.capabilities as Record<string, unknown>)
          : undefined,
      inventory: Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined,
      auto_unload_models: typeof body.auto_unload_models === 'boolean' ? body.auto_unload_models : undefined
    });
    if (!updated) return jsonResponse({ error: 'Runner not found' }, 404);
    return jsonResponse({ runner: updated });
  });

  app.delete('/runners/:id', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const ok = await c.get('store').deleteRunner(runnerId, auth.tenantId);
    return jsonResponse({ ok }, ok ? 200 : 404);
  });

  app.post('/runners/:id/heartbeat', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const bodyRes = await readJsonBody(c.req.raw, 64 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    try {
      validateRunnerInventory(body.inventory);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
    const runner = await c.get('store').heartbeatRunner(
      runnerId,
      auth.tenantId,
      Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined,
      body.capabilities && typeof body.capabilities === 'object' && !Array.isArray(body.capabilities)
        ? (body.capabilities as Record<string, unknown>)
        : undefined,
      typeof body.status === 'string' && body.status.trim() ? body.status.trim() : 'online'
    );
    if (!runner) return jsonResponse({ error: 'Runner not found' }, 404);
    return jsonResponse({ runner });
  });

  // Worker-specific Runner Hub WebSocket & Stateless Take Relays
  app.get('/runners/:id/ws', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (!c.env.RUNNER_HUB) {
      return jsonResponse({ error: 'WebSocket hub not configured' }, 503);
    }
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const id = c.env.RUNNER_HUB.idFromName(auth.tenantId);
    const stub = c.env.RUNNER_HUB.get(id);
    const wsUrl = new URL(c.req.raw.url);
    wsUrl.pathname = '/ws';
    wsUrl.searchParams.set('runner_id', runnerId);
    return stub.fetch(new Request(wsUrl.toString(), c.req.raw));
  });

  // Backward-compatible empty inbox response (zero D1 reads/writes).
  app.get('/runners/:id/inbox', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    return jsonResponse(
      { jobs: [], messages: [], job: null, retry_after_ms: IDLE_POLL_RETRY_AFTER_MS },
      200,
      { 'Retry-After': String(Math.ceil(IDLE_POLL_RETRY_AFTER_MS / 1000)) }
    );
  });

  app.get('/takes', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const limit = Number(c.req.query('limit') || 50);
    const takes = await listTakesFromRunners(createHubRpcBridge(c.env), auth.tenantId, limit);
    return jsonResponse({ takes, count: takes.length });
  });

  app.get('/takes/:id', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const takeId = safeDecodeSegment(c.req.param('id'));
    if (!takeId) return jsonResponse({ error: 'Invalid take ID encoding' }, 400);
    const found = await getTakeFromRunners(createHubRpcBridge(c.env), auth.tenantId, takeId);
    if (!found) return jsonResponse({ error: 'Take not found on any connected runner' }, 404);
    const image = typeof found.take.image === 'string' && found.take.image ? found.take.image : null;
    return jsonResponse({
      take: found.take,
      runner_id: found.runner_id,
      asset_url: image ? `${c.get('baseUrl')}/assets/${encodeURIComponent(image)}` : null
    });
  });

  // Deprecated cloud job/take write endpoints (D1 storage removed)
  const goneHandler = async (c: Context<WorkerHonoEnv>) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    return jsonResponse(
      { error: 'Cloud job/take storage has been removed; runners are the sole source of truth via WebSocket RPC.' },
      410
    );
  };
  app.post('/runners/:id/ack', goneHandler);
  app.post('/runners/:id/messages', goneHandler);
  app.post('/jobs/:id/progress', goneHandler);
  app.post('/jobs/:id/complete', goneHandler);

  // Authenticated R2 asset uploads (gated by RTI_ALLOW_CLOUD_MEDIA_UPLOAD)
  const handleAssetPut = async (c: Context<WorkerHonoEnv>) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (c.env.RTI_ALLOW_CLOUD_MEDIA_UPLOAD !== 'true') {
      return jsonResponse(
        {
          error:
            'Cloud media uploads are disabled on the community MCP tier. Media stays on your local LAN runner (set RTI_ALLOW_CLOUD_MEDIA_UPLOAD=true on self-hosted Workers to enable R2 uploads).'
        },
        403
      );
    }
    if (!c.env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }

    const runnerParam = c.req.param('id');
    if (runnerParam) {
      const runnerId = safeDecodeSegment(runnerParam);
      if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
      if (runnerId !== 'local') {
        const runner = await c.get('store').getRunner(runnerId, auth.tenantId);
        if (!runner) return jsonResponse({ error: 'Runner not found' }, 404);
      }
    }

    const path = c.get('path');
    const rawName = runnerParam
      ? safeDecodeSegment(path.replace(/^\/runners\/[^/]+\/assets\//, ''))
      : safeDecodeSegment(path.slice('/assets/'.length));
    if (!rawName) return jsonResponse({ error: 'Invalid asset filename encoding' }, 400);
    let safeName: string;
    try {
      safeName = validateAssetFilename(rawName);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    const r2Key = `${auth.tenantId}/${safeName}`;
    await c.env.RTI_ASSETS.put(r2Key, c.req.raw.body, {
      httpMetadata: { contentType: contentTypeForAsset(safeName) }
    });
    return jsonResponse(
      { ok: true, key: safeName, url: `${c.get('baseUrl')}/assets/${encodeURIComponent(safeName)}` },
      201
    );
  };
  app.put('/runners/:id/assets/*', handleAssetPut);
  app.put('/assets/*', handleAssetPut);

  // Fallback: auth gate + clean 404
  app.all('*', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    return jsonResponse({ error: `Not found: ${c.req.method} ${c.get('path')}` }, 404);
  });

  return app;
}

const workerApp = createWorkerApp();

type OAuthTokenProps = {
  uid?: string;
  tenantId?: string;
  email?: string | null;
};

const OAUTH_PROVIDERS_BY_BASE = new Map<string, OAuthProvider<Env>>();

function noopExecutionContext(): ExecutionContext {
  return {
    waitUntil(_promise: Promise<unknown>) {},
    passThroughOnException() {},
    props: {}
  } as unknown as ExecutionContext;
}

async function handleOAuthMcpApi(
  req: Request,
  env: Env & { __storeOverride?: RtiStore },
  ctx: OAuthResourceContext<OAuthTokenProps>
): Promise<Response> {
  const baseUrl = getBaseUrl(req, env);
  const allowTestAuth = env.RTI_ALLOW_TEST_AUTH === 'true';
  const reqUrl = new URL(req.url);
  const normPath = reqUrl.pathname.replace(/\/+$/, '') || '/';
  if (normPath !== '/mcp') {
    return jsonResponse({ error: `Not found: ${req.method} ${normPath}` }, 404);
  }
  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeadersForRequest(req, '/mcp', baseUrl, allowTestAuth) });
  }
  if (req.method !== 'POST') {
    return jsonResponse({ error: 'Method not allowed' }, 405, { Allow: 'POST, OPTIONS' });
  }

  const store = env.__storeOverride || resolveStore(env);
  const props = (ctx.props || {}) as OAuthTokenProps;
  const authUserId = typeof ctx.auth.userId === 'string' ? ctx.auth.userId.trim() : '';
  const propsUid = typeof props.uid === 'string' ? props.uid.trim() : '';
  if (authUserId && propsUid && authUserId !== propsUid) {
    return jsonResponse({ error: 'Unauthorized: OAuth grant identity mismatch' }, 401);
  }
  const uid = authUserId || propsUid;
  if (!uid) {
    return jsonResponse({ error: 'Unauthorized: missing user identity in OAuth grant' }, 401);
  }
  const scopes = Array.isArray(ctx.auth.scope) ? ctx.auth.scope : [];
  const auth: WorkerAuthContext = {
    uid,
    email: props.email || undefined,
    tenantId: props.tenantId || `user:${uid}`,
    isTestAuth: false,
    authMethod: 'oauth',
    scopes
  };

  const termsRec = await store.getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
  if (!termsRec) {
    return jsonForReq(
      req,
      '/mcp',
      baseUrl,
      allowTestAuth,
      {
        error:
          'You must accept the RTI Terms of Service and Zero-Liability Agreement before using the cloud MCP service.',
        code: 'terms_not_accepted',
        terms_version: CURRENT_TERMS_VERSION,
        accept_url: 'https://rti.ai/#signup'
      },
      403
    );
  }

  const bodyRes = await readJsonBody(req, 256 * 1024);
  if (!bodyRes.ok) return bodyRes.response;
  const body = bodyRes.data;

  const limit = resolveDailyLimit(env);
  const quotaKey = `${auth.tenantId}:${auth.uid}:${utcDayKey()}`;
  const quota = await store.incrementDailyQuota(quotaKey, limit);
  const rateHeaders = {
    'X-RateLimit-Limit': String(quota.limit),
    'X-RateLimit-Remaining': String(quota.remaining)
  };
  if (!quota.allowed) {
    return jsonResponse(
      {
        error: `Daily MCP rate limit exceeded (${quota.limit} requests/day). Self-host the RTI MCP server or retry tomorrow UTC.`
      },
      429,
      { ...rateHeaders, 'Retry-After': '3600' }
    );
  }

  const requiredScope = getRequiredScopeForMcpMethod(String(body.method || ''));
  if (requiredScope && !scopes.includes(requiredScope)) {
    const scopeRes = insufficientScope(
      ctx.auth,
      [requiredScope],
      `Insufficient OAuth scope: requires ${requiredScope}`
    );
    const scopeHeaders = new Headers(scopeRes.headers);
    for (const [k, v] of Object.entries(rateHeaders)) {
      scopeHeaders.set(k, v);
    }
    return new Response(scopeRes.body, { status: scopeRes.status, headers: scopeHeaders });
  }

  const rpcRes = await handleMcpJsonRpc(store, createHubRpcBridge(env), auth, baseUrl, body);

  return jsonResponse(rpcRes, 200, rateHeaders);
}

function getOAuthProvider(baseUrl: string): OAuthProvider<Env> {
  const existing = OAUTH_PROVIDERS_BY_BASE.get(baseUrl);
  if (existing) return existing;
  if (OAUTH_PROVIDERS_BY_BASE.size >= MAX_OAUTH_PROVIDERS_CACHE) {
    const oldestKey = OAUTH_PROVIDERS_BY_BASE.keys().next().value;
    if (oldestKey !== undefined) {
      OAUTH_PROVIDERS_BY_BASE.delete(oldestKey);
    }
  }
  const provider = new OAuthProvider<Env>({
    apiRoute: '/mcp',
    apiHandler: {
      fetch(req, env, ctx) {
        return handleOAuthMcpApi(
          req,
          env as Env & { __storeOverride?: RtiStore },
          ctx as OAuthResourceContext<OAuthTokenProps>
        );
      }
    },
    defaultHandler: {
      fetch(req, env, ctx) {
        return workerApp.fetch(req, env as Env & { __storeOverride?: RtiStore }, ctx);
      }
    },
    authorizeEndpoint: '/oauth/authorize',
    tokenEndpoint: '/oauth/token',
    clientRegistrationEndpoint: '/oauth/register',
    scopesSupported: ['mcp:tools', 'mcp:resources'],
    requiredScopes: ['mcp:tools', 'mcp:resources'],
    accessTokenTTL: 3600,
    refreshTokenTTL: 14 * 24 * 3600,
    clientRegistrationTTL: 30 * 24 * 3600,
    resourceMetadata: {
      resource: `${baseUrl}/mcp`,
      authorization_servers: [baseUrl],
      bearer_methods_supported: ['header'],
      resource_name: 'RTI Cloud MCP Server'
    }
  });
  OAUTH_PROVIDERS_BY_BASE.set(baseUrl, provider);
  return provider;
}

async function shouldBypassOAuthProviderForMcp(req: Request, env: Env): Promise<boolean> {
  const authHeader = (req.headers.get('authorization') || '').trim();
  const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : '';
  if (env.RTI_ALLOW_TEST_AUTH === 'true') {
    return !bearer || bearer.startsWith('test-token');
  }
  if (!bearer) return false;
  if (env.RTI_API_KEY && env.RTI_API_KEY.trim().length > 0 && (await timingSafeEqualStr(bearer, env.RTI_API_KEY.trim()))) {
    return true;
  }
  // Strict 3-segment base64url compact JWS -> Firebase RS256 ID token
  if (COMPACT_JWS_REGEX.test(bearer)) return true;
  return false;
}

function rewriteRequestPath(req: Request, newPathname: string): Request {
  const u = new URL(req.url);
  if (u.pathname === newPathname) return req;
  u.pathname = newPathname;
  return new Request(u.toString(), req);
}

export async function handleRequest(
  req: Request,
  env: Env,
  storeOverride?: RtiStore,
  ctx?: ExecutionContext
): Promise<Response> {
  const effectiveEnv: Env & { __storeOverride?: RtiStore } = storeOverride
    ? { ...env, __storeOverride: storeOverride }
    : { ...env };
  const execCtx = ctx || noopExecutionContext();
  if (!effectiveEnv.OAUTH_KV) {
    return workerApp.fetch(req, effectiveEnv, execCtx);
  }

  const url = new URL(req.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  const baseUrl = getBaseUrl(req, effectiveEnv);
  const allowTestAuth = effectiveEnv.RTI_ALLOW_TEST_AUTH === 'true';
  const store = storeOverride || resolveStore(effectiveEnv);

  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeadersForRequest(req, path, baseUrl, allowTestAuth) });
  }

  // Enforce POST on exact /mcp before OAuthProvider so GET /mcp returns 405 consistently.
  if (path === '/mcp' && req.method !== 'POST') {
    return jsonResponse({ error: 'Method not allowed' }, 405, { Allow: 'POST, OPTIONS' });
  }

  // Normalize trailing slashes on /oauth/* and /.well-known/* so OAuthProvider always handles them.
  let effectiveReq =
    path !== url.pathname && (path.startsWith('/oauth/') || path.startsWith('/.well-known/'))
      ? rewriteRequestPath(req, path)
      : req;

  // Protect OAUTH_KV against unauthenticated write spam and oversized payloads on DCR/token/revocation routes.
  if (req.method === 'POST' && path === '/oauth/register') {
    const rlErr = await enforceUnauthIpLimit(effectiveReq, effectiveEnv, store, 'oauth_reg', 20);
    if (rlErr) return rlErr;
    const read = await readLimitedBody(effectiveReq, MAX_OAUTH_DCR_BODY_BYTES);
    if (!read.ok) return read.response;
    effectiveReq = new Request(effectiveReq.url, {
      method: effectiveReq.method,
      headers: effectiveReq.headers,
      body: read.text
    });
  } else if (req.method === 'POST' && path === '/oauth/token') {
    const rlErr = await enforceUnauthIpLimit(effectiveReq, effectiveEnv, store, 'oauth_tok', 120);
    if (rlErr) return rlErr;
  } else if (path === '/oauth/revoke') {
    if (req.method !== 'POST') {
      return jsonResponse({ error: 'Method not allowed' }, 405, { Allow: 'POST, OPTIONS' });
    }
    const rlErr = await enforceUnauthIpLimit(effectiveReq, effectiveEnv, store, 'oauth_rev', 60);
    if (rlErr) return rlErr;
    const read = await readLimitedBody(effectiveReq, MAX_OAUTH_DCR_BODY_BYTES);
    if (!read.ok) return read.response;
    const contentType = (effectiveReq.headers.get('content-type') || '').toLowerCase();
    let formBody = read.text;
    if (contentType.includes('application/json')) {
      try {
        const obj = JSON.parse(read.text) as Record<string, unknown>;
        const params = new URLSearchParams();
        for (const [k, v] of Object.entries(obj)) {
          if (typeof v === 'string') params.set(k, v);
        }
        formBody = params.toString();
      } catch {
        formBody = '';
      }
    }
    const fwdHeaders = new Headers(effectiveReq.headers);
    fwdHeaders.set('Content-Type', 'application/x-www-form-urlencoded');
    const fwdUrl = new URL(effectiveReq.url);
    fwdUrl.pathname = '/oauth/token';
    const revRes = await getOAuthProvider(baseUrl).fetch(
      new Request(fwdUrl.toString(), { method: 'POST', headers: fwdHeaders, body: formBody }),
      effectiveEnv,
      execCtx
    );
    return withCorsHeaders(revRes, effectiveReq, path, baseUrl, allowTestAuth);
  }

  // Allow runners, API keys, and explicit test-auth callers to bypass OAuthProvider on /mcp.
  if (path === '/mcp' && (await shouldBypassOAuthProviderForMcp(effectiveReq, effectiveEnv))) {
    return workerApp.fetch(effectiveReq, effectiveEnv, execCtx);
  }

  // Preserve root protected-resource metadata alias for older MCP clients (OAuthProvider serves /.well-known/oauth-protected-resource/mcp per RFC 9728).
  if (path === '/.well-known/oauth-protected-resource') {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      return jsonResponse({ error: 'Method not allowed' }, 405, { Allow: 'GET, HEAD, OPTIONS' });
    }
    const prRes = handleProtectedResourceMetadata(baseUrl);
    if (req.method === 'HEAD') {
      return new Response(null, { status: prRes.status, headers: prRes.headers });
    }
    return prRes;
  }

  // Serve OIDC discovery alias using OAuthProvider's authorization-server metadata (so revocation_endpoint matches /oauth/token).
  if (path === '/.well-known/openid-configuration') {
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      return jsonResponse({ error: 'Method not allowed' }, 405, { Allow: 'GET, HEAD, OPTIONS' });
    }
    effectiveReq = rewriteRequestPath(effectiveReq, '/.well-known/oauth-authorization-server');
  }

  const res = await getOAuthProvider(baseUrl).fetch(effectiveReq, effectiveEnv, execCtx);
  if (res.status === 101) return res;
  if (path === '/oauth/authorize') return res;
  if (res.headers.has('X-Frame-Options') && req.method === 'GET' && (path === '/' || path === '/index.html' || path.startsWith('/assets/'))) {
    return res;
  }
  return withCorsHeaders(res, effectiveReq, path, baseUrl, allowTestAuth);
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    return handleRequest(request, env, undefined, ctx);
  }
};
