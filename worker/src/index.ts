import {
  clearFirebaseJwksCacheForTest,
  contentTypeForAsset,
  getRequestBaseUrl,
  JOB_QUEUE_TOOLS,
  parseByteRange,
  registerCoreControlPlaneRoutes,
  safeDecodeSegment,
  setJwksForceRefreshCooldownForTest,
  sha256Base64Url,
  sha256Hex,
  timingSafeEqualStr,
  verifyFirebaseIdToken
} from '@rti/core';
import { validateAssetFilename } from '@rti/protocol';
import { type Context, Hono } from 'hono';
import { RunnerHubDO } from './hub.ts';
import { handleMcpJsonRpc } from './mcp.ts';
import {
  AUTH_HTML_SECURITY_HEADERS,
  decryptWithCode,
  encryptWithCode,
  handleAuthServerMetadata,
  handleOAuthApprove,
  handleOAuthAuthorizeGet,
  handleOAuthRegister,
  handleOAuthRevoke,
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
const IDLE_POLL_RETRY_AFTER_MS = 15_000;
const FALLBACK_STORE = new MemoryRtiStore();
const ALLOWED_STATIC_HOSTS = new Set(['https://rti.ai', 'https://www.rti.ai', 'https://mcp.rti.ai']);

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

function isAllowedBrowserOrigin(origin: string, baseUrl: string): boolean {
  if (!origin) return false;
  const norm = origin.replace(/\/+$/, '');
  if (ALLOWED_STATIC_HOSTS.has(norm) || norm === baseUrl.replace(/\/+$/, '')) return true;
  try {
    const parsed = new URL(norm);
    return (
      parsed.protocol === 'http:' &&
      (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]')
    );
  } catch {
    return false;
  }
}

function isSensitiveAuthRoute(path: string): boolean {
  return (
    path === '/oauth/approve' ||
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
    'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, ETag, WWW-Authenticate',
    ...extra
  };
}

function corsHeadersForRequest(
  req: Request,
  path: string,
  baseUrl: string,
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
    if (isAllowedBrowserOrigin(origin, baseUrl)) {
      hdrs['Access-Control-Allow-Origin'] = origin;
    }
    return hdrs;
  }
  return corsHeaders(extra);
}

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
  data: unknown,
  status = 200,
  extraHeaders: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: corsHeadersForRequest(req, path, baseUrl, {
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

function resolveDailyLimit(env: Env): number {
  const parsed = Number(env.RTI_DAILY_RATE_LIMIT);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : DEFAULT_DAILY_RATE_LIMIT;
}

function utcDayKey(): string {
  return new Date().toISOString().slice(0, 10);
}

async function notifyRunnerHub(
  env: Env,
  tenantId: string,
  runnerId: string | null,
  takeId?: string
): Promise<void> {
  if (!env.RUNNER_HUB) return;
  try {
    const id = env.RUNNER_HUB.idFromName(tenantId);
    const stub = env.RUNNER_HUB.get(id);
    await stub.fetch('https://hub.internal/notify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runner_id: runnerId, event: 'job_available', take_id: takeId || null })
    });
  } catch {
    // Non-fatal: runner can still fall back to inbox polling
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
      { error: 'Unauthorized: Authorization Bearer token required' },
      401,
      buildWwwAuthHeaders(false)
    );
  }

  if (bearer.startsWith('rti_at_')) {
    const tokenRec = await store.getActiveOAuthToken(await sha256Hex(bearer), 'access');
    if (tokenRec) {
      return {
        auth: { uid: tokenRec.uid, tenantId: tokenRec.tenant_id, isTestAuth: false, authMethod: 'oauth' },
        bearer
      };
    }
    return jsonForReq(
      req,
      path,
      baseUrl,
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
    { error: 'Unauthorized: invalid or expired bearer token' },
    401,
    buildWwwAuthHeaders(true)
  );
}

function getBaseUrl(req: Request, env: Env): string {
  return getRequestBaseUrl(req, env.RTI_PUBLIC_BASE_URL);
}

function resolveStore(env: Env): RtiStore {
  return env.RTI_DB ? new D1RtiStore(env.RTI_DB) : FALLBACK_STORE;
}

function withCorsHeaders(res: Response, req: Request, path: string, baseUrl: string): Response {
  if (path === '/oauth/authorize') return res;
  const headers = new Headers(res.headers);
  if (isSensitiveAuthRoute(path)) {
    const origin = (req.headers.get('origin') || '').trim();
    headers.set('Vary', 'Origin');
    if (isAllowedBrowserOrigin(origin, baseUrl)) {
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
      return new Response(null, { status: 204, headers: corsHeadersForRequest(req, path, baseUrl) });
    }

    await next();

    // Do not mutate WebSocket 101 upgrade responses or static asset HTML headers.
    if (c.res.status === 101) return;
    if (c.res.headers.has('X-Frame-Options') && c.req.method === 'GET' && (path === '/' || path === '/index.html' || path.startsWith('/assets/'))) {
      return;
    }
    c.res = withCorsHeaders(c.res, req, path, baseUrl);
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
      daily_rate_limit: resolveDailyLimit(env),
      auth: env.RTI_FIREBASE_PROJECT_ID ? 'firebase' : 'bearer',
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

  // OAuth 2.1 Discovery & Endpoints
  app.get('/.well-known/oauth-protected-resource', (c) => handleProtectedResourceMetadata(c.get('baseUrl')));
  app.get('/.well-known/oauth-protected-resource/mcp', (c) => handleProtectedResourceMetadata(c.get('baseUrl')));
  app.get('/.well-known/oauth-authorization-server', (c) => handleAuthServerMetadata(c.get('baseUrl')));
  app.get('/.well-known/openid-configuration', (c) => handleAuthServerMetadata(c.get('baseUrl')));

  app.post('/oauth/register', async (c) => {
    const rlErr = await enforceUnauthIpLimit(c.req.raw, c.env, c.get('store'), 'oauth_reg', 20);
    if (rlErr) return rlErr;
    return handleOAuthRegister(c.req.raw, c.get('store'));
  });
  app.get('/oauth/authorize', (c) => handleOAuthAuthorizeGet(new URL(c.req.raw.url), c.get('store'), c.get('baseUrl')));
  app.post('/oauth/token', async (c) => {
    const rlErr = await enforceUnauthIpLimit(c.req.raw, c.env, c.get('store'), 'oauth_tok', 120);
    if (rlErr) return rlErr;
    return handleOAuthToken(c.req.raw, c.get('store'));
  });
  app.post('/oauth/revoke', async (c) => {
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

    const rlErr = await enforceUnauthIpLimit(req, c.env, store, 'runner_ex', 60);
    if (rlErr) return rlErr;

    const bodyRes = await readJsonBody(req, 16 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;

    const code = typeof body.code === 'string' ? body.code.trim() : '';
    const codeVerifier = typeof body.code_verifier === 'string' ? body.code_verifier.trim() : '';
    const state = typeof body.state === 'string' ? body.state.trim() : '';
    if (!code || !codeVerifier || !state) {
      return jsonForReq(req, path, baseUrl, { error: 'code, code_verifier, and state are required' }, 400);
    }

    const rec = await store.consumeRunnerAuthCode(await sha256Hex(code));
    if (!rec) {
      return jsonForReq(
        req,
        path,
        baseUrl,
        { error: 'Invalid, expired, or already used runner authorization code' },
        401
      );
    }
    if (!rec.state || !(await timingSafeEqualStr(rec.state, state))) {
      return jsonForReq(req, path, baseUrl, { error: 'OAuth/runner state mismatch' }, 401);
    }
    const computedChallenge = await sha256Base64Url(codeVerifier);
    if (!(await timingSafeEqualStr(computedChallenge, rec.code_challenge))) {
      return jsonForReq(req, path, baseUrl, { error: 'PKCE code_verifier verification failed' }, 401);
    }

    const termsRec = await store.getTermsAcceptance(rec.uid, CURRENT_TERMS_VERSION);
    if (!termsRec) {
      return jsonForReq(
        req,
        path,
        baseUrl,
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
      return jsonForReq(req, path, baseUrl, { error: 'Failed to decrypt runner authorization payload' }, 500);
    }

    return jsonForReq(
      req,
      path,
      baseUrl,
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
    return jsonForReq(c.req.raw, c.get('path'), c.get('baseUrl'), {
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
    const authRes = await resolveAuth(req, c.env, store, baseUrl);
    if (authRes instanceof Response) return authRes;
    const { auth } = authRes;

    if (auth.authMethod !== 'firebase') {
      return jsonForReq(
        req,
        path,
        baseUrl,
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

    return jsonForReq(req, path, baseUrl, {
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
    return jsonForReq(c.req.raw, c.get('path'), c.get('baseUrl'), {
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
    const authRes = await resolveAuth(req, c.env, store, baseUrl);
    if (authRes instanceof Response) return authRes;
    return handleOAuthApprove(req, store, authRes.auth, baseUrl, corsHeadersForRequest(req, path, baseUrl));
  });

  app.post('/auth/runner-code', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const req = c.req.raw;
    const path = c.get('path');
    const baseUrl = c.get('baseUrl');

    if (auth.authMethod !== 'firebase') {
      return jsonForReq(
        req,
        path,
        baseUrl,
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
    return jsonForReq(req, path, baseUrl, { code }, 200, { 'Cache-Control': 'no-store' });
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

    const rpcRes = await handleMcpJsonRpc(store, auth, c.get('baseUrl'), body);

    if (body.method === 'tools/call') {
      const params = (body.params as Record<string, unknown> | undefined) || {};
      const toolName = String(params.name || '');
      if (JOB_QUEUE_TOOLS.has(toolName)) {
        const args = (params.arguments as Record<string, unknown> | undefined) || {};
        const targetRunner = typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
        await notifyRunnerHub(c.env, auth.tenantId, targetRunner);
      }
    }

    return jsonResponse(rpcRes, 200, rateHeaders);
  });

  // Shared core REST routes (/runners*, /takes, /takes/:id, /profiles, /profiles/:id)
  registerCoreControlPlaneRoutes(app, {
    authenticate: requireTermsAuth,
    getStore: (c) => c.get('store'),
    requireRunnerExistsOnAck: false,
    defaultRunnerName: 'gpu-runner'
  });

  // Worker-specific Runner Hub WebSocket & Inbox
  app.get('/runners/:id/ws', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (!c.env.RUNNER_HUB) {
      return jsonResponse({ error: 'WebSocket hub not configured; fall back to /inbox polling' }, 503);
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

  app.get('/runners/:id/inbox', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const store = c.get('store');
    const shouldClaim = c.req.query('claim') === 'true';
    if (shouldClaim) {
      const job = await store.pollJobForRunner(auth.tenantId, runnerId);
      if (!job) {
        return jsonResponse(
          { jobs: [], messages: [], job: null, retry_after_ms: IDLE_POLL_RETRY_AFTER_MS },
          200,
          { 'Retry-After': String(Math.ceil(IDLE_POLL_RETRY_AFTER_MS / 1000)) }
        );
      }
      return jsonResponse({ jobs: [job], messages: [], job, retry_after_ms: 0 });
    }

    const inbox = await store.fetchRunnerInbox(auth.tenantId, runnerId);
    const firstJob = inbox.jobs[0] ?? null;
    if (inbox.jobs.length === 0 && inbox.messages.length === 0) {
      return jsonResponse(
        { jobs: [], messages: [], job: null, retry_after_ms: IDLE_POLL_RETRY_AFTER_MS },
        200,
        { 'Retry-After': String(Math.ceil(IDLE_POLL_RETRY_AFTER_MS / 1000)) }
      );
    }
    return jsonResponse({ ...inbox, job: firstJob, retry_after_ms: 0 });
  });

  // Worker job progress/completion routes
  app.post('/jobs/:id/progress', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const jobId = safeDecodeSegment(c.req.param('id'));
    if (!jobId) return jsonResponse({ error: 'Invalid job ID encoding' }, 400);
    const bodyRes = await readJsonBody(c.req.raw, 32 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    const ok = await c.get('store').updateJobProgress(
      jobId,
      auth.tenantId,
      Number(body.progress || 0),
      typeof body.stage === 'string' ? body.stage : undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  });

  app.post('/jobs/:id/complete', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const jobId = safeDecodeSegment(c.req.param('id'));
    if (!jobId) return jsonResponse({ error: 'Invalid job ID encoding' }, 400);
    const bodyRes = await readJsonBody(c.req.raw, 32 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    const status = body.status === 'failed' ? 'failed' : 'completed';
    const ok = await c.get('store').completeJob(
      jobId,
      auth.tenantId,
      status,
      typeof body.asset === 'string' ? body.asset : undefined,
      typeof body.error_message === 'string' ? body.error_message : undefined,
      typeof body.elapsed_seconds === 'number' ? body.elapsed_seconds : undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  });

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

export async function handleRequest(req: Request, env: Env, storeOverride?: RtiStore): Promise<Response> {
  return workerApp.fetch(req, storeOverride ? { ...env, __storeOverride: storeOverride } : env);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  }
};
