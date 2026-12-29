import {
  clearFirebaseJwksCacheForTest,
  safeDecodeSegment,
  setJwksForceRefreshCooldownForTest,
  sha256Base64Url,
  sha256Hex,
  timingSafeEqualStr,
  verifyFirebaseIdToken
} from '@rti/core';
import { validateSafetensorsPolicy } from '@rti/protocol';
import { type Context, Hono } from 'hono';
import {
  AUTH_HTML_SECURITY_HEADERS,
  decryptWithCode,
  encryptWithCode,
  isValidPkceS256Challenge,
  randomToken,
  readLimitedBody
} from './auth_utils.ts';
import { RunnerHubDO } from './hub.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import { CURRENT_TERMS_VERSION, TERMS_TEXT, TERMS_TITLE } from './terms.ts';
import type { Env, RtiStore, WorkerAuthContext } from './types.ts';

export { RunnerHubDO, setJwksForceRefreshCooldownForTest };

export function clearWorkerJwksCacheForTest(): void {
  clearFirebaseJwksCacheForTest();
}

const DEFAULT_DAILY_RATE_LIMIT = 1000;
const IDLE_POLL_RETRY_AFTER_MS = 60_000;
const DEFAULT_PUBLIC_BASE_URL = 'https://mcp.rti.ai';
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

function isLoopbackOrigin(parsed: URL): boolean {
  return (
    parsed.protocol === 'http:' &&
    (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]')
  );
}

function normalizeCanonicalOrigin(raw: string): string | null {
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol === 'https:' && parsed.hostname) return parsed.origin.toLowerCase();
    if (isLoopbackOrigin(parsed)) return parsed.origin.toLowerCase();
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
  return path.startsWith('/auth/') || path === '/api/terms/status' || path === '/api/terms/accept';
}

function corsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept, x-rti-tenant-id',
    'Access-Control-Expose-Headers': 'Retry-After',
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
    return jsonResponse({ error: 'Too many requests; please try again later.' }, 429, { 'Retry-After': '3600' });
  }
  return null;
}

function resolveDailyLimit(env: Env): number {
  const parsed = Number(env.RTI_DAILY_RATE_LIMIT);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : DEFAULT_DAILY_RATE_LIMIT;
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

async function listConnectedRunnerIds(env: Env, tenantId: string): Promise<string[]> {
  if (!env.RUNNER_HUB) return [];
  try {
    const id = env.RUNNER_HUB.idFromName(tenantId);
    const stub = env.RUNNER_HUB.get(id);
    const res = await stub.fetch('https://hub.internal/connected', { method: 'GET' });
    if (!res.ok) return [];
    const json = (await res.json().catch(() => ({}))) as { connected_runner_ids?: string[] };
    return Array.isArray(json.connected_runner_ids) ? json.connected_runner_ids : [];
  } catch {
    return [];
  }
}

async function resolveAuth(
  req: Request,
  env: Env,
  baseUrl: string
): Promise<{ auth: WorkerAuthContext; bearer: string } | Response> {
  const requestedTenant = (req.headers.get('x-rti-tenant-id') || 'default-tenant').trim() || 'default-tenant';
  const authHeader = (req.headers.get('authorization') || '').trim();
  const url = new URL(req.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : '';
  const allowTestAuth = env.RTI_ALLOW_TEST_AUTH === 'true';

  if (env.RTI_API_KEY && env.RTI_API_KEY.trim().length > 0 && bearer) {
    if (await timingSafeEqualStr(bearer, env.RTI_API_KEY.trim())) {
      return {
        auth: { uid: 'api-key-user', tenantId: requestedTenant, isTestAuth: false, authMethod: 'api_key' },
        bearer
      };
    }
  }

  if (allowTestAuth) {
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
      allowTestAuth,
      { error: 'Unauthorized: Authorization Bearer token required' },
      401
    );
  }

  const fbProject = (env.RTI_FIREBASE_PROJECT_ID || '').trim();
  if (fbProject) {
    const verified = await verifyFirebaseIdToken(bearer, fbProject);
    if (verified) {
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
    allowTestAuth,
    { error: 'Unauthorized: invalid or expired bearer token' },
    401
  );
}

function resolveStore(env: Env): RtiStore {
  return env.RTI_DB ? new D1RtiStore(env.RTI_DB) : FALLBACK_STORE;
}

function withCorsHeaders(res: Response, req: Request, path: string, baseUrl: string, allowTestAuth: boolean): Response {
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
      : await resolveAuth(c.req.raw, c.env, c.get('baseUrl'));
    if (authRes instanceof Response) return authRes;
    c.set('auth', authRes.auth);
    c.set('bearer', authRes.bearer);

    if (authRes.auth.authMethod === 'firebase') {
      const termsRec = await c.get('store').getTermsAcceptance(authRes.auth.uid, CURRENT_TERMS_VERSION);
      if (!termsRec) {
        return jsonForReq(
          c.req.raw,
          c.get('path'),
          c.get('baseUrl'),
          c.env.RTI_ALLOW_TEST_AUTH === 'true',
          {
            error:
              'You must accept the RTI Terms of Service and Zero-Liability Agreement before using RTI.',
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
      service: 'rti-auth-signaling-worker',
      mode: 'auth-signaling-only',
      storage: env.RTI_DB ? 'd1' : 'memory',
      signaling: env.RUNNER_HUB ? 'webrtc-do-hibernation' : 'unconfigured',
      auth: env.RTI_FIREBASE_PROJECT_ID ? 'firebase' : 'bearer',
      daily_rate_limit: resolveDailyLimit(env),
      terms_version: CURRENT_TERMS_VERSION,
      endpoints: {
        auth_config: `${baseUrl}/api/auth-config`,
        runners: `${baseUrl}/runners`,
        signal_ws: `${baseUrl}/signal/ws`,
        health: `${baseUrl}/healthz`
      }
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

  // Static website assets (only when ASSETS binding is attached)
  const handleStaticAsset = async (c: Context<WorkerHonoEnv>) => {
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
    return jsonResponse({ error: `Not found: ${c.req.method} ${c.get('path')}` }, 404);
  };
  app.get('/index.html', handleStaticAsset);
  app.get('/assets/*', handleStaticAsset);

  // Authenticated routes accessible BEFORE Terms acceptance
  app.get('/api/terms/status', async (c) => {
    const authRes = await resolveAuth(c.req.raw, c.env, c.get('baseUrl'));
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
    const authRes = await resolveAuth(req, c.env, baseUrl);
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
    const authRes = await resolveAuth(c.req.raw, c.env, c.get('baseUrl'));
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

  // Runner discovery & registration (strictly .safetensors inventory validated)
  app.get('/runners', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    const [runners, connectedIds] = await Promise.all([
      c.get('store').listRunners(auth.tenantId),
      listConnectedRunnerIds(c.env, auth.tenantId)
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
    const connectedIds = await listConnectedRunnerIds(c.env, auth.tenantId);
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

  // Backward-compatible empty inbox response (zero D1 reads/writes)
  app.get('/runners/:id/inbox', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    return jsonResponse(
      { jobs: [], messages: [], job: null, retry_after_ms: IDLE_POLL_RETRY_AFTER_MS },
      200,
      { 'Retry-After': String(Math.ceil(IDLE_POLL_RETRY_AFTER_MS / 1000)) }
    );
  });

  // Ephemeral WebRTC signaling WebSockets (server-assigned peer identity)
  app.get('/runners/:id/ws', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (!c.env.RUNNER_HUB) {
      return jsonResponse({ error: 'WebRTC signaling hub not configured' }, 503);
    }
    const runnerId = safeDecodeSegment(c.req.param('id'));
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const id = c.env.RUNNER_HUB.idFromName(auth.tenantId);
    const stub = c.env.RUNNER_HUB.get(id);
    const wsUrl = new URL(c.req.raw.url);
    wsUrl.pathname = '/ws';
    wsUrl.search = '';
    wsUrl.searchParams.set('peer_id', runnerId);
    wsUrl.searchParams.set('role', 'runner');
    return stub.fetch(new Request(wsUrl.toString(), c.req.raw));
  });

  app.get('/signal/ws', async (c) => {
    const auth = await requireTermsAuth(c);
    if (auth instanceof Response) return auth;
    if (!c.env.RUNNER_HUB) {
      return jsonResponse({ error: 'WebRTC signaling hub not configured' }, 503);
    }
    const id = c.env.RUNNER_HUB.idFromName(auth.tenantId);
    const stub = c.env.RUNNER_HUB.get(id);
    const wsUrl = new URL(c.req.raw.url);
    wsUrl.pathname = '/ws';
    wsUrl.search = '';
    wsUrl.searchParams.set('peer_id', auth.uid);
    wsUrl.searchParams.set('role', 'client');
    return stub.fetch(new Request(wsUrl.toString(), c.req.raw));
  });

  // Clean 404 for removed MCP/OAuth/job/take routes
  app.all('*', (c) => jsonResponse({ error: `Not found: ${c.req.method} ${c.get('path')}` }, 404));

  return app;
}

const workerApp = createWorkerApp();

function noopExecutionContext(): ExecutionContext {
  return {
    waitUntil(_promise: Promise<unknown>) {},
    passThroughOnException() {},
    props: {}
  } as unknown as ExecutionContext;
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
  return workerApp.fetch(req, effectiveEnv, ctx || noopExecutionContext());
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    return handleRequest(request, env, undefined, ctx);
  }
};
