import { validateAssetFilename, validateSafetensorsPolicy } from '@rti/protocol';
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
  readLimitedBody,
  sha256Base64Url,
  sha256Hex,
  timingSafeEqualStr
} from './oauth.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import { CURRENT_TERMS_VERSION, TERMS_TEXT, TERMS_TITLE } from './terms.ts';
import type { Env, RtiStore, WorkerAuthContext } from './types.ts';

export { RunnerHubDO };

const DEFAULT_DAILY_RATE_LIMIT = 1000;
const IDLE_POLL_RETRY_AFTER_MS = 15_000;
const JOB_QUEUE_TOOLS = new Set([
  'rti_generate_take',
  'rti_generate_music',
  'rti_upscale_take',
  'rti_generate_image',
  'rti_edit_image'
]);

const FALLBACK_STORE = new MemoryRtiStore();

const ALLOWED_STATIC_HOSTS = new Set(['https://rti.ai', 'https://www.rti.ai', 'https://mcp.rti.ai']);

const CONTENT_TYPE_BY_EXT: Record<string, string> = {
  '.mp4': 'video/mp4',
  '.wav': 'audio/wav',
  '.mp3': 'audio/mpeg',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.json': 'application/json; charset=utf-8'
};

function contentTypeForAsset(filename: string): string {
  const dot = filename.lastIndexOf('.');
  if (dot < 0) return 'application/octet-stream';
  return CONTENT_TYPE_BY_EXT[filename.slice(dot).toLowerCase()] || 'application/octet-stream';
}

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
    headers: corsHeadersForRequest(req, path, baseUrl, { 'Content-Type': 'application/json; charset=utf-8', ...extraHeaders })
  });
}

function safeDecodeSegment(raw: string): string | null {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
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

const FIREBASE_JWKS_URL =
  'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';
type JwkEntry = JsonWebKey & { kid?: string; kty?: string; use?: string; alg?: string };
let cachedJwks: { keys: JwkEntry[]; expiresAt: number } | null = null;
let inFlightJwksFetch: Promise<JwkEntry[]> | null = null;
let lastJwksForceRefreshMs = 0;
let jwksForceRefreshCooldownMs = 60_000;

export function clearWorkerJwksCacheForTest(): void {
  cachedJwks = null;
  inFlightJwksFetch = null;
  lastJwksForceRefreshMs = 0;
}

export function setJwksForceRefreshCooldownForTest(ms: number): void {
  jwksForceRefreshCooldownMs = Math.max(0, ms);
}

function base64UrlToBytes(input: string): Uint8Array {
  const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function parseMaxAgeMs(cacheControl: string | null): number {
  if (!cacheControl) return 3_600_000;
  const match = cacheControl.match(/max-age=(\d+)/i);
  if (!match) return 3_600_000;
  const secs = Number(match[1]);
  if (!Number.isFinite(secs)) return 3_600_000;
  return Math.min(3_600_000, Math.max(60_000, secs * 1000));
}

async function getFirebaseJwks(forceRefresh = false): Promise<JwkEntry[]> {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && cachedJwks.expiresAt > now) {
    return cachedJwks.keys;
  }
  if (forceRefresh && cachedJwks && now - lastJwksForceRefreshMs < jwksForceRefreshCooldownMs) {
    return cachedJwks.keys;
  }
  if (inFlightJwksFetch) {
    return inFlightJwksFetch;
  }
  if (forceRefresh) {
    lastJwksForceRefreshMs = now;
  }

  inFlightJwksFetch = (async () => {
    const res = await fetch(FIREBASE_JWKS_URL);
    if (!res.ok) throw new Error(`Failed to fetch Firebase JWKS (${res.status})`);
    const ttlMs = parseMaxAgeMs(res.headers.get('cache-control'));
    const data = (await res.json()) as { keys?: JwkEntry[] };
    const keys = (Array.isArray(data.keys) ? data.keys : []).filter(
      (k) =>
        typeof k.kid === 'string' &&
        k.kid.length > 0 &&
        k.kty === 'RSA' &&
        (!k.use || k.use === 'sig') &&
        (!k.alg || k.alg === 'RS256')
    );
    cachedJwks = { keys, expiresAt: Date.now() + ttlMs };
    return keys;
  })();

  try {
    return await inFlightJwksFetch;
  } finally {
    inFlightJwksFetch = null;
  }
}

async function verifyFirebaseIdToken(
  token: string,
  projectId: string
): Promise<{ uid: string; email?: string } | null> {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  try {
    const header = JSON.parse(new TextDecoder().decode(base64UrlToBytes(parts[0]))) as {
      alg?: unknown;
      kid?: unknown;
    };
    const payload = JSON.parse(new TextDecoder().decode(base64UrlToBytes(parts[1]))) as {
      aud?: unknown;
      iss?: unknown;
      sub?: unknown;
      email?: unknown;
      exp?: unknown;
      iat?: unknown;
      auth_time?: unknown;
    };
    if (
      header.alg !== 'RS256' ||
      typeof header.kid !== 'string' ||
      header.kid.length === 0 ||
      header.kid.length > 128
    ) {
      return null;
    }
    const nowSec = Math.floor(Date.now() / 1000);
    if (payload.aud !== projectId) return null;
    if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
    if (!payload.sub || typeof payload.sub !== 'string' || payload.sub.length > 128) return null;
    if (typeof payload.exp !== 'number' || payload.exp <= nowSec) return null;
    if (typeof payload.iat !== 'number' || payload.iat < 0 || payload.iat > nowSec + 300 || payload.iat >= payload.exp) {
      return null;
    }
    if (payload.auth_time !== undefined && (typeof payload.auth_time !== 'number' || payload.auth_time > nowSec + 300)) {
      return null;
    }

    let keys = await getFirebaseJwks(false);
    let jwk = keys.find((k) => k.kid === header.kid);
    if (!jwk) {
      keys = await getFirebaseJwks(true);
      jwk = keys.find((k) => k.kid === header.kid);
    }
    if (!jwk) return null;

    const key = await crypto.subtle.importKey(
      'jwk',
      jwk,
      { name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256' },
      false,
      ['verify']
    );
    const sig = base64UrlToBytes(parts[2]);
    const signingInput = new TextEncoder().encode(`${parts[0]}.${parts[1]}`);
    const valid = await crypto.subtle.verify(
      'RSASSA-PKCS1-v1_5',
      key,
      sig as unknown as BufferSource,
      signingInput as unknown as BufferSource
    );
    if (!valid) return null;
    const email = typeof payload.email === 'string' && payload.email.trim() ? payload.email.trim() : undefined;
    return { uid: payload.sub, email };
  } catch {
    return null;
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

function getStore(env: Env): RtiStore {
  return env.RTI_DB ? new D1RtiStore(env.RTI_DB) : FALLBACK_STORE;
}

function getBaseUrl(req: Request, env: Env): string {
  if (env.RTI_PUBLIC_BASE_URL && env.RTI_PUBLIC_BASE_URL.trim()) {
    return env.RTI_PUBLIC_BASE_URL.trim().replace(/\/+$/, '');
  }
  const url = new URL(req.url);
  return `${url.protocol}//${url.host}`;
}

function parseByteRange(
  rangeHeader: string,
  size: number
): { kind: 'valid'; offset: number; length: number; end: number } | { kind: 'invalid' } {
  if (!rangeHeader.startsWith('bytes=')) return { kind: 'invalid' };
  const spec = rangeHeader.slice('bytes='.length).trim();
  if (!spec || spec.includes(',')) return { kind: 'invalid' };
  const dashIdx = spec.indexOf('-');
  if (dashIdx < 0) return { kind: 'invalid' };
  const startRaw = spec.slice(0, dashIdx).trim();
  const endRaw = spec.slice(dashIdx + 1).trim();

  let start: number;
  let end: number;
  if (startRaw === '') {
    const suffixLen = Number.parseInt(endRaw, 10);
    if (!Number.isFinite(suffixLen) || suffixLen <= 0 || size <= 0) return { kind: 'invalid' };
    start = Math.max(0, size - suffixLen);
    end = size - 1;
  } else {
    start = Number.parseInt(startRaw, 10);
    end = endRaw === '' ? size - 1 : Number.parseInt(endRaw, 10);
  }

  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= size || start > end) {
    return { kind: 'invalid' };
  }
  end = Math.min(end, size - 1);
  return { kind: 'valid', offset: start, length: end - start + 1, end };
}

export async function handleRequest(req: Request, env: Env, storeOverride?: RtiStore): Promise<Response> {
  const url = new URL(req.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  const store = storeOverride || getStore(env);
  const baseUrl = getBaseUrl(req, env);

  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeadersForRequest(req, path, baseUrl) });
  }

  if (path === '/healthz' || (path === '/' && !env.ASSETS)) {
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
  }

  // OAuth 2.1 Discovery & Endpoints (RFC 9728, RFC 8414, RFC 7591, RFC 7009)
  if (
    (path === '/.well-known/oauth-protected-resource' || path === '/.well-known/oauth-protected-resource/mcp') &&
    req.method === 'GET'
  ) {
    return handleProtectedResourceMetadata(baseUrl);
  }
  if (
    (path === '/.well-known/oauth-authorization-server' || path === '/.well-known/openid-configuration') &&
    req.method === 'GET'
  ) {
    return handleAuthServerMetadata(baseUrl);
  }
  if (path === '/oauth/register' && req.method === 'POST') {
    const rlErr = await enforceUnauthIpLimit(req, env, store, 'oauth_reg', 20);
    if (rlErr) return rlErr;
    return handleOAuthRegister(req, store);
  }
  if (path === '/oauth/authorize' && req.method === 'GET') {
    return handleOAuthAuthorizeGet(url, store, baseUrl);
  }
  if (path === '/oauth/token' && req.method === 'POST') {
    const rlErr = await enforceUnauthIpLimit(req, env, store, 'oauth_tok', 120);
    if (rlErr) return rlErr;
    return handleOAuthToken(req, store);
  }
  if (path === '/oauth/revoke' && req.method === 'POST') {
    const rlErr = await enforceUnauthIpLimit(req, env, store, 'oauth_rev', 60);
    if (rlErr) return rlErr;
    return handleOAuthRevoke(req, store);
  }

  // Public Terms & Zero-Liability Agreement text
  if (path === '/api/terms' && req.method === 'GET') {
    return jsonResponse({
      version: CURRENT_TERMS_VERSION,
      title: TERMS_TITLE,
      text: TERMS_TEXT
    });
  }

  // Browser login redirect for `rti-runner login`
  if (path === '/login' && req.method === 'GET') {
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
  }

  // Unauthenticated PKCE runner code exchange (single-use atomic deletion + code-keyed AES-GCM decrypt)
  if (path === '/auth/runner-exchange' && req.method === 'POST') {
    const rlErr = await enforceUnauthIpLimit(req, env, store, 'runner_ex', 60);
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
  }

  // Serve rti.ai static homepage & website/assets/* when Cloudflare Workers Static Assets is bound
  if (req.method === 'GET' && env.ASSETS && (path === '/' || path === '/index.html' || path.startsWith('/assets/'))) {
    const assetRes = await env.ASSETS.fetch(req);
    if (assetRes.status !== 404) {
      const hdrs = new Headers(assetRes.headers);
      hdrs.set('X-Frame-Options', AUTH_HTML_SECURITY_HEADERS['X-Frame-Options']);
      hdrs.set('Referrer-Policy', AUTH_HTML_SECURITY_HEADERS['Referrer-Policy']);
      hdrs.set('X-Content-Type-Options', AUTH_HTML_SECURITY_HEADERS['X-Content-Type-Options']);
      hdrs.set('Strict-Transport-Security', AUTH_HTML_SECURITY_HEADERS['Strict-Transport-Security']);
      hdrs.set('Content-Security-Policy', AUTH_HTML_SECURITY_HEADERS['Content-Security-Policy']);
      return new Response(assetRes.body, { status: assetRes.status, headers: hdrs });
    }
  }

  // Public Firebase Web Auth config (served from Worker env vars; matches RTI Runner Firebase project)
  if (path === '/api/auth-config' && req.method === 'GET') {
    const projectId = (env.RTI_FIREBASE_PROJECT_ID || '').trim();
    const authDomain = (env.RTI_FIREBASE_AUTH_DOMAIN || (projectId ? `${projectId}.firebaseapp.com` : '')).trim();
    const apiKey = (env.RTI_FIREBASE_API_KEY || '').trim();
    const configured = Boolean(projectId && authDomain && apiKey);
    return jsonResponse({
      provider: 'firebase',
      configured,
      firebase: configured ? { projectId, authDomain, apiKey } : null
    });
  }

  const authOrErr = await resolveAuth(req, env, store, baseUrl);
  if (authOrErr instanceof Response) return authOrErr;
  const { auth, bearer } = authOrErr;

  // Authenticated routes accessible BEFORE Terms acceptance
  if (path === '/api/terms/status' && req.method === 'GET') {
    const rec = await store.getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
    return jsonForReq(req, path, baseUrl, {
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
  }

  if (path === '/api/terms/accept' && req.method === 'POST') {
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
    const nowSecVal = Math.floor(nowMs / 1000);
    const nowIso = new Date(nowMs).toISOString();
    const rawIp = (req.headers.get('cf-connecting-ip') || '').trim();
    const ipHash = rawIp ? await sha256Hex(rawIp) : null;
    const rawUa = (req.headers.get('user-agent') || '').trim();
    const userAgent = rawUa ? rawUa.slice(0, 256) : null;

    const saved = await store.recordTermsAcceptance({
      uid: auth.uid,
      terms_version: CURRENT_TERMS_VERSION,
      email: auth.email || null,
      accepted_at: nowSecVal,
      accepted_at_iso: nowIso,
      user_agent: userAgent,
      ip_hash: ipHash
    });

    return jsonForReq(req, path, baseUrl, {
      accepted: true,
      uid: saved.uid,
      terms_version: saved.terms_version,
      accepted_at: saved.accepted_at,
      accepted_at_iso: saved.accepted_at_iso
    });
  }

  if (path === '/auth/session' && req.method === 'GET') {
    const termsRec = await store.getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
    return jsonForReq(req, path, baseUrl, {
      uid: auth.uid,
      email: auth.email || null,
      memberships: [{ tenant_id: auth.tenantId, role: 'owner' }],
      terms_accepted: Boolean(termsRec) || auth.authMethod === 'api_key' || auth.authMethod === 'test',
      terms_version: CURRENT_TERMS_VERSION
    });
  }

  if (path === '/oauth/approve' && req.method === 'POST') {
    return handleOAuthApprove(req, store, auth, baseUrl, corsHeadersForRequest(req, path, baseUrl));
  }

  // Global Terms & Zero-Liability enforcement gate for Firebase & OAuth users
  if (auth.authMethod === 'firebase' || auth.authMethod === 'oauth') {
    const termsRec = await store.getTermsAcceptance(auth.uid, CURRENT_TERMS_VERSION);
    if (!termsRec) {
      return jsonForReq(
        req,
        path,
        baseUrl,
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

  if (path === '/auth/runner-code' && req.method === 'POST') {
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
      encryptWithCode(code, bearer),
      encryptWithCode(code, refreshToken)
    ]);
    await store.createRunnerAuthCode({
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
  }

  // Authenticated tenant-prefixed R2 asset GET/HEAD with RFC 7233 Byte-Range support
  if ((req.method === 'GET' || req.method === 'HEAD') && path.startsWith('/assets/')) {
    if (!env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }
    let safeName: string;
    try {
      safeName = validateAssetFilename(decodeURIComponent(path.slice('/assets/'.length)));
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    let r2Key = `${auth.tenantId}/${safeName}`;
    let headObj = await env.RTI_ASSETS.head(r2Key);
    if (!headObj && env.RTI_ALLOW_TEST_AUTH === 'true') {
      r2Key = safeName;
      headObj = await env.RTI_ASSETS.head(r2Key);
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
      if (parsedRange.kind === 'invalid') {
        headers.set('Content-Range', `bytes */${headObj.size}`);
        return new Response(null, { status: 416, headers });
      }
      headers.set('Content-Range', `bytes ${parsedRange.offset}-${parsedRange.end}/${headObj.size}`);
      headers.set('Content-Length', String(parsedRange.length));
      if (req.method === 'HEAD') {
        return new Response(null, { status: 206, headers });
      }
      const obj = await env.RTI_ASSETS.get(r2Key, {
        range: { offset: parsedRange.offset, length: parsedRange.length }
      });
      if (!obj) return jsonResponse({ error: 'Asset not found' }, 404);
      return new Response(obj.body, { status: 206, headers });
    }

    headers.set('Content-Length', String(headObj.size));
    if (req.method === 'HEAD') {
      return new Response(null, { status: 200, headers });
    }
    const obj = await env.RTI_ASSETS.get(r2Key);
    if (!obj) return jsonResponse({ error: 'Asset not found' }, 404);
    return new Response(obj.body, { status: 200, headers });
  }

  // Streamable HTTP MCP JSON-RPC endpoint (with per-user daily rate limit)
  if (path === '/mcp' && req.method === 'POST') {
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

    const rpcRes = await handleMcpJsonRpc(store, auth, baseUrl, body);

    if (body.method === 'tools/call') {
      const params = (body.params as Record<string, unknown> | undefined) || {};
      const toolName = String(params.name || '');
      if (JOB_QUEUE_TOOLS.has(toolName)) {
        const args = (params.arguments as Record<string, unknown> | undefined) || {};
        const targetRunner = typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
        await notifyRunnerHub(env, auth.tenantId, targetRunner);
      }
    }

    return jsonResponse(rpcRes, 200, rateHeaders);
  }

  // Runner Control-Plane endpoints
  if (path === '/runners' && req.method === 'GET') {
    return jsonResponse(await store.listRunners(auth.tenantId));
  }

  if (path === '/runners/register' && req.method === 'POST') {
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : [];
      validateSafetensorsPolicy({ inventory });
      const now = Math.floor(Date.now() / 1000);
      const runner = await store.upsertRunner({
        id: typeof body.id === 'string' && body.id.trim() ? body.id.trim() : crypto.randomUUID(),
        tenant_id: auth.tenantId,
        uid: auth.uid,
        name: String(body.name || 'gpu-runner'),
        status: 'online',
        capabilities: (body.capabilities as Record<string, unknown>) || {},
        inventory,
        auto_unload_models: Boolean(body.auto_unload_models),
        last_seen_at: now,
        created_at: now,
        updated_at: now
      });
      return jsonResponse({ runner }, 201);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const status = msg.includes('another tenant') ? 403 : 400;
      return jsonResponse({ error: msg }, status);
    }
  }

  if (path === '/runners/heartbeat' && req.method === 'POST') {
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined;
      if (inventory) validateSafetensorsPolicy({ inventory });
      const updated = await store.heartbeatRunner(
        String(body.runner_id || body.id || ''),
        auth.tenantId,
        inventory,
        (body.capabilities as Record<string, unknown>) || undefined
      );
      return jsonResponse({ ok: Boolean(updated), runner: updated }, updated ? 200 : 404);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  }

  const runnerItemMatch = path.match(/^\/runners\/([^/]+)$/);
  if (runnerItemMatch && req.method === 'GET') {
    const runnerId = safeDecodeSegment(runnerItemMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const runner = await store.getRunner(runnerId, auth.tenantId);
    return runner ? jsonResponse(runner) : jsonResponse({ error: 'Runner not found' }, 404);
  }
  if (runnerItemMatch && req.method === 'PATCH') {
    const runnerId = safeDecodeSegment(runnerItemMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined;
      if (inventory) validateSafetensorsPolicy({ inventory });
      const updated = await store.updateRunner(runnerId, auth.tenantId, {
        name: typeof body.name === 'string' ? body.name : undefined,
        status: typeof body.status === 'string' ? body.status : undefined,
        capabilities: body.capabilities && typeof body.capabilities === 'object' ? (body.capabilities as Record<string, unknown>) : undefined,
        inventory,
        auto_unload_models: typeof body.auto_unload_models === 'boolean' ? body.auto_unload_models : undefined
      });
      return updated ? jsonResponse(updated) : jsonResponse({ error: 'Runner not found' }, 404);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  }

  const hbMatch = path.match(/^\/runners\/([^/]+)\/heartbeat$/);
  if (hbMatch && req.method === 'POST') {
    const runnerId = safeDecodeSegment(hbMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    try {
      const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined;
      if (inventory) validateSafetensorsPolicy({ inventory });
      const status = typeof body.status === 'string' ? body.status : 'online';
      const updated = await store.heartbeatRunner(
        runnerId,
        auth.tenantId,
        inventory,
        body.capabilities && typeof body.capabilities === 'object' ? (body.capabilities as Record<string, unknown>) : undefined,
        status
      );
      return updated ? jsonResponse(updated) : jsonResponse({ error: 'Runner not found' }, 404);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  }

  const wsMatch = path.match(/^\/runners\/([^/]+)\/ws$/);
  if (wsMatch && req.method === 'GET') {
    if (!env.RUNNER_HUB) {
      return jsonResponse({ error: 'WebSocket hub not configured; fall back to /inbox polling' }, 503);
    }
    const runnerId = safeDecodeSegment(wsMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const id = env.RUNNER_HUB.idFromName(auth.tenantId);
    const stub = env.RUNNER_HUB.get(id);
    const wsUrl = new URL(req.url);
    wsUrl.pathname = '/ws';
    wsUrl.searchParams.set('runner_id', runnerId);
    return stub.fetch(new Request(wsUrl.toString(), req));
  }

  const inboxMatch = path.match(/^\/runners\/([^/]+)\/inbox$/);
  if (inboxMatch && req.method === 'GET') {
    const runnerId = safeDecodeSegment(inboxMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const shouldClaim = url.searchParams.get('claim') === 'true';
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
  }

  const ackMatch = path.match(/^\/runners\/([^/]+)\/ack$/);
  if (ackMatch && req.method === 'POST') {
    const runnerId = safeDecodeSegment(ackMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
    const jobIds = Array.isArray(body.job_ids) ? body.job_ids.map(String) : [];
    const messageIds = Array.isArray(body.message_ids) ? body.message_ids.map(String) : [];
    const result = await store.ackRunnerInbox(auth.tenantId, runnerId, jobIds, messageIds);
    return jsonResponse(result);
  }

  const msgMatch = path.match(/^\/runners\/([^/]+)\/messages$/);
  if (msgMatch && req.method === 'POST') {
    const runnerId = safeDecodeSegment(msgMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const receipt = await store.recordRunnerMessage({
        tenant_id: auth.tenantId,
        runner_id: runnerId,
        client_message_id: String(body.client_message_id || crypto.randomUUID()),
        kind: String(body.kind || 'status'),
        payload: body.payload && typeof body.payload === 'object' ? (body.payload as Record<string, unknown>) : {}
      });
      return jsonResponse(receipt, 201);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: msg }, msg.includes('not found') ? 404 : 400);
    }
  }

  const receiptsMatch = path.match(/^\/runners\/([^/]+)\/receipts$/);
  if (receiptsMatch && req.method === 'GET') {
    const runnerId = safeDecodeSegment(receiptsMatch[1]);
    if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
    return jsonResponse(await store.listRunnerReceipts(auth.tenantId, runnerId));
  }

  const progMatch = path.match(/^\/jobs\/([^/]+)\/progress$/);
  if (progMatch && req.method === 'POST') {
    const jobId = safeDecodeSegment(progMatch[1]);
    if (!jobId) return jsonResponse({ error: 'Invalid job ID encoding' }, 400);
    const bodyRes = await readJsonBody(req, 32 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    const ok = await store.updateJobProgress(
      jobId,
      auth.tenantId,
      Number(body.progress || 0),
      typeof body.stage === 'string' ? body.stage : undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  }

  const completeMatch = path.match(/^\/jobs\/([^/]+)\/complete$/);
  if (completeMatch && req.method === 'POST') {
    const jobId = safeDecodeSegment(completeMatch[1]);
    if (!jobId) return jsonResponse({ error: 'Invalid job ID encoding' }, 400);
    const bodyRes = await readJsonBody(req, 32 * 1024);
    if (!bodyRes.ok) return bodyRes.response;
    const body = bodyRes.data;
    const status = body.status === 'failed' ? 'failed' : 'completed';
    const ok = await store.completeJob(
      jobId,
      auth.tenantId,
      status,
      typeof body.asset === 'string' ? body.asset : undefined,
      typeof body.error_message === 'string' ? body.error_message : undefined,
      typeof body.elapsed_seconds === 'number' ? body.elapsed_seconds : undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  }

  if (path === '/takes' && req.method === 'GET') {
    return jsonResponse(await store.listTakes(auth.tenantId));
  }

  const takeMatch = path.match(/^\/takes\/([^/]+)$/);
  if (takeMatch && req.method === 'GET') {
    const takeId = safeDecodeSegment(takeMatch[1]);
    if (!takeId) return jsonResponse({ error: 'Invalid take ID encoding' }, 400);
    const take = await store.getTake(takeId, auth.tenantId);
    return take ? jsonResponse(take) : jsonResponse({ error: 'Take not found' }, 404);
  }

  const runnerAssetPutMatch = path.match(/^\/runners\/([^/]+)\/assets\/(.+)$/);
  if (req.method === 'PUT' && (path.startsWith('/assets/') || runnerAssetPutMatch)) {
    if (env.RTI_ALLOW_CLOUD_MEDIA_UPLOAD !== 'true') {
      return jsonResponse(
        {
          error:
            'Cloud media uploads are disabled on the community MCP tier. Media stays on your local LAN runner (set RTI_ALLOW_CLOUD_MEDIA_UPLOAD=true on self-hosted Workers to enable R2 uploads).'
        },
        403
      );
    }
    if (!env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }
    if (runnerAssetPutMatch) {
      const runnerId = safeDecodeSegment(runnerAssetPutMatch[1]);
      if (!runnerId) return jsonResponse({ error: 'Invalid runner ID encoding' }, 400);
      if (runnerId !== 'local') {
        const runner = await store.getRunner(runnerId, auth.tenantId);
        if (!runner) {
          return jsonResponse({ error: 'Runner not found' }, 404);
        }
      }
    }

    const decodedAssetName = runnerAssetPutMatch
      ? safeDecodeSegment(runnerAssetPutMatch[2])
      : safeDecodeSegment(path.slice('/assets/'.length));
    if (!decodedAssetName) return jsonResponse({ error: 'Invalid asset filename encoding' }, 400);
    let safeName: string;
    try {
      safeName = validateAssetFilename(decodedAssetName);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    const r2Key = `${auth.tenantId}/${safeName}`;
    await env.RTI_ASSETS.put(r2Key, req.body, {
      httpMetadata: { contentType: contentTypeForAsset(safeName) }
    });
    return jsonResponse({ ok: true, key: safeName, url: `${baseUrl}/assets/${encodeURIComponent(safeName)}` }, 201);
  }

  return jsonResponse({ error: `Not found: ${req.method} ${path}` }, 404);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  }
};
