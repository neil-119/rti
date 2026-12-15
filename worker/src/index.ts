import { validateAssetFilename, validateSafetensorsPolicy } from '@rti/protocol';
import { RunnerHubDO } from './hub.ts';
import { handleMcpJsonRpc } from './mcp.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import type { AuthContext, Env, RtiStore } from './types.ts';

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

function corsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept, Range, x-rti-tenant-id, Mcp-Session-Id',
    'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, ETag',
    ...extra
  };
}

function jsonResponse(data: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: corsHeaders({ 'Content-Type': 'application/json; charset=utf-8', ...extraHeaders })
  });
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
let cachedJwks: { keys: Array<JsonWebKey & { kid?: string }>; expiresAt: number } | null = null;

export function clearWorkerJwksCacheForTest(): void {
  cachedJwks = null;
}

async function timingSafeEqualStr(a: string, b: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [haBuf, hbBuf] = await Promise.all([
    crypto.subtle.digest('SHA-256', enc.encode(a)),
    crypto.subtle.digest('SHA-256', enc.encode(b))
  ]);
  const ab = new Uint8Array(haBuf);
  const bb = new Uint8Array(hbBuf);
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

function base64UrlToBytes(input: string): Uint8Array {
  const padded = input.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (input.length % 4)) % 4);
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function getFirebaseJwks(forceRefresh = false): Promise<Array<JsonWebKey & { kid?: string }>> {
  const now = Date.now();
  if (!forceRefresh && cachedJwks && cachedJwks.expiresAt > now) {
    return cachedJwks.keys;
  }
  const res = await fetch(FIREBASE_JWKS_URL);
  if (!res.ok) throw new Error(`Failed to fetch Firebase JWKS (${res.status})`);
  const data = (await res.json()) as { keys?: Array<JsonWebKey & { kid?: string }> };
  const keys = Array.isArray(data.keys) ? data.keys : [];
  cachedJwks = { keys, expiresAt: now + 3_600_000 };
  return keys;
}

async function verifyFirebaseIdToken(token: string, projectId: string): Promise<{ uid: string } | null> {
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  try {
    const header = JSON.parse(new TextDecoder().decode(base64UrlToBytes(parts[0]))) as { alg?: string; kid?: string };
    const payload = JSON.parse(new TextDecoder().decode(base64UrlToBytes(parts[1]))) as {
      aud?: string;
      iss?: string;
      sub?: string;
      exp?: number;
      iat?: number;
    };
    if (header.alg !== 'RS256' || !header.kid) return null;
    const nowSec = Math.floor(Date.now() / 1000);
    if (payload.aud !== projectId) return null;
    if (payload.iss !== `https://securetoken.google.com/${projectId}`) return null;
    if (!payload.sub || typeof payload.sub !== 'string' || payload.sub.length > 128) return null;
    if (typeof payload.exp !== 'number' || payload.exp <= nowSec) return null;
    if (typeof payload.iat !== 'number' || payload.iat > nowSec + 300) return null;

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
    return valid ? { uid: payload.sub } : null;
  } catch {
    return null;
  }
}

async function resolveAuth(req: Request, env: Env): Promise<AuthContext | Response> {
  const requestedTenant = (req.headers.get('x-rti-tenant-id') || 'default-tenant').trim() || 'default-tenant';
  const authHeader = (req.headers.get('authorization') || '').trim();
  const url = new URL(req.url);
  const queryToken = url.pathname.startsWith('/assets/') ? (url.searchParams.get('token') || '').trim() : '';
  const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : queryToken;

  if (env.RTI_API_KEY && env.RTI_API_KEY.trim().length > 0 && bearer) {
    if (await timingSafeEqualStr(bearer, env.RTI_API_KEY.trim())) {
      return { uid: 'api-key-user', tenantId: requestedTenant, isTestAuth: false };
    }
  }

  if (env.RTI_ALLOW_TEST_AUTH === 'true') {
    const uid = bearer.startsWith('test-token:') ? bearer.slice(11).trim() || 'local-user' : bearer || 'local-user';
    return { uid, tenantId: requestedTenant, isTestAuth: true };
  }

  if (!bearer) {
    return jsonResponse({ error: 'Unauthorized: Authorization Bearer token required' }, 401);
  }

  const fbProject = (env.RTI_FIREBASE_PROJECT_ID || '').trim();
  if (fbProject) {
    const verified = await verifyFirebaseIdToken(bearer, fbProject);
    if (verified) {
      // Scope tenant to verified Firebase UID (prevents cross-tenant spoofing via x-rti-tenant-id)
      return { uid: verified.uid, tenantId: `user:${verified.uid}`, isTestAuth: false };
    }
  }

  return jsonResponse({ error: 'Unauthorized: invalid or expired bearer token' }, 401);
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
  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders() });
  }

  const url = new URL(req.url);
  const path = url.pathname.replace(/\/+$/, '') || '/';
  const store = storeOverride || getStore(env);
  const baseUrl = getBaseUrl(req, env);

  if (path === '/healthz' || (path === '/' && !env.ASSETS)) {
    return jsonResponse({
      status: 'ok',
      service: 'rti-mcp-worker',
      storage: env.RTI_DB ? 'd1' : 'memory',
      assets: env.RTI_ALLOW_CLOUD_MEDIA_UPLOAD === 'true' && env.RTI_ASSETS ? 'r2' : 'lan-only',
      signaling: env.RUNNER_HUB ? 'ws-hibernation' : 'http-poll',
      daily_rate_limit: resolveDailyLimit(env),
      auth: env.RTI_FIREBASE_PROJECT_ID ? 'firebase' : 'bearer',
      endpoints: { mcp: `${baseUrl}/mcp`, auth_config: `${baseUrl}/api/auth-config`, health: `${baseUrl}/healthz` }
    });
  }

  // Serve rti.ai static homepage & website/assets/* when Cloudflare Workers Static Assets is bound
  if (req.method === 'GET' && env.ASSETS && (path === '/' || path === '/index.html' || path.startsWith('/assets/'))) {
    const assetRes = await env.ASSETS.fetch(req);
    if (assetRes.status !== 404) {
      return assetRes;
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

  const authOrErr = await resolveAuth(req, env);
  if (authOrErr instanceof Response) return authOrErr;
  const auth = authOrErr;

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
    headObj.writeHttpMetadata(headers);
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

    const body = (await req.json()) as Record<string, unknown>;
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
    const runner = await store.getRunner(decodeURIComponent(runnerItemMatch[1]), auth.tenantId);
    return runner ? jsonResponse(runner) : jsonResponse({ error: 'Runner not found' }, 404);
  }
  if (runnerItemMatch && req.method === 'PATCH') {
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined;
      if (inventory) validateSafetensorsPolicy({ inventory });
      const updated = await store.updateRunner(decodeURIComponent(runnerItemMatch[1]), auth.tenantId, {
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
    try {
      const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
      const inventory = Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined;
      if (inventory) validateSafetensorsPolicy({ inventory });
      const status = typeof body.status === 'string' ? body.status : 'online';
      const updated = await store.heartbeatRunner(
        decodeURIComponent(hbMatch[1]),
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
    const runnerId = decodeURIComponent(wsMatch[1]);
    const id = env.RUNNER_HUB.idFromName(auth.tenantId);
    const stub = env.RUNNER_HUB.get(id);
    const wsUrl = new URL(req.url);
    wsUrl.pathname = '/ws';
    wsUrl.searchParams.set('runner_id', runnerId);
    return stub.fetch(new Request(wsUrl.toString(), req));
  }

  const inboxMatch = path.match(/^\/runners\/([^/]+)\/inbox$/);
  if (inboxMatch && req.method === 'GET') {
    const runnerId = decodeURIComponent(inboxMatch[1]);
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
    const body = (await req.json().catch(() => ({}))) as Record<string, unknown>;
    const jobIds = Array.isArray(body.job_ids) ? body.job_ids.map(String) : [];
    const messageIds = Array.isArray(body.message_ids) ? body.message_ids.map(String) : [];
    const result = await store.ackRunnerInbox(auth.tenantId, decodeURIComponent(ackMatch[1]), jobIds, messageIds);
    return jsonResponse(result);
  }

  const msgMatch = path.match(/^\/runners\/([^/]+)\/messages$/);
  if (msgMatch && req.method === 'POST') {
    try {
      const body = (await req.json()) as Record<string, unknown>;
      const receipt = await store.recordRunnerMessage({
        tenant_id: auth.tenantId,
        runner_id: decodeURIComponent(msgMatch[1]),
        client_message_id: String(body.client_message_id || crypto.randomUUID()),
        kind: String(body.kind || 'status'),
        payload: body.payload && typeof body.payload === 'object' ? (body.payload as Record<string, unknown>) : {}
      });
      return jsonResponse(receipt, 201);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return jsonResponse({ error: msg }, msg.includes('another tenant') ? 403 : 400);
    }
  }

  const receiptsMatch = path.match(/^\/runners\/([^/]+)\/receipts$/);
  if (receiptsMatch && req.method === 'GET') {
    return jsonResponse(await store.listRunnerReceipts(auth.tenantId, decodeURIComponent(receiptsMatch[1])));
  }

  const progMatch = path.match(/^\/jobs\/([^/]+)\/progress$/);
  if (progMatch && req.method === 'POST') {
    const body = (await req.json()) as Record<string, unknown>;
    const ok = await store.updateJobProgress(
      decodeURIComponent(progMatch[1]),
      auth.tenantId,
      Number(body.progress || 0),
      typeof body.stage === 'string' ? body.stage : undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  }

  const completeMatch = path.match(/^\/jobs\/([^/]+)\/complete$/);
  if (completeMatch && req.method === 'POST') {
    const body = (await req.json()) as Record<string, unknown>;
    const status = body.status === 'failed' ? 'failed' : 'completed';
    const ok = await store.completeJob(
      decodeURIComponent(completeMatch[1]),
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
    const take = await store.getTake(decodeURIComponent(takeMatch[1]), auth.tenantId);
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
      const runnerId = decodeURIComponent(runnerAssetPutMatch[1]);
      if (runnerId !== 'local') {
        const runner = await store.getRunner(runnerId, auth.tenantId);
        if (!runner) {
          return jsonResponse({ error: 'Runner not found' }, 404);
        }
      }
    }

    const rawAssetName = runnerAssetPutMatch
      ? decodeURIComponent(runnerAssetPutMatch[2])
      : decodeURIComponent(path.slice('/assets/'.length));
    let safeName: string;
    try {
      safeName = validateAssetFilename(rawAssetName);
    } catch (err) {
      return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
    }

    const r2Key = `${auth.tenantId}/${safeName}`;
    await env.RTI_ASSETS.put(r2Key, req.body, {
      httpMetadata: { contentType: req.headers.get('content-type') || 'application/octet-stream' }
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
