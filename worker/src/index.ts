import { handleMcpJsonRpc } from './mcp.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import type { AuthContext, Env, RtiStore } from './types.ts';

const FALLBACK_STORE = new MemoryRtiStore();

function corsHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, Accept, x-rti-tenant-id, Mcp-Session-Id',
    ...extra
  };
}

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: corsHeaders({ 'Content-Type': 'application/json; charset=utf-8' })
  });
}

function resolveAuth(req: Request, env: Env): AuthContext | Response {
  const tenantId = (req.headers.get('x-rti-tenant-id') || 'default-tenant').trim() || 'default-tenant';
  const authHeader = (req.headers.get('authorization') || '').trim();
  const bearer = authHeader.toLowerCase().startsWith('bearer ') ? authHeader.slice(7).trim() : '';

  if (env.RTI_API_KEY && env.RTI_API_KEY.trim().length > 0) {
    if (bearer !== env.RTI_API_KEY.trim()) {
      return jsonResponse({ error: 'Unauthorized: invalid bearer token' }, 401);
    }
    return { uid: 'api-key-user', tenantId };
  }

  if (env.RTI_ALLOW_TEST_AUTH === 'true') {
    return { uid: bearer || 'local-user', tenantId };
  }

  if (!bearer) {
    return jsonResponse({ error: 'Unauthorized: Authorization Bearer token required' }, 401);
  }
  return { uid: bearer.slice(0, 64), tenantId };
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
      assets: env.RTI_ASSETS ? 'r2' : 'none',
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

  // Public byte-range streaming for completed R2 assets
  if (req.method === 'GET' && path.startsWith('/assets/')) {
    if (!env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }
    const key = decodeURIComponent(path.slice('/assets/'.length));
    const obj = await env.RTI_ASSETS.get(key);
    if (!obj) return jsonResponse({ error: 'Asset not found' }, 404);
    const headers = new Headers(corsHeaders());
    obj.writeHttpMetadata(headers);
    headers.set('etag', obj.httpEtag);
    return new Response(obj.body, { headers });
  }

  const authOrErr = resolveAuth(req, env);
  if (authOrErr instanceof Response) return authOrErr;
  const auth = authOrErr;

  // Streamable HTTP MCP JSON-RPC endpoint
  if (path === '/mcp' && req.method === 'POST') {
    const body = (await req.json()) as Record<string, unknown>;
    const rpcRes = await handleMcpJsonRpc(store, auth, baseUrl, body);
    return jsonResponse(rpcRes, 200);
  }

  // Runner Control-Plane endpoints
  if (path === '/runners' && req.method === 'GET') {
    return jsonResponse(await store.listRunners(auth.tenantId));
  }

  if (path === '/runners/register' && req.method === 'POST') {
    const body = (await req.json()) as Record<string, unknown>;
    const now = Math.floor(Date.now() / 1000);
    const runner = await store.upsertRunner({
      id: typeof body.id === 'string' && body.id.trim() ? body.id.trim() : crypto.randomUUID(),
      tenant_id: auth.tenantId,
      uid: auth.uid,
      name: String(body.name || 'gpu-runner'),
      status: 'online',
      capabilities: (body.capabilities as Record<string, unknown>) || {},
      inventory: Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : [],
      auto_unload_models: Boolean(body.auto_unload_models),
      last_seen_at: now,
      created_at: now,
      updated_at: now
    });
    return jsonResponse(runner, 201);
  }

  if (path === '/runners/heartbeat' && req.method === 'POST') {
    const body = (await req.json()) as Record<string, unknown>;
    const ok = await store.heartbeatRunner(
      String(body.runner_id || body.id || ''),
      auth.tenantId,
      Array.isArray(body.inventory) ? (body.inventory as Array<Record<string, unknown>>) : undefined,
      (body.capabilities as Record<string, unknown>) || undefined
    );
    return jsonResponse({ ok }, ok ? 200 : 404);
  }

  const inboxMatch = path.match(/^\/runners\/([^/]+)\/inbox$/);
  if (inboxMatch && req.method === 'GET') {
    const job = await store.pollJobForRunner(auth.tenantId, decodeURIComponent(inboxMatch[1]));
    return jsonResponse({ job });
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

  if (req.method === 'PUT' && path.startsWith('/assets/')) {
    if (!env.RTI_ASSETS) {
      return jsonResponse({ error: 'R2 asset bucket not bound' }, 503);
    }
    const key = decodeURIComponent(path.slice('/assets/'.length));
    await env.RTI_ASSETS.put(key, req.body, {
      httpMetadata: { contentType: req.headers.get('content-type') || 'application/octet-stream' }
    });
    return jsonResponse({ ok: true, key, url: `${baseUrl}/assets/${encodeURIComponent(key)}` }, 201);
  }

  return jsonResponse({ error: `Not found: ${req.method} ${path}` }, 404);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  }
};
