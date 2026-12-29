import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import { RunnerHubDO } from './hub.ts';
import {
  clearWorkerJwksCacheForTest,
  handleRequest,
  setJwksForceRefreshCooldownForTest
} from './index.ts';
import { sha256Base64Url, sha256Hex } from './oauth.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import { CURRENT_TERMS_VERSION } from './terms.ts';
import type { Env } from './types.ts';

const testEnv: Env = {
  RTI_ALLOW_TEST_AUTH: 'true',
  RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
};

interface FakeRunnerState {
  takes: Map<string, Record<string, unknown>>;
  jobs: Map<string, Record<string, unknown>>;
  profiles: Map<string, Record<string, unknown>>;
}

function createMockRunnerHub() {
  const hubs = new Map<string, { hub: RunnerHubDO; sockets: Array<{ ws: WebSocket; tag: string; state: FakeRunnerState }> }>();

  const getOrCreate = (tenantId: string) => {
    let entry = hubs.get(tenantId);
    if (!entry) {
      const sockets: Array<{ ws: WebSocket; tag: string; state: FakeRunnerState }> = [];
      const hub = new RunnerHubDO({
        acceptWebSocket() {},
        getWebSockets(tag?: string) {
          return sockets.filter((s) => !tag || s.tag === tag).map((s) => s.ws);
        },
        getTags(ws: WebSocket) {
          const hit = sockets.find((s) => s.ws === ws);
          return hit ? [hit.tag] : [];
        }
      } as unknown as DurableObjectState);
      entry = { hub, sockets };
      hubs.set(tenantId, entry);
    }
    return entry;
  };

  const connectRunner = (tenantId: string, runnerId: string): FakeRunnerState => {
    const entry = getOrCreate(tenantId);
    const state: FakeRunnerState = { takes: new Map(), jobs: new Map(), profiles: new Map() };
    const ws = {
      send(raw: string) {
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(raw) as Record<string, unknown>;
        } catch {
          return;
        }
        if (msg.type !== 'rpc_request' || typeof msg.req_id !== 'string') return;
        const reqId = msg.req_id;
        const method = String(msg.method || '');
        const params = (msg.params as Record<string, unknown>) || {};
        const reply = (ok: boolean, result?: unknown, error?: string) => {
          queueMicrotask(() => {
            entry.hub.webSocketMessage(
              ws,
              JSON.stringify({ type: 'rpc_response', req_id: reqId, ok, result, error })
            );
          });
        };
        if (method === 'enqueue_job') {
          const take = params.take as Record<string, unknown>;
          const job = params.job as Record<string, unknown>;
          state.takes.set(String(take.id), { ...take });
          state.jobs.set(String(job.id), { ...job });
          reply(true, { take, job });
        } else if (method === 'get_take') {
          const id = String(params.id || '');
          const take = state.takes.get(id) || null;
          reply(true, { take });
        } else if (method === 'list_takes') {
          const limit = Number(params.limit || 50);
          const takes = [...state.takes.values()]
            .sort((a, b) => Number(b.created_at || 0) - Number(a.created_at || 0))
            .slice(0, limit);
          reply(true, { takes });
        } else if (method === 'cancel_job') {
          const id = String(params.id || '');
          let cancelled = false;
          const t = state.takes.get(id);
          if (t) {
            t.status = 'cancelled';
            cancelled = true;
          }
          for (const j of state.jobs.values()) {
            if (j.id === id || j.take_id === id) {
              j.status = 'cancelled';
              cancelled = true;
            }
          }
          reply(true, { cancelled });
        } else if (method === 'upsert_profile') {
          const profile = params.profile as Record<string, unknown>;
          state.profiles.set(String(profile.id), { ...profile });
          reply(true, { profile });
        } else if (method === 'get_profile') {
          const id = String(params.id || '');
          reply(true, { profile: state.profiles.get(id) || null });
        } else if (method === 'list_profiles') {
          reply(true, { profiles: [...state.profiles.values()] });
        } else {
          reply(false, undefined, `Unknown RPC method: ${method}`);
        }
      },
      close() {}
    } as unknown as WebSocket;
    entry.sockets.push({ ws, tag: runnerId, state });
    return state;
  };

  const namespace = {
    idFromName(name: string) {
      return name as unknown as DurableObjectId;
    },
    get(id: DurableObjectId) {
      const entry = getOrCreate(String(id));
      return {
        fetch(input: RequestInfo | URL, init?: RequestInit) {
          const req = input instanceof Request ? input : new Request(String(input), init);
          return entry.hub.fetch(req);
        }
      } as unknown as DurableObjectStub;
    }
  } as unknown as DurableObjectNamespace;

  return { namespace, connectRunner, getOrCreate };
}

async function callMcp(store: MemoryRtiStore, method: string, params: Record<string, unknown> = {}) {
  const req = new Request('https://mcp.rti.example/mcp', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params })
  });
  const res = await handleRequest(req, testEnv, store);
  assert.equal(res.status, 200);
  return (await res.json()) as Record<string, any>;
}

test('healthz returns ok', async () => {
  const res = await handleRequest(new Request('https://mcp.rti.example/healthz'), testEnv, new MemoryRtiStore());
  assert.equal(res.status, 200);
  const json = (await res.json()) as Record<string, unknown>;
  assert.equal(json.status, 'ok');
  assert.equal(json.service, 'rti-mcp-worker');
});

test('MCP initialize, tools/list, and catalog enforce safetensors-only', async () => {
  const store = new MemoryRtiStore();
  const init = await callMcp(store, 'initialize');
  assert.equal(init.result.serverInfo.name, 'rti-mcp-worker');

  const tools = await callMcp(store, 'tools/list');
  const names = tools.result.tools.map((t: { name: string }) => t.name);
  assert.ok(names.includes('rti_generate_take'));
  assert.ok(names.includes('rti_generate_image'));
  assert.ok(names.includes('rti_edit_image'));
  assert.ok(names.includes('rti_upscale_take'));

  const blocked = await callMcp(store, 'tools/call', {
    name: 'rti_generate_take',
    arguments: { prompt: 'test', model_id: 'unsafe-model.ckpt' }
  });
  assert.equal(blocked.result.isError, true);
  assert.ok(String(blocked.result.content[0].text).includes('strictly prohibited'));
});

test('end-to-end runner registration and zero-D1 WebSocket RPC relay (enqueue, status, list, cancel, profiles)', async () => {
  const store = new MemoryRtiStore();
  const hubMock = createMockRunnerHub();
  const rpcEnv: Env = { ...testEnv, RUNNER_HUB: hubMock.namespace };

  const callRpcMcp = async (method: string, params: Record<string, unknown> = {}) => {
    const req = new Request('https://mcp.rti.example/mcp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params })
    });
    const res = await handleRequest(req, rpcEnv, store);
    assert.equal(res.status, 200);
    return (await res.json()) as Record<string, any>;
  };

  const regRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
      body: JSON.stringify({ id: 'spark-head', name: 'spark-head', inventory: [{ model_id: 'sensenova-u1.6-8b-mot' }] })
    }),
    rpcEnv,
    store
  );
  assert.equal(regRes.status, 201);

  // Offline runner -> rti_generate_image fails cleanly, rti_list_takes returns empty []
  const offlineGen = await callRpcMcp('tools/call', {
    name: 'rti_generate_image',
    arguments: { prompt: 'astronaut', fast_lora: '8step', runner_id: 'spark-head' }
  });
  assert.equal(offlineGen.result.isError, true);
  assert.ok(String(offlineGen.result.content[0].text).toLowerCase().includes('offline'));

  const offlineList = await callRpcMcp('tools/call', { name: 'rti_list_takes', arguments: {} });
  assert.equal(JSON.parse(offlineList.result.content[0].text).count, 0);

  // Connect fake runner over RunnerHubDO WebSocket
  const runnerState = hubMock.connectRunner('default-tenant', 'spark-head');

  const runnersList = await callRpcMcp('tools/call', { name: 'rti_list_runners', arguments: {} });
  const runnersData = JSON.parse(runnersList.result.content[0].text);
  assert.equal(runnersData.runners[0].ws_connected, true);

  const gen = await callRpcMcp('tools/call', {
    name: 'rti_generate_image',
    arguments: { prompt: 'astronaut facing a black hole', fast_lora: '8step', runner_id: 'spark-head' }
  });
  const genData = JSON.parse(gen.result.content[0].text);
  assert.equal(genData.mode, 'runner_rpc');
  assert.equal(genData.runner_id, 'spark-head');
  assert.equal(genData.take.status, 'queued');

  // Runner updates its own local state directly (zero D1 writes!)
  const localTake = runnerState.takes.get(genData.take.id)!;
  localTake.status = 'completed';
  localTake.image = 'sensenova_test.png';

  const status = await callRpcMcp('tools/call', {
    name: 'rti_get_job_status',
    arguments: { id: genData.take.id }
  });
  const stData = JSON.parse(status.result.content[0].text);
  assert.equal(stData.take.status, 'completed');
  assert.equal(stData.runner_id, 'spark-head');
  assert.equal(stData.asset_url, 'https://mcp.rti.example/assets/sensenova_test.png');

  // GET /takes and GET /takes/:id relay live from the runner
  const restTakes = (await (
    await handleRequest(
      new Request('https://mcp.rti.example/takes', { headers: { Authorization: 'Bearer test-token' } }),
      rpcEnv,
      store
    )
  ).json()) as { count: number };
  assert.equal(restTakes.count, 1);

  const restTake = await handleRequest(
    new Request(`https://mcp.rti.example/takes/${genData.take.id}`, {
      headers: { Authorization: 'Bearer test-token' }
    }),
    rpcEnv,
    store
  );
  assert.equal(restTake.status, 200);

  // Profiles live solely on the runner via RPC
  const profUp = await callRpcMcp('tools/call', {
    name: 'rti_upsert_profile',
    arguments: { id: 'hero-1', name: 'Hero Bible', runner_id: 'spark-head' }
  });
  assert.equal(JSON.parse(profUp.result.content[0].text).profile.id, 'hero-1');

  const profList = await callRpcMcp('tools/call', { name: 'rti_list_profiles', arguments: {} });
  assert.equal(JSON.parse(profList.result.content[0].text).count, 1);

  const cancelled = await callRpcMcp('tools/call', {
    name: 'rti_cancel_job',
    arguments: { id: genData.take.id }
  });
  assert.equal(JSON.parse(cancelled.result.content[0].text).cancelled, true);

  // Legacy cloud job write endpoints return 410 Gone
  const goneRes = await handleRequest(
    new Request(`https://mcp.rti.example/jobs/${genData.job.id}/progress`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
      body: JSON.stringify({ progress: 50 })
    }),
    rpcEnv,
    store
  );
  assert.equal(goneRes.status, 410);
});

test('GET /api/auth-config returns Firebase config when env vars are set', async () => {
  const store = new MemoryRtiStore();
  const unconf = await handleRequest(new Request('https://rti.ai/api/auth-config'), testEnv, store);
  assert.equal(unconf.status, 200);
  const unconfJson = (await unconf.json()) as { provider: string; configured: boolean; firebase: unknown };
  assert.equal(unconfJson.provider, 'firebase');
  assert.equal(unconfJson.configured, false);
  assert.equal(unconfJson.firebase, null);

  const fbEnv: Env = {
    ...testEnv,
    RTI_FIREBASE_PROJECT_ID: 'example-rti',
    RTI_FIREBASE_AUTH_DOMAIN: 'example-rti.firebaseapp.com',
    RTI_FIREBASE_API_KEY: 'example-public-web-key'
  };
  const conf = await handleRequest(new Request('https://rti.ai/api/auth-config'), fbEnv, store);
  assert.equal(conf.status, 200);
  const confJson = (await conf.json()) as { configured: boolean; firebase: { projectId: string; authDomain: string; apiKey: string } };
  assert.equal(confJson.configured, true);
  assert.equal(confJson.firebase.projectId, 'example-rti');
  assert.equal(confJson.firebase.authDomain, 'example-rti.firebaseapp.com');
});

test('cost-hardening: enforces per-user daily rate limit, disables public R2 uploads, and backs off idle polls', async () => {
  const store = new MemoryRtiStore();
  const limitedEnv: Env = { ...testEnv, RTI_DAILY_RATE_LIMIT: '2' };

  // 1. PUT /assets/* blocked by default (RTI_ALLOW_CLOUD_MEDIA_UPLOAD !== "true")
  const putRes = await handleRequest(
    new Request('https://mcp.rti.example/assets/video.mp4', {
      method: 'PUT',
      headers: { Authorization: 'Bearer test-token' },
      body: 'test-bytes'
    }),
    limitedEnv,
    store
  );
  assert.equal(putRes.status, 403);

  // 2. Idle runner inbox returns empty backward-compat response (retry_after_ms: 60000 + Retry-After: 60)
  const idleRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/r-idle/inbox', {
      headers: { Authorization: 'Bearer test-token' }
    }),
    limitedEnv,
    store
  );
  assert.equal(idleRes.status, 200);
  assert.equal(idleRes.headers.get('Retry-After'), '60');
  const idleJson = (await idleRes.json()) as { job: unknown; retry_after_ms: number };
  assert.equal(idleJson.job, null);
  assert.equal(idleJson.retry_after_ms, 60000);

  // 3. Per-user daily rate limit enforced on POST /mcp (limit = 2)
  const makeMcp = () =>
    handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer user-a' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      limitedEnv,
      store
    );

  const r1 = await makeMcp();
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get('X-RateLimit-Remaining'), '1');

  const r2 = await makeMcp();
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get('X-RateLimit-Remaining'), '0');

  const r3 = await makeMcp();
  assert.equal(r3.status, 429);
  assert.equal(r3.headers.get('Retry-After'), '3600');
});

test('auth: fails closed on arbitrary Bearer tokens when RTI_ALLOW_TEST_AUTH is false', async () => {
  const store = new MemoryRtiStore();
  const prodEnv: Env = {
    RTI_ALLOW_TEST_AUTH: 'false',
    RTI_FIREBASE_PROJECT_ID: 'rti-ai-studio'
  };
  const forged = await handleRequest(
    new Request('https://mcp.rti.example/mcp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer forged-arbitrary-token' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
    }),
    prodEnv,
    store
  );
  assert.equal(forged.status, 401);
});

test('auth: supports length-safe RTI_API_KEY and Firebase RS256 JWT with JWKS rotation', async () => {
  const store = new MemoryRtiStore();
  const apiEnv: Env = {
    RTI_ALLOW_TEST_AUTH: 'false',
    RTI_API_KEY: 'worker-secret-key-xyz-987',
    RTI_FIREBASE_PROJECT_ID: 'rti-proj-1'
  };

  assert.equal(
    (
      await handleRequest(
        new Request('https://mcp.rti.example/takes', { headers: { Authorization: 'Bearer short' } }),
        apiEnv,
        store
      )
    ).status,
    401
  );
  assert.equal(
    (
      await handleRequest(
        new Request('https://mcp.rti.example/takes', {
          headers: { Authorization: 'Bearer worker-secret-key-xyz-987', 'x-rti-tenant-id': 'tenant-api' }
        }),
        apiEnv,
        store
      )
    ).status,
    200
  );

  // Sign two JWTs with kid-1 then rotate JWKS to kid-2
  const makeRsaJwt = async (kid: string) => {
    const kp = await crypto.webcrypto.subtle.generateKey(
      { name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' },
      true,
      ['sign', 'verify']
    );
    const pubJwk = (await crypto.webcrypto.subtle.exportKey('jwk', kp.publicKey)) as JsonWebKey & { kid?: string };
    pubJwk.kid = kid;
    const nowSec = Math.floor(Date.now() / 1000);
    const b64u = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
    const unsigned = `${b64u({ alg: 'RS256', kid })}.${b64u({
      aud: 'rti-proj-1',
      iss: 'https://securetoken.google.com/rti-proj-1',
      sub: 'fb-uid-123',
      iat: nowSec - 10,
      exp: nowSec + 600
    })}`;
    const sigBuf = await crypto.webcrypto.subtle.sign(
      'RSASSA-PKCS1-v1_5',
      kp.privateKey,
      new TextEncoder().encode(unsigned)
    );
    const jwt = `${unsigned}.${Buffer.from(sigBuf).toString('base64url')}`;
    return { jwt, pubJwk };
  };

  const k1 = await makeRsaJwt('kid-1');
  const k2 = await makeRsaJwt('kid-2');
  let activeKey = k1.pubJwk;
  const origFetch = globalThis.fetch;
  clearWorkerJwksCacheForTest();
  globalThis.fetch = (async (input: string | URL | Request) => {
    const target = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (target.includes('securetoken@system.gserviceaccount.com')) {
      return new Response(JSON.stringify({ keys: [activeKey] }), { status: 200 });
    }
    throw new Error(`Unexpected fetch in test: ${target}`);
  }) as typeof fetch;

  try {
    // Before accepting Terms & Zero-Liability Agreement, Firebase JWT is blocked with 403
    const r0 = await handleRequest(
      new Request('https://mcp.rti.example/takes', {
        headers: { Authorization: `Bearer ${k1.jwt}`, 'x-rti-tenant-id': 'spoofed-tenant' }
      }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(r0.status, 403);
    const r0Json = (await r0.json()) as { code: string };
    assert.equal(r0Json.code, 'terms_not_accepted');

    // Accept Terms
    const accRes = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${k1.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(accRes.status, 200);

    const r1 = await handleRequest(
      new Request('https://mcp.rti.example/takes', {
        headers: { Authorization: `Bearer ${k1.jwt}`, 'x-rti-tenant-id': 'spoofed-tenant' }
      }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(r1.status, 200);

    // Rotate server JWKS to kid-2 while cache still holds kid-1; test immediate refresh with cooldown 0
    activeKey = k2.pubJwk;
    setJwksForceRefreshCooldownForTest(0);
    const r2 = await handleRequest(
      new Request('https://mcp.rti.example/takes', { headers: { Authorization: `Bearer ${k2.jwt}` } }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(r2.status, 200);
  } finally {
    globalThis.fetch = origFetch;
    clearWorkerJwksCacheForTest();
    setJwksForceRefreshCooldownForTest(60_000);
  }
});

test('R2 assets require auth, prefix by tenant, and support HEAD & RFC 7233 Range (206/416)', async () => {
  const store = new MemoryRtiStore();
  const r2Data = new Map<string, { bytes: Uint8Array; contentType: string; etag: string }>();
  const mockR2 = {
    async put(key: string, value: ReadableStream | ArrayBuffer | string | null, opts?: { httpMetadata?: { contentType?: string } }) {
      const buf =
        typeof value === 'string'
          ? new TextEncoder().encode(value)
          : value instanceof ArrayBuffer
            ? new Uint8Array(value)
            : value
              ? new Uint8Array(await new Response(value).arrayBuffer())
              : new Uint8Array(0);
      r2Data.set(key, {
        bytes: buf,
        contentType: opts?.httpMetadata?.contentType || 'application/octet-stream',
        etag: `"etag-${key}"`
      });
      return null as unknown as R2Object;
    },
    async head(key: string) {
      const item = r2Data.get(key);
      if (!item) return null;
      return {
        size: item.bytes.length,
        httpEtag: item.etag,
        writeHttpMetadata(h: Headers) {
          h.set('Content-Type', item.contentType);
        }
      } as unknown as R2Object;
    },
    async get(key: string, opts?: { range?: { offset?: number; length?: number } }) {
      const item = r2Data.get(key);
      if (!item) return null;
      const start = opts?.range?.offset ?? 0;
      const len = opts?.range?.length ?? item.bytes.length - start;
      const slice = item.bytes.slice(start, start + len);
      return {
        size: item.bytes.length,
        httpEtag: item.etag,
        body: new ReadableStream({
          start(c) {
            c.enqueue(slice);
            c.close();
          }
        }),
        writeHttpMetadata(h: Headers) {
          h.set('Content-Type', item.contentType);
        }
      } as unknown as R2ObjectBody;
    }
  } as unknown as R2Bucket;

  const r2Env: Env = {
    ...testEnv,
    RTI_ALLOW_CLOUD_MEDIA_UPLOAD: 'true',
    RTI_ASSETS: mockR2,
    ASSETS: {
      async fetch(req: Request) {
        const u = new URL(req.url);
        if (u.pathname === '/' || u.pathname === '/assets/site.js') {
          return new Response('public-asset', { status: 200 });
        }
        return new Response('Not found', { status: 404 });
      }
    }
  };

  // Public static ASSETS pass before auth; missing paths fall through to auth (401)
  const siteRes = await handleRequest(new Request('https://mcp.rti.example/assets/site.js'), { ...r2Env, RTI_ALLOW_TEST_AUTH: 'false' }, store);
  assert.equal(siteRes.status, 200);
  const unauthR2 = await handleRequest(new Request('https://mcp.rti.example/assets/clip.mp4'), { ...r2Env, RTI_ALLOW_TEST_AUTH: 'false' }, store);
  assert.equal(unauthR2.status, 401);

  // Reject disallowed extensions on PUT
  const badPut = await handleRequest(
    new Request('https://mcp.rti.example/assets/weights.ckpt', {
      method: 'PUT',
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 'tenant-r2-a' },
      body: 'evil'
    }),
    r2Env,
    store
  );
  assert.equal(badPut.status, 400);

  // Upload MP4 under tenant-r2-a
  const putOk = await handleRequest(
    new Request('https://mcp.rti.example/assets/clip.mp4', {
      method: 'PUT',
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 'tenant-r2-a', 'Content-Type': 'video/mp4' },
      body: '0123456789ABCDEF'
    }),
    r2Env,
    store
  );
  assert.equal(putOk.status, 201);
  assert.ok(r2Data.has('tenant-r2-a/clip.mp4'));

  // Tenant B cannot see Tenant A's R2 asset
  const tenantBGet = await handleRequest(
    new Request('https://mcp.rti.example/assets/clip.mp4', {
      headers: { Authorization: 'Bearer b', 'x-rti-tenant-id': 'tenant-r2-b' }
    }),
    r2Env,
    store
  );
  assert.equal(tenantBGet.status, 404);

  // HEAD, 206 Range, and 416 Range Not Satisfiable
  const headRes = await handleRequest(
    new Request('https://mcp.rti.example/assets/clip.mp4', {
      method: 'HEAD',
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 'tenant-r2-a' }
    }),
    r2Env,
    store
  );
  assert.equal(headRes.status, 200);
  assert.equal(headRes.headers.get('Accept-Ranges'), 'bytes');
  assert.equal(headRes.headers.get('Content-Length'), '16');

  const rangeRes = await handleRequest(
    new Request('https://mcp.rti.example/assets/clip.mp4', {
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 'tenant-r2-a', Range: 'bytes=2-5' }
    }),
    r2Env,
    store
  );
  assert.equal(rangeRes.status, 206);
  assert.equal(rangeRes.headers.get('Content-Range'), 'bytes 2-5/16');
  assert.equal(await rangeRes.text(), '2345');

  const badRange = await handleRequest(
    new Request('https://mcp.rti.example/assets/clip.mp4', {
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 'tenant-r2-a', Range: 'bytes=999-1000' }
    }),
    r2Env,
    store
  );
  assert.equal(badRange.status, 416);
  assert.equal(badRange.headers.get('Content-Range'), 'bytes */16');
});

test('runner REST parity, safetensors allowlist, 410 deprecated write routes, and RunnerHubDO websocket lifecycle', async () => {
  const store = new MemoryRtiStore();

  // Reject unsafe inventory on /runners/register & PATCH
  const badReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
      body: JSON.stringify({ id: 'r1', name: 'Bad', inventory: [{ model_id: 'model.ckpt' }] })
    }),
    testEnv,
    store
  );
  assert.equal(badReg.status, 400);

  const okReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
      body: JSON.stringify({
        id: 'r1',
        name: 'Spark Head',
        inventory: [{ model_id: 'ace-music-v1-flash.safetensors' }]
      })
    }),
    testEnv,
    store
  );
  assert.equal(okReg.status, 201);
  const regBody = (await okReg.json()) as { runner: { id: string } };
  assert.equal(regBody.runner.id, 'r1');

  // Cross-tenant overwrite of existing runner ID is rejected (403)
  const crossReg = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer b', 'x-rti-tenant-id': 't2' },
      body: JSON.stringify({ id: 'r1', name: 'Hijack' })
    }),
    testEnv,
    store
  );
  assert.equal(crossReg.status, 403);

  // Backward-compatible /inbox returns empty, deprecated write routes return 410 Gone
  const inboxRes = (await (
    await handleRequest(
      new Request('https://mcp.rti.example/runners/r1/inbox', {
        headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' }
      }),
      testEnv,
      store
    )
  ).json()) as { jobs: unknown[]; messages: unknown[] };
  assert.equal(inboxRes.jobs.length, 0);
  assert.equal(inboxRes.messages.length, 0);

  for (const deprecatedPath of ['/runners/r1/ack', '/runners/r1/messages', '/jobs/j1/progress', '/jobs/j1/complete']) {
    const res = await handleRequest(
      new Request(`https://mcp.rti.example${deprecatedPath}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
        body: JSON.stringify({})
      }),
      testEnv,
      store
    );
    assert.equal(res.status, 410, `expected 410 for ${deprecatedPath}`);
  }

  // DELETE /runners/:id removes runner cleanly for owning tenant
  const delRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/r1', {
      method: 'DELETE',
      headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' }
    }),
    testEnv,
    store
  );
  assert.equal(delRes.status, 200);
  assert.equal(await store.getRunner('r1', 't1'), null);

  // RunnerHubDO webSocketMessage/connected/rpc/webSocketError smoke check
  let sentMsg = '';
  let closedCode = 0;
  const fakeWs = {
    send(msg: string) {
      sentMsg = msg;
    },
    close(code: number) {
      closedCode = code;
    }
  } as unknown as WebSocket;
  const hub = new RunnerHubDO({
    acceptWebSocket() {},
    getWebSockets() {
      return [fakeWs];
    },
    getTags() {
      return ['r1'];
    }
  } as unknown as DurableObjectState);
  hub.webSocketMessage(fakeWs, 'ping');
  assert.equal(sentMsg, 'pong');

  const connRes = (await (await hub.fetch(new Request('https://hub.internal/connected'))).json()) as {
    connected_runner_ids: string[];
  };
  assert.deepEqual(connRes.connected_runner_ids, ['r1']);

  // Pending RPC rejects immediately on webSocketError
  const rpcPromise = hub.fetch(
    new Request('https://hub.internal/rpc', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runner_id: 'r1', method: 'list_takes', params: {}, timeout_ms: 2000 })
    })
  );
  await new Promise((r) => setTimeout(r, 15));
  hub.webSocketError(fakeWs, new Error('reset'));
  assert.equal(closedCode, 1011);
  const rpcRes = await rpcPromise;
  assert.equal(rpcRes.status, 502);
});

async function setupFirebaseMock(projectId: string, uid: string, email: string) {
  const kp = await crypto.webcrypto.subtle.generateKey(
    { name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' },
    true,
    ['sign', 'verify']
  );
  const kid = `kid-${uid}`;
  const pubJwk = (await crypto.webcrypto.subtle.exportKey('jwk', kp.publicKey)) as JsonWebKey & { kid?: string };
  pubJwk.kid = kid;
  const nowSec = Math.floor(Date.now() / 1000);
  const b64u = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  const unsigned = `${b64u({ alg: 'RS256', kid })}.${b64u({
    aud: projectId,
    iss: `https://securetoken.google.com/${projectId}`,
    sub: uid,
    email,
    iat: nowSec - 5,
    exp: nowSec + 600
  })}`;
  const sigBuf = await crypto.webcrypto.subtle.sign(
    'RSASSA-PKCS1-v1_5',
    kp.privateKey,
    new TextEncoder().encode(unsigned)
  );
  const jwt = `${unsigned}.${Buffer.from(sigBuf).toString('base64url')}`;
  const origFetch = globalThis.fetch;
  clearWorkerJwksCacheForTest();
  globalThis.fetch = (async (input: string | URL | Request) => {
    const target = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (target.includes('securetoken@system.gserviceaccount.com')) {
      return new Response(JSON.stringify({ keys: [pubJwk] }), { status: 200 });
    }
    throw new Error(`Unexpected fetch in test: ${target}`);
  }) as typeof fetch;

  return {
    jwt,
    env: {
      RTI_ALLOW_TEST_AUTH: 'false',
      RTI_FIREBASE_PROJECT_ID: projectId,
      RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
    } satisfies Env,
    restore: () => {
      globalThis.fetch = origFetch;
      clearWorkerJwksCacheForTest();
    }
  };
}

test('terms acceptance validates payload, stores timestamp idempotently, and gates MCP', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-terms', 'uid-terms-1', 'creator@rti.example');
  try {
    // Public /api/terms returns waiver metadata
    const termsRes = await handleRequest(new Request('https://mcp.rti.example/api/terms'), fb.env, store);
    assert.equal(termsRes.status, 200);
    const termsJson = (await termsRes.json()) as { version: string; text: string };
    assert.equal(termsJson.version, CURRENT_TERMS_VERSION);
    assert.ok(termsJson.text.includes('ZERO LIABILITY'));

    // Before accepting: /mcp blocked with 403 terms_not_accepted
    const mcpBlocked = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(mcpBlocked.status, 403);
    assert.equal(((await mcpBlocked.json()) as { code: string }).code, 'terms_not_accepted');

    // Reject accepted: false and mismatched version
    const badAcc1 = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: false, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    assert.equal(badAcc1.status, 400);

    const badAcc2 = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: 'old-version' })
      }),
      fb.env,
      store
    );
    assert.equal(badAcc2.status, 400);

    // Accept Terms -> records timestamp & IP hash
    const okAcc = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${fb.jwt}`,
          'Content-Type': 'application/json',
          'cf-connecting-ip': '203.0.113.10',
          'user-agent': 'RTI-Test/1.0'
        },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    assert.equal(okAcc.status, 200);
    const accJson = (await okAcc.json()) as {
      accepted: boolean;
      accepted_at: number;
      accepted_at_iso: string;
      terms_version: string;
    };
    assert.equal(accJson.accepted, true);
    assert.equal(accJson.terms_version, CURRENT_TERMS_VERSION);
    assert.ok(accJson.accepted_at > 0);
    assert.ok(accJson.accepted_at_iso.endsWith('Z'));

    // Re-accept preserves initial timestamp idempotently
    const statusRes = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/status', {
        headers: { Authorization: `Bearer ${fb.jwt}` }
      }),
      fb.env,
      store
    );
    assert.equal(statusRes.status, 200);
    const statusJson = (await statusRes.json()) as { accepted: boolean; acceptance: { accepted_at: number } };
    assert.equal(statusJson.accepted, true);
    assert.equal(statusJson.acceptance.accepted_at, accJson.accepted_at);

    // Now /mcp succeeds
    const mcpOk = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(mcpOk.status, 200);
  } finally {
    fb.restore();
  }
});

test('MCP OAuth 2.1 end-to-end: discovery, dynamic register, authorize, PKCE token, MCP call, refresh rotation & revoke', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-oauth', 'uid-oauth-1', 'oauth@rti.example');
  try {
    // 1. Unauthenticated /mcp returns 401 with WWW-Authenticate resource_metadata
    const unauth = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(unauth.status, 401);
    const wwwAuth = unauth.headers.get('WWW-Authenticate') || '';
    assert.ok(wwwAuth.includes('resource_metadata="https://mcp.rti.example/.well-known/oauth-protected-resource"'));

    // 2. OAuth metadata endpoints
    const prRes = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource'),
      fb.env,
      store
    );
    assert.equal(prRes.status, 200);
    const prJson = (await prRes.json()) as { resource: string; authorization_servers: string[] };
    assert.equal(prJson.resource, 'https://mcp.rti.example/mcp');
    assert.deepEqual(prJson.authorization_servers, ['https://mcp.rti.example']);

    const asRes = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-authorization-server'),
      fb.env,
      store
    );
    assert.equal(asRes.status, 200);
    const asJson = (await asRes.json()) as {
      authorization_endpoint: string;
      token_endpoint: string;
      registration_endpoint: string;
      code_challenge_methods_supported: string[];
    };
    assert.equal(asJson.authorization_endpoint, 'https://mcp.rti.example/oauth/authorize');
    assert.deepEqual(asJson.code_challenge_methods_supported, ['S256']);

    // 3. Reject unsafe redirect_uris on dynamic registration
    const badReg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_name: 'Bad', redirect_uris: ['javascript:alert(1)'] })
      }),
      fb.env,
      store
    );
    assert.equal(badReg.status, 400);

    const regRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          client_name: 'Codex <Test>',
          redirect_uris: ['http://127.0.0.1:43210/callback']
        })
      }),
      fb.env,
      store
    );
    assert.equal(regRes.status, 201);
    const client = (await regRes.json()) as { client_id: string };
    assert.ok(client.client_id.startsWith('rti_client_'));

    // 4. PKCE S256 challenge & GET /oauth/authorize consent HTML (escaped)
    const verifier = 'verifier-secret-random-string-0123456789abcdef';
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');

    const authPageRes = await handleRequest(
      new Request(
        `https://mcp.rti.example/oauth/authorize?response_type=code&client_id=${encodeURIComponent(
          client.client_id
        )}&redirect_uri=${encodeURIComponent('http://127.0.0.1:43210/callback')}&code_challenge=${encodeURIComponent(
          challenge
        )}&code_challenge_method=S256&state=st_123`
      ),
      fb.env,
      store
    );
    assert.equal(authPageRes.status, 200);
    const authHtml = await authPageRes.text();
    assert.ok(authHtml.includes('Codex &lt;Test&gt;'));

    // 5. POST /oauth/approve blocked until Terms accepted
    const approvePayload = {
      client_id: client.client_id,
      redirect_uri: 'http://127.0.0.1:43210/callback',
      code_challenge: challenge,
      code_challenge_method: 'S256',
      state: 'st_123'
    };
    const appBeforeTerms = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(approvePayload)
      }),
      fb.env,
      store
    );
    assert.equal(appBeforeTerms.status, 403);

    // Accept Terms, then approve
    await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    const appRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(approvePayload)
      }),
      fb.env,
      store
    );
    assert.equal(appRes.status, 200);
    const { redirect_url } = (await appRes.json()) as { redirect_url: string };
    const parsedCb = new URL(redirect_url);
    const code = parsedCb.searchParams.get('code') || '';
    assert.ok(code.startsWith('rti_code_'));
    assert.equal(parsedCb.searchParams.get('state'), 'st_123');

    // 6. Exchange with wrong PKCE verifier fails (and consumes single-use code!)
    const badTok = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({
          grant_type: 'authorization_code',
          code,
          code_verifier: 'wrong-verifier',
          client_id: client.client_id,
          redirect_uri: 'http://127.0.0.1:43210/callback'
        }).toString()
      }),
      fb.env,
      store
    );
    assert.equal(badTok.status, 400);

    // Approve fresh code and exchange with valid PKCE verifier
    const appRes2 = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(approvePayload)
      }),
      fb.env,
      store
    );
    const code2 = new URL(((await appRes2.json()) as { redirect_url: string }).redirect_url).searchParams.get('code') || '';

    const tokRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({
          grant_type: 'authorization_code',
          code: code2,
          code_verifier: verifier,
          client_id: client.client_id,
          redirect_uri: 'http://127.0.0.1:43210/callback'
        }).toString()
      }),
      fb.env,
      store
    );
    assert.equal(tokRes.status, 200);
    const tokJson = (await tokRes.json()) as { access_token: string; refresh_token: string; expires_in: number };
    assert.ok(tokJson.access_token.startsWith('rti_at_'));
    assert.ok(tokJson.refresh_token.startsWith('rti_rt_'));

    // Replaying code2 fails
    const replay = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({
          grant_type: 'authorization_code',
          code: code2,
          code_verifier: verifier,
          client_id: client.client_id,
          redirect_uri: 'http://127.0.0.1:43210/callback'
        }).toString()
      }),
      fb.env,
      store
    );
    assert.equal(replay.status, 400);

    // 7. Call /mcp with OAuth access token
    const mcpRes = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${tokJson.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(mcpRes.status, 200);
    const mcpBody = (await mcpRes.json()) as { result: { tools: Array<{ name: string }> } };
    assert.equal(mcpBody.result.tools.length, 18);
    assert.ok(mcpBody.result.tools.some((t) => t.name === 'rti_generate_take'));
    assert.ok(mcpBody.result.tools.some((t) => t.name === 'rti_face_fix'));
    assert.ok(mcpBody.result.tools.some((t) => t.name === 'rti_prepare_webrtc_upload'));
    assert.ok(mcpBody.result.tools.some((t) => t.name === 'rti_inspect_take'));
    assert.ok(mcpBody.result.tools.some((t) => t.name === 'rti_stitch_takes'));

    // 8. Refresh token rotation invalidates old refresh token
    const refRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          grant_type: 'refresh_token',
          refresh_token: tokJson.refresh_token,
          client_id: client.client_id
        })
      }),
      fb.env,
      store
    );
    assert.equal(refRes.status, 200);
    const refJson = (await refRes.json()) as { access_token: string; refresh_token: string };
    assert.notEqual(refJson.refresh_token, tokJson.refresh_token);

    const oldRefReplay = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          grant_type: 'refresh_token',
          refresh_token: tokJson.refresh_token,
          client_id: client.client_id
        })
      }),
      fb.env,
      store
    );
    assert.equal(oldRefReplay.status, 400);

    // 9. Revoke new access token -> 401 on /mcp
    const revRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/revoke', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ token: refJson.access_token }).toString()
      }),
      fb.env,
      store
    );
    assert.equal(revRes.status, 200);

    const postRevoke = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${refJson.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(postRevoke.status, 401);
  } finally {
    fb.restore();
  }
});

test('Runner PKCE login redirect, session check, code minting, and exchange', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-runner', 'uid-runner-1', 'runner@rti.example');
  try {
    const verifier = 'runner-pkce-verifier-0123456789abcdef';
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');
    const loginRes = await handleRequest(
      new Request(
        `https://mcp.rti.example/login?runner_callback=http%3A%2F%2F127.0.0.1%3A13337%2Fauth%2Fcallback&code_challenge=${encodeURIComponent(challenge)}&state=st_r1`
      ),
      fb.env,
      store
    );
    assert.equal(loginRes.status, 302);
    const loginLoc = loginRes.headers.get('location') || '';
    assert.ok(loginLoc.includes('runner_callback='));
    assert.ok(loginLoc.includes('code_challenge='));

    await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );

    const sessRes = await handleRequest(
      new Request('https://mcp.rti.example/auth/session', {
        headers: { Authorization: `Bearer ${fb.jwt}` }
      }),
      fb.env,
      store
    );
    assert.equal(sessRes.status, 200);
    const sessJson = (await sessRes.json()) as { uid: string; terms_accepted: boolean; memberships: Array<{ tenant_id: string }> };
    assert.equal(sessJson.uid, 'uid-runner-1');
    assert.equal(sessJson.terms_accepted, true);
    assert.equal(sessJson.memberships[0].tenant_id, 'user:uid-runner-1');

    const codeRes = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-code', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ code_challenge: challenge, state: 'st_r1', refresh_token: 'fb-refresh-xyz' })
      }),
      fb.env,
      store
    );
    assert.equal(codeRes.status, 200);
    const { code } = (await codeRes.json()) as { code: string };
    assert.ok(code.startsWith('rti_rc_'));

    // Verify stored runner auth code encrypts tokens with AES-GCM (never plaintext)
    const rawMap = (store as unknown as { runnerAuthCodes: Map<string, { id_token: string; refresh_token: string }> }).runnerAuthCodes;
    const storedCodeRec = rawMap.get(await sha256Hex(code));
    assert.ok(storedCodeRec);
    assert.ok(storedCodeRec.id_token.startsWith('v1:'));
    assert.ok(storedCodeRec.refresh_token.startsWith('v1:'));
    assert.notEqual(storedCodeRec.id_token, fb.jwt);
    assert.notEqual(storedCodeRec.refresh_token, 'fb-refresh-xyz');

    const exRes = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-exchange', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, code_verifier: verifier, state: 'st_r1' })
      }),
      fb.env,
      store
    );
    assert.equal(exRes.status, 200);
    const exJson = (await exRes.json()) as {
      id_token: string;
      refresh_token: string;
      user_uid: string;
      tenant_id: string;
    };
    assert.equal(exJson.id_token, fb.jwt);
    assert.equal(exJson.refresh_token, 'fb-refresh-xyz');
    assert.equal(exJson.user_uid, 'uid-runner-1');
    assert.equal(exJson.tenant_id, 'user:uid-runner-1');
    assert.equal(rawMap.has(await sha256Hex(code)), false);

    // Replaying runner code must fail
    const replay = await handleRequest(
      new Request('https://mcp.rti.example/auth/runner-exchange', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code, code_verifier: verifier, state: 'st_r1' })
      }),
      fb.env,
      store
    );
    assert.equal(replay.status, 401);
  } finally {
    fb.restore();
  }
});

test('security regressions: concurrent refresh race, OAuth Terms bypass, security headers, DCR validation, JWKS flood & body limits', async () => {
  const store = new MemoryRtiStore();
  const fb = await setupFirebaseMock('rti-proj-sec', 'uid-sec-1', 'sec@rti.example');
  try {
    // 1. Userinfo in redirect_uri rejected, oversized registration body -> 413
    const userinfoReg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ redirect_uris: ['https://trusted.example@evil.example/cb'] })
      }),
      fb.env,
      store
    );
    assert.equal(userinfoReg.status, 400);

    const bigReg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_name: 'x'.repeat(20_000), redirect_uris: ['http://127.0.0.1:4100/cb'] })
      }),
      fb.env,
      store
    );
    assert.equal(bigReg.status, 413);

    // Register clean client
    const okReg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_name: 'SecTest', redirect_uris: ['http://127.0.0.1:4100/cb'] })
      }),
      fb.env,
      store
    );
    assert.equal(okReg.status, 201);
    const { client_id: clientId } = (await okReg.json()) as { client_id: string };

    // 2. /oauth/authorize enforces strict framing, CSP, Referrer-Policy, full redirect URI, and omits ACAO: *
    const verifier = 'sec-pkce-verifier-0123456789abcdef';
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');
    const authRes = await handleRequest(
      new Request(
        `https://mcp.rti.example/oauth/authorize?response_type=code&client_id=${encodeURIComponent(
          clientId
        )}&redirect_uri=${encodeURIComponent('http://127.0.0.1:4100/cb')}&code_challenge=${encodeURIComponent(
          challenge
        )}&code_challenge_method=S256&state=st_sec`
      ),
      fb.env,
      store
    );
    assert.equal(authRes.status, 200);
    assert.equal(authRes.headers.get('X-Frame-Options'), 'DENY');
    assert.equal(authRes.headers.get('Referrer-Policy'), 'no-referrer');
    assert.equal(authRes.headers.get('Access-Control-Allow-Origin'), null);
    assert.ok((authRes.headers.get('Content-Security-Policy') || '').includes("frame-ancestors 'none'"));
    const authBody = await authRes.text();
    assert.ok(authBody.includes('http://127.0.0.1:4100/cb'));

    // 3. Accept Terms via Firebase -> approve OAuth -> issue token pair -> block OAuth token on /api/terms/accept
    await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    const appRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${fb.jwt}`,
          'Content-Type': 'application/json',
          Origin: 'https://evil.example'
        },
        body: JSON.stringify({
          client_id: clientId,
          redirect_uri: 'http://127.0.0.1:4100/cb',
          code_challenge: challenge,
          code_challenge_method: 'S256',
          state: 'st_sec'
        })
      }),
      fb.env,
      store
    );
    assert.equal(appRes.status, 200);
    assert.equal(appRes.headers.get('Access-Control-Allow-Origin'), null);
    const code = new URL(((await appRes.json()) as { redirect_url: string }).redirect_url).searchParams.get('code') || '';

    const tokRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          grant_type: 'authorization_code',
          code,
          code_verifier: verifier,
          client_id: clientId,
          redirect_uri: 'http://127.0.0.1:4100/cb'
        })
      }),
      fb.env,
      store
    );
    assert.equal(tokRes.status, 200);
    const { access_token: at, refresh_token: rt } = (await tokRes.json()) as {
      access_token: string;
      refresh_token: string;
    };

    const oauthAcceptTerms = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${at}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      fb.env,
      store
    );
    assert.equal(oauthAcceptTerms.status, 403);

    // 4. Concurrent refresh token rotation race: strictly ONE wins
    const refReq = () =>
      handleRequest(
        new Request('https://mcp.rti.example/oauth/token', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ grant_type: 'refresh_token', refresh_token: rt, client_id: clientId })
        }),
        fb.env,
        store
      );
    const [rA, rB] = await Promise.all([refReq(), refReq()]);
    const statuses = [rA.status, rB.status].sort((x, y) => x - y);
    assert.deepEqual(statuses, [200, 400]);

    // 5. Invalid bearer on /mcp returns error="invalid_token" in WWW-Authenticate
    const badBearerMcp = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: 'Bearer rti_at_invalid_bogus', 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      fb.env,
      store
    );
    assert.equal(badBearerMcp.status, 401);
    assert.ok((badBearerMcp.headers.get('WWW-Authenticate') || '').includes('error="invalid_token"'));
  } finally {
    fb.restore();
  }
});

class MemoryKVNamespace {
  private readonly entries = new Map<string, { value: string; expiresAt: number | null; metadata?: unknown }>();

  private prune(key: string): { value: string; expiresAt: number | null; metadata?: unknown } | null {
    const rec = this.entries.get(key);
    if (!rec) return null;
    if (rec.expiresAt !== null && rec.expiresAt <= Math.floor(Date.now() / 1000)) {
      this.entries.delete(key);
      return null;
    }
    return rec;
  }

  async get(key: string, typeOrOpts?: string | { type?: string }): Promise<unknown> {
    const rec = this.prune(key);
    if (!rec) return null;
    const type = typeof typeOrOpts === 'string' ? typeOrOpts : typeOrOpts?.type || 'text';
    if (type === 'json') return JSON.parse(rec.value);
    if (type === 'arrayBuffer') return new TextEncoder().encode(rec.value).buffer;
    if (type === 'stream') return new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(rec.value)); c.close(); } });
    return rec.value;
  }

  async put(
    key: string,
    value: string | ArrayBuffer | ArrayBufferView,
    opts?: { expiration?: number; expirationTtl?: number; metadata?: unknown }
  ): Promise<void> {
    const str =
      typeof value === 'string'
        ? value
        : value instanceof ArrayBuffer
          ? new TextDecoder().decode(value)
          : new TextDecoder().decode(value);
    const now = Math.floor(Date.now() / 1000);
    const expiresAt = opts?.expiration
      ? opts.expiration
      : opts?.expirationTtl
        ? now + opts.expirationTtl
        : null;
    this.entries.set(key, { value: str, expiresAt, metadata: opts?.metadata });
  }

  async delete(key: string): Promise<void> {
    this.entries.delete(key);
  }

  async list(opts?: { prefix?: string; limit?: number; cursor?: string }) {
    const prefix = opts?.prefix || '';
    const limit = opts?.limit ?? 1000;
    const cursor = opts?.cursor;
    const matched: Array<{ name: string; expiration?: number; metadata?: unknown }> = [];
    for (const key of Array.from(this.entries.keys()).sort()) {
      if (!key.startsWith(prefix)) continue;
      if (cursor !== undefined && key <= cursor) continue;
      const rec = this.prune(key);
      if (!rec) continue;
      matched.push({ name: key, expiration: rec.expiresAt ?? undefined, metadata: rec.metadata });
      if (matched.length > limit) break;
    }
    const complete = matched.length <= limit;
    const slice = matched.slice(0, limit);
    return {
      keys: slice,
      list_complete: complete,
      cursor: complete ? undefined : slice[slice.length - 1]?.name
    };
  }

  async getWithMetadata(key: string, typeOrOpts?: string | { type?: string }) {
    const rec = this.prune(key);
    if (!rec) return { value: null, metadata: null };
    return { value: await this.get(key, typeOrOpts), metadata: rec.metadata ?? null };
  }
}

test('Cloudflare OAuthProvider + OAUTH_KV end-to-end: discovery, DCR, PKCE, scopes, refresh, revoke-all', async () => {
  const store = new MemoryRtiStore();
  const kv = new MemoryKVNamespace();
  const fb = await setupFirebaseMock('rti-proj-kv', 'kv-user-1', 'kv@example.com');
  const env: Env = {
    ...fb.env,
    RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example',
    OAUTH_KV: kv as unknown as KVNamespace
  };

  try {
    // 0. Healthz reports cloudflare-kv
    const hz = await handleRequest(new Request('https://mcp.rti.example/healthz'), env, store);
    assert.equal(hz.status, 200);
    const hzJson = (await hz.json()) as { oauth_provider: string };
    assert.equal(hzJson.oauth_provider, 'cloudflare-kv');

    // 1. Discovery endpoints
    const pr = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource'),
      env,
      store
    );
    assert.equal(pr.status, 200);
    const prJson = (await pr.json()) as { resource: string; authorization_servers: string[] };
    assert.equal(prJson.resource, 'https://mcp.rti.example/mcp');
    assert.ok(prJson.authorization_servers.includes('https://mcp.rti.example'));

    const asMeta = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-authorization-server'),
      env,
      store
    );
    assert.equal(asMeta.status, 200);
    const asJson = (await asMeta.json()) as {
      authorization_endpoint: string;
      token_endpoint: string;
      registration_endpoint: string;
      scopes_supported: string[];
    };
    assert.equal(asJson.authorization_endpoint, 'https://mcp.rti.example/oauth/authorize');
    assert.equal(asJson.token_endpoint, 'https://mcp.rti.example/oauth/token');
    assert.equal(asJson.registration_endpoint, 'https://mcp.rti.example/oauth/register');
    assert.ok(asJson.scopes_supported.includes('mcp:tools'));
    assert.ok(asJson.scopes_supported.includes('mcp:resources'));

    // 2. Dynamic Client Registration (public PKCE client)
    const regRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'cf-connecting-ip': '203.0.113.10' },
        body: JSON.stringify({
          client_name: 'KV Test MCP Client',
          redirect_uris: ['http://127.0.0.1:4200/cb'],
          token_endpoint_auth_method: 'none'
        })
      }),
      env,
      store
    );
    assert.equal(regRes.status, 201);
    const regJson = (await regRes.json()) as { client_id: string };
    assert.ok(regJson.client_id);

    // 3. Firebase user accepts Terms
    const idToken = fb.jwt;
    const accRes = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: { Authorization: `Bearer ${idToken}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      env,
      store
    );
    assert.equal(accRes.status, 200);

    // Helper to complete PKCE authorization for arbitrary scope
    const authorizeWithScope = async (scope: string) => {
      const verifier = 'kv-pkce-verifier-string-0123456789abcdefghijklmnopqrstuvwxyz';
      const challenge = await sha256Base64Url(verifier);
      const authzUrl =
        `https://mcp.rti.example/oauth/authorize?response_type=code&client_id=${encodeURIComponent(regJson.client_id)}` +
        `&redirect_uri=${encodeURIComponent('http://127.0.0.1:4200/cb')}` +
        `&code_challenge=${encodeURIComponent(challenge)}&code_challenge_method=S256` +
        `&scope=${encodeURIComponent(scope)}&state=kv-st-1`;
      const getRes = await handleRequest(new Request(authzUrl), env, store);
      assert.equal(getRes.status, 200);
      const html = await getRes.text();
      assert.ok(html.includes('KV Test MCP Client'));

      const appRes = await handleRequest(
        new Request('https://mcp.rti.example/oauth/approve', {
          method: 'POST',
          headers: { Authorization: `Bearer ${idToken}`, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            client_id: regJson.client_id,
            redirect_uri: 'http://127.0.0.1:4200/cb',
            code_challenge: challenge,
            code_challenge_method: 'S256',
            scope,
            state: 'kv-st-1'
          })
        }),
        env,
        store
      );
      assert.equal(appRes.status, 200);
      const { redirect_url } = (await appRes.json()) as { redirect_url: string };
      const code = new URL(redirect_url).searchParams.get('code')!;
      assert.ok(code);

      const tokRes = await handleRequest(
        new Request('https://mcp.rti.example/oauth/token', {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'cf-connecting-ip': '203.0.113.10' },
          body: new URLSearchParams({
            grant_type: 'authorization_code',
            code,
            code_verifier: verifier,
            client_id: regJson.client_id,
            redirect_uri: 'http://127.0.0.1:4200/cb'
          }).toString()
        }),
        env,
        store
      );
      assert.equal(tokRes.status, 200);
      return (await tokRes.json()) as { access_token: string; refresh_token: string; scope: string };
    };

    // 4. Full-scope flow -> tools/list returns 18 tools including rti_face_fix
    const fullTokens = await authorizeWithScope('mcp:tools mcp:resources');
    const toolsRes = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fullTokens.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })
      }),
      env,
      store
    );
    assert.equal(toolsRes.status, 200);
    const toolsBody = (await toolsRes.json()) as { result: { tools: Array<{ name: string }> } };
    assert.equal(toolsBody.result.tools.length, 18);
    assert.ok(toolsBody.result.tools.some((t) => t.name === 'rti_face_fix'));

    // 5. Refresh token rotation works
    const refreshRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'cf-connecting-ip': '203.0.113.10' },
        body: new URLSearchParams({
          grant_type: 'refresh_token',
          refresh_token: fullTokens.refresh_token,
          client_id: regJson.client_id
        }).toString()
      }),
      env,
      store
    );
    assert.equal(refreshRes.status, 200);
    const rotated = (await refreshRes.json()) as { access_token: string; refresh_token: string };
    assert.ok(rotated.access_token);
    assert.notEqual(rotated.access_token, fullTokens.access_token);

    // 6. Resources-only token -> tools/call rejected with 403 insufficient_scope, resources/list allowed
    const resOnly = await authorizeWithScope('mcp:resources');
    const deniedTools = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${resOnly.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'rti_list_runners', arguments: {} } })
      }),
      env,
      store
    );
    assert.equal(deniedTools.status, 403);
    const wwwScope = deniedTools.headers.get('WWW-Authenticate') || '';
    assert.ok(wwwScope.includes('insufficient_scope'));
    assert.ok(wwwScope.includes('mcp:tools'));

    const okResources = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${resOnly.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'resources/list', params: {} })
      }),
      env,
      store
    );
    assert.equal(okResources.status, 200);
    const resBody = (await okResources.json()) as { result?: { resources: unknown[] } };
    assert.ok(Array.isArray(resBody.result?.resources));

    // 7. POST /oauth/revoke-all revokes active user grants
    const revAllRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/revoke-all', {
        method: 'POST',
        headers: { Authorization: `Bearer ${idToken}` }
      }),
      env,
      store
    );
    assert.equal(revAllRes.status, 200);
    const revAllJson = (await revAllRes.json()) as { ok: boolean; revoked: number };
    assert.equal(revAllJson.ok, true);
    assert.ok(revAllJson.revoked >= 1);

    // Revoked token is now rejected on /mcp
    const afterRev = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${resOnly.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'resources/list', params: {} })
      }),
      env,
      store
    );
    assert.equal(afterRev.status, 401);

    // 8. DCR IP rate limit (20/hour) blocks 21st registration with 429
    let got429 = false;
    for (let i = 0; i < 21; i++) {
      const r = await handleRequest(
        new Request('https://mcp.rti.example/oauth/register', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'cf-connecting-ip': '203.0.113.99' },
          body: JSON.stringify({
            client_name: `Spam ${i}`,
            redirect_uris: ['http://127.0.0.1:4200/cb'],
            token_endpoint_auth_method: 'none'
          })
        }),
        env,
        store
      );
      if (r.status === 429) {
        got429 = true;
        break;
      }
    }
    assert.equal(got429, true);
  } finally {
    fb.restore();
  }
});

test('security review regressions: H1-H5, M1-M4, L2-L5 across KV and D1 fallback modes', async () => {
  const store = new MemoryRtiStore();
  const kv = new MemoryKVNamespace();
  const fb = await setupFirebaseMock('rti-proj-sec-rev', 'uid.with.dots', 'dots@example.com');
  const kvEnv: Env = {
    ...fb.env,
    RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example',
    OAUTH_KV: kv as unknown as KVNamespace
  };
  const d1Env: Env = {
    ...fb.env,
    RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
  };

  try {
    // H1: X-Forwarded-Host / X-Forwarded-Proto are ignored when RTI_PUBLIC_BASE_URL is unset
    const noBaseEnv: Env = {
      RTI_ALLOW_TEST_AUTH: 'false',
      RTI_FIREBASE_PROJECT_ID: 'rti-proj-sec-rev',
      OAUTH_KV: kv as unknown as KVNamespace
    };
    const h1Res = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource', {
        headers: { 'X-Forwarded-Host': 'evil.example', 'X-Forwarded-Proto': 'http' }
      }),
      noBaseEnv,
      store
    );
    assert.equal(h1Res.status, 200);
    const h1Json = (await h1Res.json()) as { resource: string; authorization_servers: string[] };
    assert.equal(h1Json.resource, 'https://mcp.rti.example/mcp');
    assert.deepEqual(h1Json.authorization_servers, ['https://mcp.rti.example']);

    // L3: protected-resource metadata gates methods and /mcp advertises scopes_supported
    const prPost = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource', { method: 'POST' }),
      kvEnv,
      store
    );
    assert.equal(prPost.status, 405);
    const prHead = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource', { method: 'HEAD' }),
      kvEnv,
      store
    );
    assert.equal(prHead.status, 200);
    assert.equal(await prHead.text(), '');
    const prMcp = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/oauth-protected-resource/mcp'),
      kvEnv,
      store
    );
    assert.equal(prMcp.status, 200);
    const prMcpJson = (await prMcp.json()) as { scopes_supported?: string[] };
    assert.deepEqual(prMcpJson.scopes_supported, ['mcp:tools', 'mcp:resources']);

    // H2: /.well-known/openid-configuration matches OAuthProvider (revocation_endpoint = /oauth/token)
    const oidcRes = await handleRequest(
      new Request('https://mcp.rti.example/.well-known/openid-configuration'),
      kvEnv,
      store
    );
    assert.equal(oidcRes.status, 200);
    const oidcJson = (await oidcRes.json()) as { revocation_endpoint: string };
    assert.equal(oidcJson.revocation_endpoint, 'https://mcp.rti.example/oauth/token');

    // M4: /oauth/register > 16 KiB returns 413 in KV mode & Retry-After exposed in CORS
    const bigKvReg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'cf-connecting-ip': '203.0.113.50' },
        body: JSON.stringify({ client_name: 'a'.repeat(20_000), redirect_uris: ['http://127.0.0.1:4200/cb'] })
      }),
      kvEnv,
      store
    );
    assert.equal(bigKvReg.status, 413);
    assert.ok((bigKvReg.headers.get('Access-Control-Expose-Headers') || '').includes('Retry-After'));

    // H4: trailing slash /oauth/register/ routes to OAuthProvider (NOT D1 legacy client)
    const regSlashRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'cf-connecting-ip': '203.0.113.51' },
        body: JSON.stringify({
          client_name: 'Slash Client',
          redirect_uris: ['http://127.0.0.1:4200/cb'],
          token_endpoint_auth_method: 'none'
        })
      }),
      kvEnv,
      store
    );
    assert.equal(regSlashRes.status, 201);
    const kvClient = (await regSlashRes.json()) as { client_id: string };
    assert.equal(kvClient.client_id.startsWith('rti_client_'), false);

    // Accept Terms for uid.with.dots
    const accRes = await handleRequest(
      new Request('https://mcp.rti.example/api/terms/accept', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${fb.jwt}`,
          'Content-Type': 'application/json',
          Origin: 'http://localhost:3000'
        },
        body: JSON.stringify({ accepted: true, terms_version: CURRENT_TERMS_VERSION })
      }),
      kvEnv,
      store
    );
    assert.equal(accRes.status, 200);
    // L2: localhost HTTP origin is NOT echoed in production mode
    assert.equal(accRes.headers.get('Access-Control-Allow-Origin'), null);

    // H5: state > 512 chars rejected with 400
    const verifier = 'sec-rev-pkce-verifier-0123456789abcdefghijklmnopqrstuvwxyz';
    const challenge = await sha256Base64Url(verifier);
    const longStateRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          client_id: kvClient.client_id,
          redirect_uri: 'http://127.0.0.1:4200/cb',
          code_challenge: challenge,
          code_challenge_method: 'S256',
          state: 's'.repeat(513)
        })
      }),
      kvEnv,
      store
    );
    assert.equal(longStateRes.status, 400);

    // H5: tampered oauth_request.issuer/resource ignored, RFC 8252 dynamic loopback port allowed
    const appRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          client_id: kvClient.client_id,
          redirect_uri: 'http://127.0.0.1:49999/cb',
          code_challenge: challenge,
          code_challenge_method: 'S256',
          scope: 'mcp:tools mcp:resources',
          state: 'rfc8252-st',
          oauth_request: {
            issuer: 'https://evil-issuer.example',
            resource: 'https://evil-resource.example/mcp'
          }
        })
      }),
      kvEnv,
      store
    );
    assert.equal(appRes.status, 200);
    const cbUrl = new URL(((await appRes.json()) as { redirect_url: string }).redirect_url);
    assert.equal(cbUrl.port, '49999');
    assert.equal(cbUrl.searchParams.get('iss'), 'https://mcp.rti.example');
    const code = cbUrl.searchParams.get('code')!;

    // H4: trailing slash /oauth/token/ works through OAuthProvider
    const tokRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'cf-connecting-ip': '203.0.113.52' },
        body: new URLSearchParams({
          grant_type: 'authorization_code',
          code,
          code_verifier: verifier,
          client_id: kvClient.client_id,
          redirect_uri: 'http://127.0.0.1:49999/cb'
        }).toString()
      }),
      kvEnv,
      store
    );
    assert.equal(tokRes.status, 200);
    const kvTok = (await tokRes.json()) as { access_token: string };
    // M1: KV token for uid.with.dots contains dots and must NOT be misrouted as a Firebase JWT
    assert.equal(kvTok.access_token.split('.').length >= 3 || kvTok.access_token.includes(':'), true);

    // M1: GET /mcp returns 405; POST /mcp/extra returns 404
    const getMcp = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'GET',
        headers: { Authorization: `Bearer ${kvTok.access_token}` }
      }),
      kvEnv,
      store
    );
    assert.equal(getMcp.status, 405);
    assert.equal(getMcp.headers.get('Allow'), 'POST, OPTIONS');

    const extraMcp = await handleRequest(
      new Request('https://mcp.rti.example/mcp/extra', {
        method: 'POST',
        headers: { Authorization: `Bearer ${kvTok.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' })
      }),
      kvEnv,
      store
    );
    assert.equal(extraMcp.status, 404);

    // M2: method "constructor" does not hit Object.prototype -> returns JSON-RPC -32601
    const ctorMcp = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${kvTok.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 9, method: 'constructor', params: {} })
      }),
      kvEnv,
      store
    );
    assert.equal(ctorMcp.status, 200);
    const ctorBody = (await ctorMcp.json()) as { error?: { code: number } };
    assert.equal(ctorBody.error?.code, -32601);

    // H2: POST /oauth/revoke (JSON body) revokes KV token -> /mcp returns 401
    const revRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/revoke', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'cf-connecting-ip': '203.0.113.53' },
        body: JSON.stringify({ token: kvTok.access_token, client_id: kvClient.client_id })
      }),
      kvEnv,
      store
    );
    assert.equal(revRes.status, 200);
    const afterKvRev = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${kvTok.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 10, method: 'tools/list' })
      }),
      kvEnv,
      store
    );
    assert.equal(afterKvRev.status, 401);

    // H3 & M3: D1 fallback mode enforces scope (403 insufficient_scope) & supports revoke-all
    const d1Reg = await handleRequest(
      new Request('https://mcp.rti.example/oauth/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_name: 'D1 Client', redirect_uris: ['http://127.0.0.1:4300/cb'] })
      }),
      d1Env,
      store
    );
    const d1Client = (await d1Reg.json()) as { client_id: string };
    const d1App = await handleRequest(
      new Request('https://mcp.rti.example/oauth/approve', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          client_id: d1Client.client_id,
          redirect_uri: 'http://127.0.0.1:4300/cb',
          code_challenge: challenge,
          code_challenge_method: 'S256',
          scope: 'mcp:resources'
        })
      }),
      d1Env,
      store
    );
    const d1Code = new URL(((await d1App.json()) as { redirect_url: string }).redirect_url).searchParams.get('code')!;
    const d1TokRes = await handleRequest(
      new Request('https://mcp.rti.example/oauth/token', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({
          grant_type: 'authorization_code',
          code: d1Code,
          code_verifier: verifier,
          client_id: d1Client.client_id,
          redirect_uri: 'http://127.0.0.1:4300/cb'
        }).toString()
      }),
      d1Env,
      store
    );
    const d1Tok = (await d1TokRes.json()) as { access_token: string };

    // H3: D1 resources-only token denied tools/list with 403 insufficient_scope
    const d1Denied = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${d1Tok.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 11, method: 'tools/list' })
      }),
      d1Env,
      store
    );
    assert.equal(d1Denied.status, 403);
    assert.ok((d1Denied.headers.get('WWW-Authenticate') || '').includes('insufficient_scope'));

    // H4: legacy D1 rti_at_ token rejected when OAUTH_KV is bound
    const d1InKvMode = await handleRequest(
      new Request('https://mcp.rti.example/takes', {
        headers: { Authorization: `Bearer ${d1Tok.access_token}` }
      }),
      kvEnv,
      store
    );
    assert.equal(d1InKvMode.status, 401);

    // M3: D1 fallback POST /oauth/revoke-all returns 200 and revokes D1 tokens
    const d1RevAll = await handleRequest(
      new Request('https://mcp.rti.example/oauth/revoke-all', {
        method: 'POST',
        headers: { Authorization: `Bearer ${fb.jwt}` }
      }),
      d1Env,
      store
    );
    assert.equal(d1RevAll.status, 200);
    const d1RevAllJson = (await d1RevAll.json()) as { ok: boolean; revoked: number; failed: number; has_more: boolean };
    assert.equal(d1RevAllJson.ok, true);
    assert.ok(d1RevAllJson.revoked >= 1);
    assert.equal(d1RevAllJson.failed, 0);
    assert.equal(d1RevAllJson.has_more, false);

    const afterD1RevAll = await handleRequest(
      new Request('https://mcp.rti.example/mcp', {
        method: 'POST',
        headers: { Authorization: `Bearer ${d1Tok.access_token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 12, method: 'resources/list' })
      }),
      d1Env,
      store
    );
    assert.equal(afterD1RevAll.status, 401);
  } finally {
    fb.restore();
  }
});
