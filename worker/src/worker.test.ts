import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import { RunnerHubDO } from './hub.ts';
import { clearWorkerJwksCacheForTest, handleRequest } from './index.ts';
import { D1RtiStore, MemoryRtiStore } from './store.ts';
import type { Env } from './types.ts';

const testEnv: Env = {
  RTI_ALLOW_TEST_AUTH: 'true',
  RTI_PUBLIC_BASE_URL: 'https://mcp.rti.example'
};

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

test('end-to-end runner registration, MCP queue, poll, and completion', async () => {
  const store = new MemoryRtiStore();

  const regRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
      body: JSON.stringify({ id: 'spark-head', name: 'spark-head', inventory: [{ model_id: 'sensenova-u1.6-8b-mot' }] })
    }),
    testEnv,
    store
  );
  assert.equal(regRes.status, 201);

  const gen = await callMcp(store, 'tools/call', {
    name: 'rti_generate_image',
    arguments: { prompt: 'astronaut facing a black hole', fast_lora: '8step', runner_id: 'spark-head' }
  });
  const genData = JSON.parse(gen.result.content[0].text);
  assert.equal(genData.take.status, 'queued');

  const pollRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/spark-head/inbox', {
      headers: { Authorization: 'Bearer test-token' }
    }),
    testEnv,
    store
  );
  const pollJson = (await pollRes.json()) as { job: { id: string; take_id: string } };
  assert.equal(pollJson.job.take_id, genData.take.id);

  const compRes = await handleRequest(
    new Request(`https://mcp.rti.example/jobs/${pollJson.job.id}/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer test-token' },
      body: JSON.stringify({ status: 'completed', asset: 'sensenova_test.png', elapsed_seconds: 9.2 })
    }),
    testEnv,
    store
  );
  assert.equal(compRes.status, 200);

  const status = await callMcp(store, 'tools/call', {
    name: 'rti_get_job_status',
    arguments: { id: genData.take.id }
  });
  const stData = JSON.parse(status.result.content[0].text);
  assert.equal(stData.take.status, 'completed');
  assert.equal(stData.asset_url, 'https://mcp.rti.example/assets/sensenova_test.png');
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

  // 2. Idle runner inbox returns retry_after_ms: 15000 + Retry-After: 15
  const idleRes = await handleRequest(
    new Request('https://mcp.rti.example/runners/r-idle/inbox', {
      headers: { Authorization: 'Bearer test-token' }
    }),
    limitedEnv,
    store
  );
  assert.equal(idleRes.status, 200);
  assert.equal(idleRes.headers.get('Retry-After'), '15');
  const idleJson = (await idleRes.json()) as { job: unknown; retry_after_ms: number };
  assert.equal(idleJson.job, null);
  assert.equal(idleJson.retry_after_ms, 15000);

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
    const r1 = await handleRequest(
      new Request('https://mcp.rti.example/takes', {
        headers: { Authorization: `Bearer ${k1.jwt}`, 'x-rti-tenant-id': 'spoofed-tenant' }
      }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(r1.status, 200);

    // Rotate server JWKS to kid-2 while cache still holds kid-1; worker must refresh & verify kid-2
    activeKey = k2.pubJwk;
    const r2 = await handleRequest(
      new Request('https://mcp.rti.example/takes', { headers: { Authorization: `Bearer ${k2.jwt}` } }),
      { RTI_ALLOW_TEST_AUTH: 'false', RTI_FIREBASE_PROJECT_ID: 'rti-proj-1' },
      store
    );
    assert.equal(r2.status, 200);
  } finally {
    globalThis.fetch = origFetch;
    clearWorkerJwksCacheForTest();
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

test('runner REST parity, safetensors allowlist, D1 CAS retry, and RunnerHubDO websocket lifecycle', async () => {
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

  // Enqueue job via MCP, read non-destructive /inbox, ack via /ack, report via /messages (idempotent)
  await handleRequest(
    new Request('https://mcp.rti.example/mcp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: { name: 'rti_generate_music', arguments: { prompt: 'Dramatic cello theme', runner_id: 'r1' } }
      })
    }),
    testEnv,
    store
  );

  const inbox1 = (await (
    await handleRequest(
      new Request('https://mcp.rti.example/runners/r1/inbox', {
        headers: { Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' }
      }),
      testEnv,
      store
    )
  ).json()) as { jobs: Array<{ id: string; take_id: string }> };
  assert.equal(inbox1.jobs.length, 1);

  const ackRes = (await (
    await handleRequest(
      new Request('https://mcp.rti.example/runners/r1/ack', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
        body: JSON.stringify({ job_ids: [inbox1.jobs[0].id], message_ids: [] })
      }),
      testEnv,
      store
    )
  ).json()) as { jobs_acked: number };
  assert.equal(ackRes.jobs_acked, 1);

  const msgReq = () =>
    handleRequest(
      new Request('https://mcp.rti.example/runners/r1/messages', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer a', 'x-rti-tenant-id': 't1' },
        body: JSON.stringify({
          client_message_id: 'dedup-1',
          kind: 'job_complete',
          payload: { job_id: inbox1.jobs[0].id, asset_id: 'score.wav' }
        })
      }),
      testEnv,
      store
    );
  const m1 = (await (await msgReq()).json()) as { created: boolean };
  const m2 = (await (await msgReq()).json()) as { created: boolean };
  assert.equal(m1.created, true);
  assert.equal(m2.created, false);

  // D1RtiStore mock verifying CAS retry on pollJobForRunner
  let updateAttempt = 0;
  let takeUpdated = false;
  const mockD1 = {
    prepare(sql: string) {
      return {
        _args: [] as unknown[],
        bind(...args: unknown[]) {
          this._args = args;
          return this;
        },
        async first<T>() {
          if (sql.includes('FROM jobs')) {
            return {
              id: updateAttempt === 0 ? 'job-stale' : 'job-fresh',
              tenant_id: 't1',
              runner_id: null,
              take_id: 'take-fresh',
              job_type: 'generate_take',
              status: 'queued',
              priority: 0,
              payload_json: '{}',
              created_at: 1,
              updated_at: 1
            } as T;
          }
          return null;
        },
        async run() {
          if (sql.startsWith("UPDATE jobs SET status = 'running'")) {
            updateAttempt += 1;
            return { meta: { changes: updateAttempt === 1 ? 0 : 1 } };
          }
          if (sql.startsWith("UPDATE takes SET status = 'generating'")) {
            takeUpdated = true;
          }
          return { meta: { changes: 1 } };
        },
        async all() {
          return { results: [] };
        }
      };
    },
    async batch() {
      return [];
    }
  } as unknown as D1Database;

  const d1Store = new D1RtiStore(mockD1);
  const claimed = await d1Store.pollJobForRunner('t1', 'r1');
  assert.equal(updateAttempt, 2);
  assert.equal(claimed?.id, 'job-fresh');
  assert.equal(takeUpdated, true);

  // RunnerHubDO webSocketMessage/webSocketError smoke check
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
    }
  } as unknown as DurableObjectState);
  hub.webSocketMessage(fakeWs, 'ping');
  assert.equal(sentMsg, 'pong');
  const notifyRes = await hub.fetch(
    new Request('https://hub.internal/notify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ event: 'job_available', take_id: 't-1' })
    })
  );
  assert.equal(notifyRes.status, 200);
  hub.webSocketError(fakeWs, new Error('reset'));
  assert.equal(closedCode, 1011);
});
