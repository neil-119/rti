import assert from 'node:assert/strict';
import test from 'node:test';
import { handleRequest } from './index.ts';
import { MemoryRtiStore } from './store.ts';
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
  assert.ok(blocked.error.message.includes('strictly prohibited'));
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
