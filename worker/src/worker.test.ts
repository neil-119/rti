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

test('POST /api/signup validates input, hashes password, and blocks duplicates', async () => {
  const store = new MemoryRtiStore();

  const badRes = await handleRequest(
    new Request('https://rti.ai/api/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Ada', email: 'ada@rti.ai', password: 'short' })
    }),
    testEnv,
    store
  );
  assert.equal(badRes.status, 400);

  const okRes = await handleRequest(
    new Request('https://rti.ai/api/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Ada', email: 'Ada@RTI.ai', password: 'correct-horse-battery', gpu: 'RTX 5090' })
    }),
    testEnv,
    store
  );
  assert.equal(okRes.status, 201);
  const okJson = (await okRes.json()) as { ok: boolean; user: { email: string; password_hash?: string } };
  assert.equal(okJson.ok, true);
  assert.equal(okJson.user.email, 'ada@rti.ai');
  assert.equal(okJson.user.password_hash, undefined);

  const dupRes = await handleRequest(
    new Request('https://rti.ai/api/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Ada', email: 'ada@rti.ai', password: 'another-strong-password' })
    }),
    testEnv,
    store
  );
  assert.equal(dupRes.status, 409);
});
