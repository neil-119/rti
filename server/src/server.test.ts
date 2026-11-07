import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { after, before, describe, it } from 'node:test';
import { RtiDatabase, validateSafetensorsPolicy } from './db.js';
import { createRtiServer } from './index.js';

describe('RTI Agent-First Control-Plane & MCP Server (SQLite)', () => {
  let baseUrl = '';
  let closeServer: () => Promise<void>;
  let db: RtiDatabase;

  before(async () => {
    db = new RtiDatabase(':memory:');
    const { server } = createRtiServer(db);
    await new Promise<void>((resolve) => {
      server.listen(0, '127.0.0.1', () => resolve());
    });
    const addr = server.address();
    assert(addr && typeof addr === 'object');
    baseUrl = `http://127.0.0.1:${addr.port}`;
    closeServer = () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
  });

  after(async () => {
    if (closeServer) await closeServer();
  });

  it('strictly enforces the .safetensors-only Model Weight File Format Policy', () => {
    assert.equal(validateSafetensorsPolicy('minimax_h3_dit_fl2va_int8.safetensors').valid, true);
    for (const prohibited of ['model.ckpt', 'weights.pt', 'pytorch_model.bin', ' checkpoint.pth', 'data.pickle']) {
      const res = validateSafetensorsPolicy(prohibited);
      assert.equal(res.valid, false, `Expected ${prohibited} to be rejected`);
    }
  });

  it('supports PKCE runner authentication and session bootstrap', async () => {
    const sessRes = await fetch(`${baseUrl}/auth/session`, {
      headers: { Authorization: 'Bearer test-token:director-user' }
    });
    assert.equal(sessRes.status, 200);
    const sess = (await sessRes.json()) as { uid: string; memberships: Array<{ tenant_id: string }> };
    assert.equal(sess.uid, 'director-user');
    assert.ok(sess.memberships.length >= 1);

    const verifier = 'my-pkce-verifier-string-1234567890';
    const challenge = crypto.createHash('sha256').update(verifier).digest('base64url');

    const codeRes = await fetch(`${baseUrl}/auth/runner-code`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer test-token:director-user'
      },
      body: JSON.stringify({ code_challenge: challenge, state: 'state-xyz' })
    });
    assert.equal(codeRes.status, 200);
    const { code } = (await codeRes.json()) as { code: string };
    assert.ok(code);

    const exRes = await fetch(`${baseUrl}/auth/runner-exchange`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code, code_verifier: verifier, state: 'state-xyz' })
    });
    assert.equal(exRes.status, 200);
    const exchanged = (await exRes.json()) as { id_token: string; user_uid: string };
    assert.equal(exchanged.user_uid, 'director-user');
    assert.equal(exchanged.id_token, 'test-token:director-user');
  });

  it('rejects runner registration containing prohibited legacy weight formats and accepts .safetensors', async () => {
    const badRes = await fetch(`${baseUrl}/runners/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Unsafe Runner',
        inventory: [{ model_id: 'legacy_model.ckpt', quantization: 'fp16', size_bytes: 1000, status: 'ready' }]
      })
    });
    assert.equal(badRes.status, 400);

    const okRes = await fetch(`${baseUrl}/runners/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'RTX-5090-Local-Runner',
        capabilities: { gpu: 'NVIDIA GeForce RTX 5090', vram_gb: 32 },
        inventory: [
          {
            model_id: 'minimax_h3_dit_fl2va_int8.safetensors',
            quantization: 'int8',
            size_bytes: 19_000_000_000,
            status: 'ready'
          }
        ]
      })
    });
    assert.equal(okRes.status, 201);
    const { runner } = (await okRes.json()) as { runner: { id: string; name: string } };
    assert.equal(runner.name, 'RTX-5090-Local-Runner');
  });

  it('dispatches takes via MCP tools/call and completes full Runner inbox -> ack -> messages lifecycle', async () => {
    const runners = db.listRunners();
    assert.ok(runners.length >= 1);
    const runnerId = runners[0].id;

    // 1. Call MCP rti_generate_take
    const mcpRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'Shot 1 - Opening Pitch',
            prompt: 'Act 1: Cartoon speaker talks -> Act 2: Pokeball bursts -> Act 3: Pikachu lands',
            model_id: 'minimax-h3-fl2va-int8.safetensors',
            reference_image_paths: ['trump_cartoon_pokemon_ref.png'],
            reference_audio_path: 'trump_pokemon_8s_audio.wav'
          }
        }
      })
    });
    assert.equal(mcpRes.status, 200);
    const mcpJson = (await mcpRes.json()) as {
      result: { structuredContent: { take: { id: string }; job: { id: string } } };
    };
    const takeId = mcpJson.result.structuredContent.take.id;
    const jobId = mcpJson.result.structuredContent.job.id;
    assert.ok(takeId);
    assert.ok(jobId);

    // 2. Runner polls /runners/:id/inbox
    const inboxRes = await fetch(`${baseUrl}/runners/${runnerId}/inbox?timeout_ms=100`);
    assert.equal(inboxRes.status, 200);
    const inbox = (await inboxRes.json()) as { jobs: Array<{ id: string }>; messages: unknown[] };
    assert.ok(inbox.jobs.some((j) => j.id === jobId));

    // 3. Runner acknowledges job
    const ackRes = await fetch(`${baseUrl}/runners/${runnerId}/ack`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_ids: [jobId], message_ids: [] })
    });
    assert.equal(ackRes.status, 200);
    const ackJson = (await ackRes.json()) as { jobs_acked: number };
    assert.equal(ackJson.jobs_acked, 1);

    // 4. Runner sends job_progress then job_complete
    await fetch(`${baseUrl}/runners/${runnerId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_message_id: 'msg-progress-1',
        kind: 'job_progress',
        payload: { job_id: jobId, take_id: takeId, progress: 55, stage: 'Denoising Window 2/3' }
      })
    });

    const completeRes = await fetch(`${baseUrl}/runners/${runnerId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_message_id: 'msg-complete-1',
        kind: 'job_complete',
        payload: { job_id: jobId, take_id: takeId, asset_id: 'trump_cartoon_pokemon_ref.png' }
      })
    });
    assert.equal(completeRes.status, 201);

    // 5. Verify status via MCP rti_get_job_status
    const statusRpc = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: { name: 'rti_get_job_status', arguments: { id: takeId } }
      })
    });
    const statusJson = (await statusRpc.json()) as {
      result: { structuredContent: { take: { status: string; progress: number; image: string } } };
    };
    assert.equal(statusJson.result.structuredContent.take.status, 'completed');
    assert.equal(statusJson.result.structuredContent.take.progress, 100);
    assert.equal(statusJson.result.structuredContent.take.image, 'trump_cartoon_pokemon_ref.png');
  });

  it('serves interactive Generative UI widgets (take-config, take-player, sequence-stitcher)', async () => {
    for (const path of ['/widgets/take-config', '/widgets/take-player', '/widgets/sequence-stitcher']) {
      const res = await fetch(`${baseUrl}${path}`);
      assert.equal(res.status, 200);
      const html = await res.text();
      assert.ok(html.includes('<!DOCTYPE html>'));
    }
  });
});
