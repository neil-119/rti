import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { RtiDatabase, validateSafetensorsPolicy } from './db.js';
import { createRtiServer } from './index.js';
import { getStitchedOutputDir } from './stitcher.js';

describe('RTI Agent-First Control-Plane & MCP Server (SQLite)', () => {
  let baseUrl = '';
  let closeServer: () => Promise<void>;
  let db: RtiDatabase;
  let testTakeId = '';
  let testRunnerId = '';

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
    testRunnerId = runner.id;
  });

  it('supports drag-and-drop asset upload via PUT /runners/local/assets/:asset_id', async () => {
    const assetId = `test_upload_${Date.now()}.png`;
    const dummyBytes = Buffer.from('fake-png-image-binary-data');

    const res = await fetch(`${baseUrl}/runners/local/assets/${encodeURIComponent(assetId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'image/png' },
      body: dummyBytes
    });
    assert.equal(res.status, 201);
    const json = (await res.json()) as { asset_id: string; size_bytes: number; url: string };
    assert.equal(json.asset_id, assetId);
    assert.equal(json.size_bytes, dummyBytes.length);

    // Verify it is readable via GET /assets/:asset_id
    const getRes = await fetch(`${baseUrl}/assets/${encodeURIComponent(assetId)}`);
    assert.equal(getRes.status, 200);
    const readBytes = Buffer.from(await getRes.arrayBuffer());
    assert.equal(readBytes.toString(), 'fake-png-image-binary-data');
  });

  it('dispatches takes via MCP tools/call and completes full Runner inbox -> ack -> messages lifecycle', async () => {
    assert.ok(testRunnerId);

    // 1. Call MCP rti_generate_take with aspect ratio and camera movement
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
            aspect_ratio: '16:9',
            camera_movement: 'pan_right',
            duration_sec: 6,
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
    testTakeId = mcpJson.result.structuredContent.take.id;
    const jobId = mcpJson.result.structuredContent.job.id;
    assert.ok(testTakeId);
    assert.ok(jobId);

    // 2. Runner polls /runners/:id/inbox
    const inboxRes = await fetch(`${baseUrl}/runners/${testRunnerId}/inbox?timeout_ms=100`);
    assert.equal(inboxRes.status, 200);
    const inbox = (await inboxRes.json()) as { jobs: Array<{ id: string }>; messages: unknown[] };
    assert.ok(inbox.jobs.some((j) => j.id === jobId));

    // 3. Runner acknowledges job
    const ackRes = await fetch(`${baseUrl}/runners/${testRunnerId}/ack`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_ids: [jobId], message_ids: [] })
    });
    assert.equal(ackRes.status, 200);
    const ackJson = (await ackRes.json()) as { jobs_acked: number };
    assert.equal(ackJson.jobs_acked, 1);

    // 4. Runner sends job_progress then job_complete with output asset
    await fetch(`${baseUrl}/runners/${testRunnerId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_message_id: 'msg-progress-1',
        kind: 'job_progress',
        payload: { job_id: jobId, take_id: testTakeId, progress: 55, stage: 'Denoising Window 2/3' }
      })
    });

    // Create a dummy completed MP4 asset so last-frame & stitch tests can operate on it
    const dummyMp4Name = `take_${Date.now()}.mp4`;
    const dummyMp4Path = path.join(getStitchedOutputDir(), dummyMp4Name);
    fs.writeFileSync(dummyMp4Path, Buffer.from('fake-mp4-data'));

    const completeRes = await fetch(`${baseUrl}/runners/${testRunnerId}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        client_message_id: 'msg-complete-1',
        kind: 'job_complete',
        payload: { job_id: jobId, take_id: testTakeId, asset_id: dummyMp4Name }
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
        params: { name: 'rti_get_job_status', arguments: { id: testTakeId } }
      })
    });
    const statusJson = (await statusRpc.json()) as {
      result: { structuredContent: { take: { status: string; progress: number; image: string } } };
    };
    assert.equal(statusJson.result.structuredContent.take.status, 'completed');
    assert.equal(statusJson.result.structuredContent.take.progress, 100);
    assert.equal(statusJson.result.structuredContent.take.image, dummyMp4Name);
  });

  it('supports MCP resources/list and resources/read protocol endpoints', async () => {
    // 1. resources/list
    const listRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 10,
        method: 'resources/list'
      })
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as {
      result: { resources: Array<{ uri: string; name: string }> };
    };
    assert.ok(listJson.result.resources.some((r) => r.uri === 'rti://runners'));
    assert.ok(listJson.result.resources.some((r) => r.uri === 'rti://takes'));
    assert.ok(listJson.result.resources.some((r) => r.uri === 'rti://catalog'));

    // 2. resources/read rti://catalog
    const readCat = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 11,
        method: 'resources/read',
        params: { uri: 'rti://catalog' }
      })
    });
    assert.equal(readCat.status, 200);
    const readCatJson = (await readCat.json()) as {
      result: { contents: Array<{ uri: string; text: string }> };
    };
    assert.equal(readCatJson.result.contents[0].uri, 'rti://catalog');
    assert.ok(readCatJson.result.contents[0].text.includes('minimax-h3'));

    // 3. resources/read rti://takes
    const readTakes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 12,
        method: 'resources/read',
        params: { uri: 'rti://takes' }
      })
    });
    assert.equal(readTakes.status, 200);
    const readTakesJson = (await readTakes.json()) as {
      result: { contents: Array<{ uri: string; text: string }> };
    };
    assert.ok(readTakesJson.result.contents[0].text.includes(testTakeId));
  });

  it('supports MCP Server-Sent Events (SSE) streaming transport (/mcp/sse and /mcp/messages)', async () => {
    // Test that GET /mcp/sse sends endpoint announcement
    const controller = new AbortController();
    const ssePromise = fetch(`${baseUrl}/mcp/sse`, { signal: controller.signal });

    // Read the first chunk from the SSE stream
    const res = await ssePromise;
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('content-type'), 'text/event-stream');

    const reader = res.body?.getReader();
    assert.ok(reader);
    const { value } = await reader.read();
    const text = new TextDecoder().decode(value);
    assert.ok(text.includes('event: endpoint'));
    assert.ok(text.includes('/mcp/messages?sessionId='));

    // Extract sessionId
    const match = text.match(/sessionId=([a-zA-Z0-9-]+)/);
    assert.ok(match);
    const sessionId = match[1];

    // Send a message via POST /mcp/messages?sessionId=...
    const postRes = await fetch(`${baseUrl}/mcp/messages?sessionId=${sessionId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 99,
        method: 'tools/call',
        params: { name: 'rti_list_runners', arguments: {} }
      })
    });
    assert.equal(postRes.status, 202);

    // Verify SSE receives response
    const nextChunk = await reader.read();
    const sseMsg = new TextDecoder().decode(nextChunk.value);
    assert.ok(sseMsg.includes('event: message'));
    assert.ok(sseMsg.includes('RTX-5090-Local-Runner'));

    controller.abort();
  });

  it('supports sequence stitching with trim handles and crossfade transition options', async () => {
    const clip1Name = `stitch_src_1_${Date.now()}.mp4`;
    const clip2Name = `stitch_src_2_${Date.now()}.mp4`;
    const clip1Path = path.join(getStitchedOutputDir(), clip1Name);
    const clip2Path = path.join(getStitchedOutputDir(), clip2Name);

    try {
      execFileSync('ffmpeg', [
        '-y',
        '-f',
        'lavfi',
        '-i',
        'testsrc=duration=2:size=320x240:rate=24',
        '-f',
        'lavfi',
        '-i',
        'sine=frequency=1000:duration=2',
        '-c:v',
        'libx264',
        '-c:a',
        'aac',
        clip1Path
      ]);
      fs.copyFileSync(clip1Path, clip2Path);
    } catch {
      fs.writeFileSync(clip1Path, Buffer.from('fake-video-1'));
      fs.writeFileSync(clip2Path, Buffer.from('fake-video-2'));
    }

    const take1 = db.createCompletedTake({
      tenant_id: 'default-tenant',
      label: 'Scene 1 Cut',
      prompt: 'Scene 1',
      action: 'Generate',
      image: clip1Name
    });
    const take2 = db.createCompletedTake({
      tenant_id: 'default-tenant',
      label: 'Scene 2 Cut',
      prompt: 'Scene 2',
      action: 'Generate',
      image: clip2Name
    });

    // Test POST /takes/:id/last-frame
    const frameRes = await fetch(`${baseUrl}/takes/${take1.id}/last-frame`, { method: 'POST' });
    assert.equal(frameRes.status, 200);
    const frameJson = (await frameRes.json()) as { asset_id: string; url: string };
    assert.ok(frameJson.asset_id.endsWith('.png'));
    assert.ok(frameJson.url.includes(frameJson.asset_id));

    const stitchRes = await fetch(`${baseUrl}/takes/stitch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        clips: [
          { take_id: take1.id, trim_start: 0, trim_end: 1.5 },
          { take_id: take2.id, trim_start: 0.2, trim_end: 1.8 }
        ],
        label: 'Episode 1 Stitched Master',
        transition: 'crossfade',
        crossfade_duration_sec: 0.25
      })
    });
    assert.equal(stitchRes.status, 201);
    const json = (await stitchRes.json()) as {
      take: { id: string; label: string; image: string };
      asset_id: string;
      player_widget_url: string;
    };
    assert.equal(json.take.label, 'Episode 1 Stitched Master');
    assert.ok(json.asset_id.endsWith('.mp4'));
    assert.ok(json.player_widget_url.includes(json.take.id));
  });

  it('serves updated interactive Generative UI widgets with enhanced pills, waveform, and controls', async () => {
    // Take config widget includes aspect-ratio pills, camera pills, duration pills
    const configRes = await fetch(`${baseUrl}/widgets/take-config?prompt=TestPrompt&label=TestShot&first_frame_path=frame.png`);
    assert.equal(configRes.status, 200);
    const configHtml = await configRes.text();
    assert.ok(configHtml.includes('16:9 Cinema / Widescreen'));
    assert.ok(configHtml.includes('Dynamic Action Tracking'));
    assert.ok(configHtml.includes('Drop Character Reference Image'));
    assert.ok(configHtml.includes('Shot Extension Active'));

    // Take player widget includes waveform visualizer and action buttons
    const playerRes = await fetch(`${baseUrl}/widgets/take-player?take_id=${testTakeId}`);
    assert.equal(playerRes.status, 200);
    const playerHtml = await playerRes.text();
    assert.ok(playerHtml.includes('visualizerCanvas'));
    assert.ok(playerHtml.includes('Extend Take (Next Scene)'));
    assert.ok(playerHtml.includes('Create Shot Variation'));

    // Sequence stitcher widget includes trim handles and master title
    const stitcherRes = await fetch(`${baseUrl}/widgets/sequence-stitcher`);
    assert.equal(stitcherRes.status, 200);
    const stitcherHtml = await stitcherRes.text();
    assert.ok(stitcherHtml.includes('Sequence Stitcher Timeline'));
    assert.ok(stitcherHtml.includes('Trim In:'));
    assert.ok(stitcherHtml.includes('Trim Out:'));
    assert.ok(stitcherHtml.includes('Smooth Crossfade (0.25s xfade)'));
  });
});
