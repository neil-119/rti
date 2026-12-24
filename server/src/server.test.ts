import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { WebSocket } from 'ws';
import { RtiDatabase, validateSafetensorsPolicy } from './db.js';
import { createRtiServer } from './index.js';
import { getStitchedOutputDir } from './stitcher.js';

describe('RTI Agent-First Control-Plane & MCP Server (SQLite)', () => {
  let baseUrl = '';
  let closeServer: () => Promise<void>;
  let db: RtiDatabase;
  let testTakeId = '';
  let testRunnerId = '';
  let tempAssetsDir = '';
  let prevTestAuth: string | undefined;
  let prevStitchedDir: string | undefined;
  let prevEnclaveDir: string | undefined;
  let prevStaticDir: string | undefined;

  before(async () => {
    prevTestAuth = process.env.RTI_ALLOW_TEST_AUTH;
    prevStitchedDir = process.env.RTI_STITCHED_DIR;
    prevEnclaveDir = process.env.RTI_ENCLAVE_DIR;
    prevStaticDir = process.env.RTI_STATIC_ASSETS_DIR;

    tempAssetsDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rti-server-test-'));
    process.env.RTI_ALLOW_TEST_AUTH = 'true';
    process.env.RTI_STITCHED_DIR = tempAssetsDir;
    process.env.RTI_ENCLAVE_DIR = tempAssetsDir;
    process.env.RTI_STATIC_ASSETS_DIR = tempAssetsDir;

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
    if (tempAssetsDir) {
      fs.rmSync(tempAssetsDir, { recursive: true, force: true });
    }
    if (prevTestAuth === undefined) delete process.env.RTI_ALLOW_TEST_AUTH;
    else process.env.RTI_ALLOW_TEST_AUTH = prevTestAuth;
    if (prevStitchedDir === undefined) delete process.env.RTI_STITCHED_DIR;
    else process.env.RTI_STITCHED_DIR = prevStitchedDir;
    if (prevEnclaveDir === undefined) delete process.env.RTI_ENCLAVE_DIR;
    else process.env.RTI_ENCLAVE_DIR = prevEnclaveDir;
    if (prevStaticDir === undefined) delete process.env.RTI_STATIC_ASSETS_DIR;
    else process.env.RTI_STATIC_ASSETS_DIR = prevStaticDir;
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
      asset_url: string;
      player_widget_url?: string;
    };
    assert.equal(json.take.label, 'Episode 1 Stitched Master');
    assert.ok(json.asset_id.endsWith('.mp4'));
    assert.ok(json.asset_url.includes(json.asset_id));
    assert.equal(json.player_widget_url, undefined);
  });

  it('keeps workflow in chat/MCP (no custom /widgets/* web UI pages or Extend/Variation tab links)', async () => {
    // 1. Root returns JSON status instead of custom HTML dashboard
    const rootRes = await fetch(`${baseUrl}/`);
    assert.equal(rootRes.status, 200);
    const rootJson = (await rootRes.json()) as { mode: string };
    assert.equal(rootJson.mode, 'chat-first-mcp');

    // 2. Custom /widgets/* HTTP web pages are removed
    for (const widgetPath of ['/widgets/take-config', '/widgets/take-player', '/widgets/sequence-stitcher']) {
      const res = await fetch(`${baseUrl}${widgetPath}`);
      assert.equal(res.status, 404);
    }

    // 3. rti_render_widget still returns chat-embeddable HTML without tab-opening links
    const callWidget = async (args: Record<string, unknown>) => {
      const res = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 99,
          method: 'tools/call',
          params: { name: 'rti_render_widget', arguments: args }
        })
      });
      assert.equal(res.status, 200);
      const body = (await res.json()) as { result: { structuredContent: { html: string; widget_url?: string } } };
      assert.equal(body.result.structuredContent.widget_url, undefined);
      return body.result.structuredContent.html;
    };

    const configHtml = await callWidget({
      widget: 'take-config',
      default_prompt: 'TestPrompt',
      first_frame_path: 'frame.png'
    });
    assert.ok(configHtml.includes('16:9 Cinema / Widescreen'));
    assert.ok(configHtml.includes('Shot Extension Active'));
    assert.ok(!configHtml.includes('/widgets/'));

    const playerHtml = await callWidget({ widget: 'take-player', take_id: testTakeId });
    assert.ok(playerHtml.includes('visualizerCanvas'));
    assert.ok(!playerHtml.includes('Extend Take'));
    assert.ok(!playerHtml.includes('Create Shot Variation'));
    assert.ok(!playerHtml.includes('/widgets/'));

    const stitcherHtml = await callWidget({ widget: 'sequence-stitcher' });
    assert.ok(stitcherHtml.includes('Sequence Stitcher Timeline'));
    assert.ok(stitcherHtml.includes('Trim In:'));
    assert.ok(stitcherHtml.indexOf('value="cut"') < stitcherHtml.indexOf('value="crossfade"'));
    assert.ok(!stitcherHtml.includes('/widgets/'));
  });

  it('supports RFC-compliant prefix/suffix byte ranges, HEAD probes, and PNA CORS on /assets/:asset_id', async () => {
    const assetId = `range_test_${Date.now()}.mp4`;
    const payload = Buffer.from('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ');
    const putRes = await fetch(`${baseUrl}/runners/local/assets/${assetId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'video/mp4' },
      body: payload
    });
    assert.equal(putRes.status, 201);

    // 1. Prefix probe bytes=0-3
    const prefixRes = await fetch(`${baseUrl}/assets/${assetId}`, {
      headers: { Range: 'bytes=0-3' }
    });
    assert.equal(prefixRes.status, 206);
    assert.equal(prefixRes.headers.get('content-range'), `bytes 0-3/${payload.length}`);
    assert.equal(prefixRes.headers.get('access-control-allow-origin'), '*');
    assert.equal(prefixRes.headers.get('access-control-allow-private-network'), 'true');
    assert.equal(await prefixRes.text(), '0123');

    // 2. Suffix range bytes=-6 (previously broke with NaN)
    const suffixRes = await fetch(`${baseUrl}/assets/${assetId}`, {
      headers: { Range: 'bytes=-6' }
    });
    assert.equal(suffixRes.status, 206);
    assert.equal(
      suffixRes.headers.get('content-range'),
      `bytes ${payload.length - 6}-${payload.length - 1}/${payload.length}`
    );
    assert.equal(await suffixRes.text(), 'UVWXYZ');

    // 3. HEAD request
    const headRes = await fetch(`${baseUrl}/assets/${assetId}`, { method: 'HEAD' });
    assert.equal(headRes.status, 200);
    assert.equal(headRes.headers.get('accept-ranges'), 'bytes');
    assert.equal(headRes.headers.get('content-length'), String(payload.length));

    // 4. Out-of-bounds range -> 416
    const oobRes = await fetch(`${baseUrl}/assets/${assetId}`, {
      headers: { Range: `bytes=${payload.length + 10}-` }
    });
    assert.equal(oobRes.status, 416);

    // 5. ?download=1 adds Content-Disposition attachment header
    const dlRes = await fetch(`${baseUrl}/assets/${assetId}?download=1`);
    assert.equal(dlRes.status, 200);
    assert.equal(dlRes.headers.get('content-disposition'), `attachment; filename="${assetId}"`);
  });

  it('stamps from_peer and routes WebRTC STUN signaling between widget and runner without base64', async () => {
    // 1. Issue tickets for runner and browser client
    const runnerTicketRes = await fetch(`${baseUrl}/api/v1/signal/ticket`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runner_id: testRunnerId })
    });
    assert.equal(runnerTicketRes.status, 200);
    const runnerTicket = (await runnerTicketRes.json()) as { ticket: string; peer_id: string };
    assert.equal(runnerTicket.peer_id, testRunnerId);

    const browserTicketRes = await fetch(`${baseUrl}/api/v1/signal/ticket`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    assert.equal(browserTicketRes.status, 200);
    const browserTicket = (await browserTicketRes.json()) as { ticket: string; uid: string; peer_id: string };

    const wsBase = baseUrl.replace('http://', 'ws://');
    const runnerWs = new WebSocket(`${wsBase}/api/v1/signal/ws?ticket=${encodeURIComponent(runnerTicket.ticket)}`);
    const browserWs = new WebSocket(`${wsBase}/api/v1/signal/ws?ticket=${encodeURIComponent(browserTicket.ticket)}`);

    await Promise.all([
      new Promise<void>((resolve, reject) => {
        runnerWs.once('open', () => resolve());
        runnerWs.once('error', reject);
      }),
      new Promise<void>((resolve, reject) => {
        browserWs.once('open', () => resolve());
        browserWs.once('error', reject);
      })
    ]);

    const runnerReceivedPromise = new Promise<Record<string, unknown>>((resolve) => {
      runnerWs.once('message', (raw) => resolve(JSON.parse(raw.toString()) as Record<string, unknown>));
    });
    const browserReceivedPromise = new Promise<Record<string, unknown>>((resolve) => {
      browserWs.once('message', (raw) => resolve(JSON.parse(raw.toString()) as Record<string, unknown>));
    });

    // Browser sends offer attempting to spoof from_peer -> server must override with authenticated uid
    browserWs.send(
      JSON.stringify({
        target_peer: testRunnerId,
        from_peer: 'spoofed-peer',
        type: 'offer',
        payload: { type: 'offer', sdp: 'v=0' }
      })
    );
    const offerAtRunner = await runnerReceivedPromise;
    assert.equal(offerAtRunner.from_peer, browserTicket.uid);
    assert.equal(offerAtRunner.target_peer, testRunnerId);

    // Runner replies with answer -> server stamps from_peer = runner_id
    runnerWs.send(
      JSON.stringify({
        target_peer: String(offerAtRunner.from_peer),
        type: 'answer',
        payload: { type: 'answer', sdp: 'v=0' }
      })
    );
    const answerAtBrowser = await browserReceivedPromise;
    assert.equal(answerAtBrowser.from_peer, testRunnerId);
    assert.equal(answerAtBrowser.type, 'answer');

    runnerWs.close();
    browserWs.close();

    // 2. Verify take-player widget uses STUN-only WebRTC DataChannel (no TURN, no Base64) and download endpoint
    const widgetRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 101,
        method: 'tools/call',
        params: { name: 'rti_render_widget', arguments: { widget: 'take-player', take_id: testTakeId } }
      })
    });
    assert.equal(widgetRes.status, 200);
    const widgetBody = (await widgetRes.json()) as { result: { structuredContent: { html: string } } };
    const html = widgetBody.result.structuredContent.html;
    assert.ok(html.includes('stun:stun.cloudflare.com:3478'));
    assert.ok(html.includes("createDataChannel('asset_channel'"));
    assert.ok(html.includes(testRunnerId));
    assert.ok(html.includes('?download=1'));
    assert.ok(!html.includes('turn:'));
    assert.ok(!html.includes('data:video/mp4;base64'));
  });

  it('extracts visual+audio continuation state and stitches trimmed/mixed-audio cuts seamlessly', async () => {
    const outDir = getStitchedOutputDir();
    const vidWithAudio = path.join(outDir, `cont_av_${Date.now()}.mp4`);
    const vidNoAudio = path.join(outDir, `cont_vo_${Date.now()}.mp4`);
    let hasFfmpeg = true;

    try {
      execFileSync('ffmpeg', [
        '-y',
        '-f',
        'lavfi',
        '-i',
        'testsrc=duration=1.5:size=320x240:rate=24',
        '-f',
        'lavfi',
        '-i',
        'sine=frequency=440:duration=1.5',
        '-c:v',
        'libx264',
        '-c:a',
        'aac',
        vidWithAudio
      ]);
      execFileSync('ffmpeg', [
        '-y',
        '-f',
        'lavfi',
        '-i',
        'testsrc2=duration=1.2:size=640x480:rate=24',
        '-c:v',
        'libx264',
        vidNoAudio
      ]);
    } catch {
      hasFfmpeg = false;
    }

    if (!hasFfmpeg) {
      return;
    }

    const createdFiles: string[] = [vidWithAudio, vidNoAudio];
    try {
      const avTake = db.createCompletedTake({
        tenant_id: 'default-tenant',
        label: 'Continuity AV Source',
        prompt: 'Continuation AV',
        action: 'Generate',
        image: path.basename(vidWithAudio)
      });
      const voTake = db.createCompletedTake({
        tenant_id: 'default-tenant',
        label: 'Continuity Video-Only Source',
        prompt: 'Continuation VO',
        action: 'Generate',
        image: path.basename(vidNoAudio)
      });

      // 1. REST POST /takes/:id/continuation extracts PNG frame + WAV audio tail
      const contHttpRes = await fetch(`${baseUrl}/takes/${avTake.id}/continuation`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tail_audio_sec: 0.25 })
      });
      assert.equal(contHttpRes.status, 200);
      const contHttpJson = (await contHttpRes.json()) as {
        frame_asset_id: string;
        frame_path: string;
        audio_tail_asset_id: string | null;
        audio_tail_path: string | null;
      };
      assert.ok(contHttpJson.frame_asset_id.endsWith('.png'));
      assert.ok(contHttpJson.audio_tail_asset_id?.endsWith('.wav'));
      createdFiles.push(contHttpJson.frame_path);
      if (contHttpJson.audio_tail_path) createdFiles.push(contHttpJson.audio_tail_path);

      // 2. MCP rti_extract_continuation works cleanly for both AV and video-only takes
      const mcpContRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 201,
          method: 'tools/call',
          params: { name: 'rti_extract_continuation', arguments: { take_id: voTake.id } }
        })
      });
      assert.equal(mcpContRes.status, 200);
      const mcpContBody = (await mcpContRes.json()) as {
        result: {
          structuredContent: {
            frame_asset_id: string;
            frame_path: string;
            audio_tail_asset_id: string | null;
          };
        };
      };
      assert.ok(mcpContBody.result.structuredContent.frame_asset_id.endsWith('.png'));
      assert.equal(mcpContBody.result.structuredContent.audio_tail_asset_id, null);
      createdFiles.push(mcpContBody.result.structuredContent.frame_path);

      // 3. Normalized cut stitch concatenates mixed-resolution / trimmed AV + video-only clips cleanly
      const stitchCutRes = await fetch(`${baseUrl}/takes/stitch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clips: [
            { take_id: avTake.id, trim_start: 0.1, trim_end: 1.2 },
            { take_id: voTake.id, trim_start: 0.0, trim_end: 0.8 }
          ],
          label: 'Normalized Cut Master',
          transition: 'cut'
        })
      });
      assert.equal(stitchCutRes.status, 201);
      const cutJson = (await stitchCutRes.json()) as {
        asset_id: string;
        local_path: string;
      };
      assert.ok(cutJson.asset_id.endsWith('.mp4'));
      assert.ok(fs.existsSync(cutJson.local_path));
      createdFiles.push(cutJson.local_path);

      // 4. Verify rti_generate_take forwards seed, reference_audio_tail_path, and enable_scene_cuts
      const genRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 202,
          method: 'tools/call',
          params: {
            name: 'rti_generate_take',
            arguments: {
              prompt: 'Continuous camera tracking shot',
              seed: 777,
              first_frame_path: contHttpJson.frame_asset_id,
              reference_audio_tail_path: contHttpJson.audio_tail_asset_id,
              enable_scene_cuts: false,
              duration_sec: 8.0
            }
          }
        })
      });
      assert.equal(genRes.status, 200);
      const genBody = (await genRes.json()) as {
        result: {
          structuredContent: {
            job: { payload: Record<string, unknown> };
          };
        };
      };
      const payload = genBody.result.structuredContent.job.payload;
      assert.equal(payload.seed, 777);
      assert.equal(payload.reference_audio_tail_path, contHttpJson.audio_tail_asset_id);
      assert.equal(payload.enable_scene_cuts, false);
      assert.equal(payload.duration, 8);
    } finally {
      for (const f of createdFiles) {
        try {
          if (fs.existsSync(f)) fs.unlinkSync(f);
        } catch {
          // ignore cleanup
        }
      }
    }
  });

  it('enforces safetensors policy on /models-cache, forwards TTS flags, and expires stale online runners', async () => {
    const staleId = db.registerRunner({
      tenant_id: 'default-tenant',
      firebase_uid: 'local-user',
      name: 'stale-test-runner',
      inventory: []
    }).id;
    db.db.prepare(`UPDATE runners SET last_seen_at = ? WHERE id = ?`).run(Math.floor(Date.now() / 1000) - 300, staleId);

    const runnersRes = await fetch(`${baseUrl}/runners`);
    assert.equal(runnersRes.status, 200);
    const runners = (await runnersRes.json()) as Array<{ id: string; status: string }>;
    const staleRow = runners.find((r) => r.id === staleId);
    assert.ok(staleRow);
    assert.equal(staleRow.status, 'offline');

    const badExtRes = await fetch(`${baseUrl}/models-cache/foo/model.ckpt`);
    assert.equal(badExtRes.status, 400);

    const traversalRes = await fetch(`${baseUrl}/models-cache/foo/..%2Fbar.safetensors`);
    assert.ok(traversalRes.status === 400 || traversalRes.status === 403 || traversalRes.status === 404);

    const ttsRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 203,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            prompt: 'Hello world',
            model_id: 'ming-3.0-tts-0.5b',
            enable_video: false,
            enable_speech: true,
            speech_prompt: 'Speak clearly [Breathing] VERY clearly.',
            speech_speed: 'slow',
            speed: 0.9,
            speech_pitch: 'low',
            speech_volume: 'high',
            emotion: 'calm',
            speech_style: 'deliberate campaign speech',
            voice_id: 'US_James',
            reference_text: 'Reference transcript sample',
            voice_description: 'Deep broadcaster',
            quant: 'bf16'
          }
        }
      })
    });
    assert.equal(ttsRes.status, 200);
    const ttsBody = (await ttsRes.json()) as {
      result: { structuredContent: { job: { payload: Record<string, unknown> } } };
    };
    const p = ttsBody.result.structuredContent.job.payload;
    assert.equal(p.enable_video, false);
    assert.equal(p.enable_speech, true);
    assert.equal(p.speech_prompt, 'Speak clearly [Breathing] VERY clearly.');
    assert.equal(p.speech_speed, 'slow');
    assert.equal(p.speed, 0.9);
    assert.equal(p.speech_pitch, 'low');
    assert.equal(p.speech_volume, 'high');
    assert.equal(p.emotion, 'calm');
    assert.equal(p.speech_style, 'deliberate campaign speech');
    assert.equal(p.voice_id, 'US_James');
    assert.equal(p.reference_text, 'Reference transcript sample');
    assert.equal(p.voice_description, 'Deep broadcaster');
    assert.equal(p.quant, 'bf16');

    // Verify take-player progress widget supports live flat /takes/:id polling, step/chunk/ETA,
    // terminal failed/cancelled states, and universal video/audio/image media playback
    const progTakeId = (ttsBody.result.structuredContent as { take?: { id: string } }).take?.id;
    assert.ok(progTakeId);
    db.updateTake(progTakeId, {
      status: 'generating',
      progress: 40,
      step: 8,
      total_steps: 20,
      chunk: 2,
      total_chunks: 4,
      stage: 'Diffusion Sampling',
      eta_seconds: 125
    });
    const widgetRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 204,
        method: 'tools/call',
        params: { name: 'rti_render_widget', arguments: { widget: 'take-player', take_id: progTakeId } }
      })
    });
    assert.equal(widgetRes.status, 200);
    const widgetBody = (await widgetRes.json()) as {
      result: { structuredContent: { html: string } };
    };
    const html = widgetBody.result.structuredContent.html;
    assert.ok(html.includes('Step 8/20'));
    assert.ok(html.includes('Chunk 2/4'));
    assert.ok(html.includes('40%'));
    assert.ok(html.includes('Elapsed'));
    assert.ok(html.includes('Est. ~2m 05s left'));
    assert.ok(html.includes('(data && data.take) ? data.take : data'));
    assert.ok(html.includes('playerAudio'));
    assert.ok(html.includes('playerImage'));
    assert.ok(html.includes("t.status === 'failed' || t.status === 'cancelled'"));

    // Verify /takes/:id exposes elapsed_seconds and server auto-computes eta_seconds when omitted
    db.updateTake(progTakeId, { status: 'generating', progress: 50, eta_seconds: null });
    const takeCheckRes = await fetch(`${baseUrl}/takes/${progTakeId}`);
    assert.equal(takeCheckRes.status, 200);
    const takeCheckBody = (await takeCheckRes.json()) as {
      elapsed_seconds: number;
      progress: number;
    };
    assert.equal(takeCheckBody.progress, 50);
    assert.equal(typeof takeCheckBody.elapsed_seconds, 'number');
    assert.ok(takeCheckBody.elapsed_seconds >= 0);

    // Verify pi-H3 2-step DWD catalog entry and steps=2 + last_frame_path dispatch
    const catRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 205,
        method: 'tools/call',
        params: { name: 'rti_get_model_catalog', arguments: {} }
      })
    });
    assert.equal(catRes.status, 200);
    const catBody = (await catRes.json()) as {
      result: { structuredContent: { models: Array<{ model_id: string; files: string[] }> } };
    };
    const piEntry = catBody.result.structuredContent.models.find(
      (m) => m.model_id === 'minimax-h3-pi-2step-dwd-int8.safetensors'
    );
    assert.ok(piEntry, 'pi-H3 2-step DWD model missing from catalog');
    assert.ok(piEntry.files.includes('pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors'));

    const dwdRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 206,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'pi-H3 2-Step DWD Test',
            prompt: 'A red fox trotting through snowy pine forest',
            model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors',
            steps: 2,
            duration_sec: 5.0,
            last_frame_path: 'frame_end.png'
          }
        }
      })
    });
    assert.equal(dwdRes.status, 200);
    const dwdBody = (await dwdRes.json()) as {
      result: { structuredContent: { job: { payload: Record<string, unknown> } } };
    };
    assert.equal(dwdBody.result.structuredContent.job.payload.steps, 2);
    assert.equal(dwdBody.result.structuredContent.job.payload.last_frame_path, 'frame_end.png');
    assert.equal(
      dwdBody.result.structuredContent.job.payload.model_id,
      'minimax-h3-pi-2step-dwd-int8.safetensors'
    );

    const pi4Entry = catBody.result.structuredContent.models.find(
      (m) => m.model_id === 'minimax-h3-pi-4step-dwd-int8.safetensors'
    );
    assert.ok(pi4Entry, 'pi-H3 4-step DWD model missing from catalog');
    assert.ok(pi4Entry.files.includes('pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors'));

    const dwd4Res = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 207,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'pi-H3 4-Step DWD Test',
            prompt: 'A cinematic space vessel orbiting a golden black hole',
            model_id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
            duration_sec: 10.0,
            last_frame_path: 'frame_end.png'
          }
        }
      })
    });
    assert.equal(dwd4Res.status, 200);
    const dwd4Body = (await dwd4Res.json()) as {
      result: { structuredContent: { job: { payload: Record<string, unknown> } } };
    };
    assert.equal(dwd4Body.result.structuredContent.job.payload.steps, 4);
    assert.equal(
      dwd4Body.result.structuredContent.job.payload.model_id,
      'minimax-h3-pi-4step-dwd-int8.safetensors'
    );

    // Verify all MovieRoll x pi-H3 long-horizon parameters & safetensors latent tail persistence
    const lhRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 208,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'pi-H3 Long-Horizon MultiDiffusion Test',
            prompt: 'Continuous tracking shot inside orbital pod',
            model_id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
            duration_sec: 25.0,
            context_noise_sigma: 0.03,
            latent_tail_path: 'latent_tail_prev.safetensors',
            latent_tail_frames: 5,
            emit_latent_tail: true,
            sink_frame_path: 'sink_shot0.safetensors',
            mid_anchor_paths: ['mid_anchor_1.png'],
            hierakv_shallow_blocks: 6,
            window_prompts: ['Event 1 prompt', 'Event 2 prompt', 'Event 3 prompt'],
            window_overlap_sec: 2.33
          }
        }
      })
    });
    assert.equal(lhRes.status, 200);
    const lhBody = (await lhRes.json()) as {
      result: { structuredContent: { take: { id: string }; job: { id: string; payload: Record<string, unknown> } } };
    };
    const lhPayload = lhBody.result.structuredContent.job.payload;
    assert.equal(lhPayload.duration_sec, 25.0);
    assert.equal(lhPayload.context_noise_sigma, 0.03);
    assert.equal(lhPayload.latent_tail_path, 'latent_tail_prev.safetensors');
    assert.equal(lhPayload.latent_tail_frames, 5);
    assert.equal(lhPayload.sink_frame_path, 'sink_shot0.safetensors');
    assert.deepEqual(lhPayload.mid_anchor_paths, ['mid_anchor_1.png']);
    assert.equal(lhPayload.hierakv_shallow_blocks, 6);
    assert.equal((lhPayload.window_prompts as string[]).length, 3);

    // Reject non-.safetensors latent_tail_path per strict safetensors policy
    const badTailRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 209,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            prompt: 'Bad latent tail extension test',
            model_id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
            latent_tail_path: 'unsafe_tail.pt'
          }
        }
      })
    });
    const badTailBody = (await badTailRes.json()) as { result: { isError?: boolean } };
    assert.equal(badTailBody.result.isError, true);

    // Verify runner .safetensors latent tail upload + job_complete persistence
    const tailName = `latent_tail_test_${Date.now()}.safetensors`;
    const upRes = await fetch(`${baseUrl}/assets/${tailName}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: Buffer.from('SAFETENSORS_TEST_BYTES')
    });
    assert.equal(upRes.status, 201);
    db.recordRunnerMessage({
      runner_id: testRunnerId,
      client_message_id: `done-${lhBody.result.structuredContent.job.id}`,
      kind: 'job_complete',
      payload: {
        job_id: lhBody.result.structuredContent.job.id,
        take_id: lhBody.result.structuredContent.take.id,
        asset_id: 'test_out.mp4',
        latent_tail_asset_id: tailName
      }
    });
    const updatedTake = db.getTake(lhBody.result.structuredContent.take.id);
    assert.equal(updatedTake?.latent_tail_asset_id, tailName);
    const tailPath = path.join(getStitchedOutputDir(), tailName);
    if (fs.existsSync(tailPath)) fs.unlinkSync(tailPath);
  });

  it('generates an ordered interactive timeline from takes and optionally stitches via rti_stitch_takes', async () => {
    const outDir = getStitchedOutputDir();
    fs.mkdirSync(outDir, { recursive: true });
    const f1 = `tl_clip1_${Date.now()}.mp4`;
    const f2 = `tl_clip2_${Date.now()}.mp4`;
    const p1 = path.join(outDir, f1);
    const p2 = path.join(outDir, f2);
    const cleanupPaths = [p1, p2];

    try {
      execFileSync('ffmpeg', [
        '-y', '-f', 'lavfi', '-i', 'testsrc=duration=1.5:size=320x240:rate=24',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.5',
        '-c:v', 'libx264', '-c:a', 'aac', '-shortest', p1
      ]);
      execFileSync('ffmpeg', [
        '-y', '-f', 'lavfi', '-i', 'testsrc2=duration=2.0:size=320x240:rate=24',
        '-f', 'lavfi', '-i', 'sine=frequency=660:duration=2.0',
        '-c:v', 'libx264', '-c:a', 'aac', '-shortest', p2
      ]);

      const t1 = db.createCompletedTake({
        tenant_id: 'default-tenant',
        label: 'Shot 1 - Opening',
        prompt: 'Opening space view',
        image: f1
      });
      const t2 = db.createCompletedTake({
        tenant_id: 'default-tenant',
        label: 'Shot 2 - Cockpit',
        prompt: 'Inside cockpit',
        image: f2
      });
      const pending = db.createTakeAndJob({
        tenant_id: 'default-tenant',
        label: 'Shot 3 - Finale (Rendering)',
        prompt: 'Event horizon',
        payload: { model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors', steps: 2 }
      });

      // Request timeline in explicit custom order: [t2, t1, pending]
      const tlRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 301,
          method: 'tools/call',
          params: {
            name: 'rti_generate_timeline',
            arguments: {
              take_ids: [t2.id, t1.id, pending.take.id],
              title: 'Black Hole Sequence',
              transition: 'cut'
            }
          }
        })
      });
      assert.equal(tlRes.status, 200);
      const tlBody = (await tlRes.json()) as {
        result: {
          structuredContent: {
            title: string;
            shot_count: number;
            completed_count: number;
            total_duration_sec: number;
            stitch_ready: boolean;
            shots: Array<{ take_id: string; start_sec: number; end_sec: number; duration_sec: number | null; thumbnail_url: string | null }>;
            stitch_args: { take_ids: string[]; label: string; transition: string };
            html: string;
          };
        };
      };
      const tl = tlBody.result.structuredContent;
      assert.equal(tl.title, 'Black Hole Sequence');
      assert.equal(tl.shot_count, 3);
      assert.equal(tl.completed_count, 2);
      assert.equal(tl.stitch_ready, true);
      // Preserves exact requested order
      assert.deepEqual(
        tl.shots.map((s) => s.take_id),
        [t2.id, t1.id, pending.take.id]
      );
      assert.ok(tl.shots[0].duration_sec && tl.shots[0].duration_sec > 1.0);
      assert.ok(tl.shots[1].duration_sec && tl.shots[1].duration_sec > 1.0);
      assert.equal(tl.shots[2].duration_sec, null);
      assert.equal(tl.shots[0].start_sec, 0);
      assert.ok(tl.shots[1].start_sec >= tl.shots[0].end_sec - 0.01);
      assert.ok(tl.total_duration_sec > 3.0);
      assert.ok(tl.shots[0].thumbnail_url?.includes('/assets/thumb_'));
      for (const s of tl.shots) {
        if (s.thumbnail_url) {
          const fname = decodeURIComponent(s.thumbnail_url.split('/assets/')[1] || '');
          if (fname) cleanupPaths.push(path.join(outDir, fname));
        }
      }
      assert.ok(tl.html.includes('Black Hole Sequence'));
      assert.ok(tl.html.includes('/takes/stitch'));
      assert.ok(!tl.html.includes('/widgets/'));

      // Verify HTTP POST /takes/timeline works identically
      const httpTlRes = await fetch(`${baseUrl}/takes/timeline`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ take_ids: [t1.id, t2.id], title: 'HTTP Timeline' })
      });
      assert.equal(httpTlRes.status, 200);

      // Verify stitch_args from rti_generate_timeline feeds directly into existing rti_stitch_takes
      const stitchRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 302,
          method: 'tools/call',
          params: {
            name: 'rti_stitch_takes',
            arguments: tl.stitch_args
          }
        })
      });
      assert.equal(stitchRes.status, 200);
      const stitchBody = (await stitchRes.json()) as {
        result: { structuredContent: { asset_id: string; local_path: string } };
      };
      assert.ok(stitchBody.result.structuredContent.asset_id.endsWith('.mp4'));
      assert.ok(fs.existsSync(stitchBody.result.structuredContent.local_path));
      cleanupPaths.push(stitchBody.result.structuredContent.local_path);
    } finally {
      for (const p of cleanupPaths) {
        if (fs.existsSync(p)) fs.rmSync(p, { force: true });
      }
    }
  });

  it('enforces Continuity Profile forbidden terms and diegetic-only audio policy across MCP and HTTP', async () => {
    const upsertRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 401,
        method: 'tools/call',
        params: {
          name: 'rti_upsert_profile',
          arguments: {
            id: 'the-last-orbit-v2-test',
            name: 'THE LAST ORBIT v2',
            character_bible: 'Elias Vance in faded washed-orange 409-V prison jumpsuit and black steel collar.',
            set_bible: 'Bare riveted steel execution coffin with zero controls.',
            audio_policy: 'diegetic_only',
            forbidden_terms: ['cockpit', 'pilot', 'console', 'flight suit'],
            default_seed: 40900
          }
        }
      })
    });
    assert.equal(upsertRes.status, 200);
    const upsertBody = (await upsertRes.json()) as {
      result: { structuredContent: { profile: { id: string; audio_policy: string; forbidden_terms: string[] } } };
    };
    assert.equal(upsertBody.result.structuredContent.profile.id, 'the-last-orbit-v2-test');
    assert.equal(upsertBody.result.structuredContent.profile.audio_policy, 'diegetic_only');
    assert.equal(upsertBody.result.structuredContent.profile.forbidden_terms.length, 4);

    // Forbidden term must be rejected on POST /takes
    const badTakeRes = await fetch(`${baseUrl}/takes`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        label: 'Bad Pilot Shot',
        prompt: 'Prisoner sits in the pilot seat looking at the cockpit console.',
        profile_id: 'the-last-orbit-v2-test',
        payload: { model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors' }
      })
    });
    assert.equal(badTakeRes.status, 400);
    const badJson = (await badTakeRes.json()) as { error: string; violations?: string[] };
    assert.ok(badJson.error.includes('forbidden term'));
    assert.ok(badJson.violations?.includes('cockpit'));
    assert.ok(badJson.violations?.includes('pilot'));

    // Clean prompt succeeds, auto-appends diegetic-only instruction, and inherits default_seed
    const goodTakeRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 402,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'Bare Cell Shot',
            prompt: 'Elias in his faded orange 409-V prison jumpsuit stands inside the bare steel cell.',
            profile_id: 'the-last-orbit-v2-test',
            model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors'
          }
        }
      })
    });
    assert.equal(goodTakeRes.status, 200);
    const goodBody = (await goodTakeRes.json()) as {
      result: { structuredContent: { take: { prompt: string }; job: { payload: { seed: number; profile_id: string } } } };
    };
    assert.ok(goodBody.result.structuredContent.take.prompt.includes('non_diegetic_music: N/A'));
    assert.equal(goodBody.result.structuredContent.job.payload.seed, 40900);
    assert.equal(goodBody.result.structuredContent.job.payload.profile_id, 'the-last-orbit-v2-test');

    // Existing non-N/A `non_diegetic_music:` line is rewritten cleanly to `non_diegetic_music: N/A`
    const rewriteRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 403,
        method: 'tools/call',
        params: {
          name: 'rti_generate_take',
          arguments: {
            label: 'Rewrite Music Line Shot',
            prompt: 'Elias stares out the porthole.\nnon_diegetic_music: Dramatic swelling strings.',
            profile_id: 'the-last-orbit-v2-test',
            model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors'
          }
        }
      })
    });
    assert.equal(rewriteRes.status, 200);
    const rewriteBody = (await rewriteRes.json()) as {
      result: { structuredContent: { take: { prompt: string } } };
    };
    assert.ok(rewriteBody.result.structuredContent.take.prompt.includes('non_diegetic_music: N/A'));
    assert.ok(!rewriteBody.result.structuredContent.take.prompt.includes('Dramatic swelling strings'));
  });

  it('exposes ACE-Step 1.5 in catalog and supports rti_generate_music (10-600s, .safetensors only)', async () => {
    const catRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 410,
        method: 'tools/call',
        params: { name: 'rti_get_model_catalog', arguments: {} }
      })
    });
    assert.equal(catRes.status, 200);
    const catBody = (await catRes.json()) as {
      result: { structuredContent: { models: Array<{ model_id: string; files: string[] }> } };
    };
    const flash = catBody.result.structuredContent.models.find((m) => m.model_id === 'ace-music-v1-flash.safetensors');
    assert.ok(flash, 'ACE Music V1 Flash must appear in SAFETENSORS_MODEL_CATALOG');
    assert.ok(flash.files.every((f) => f.endsWith('.safetensors')));
    const ace = catBody.result.structuredContent.models.find((m) => m.model_id === 'ace-step-1.5-turbo.safetensors');
    assert.ok(ace, 'ACE-Step 1.5 must remain in SAFETENSORS_MODEL_CATALOG');
    assert.ok(ace.files.every((f) => f.endsWith('.safetensors')));

    const musicRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 411,
        method: 'tools/call',
        params: {
          name: 'rti_generate_music',
          arguments: {
            label: 'The Last Orbit - Cosmic Score',
            prompt: 'Eerie cinematic deep-space orchestral thriller soundtrack with sub-bass drone and mournful solo cello.',
            lyrics: '[Instrumental]',
            duration_sec: 225,
            bpm: 64,
            keyscale: 'D minor',
            timesignature: '4',
            shift: 3.0,
            seed: 40999
          }
        }
      })
    });
    assert.equal(musicRes.status, 200);
    const musicBody = (await musicRes.json()) as {
      result: {
        structuredContent: {
          take: { label: string; action: string; prompt: string };
          job: { payload: Record<string, unknown> };
        };
      };
    };
    const payload = musicBody.result.structuredContent.job.payload;
    assert.equal(musicBody.result.structuredContent.take.action, 'Music');
    assert.equal(payload.model_id, 'ace-music-v1-flash.safetensors');
    assert.equal(payload.enable_video, false);
    assert.equal(payload.duration_sec, 225);
    assert.equal(payload.bpm, 64);
    assert.equal(payload.keyscale, 'D minor');
    assert.equal(payload.lyrics, '[Instrumental]');
    assert.equal(payload.seed, 40999);
    assert.ok(!musicBody.result.structuredContent.take.prompt.includes('non_diegetic_music'));
  });

  it('supports mixed per-cut transitions (cut + dedup + fadeblack + dissolve), loudnorm, and ducked score bed', async () => {
    const outDir = getStitchedOutputDir();
    const c1 = `v2_mix_1_${Date.now()}.mp4`;
    const c2 = `v2_mix_2_${Date.now()}.mp4`;
    const c3 = `v2_mix_3_${Date.now()}.mp4`;
    const scoreName = `v2_score_${Date.now()}.wav`;
    const p1 = path.join(outDir, c1);
    const p2 = path.join(outDir, c2);
    const p3 = path.join(outDir, c3);
    const pScore = path.join(outDir, scoreName);
    const cleanupPaths = [p1, p2, p3, pScore];

    try {
      execFileSync('ffmpeg', [
        '-y',
        '-f', 'lavfi', '-i', 'color=c=0x1e293b:s=320x240:r=24:d=2.0',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2.0:sample_rate=44100',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
        p1
      ]);
      execFileSync('ffmpeg', [
        '-y',
        '-f', 'lavfi', '-i', 'color=c=0x7c2d12:s=320x240:r=24:d=2.0',
        '-f', 'lavfi', '-i', 'sine=frequency=660:duration=2.0:sample_rate=44100',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
        p2
      ]);
      execFileSync('ffmpeg', [
        '-y',
        '-f', 'lavfi', '-i', 'color=c=0x0f172a:s=320x240:r=24:d=2.0',
        '-f', 'lavfi', '-i', 'sine=frequency=330:duration=2.0:sample_rate=44100',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
        p3
      ]);
      execFileSync('ffmpeg', [
        '-y',
        '-f', 'lavfi', '-i', 'sine=frequency=110:duration=6.0:sample_rate=44100',
        '-ac', '2',
        pScore
      ]);

      const t1 = db.createCompletedTake({ tenant_id: 'default-tenant', label: 'A', prompt: 'A', action: 'Generate', image: c1 });
      const t2 = db.createCompletedTake({ tenant_id: 'default-tenant', label: 'B', prompt: 'B', action: 'Generate', image: c2 });
      const t3 = db.createCompletedTake({ tenant_id: 'default-tenant', label: 'C', prompt: 'C', action: 'Generate', image: c3 });

      const stitchRes = await fetch(`${baseUrl}/takes/stitch`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          label: 'Mixed Per-Cut Master',
          normalize_audio: true,
          score_audio_asset_id: scoreName,
          score_volume_db: -12,
          ducking: true,
          score_mute_ranges: [{ start_sec: 3.5, end_sec: 4.5 }],
          clips: [
            { take_id: t1.id },
            { take_id: t2.id, transition: 'cut', dedup_first_frame: true, mute_audio: true },
            { take_id: t3.id, transition: 'dissolve', transition_duration_sec: 0.5 }
          ]
        })
      });
      assert.equal(stitchRes.status, 201);
      const stitchJson = (await stitchRes.json()) as { asset_id: string; local_path: string };
      assert.ok(stitchJson.asset_id.endsWith('.mp4'));
      assert.ok(fs.existsSync(stitchJson.local_path));
      cleanupPaths.push(stitchJson.local_path);

      // Expected duration ≈ 2.0 + (2.0 - 0.042) + 2.0 - 0.5 = 5.458s
      const probeOut = execFileSync('ffprobe', [
        '-v', 'error',
        '-show_entries', 'format=duration:stream=codec_type',
        '-of', 'json',
        stitchJson.local_path
      ]).toString('utf8');
      const probed = JSON.parse(probeOut) as { format?: { duration?: string }; streams?: Array<{ codec_type?: string }> };
      const dur = parseFloat(probed.format?.duration || '0');
      assert.ok(dur > 5.0 && dur < 5.8, `Expected stitched duration ~5.46s, got ${dur}s`);
      assert.ok(probed.streams?.some((s) => s.codec_type === 'video'));
      assert.ok(probed.streams?.some((s) => s.codec_type === 'audio'));
    } finally {
      for (const p of cleanupPaths) {
        if (fs.existsSync(p)) fs.rmSync(p, { force: true });
      }
    }
  });

  it('MCP rti_upscale_take dispatches SeedVR2 .safetensors jobs and rejects non-safetensors weights', async () => {
    // 1. Ensure rti_upscale_take is advertised in tools/list
    const listRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 901, method: 'tools/list', params: {} })
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as { result: { tools: Array<{ name: string }> } };
    assert.ok(listJson.result.tools.some((t) => t.name === 'rti_upscale_take'));

    // 2. Reject forbidden .pth weight format
    const badRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 902,
        method: 'tools/call',
        params: {
          name: 'rti_upscale_take',
          arguments: {
            source_asset_id: 'sample_clip.mp4',
            model_id: 'seedvr2_ema_3b.pth'
          }
        }
      })
    });
    const badJson = (await badRes.json()) as { error?: { message: string }; result?: { isError?: boolean } };
    assert.ok(badJson.error || badJson.result?.isError, 'Expected non-.safetensors SeedVR2 weight to be rejected');

    // 3. Valid SeedVR2 .safetensors dispatch with 16:9 4K tiling parameters
    const okRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 903,
        method: 'tools/call',
        params: {
          name: 'rti_upscale_take',
          arguments: {
            source_asset_id: 'sample_clip.mp4',
            model_id: 'seedvr2-3b-int8-convrot.safetensors',
            upscale_factor: 2.0,
            target_resolution: 2160,
            aspect_ratio: '16:9',
            tile_size: 768,
            tile_overlap: 64,
            color_fix: 'wavelet',
            batch_size: 5,
            steps: 1
          }
        }
      })
    });
    assert.equal(okRes.status, 200);
    const okJson = (await okRes.json()) as {
      result?: { structuredContent?: { take?: { id: string }; job?: { payload?: Record<string, unknown> } } };
    };
    const payload = okJson.result?.structuredContent?.job?.payload;
    assert.ok(okJson.result?.structuredContent?.take?.id);
    assert.equal(payload?.source_asset_id, 'sample_clip.mp4');
    assert.equal(payload?.upscale_factor, 2.0);
    assert.equal(payload?.target_resolution, 2160);
    assert.equal(payload?.aspect_ratio, '16:9');
    assert.equal(payload?.tile_size, 768);
    assert.equal(payload?.tile_overlap, 64);
    assert.equal(payload?.color_fix, 'wavelet');
    assert.equal(payload?.batch_size, 5);
    assert.equal(payload?.steps, 1);
  });

  it('MCP rti_generate_image and rti_edit_image dispatch SenseNova-U1.6 .safetensors jobs and reject non-safetensors weights', async () => {
    // 1. Verify rti_generate_image & rti_edit_image appear in tools/list and catalog lists SenseNova-U1.6
    const listRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 910, method: 'tools/list', params: {} })
    });
    assert.equal(listRes.status, 200);
    const listJson = (await listRes.json()) as { result: { tools: Array<{ name: string }> } };
    assert.ok(listJson.result.tools.some((t) => t.name === 'rti_generate_image'));
    assert.ok(listJson.result.tools.some((t) => t.name === 'rti_edit_image'));

    const catRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 911, method: 'tools/call', params: { name: 'rti_get_model_catalog', arguments: {} } })
    });
    assert.equal(catRes.status, 200);
    const catJson = (await catRes.json()) as {
      result: { structuredContent: { models: Array<{ model_id: string }> } };
    };
    assert.ok(
      catJson.result.structuredContent.models.some((m) => m.model_id === 'sensenova-u1.6-int8-convrot.safetensors')
    );

    // 2. Reject forbidden .pt weight format
    const badRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 912,
        method: 'tools/call',
        params: {
          name: 'rti_generate_image',
          arguments: {
            prompt: 'A red apple on a table',
            model_id: 'sensenova_u16.pt'
          }
        }
      })
    });
    const badJson = (await badRes.json()) as { error?: { message: string }; result?: { isError?: boolean } };
    assert.ok(badJson.error || badJson.result?.isError, 'Expected non-.safetensors SenseNova weight to be rejected');

    // 3. Valid rti_generate_image with 4-step LoRA and 16:9 2K pixel budget
    const genRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 913,
        method: 'tools/call',
        params: {
          name: 'rti_generate_image',
          arguments: {
            prompt: 'Photorealistic astronaut helmet reflecting a golden black hole',
            label: 'KF01 Orbital Helmet',
            fast_lora: '4step',
            aspect_ratio: '16:9',
            pixel_budget: 2048 * 2048,
            cfg_scale: 1.0,
            timestep_shift: 3.0,
            seed: 42
          }
        }
      })
    });
    assert.equal(genRes.status, 200);
    const genJson = (await genRes.json()) as {
      result?: { structuredContent?: { take?: { id: string }; job?: { payload?: Record<string, unknown> } } };
    };
    const gp = genJson.result?.structuredContent?.job?.payload;
    assert.ok(genJson.result?.structuredContent?.take?.id);
    assert.equal(gp?.model_id, 'sensenova-u1.6-int8-convrot.safetensors');
    assert.equal(gp?.fast_lora, '4step');
    assert.equal(gp?.steps, 4);
    assert.equal(gp?.aspect_ratio, '16:9');
    assert.equal(gp?.pixel_budget, 2048 * 2048);
    assert.equal(gp?.cfg_scale, 1.0);
    assert.equal(gp?.enable_video, false);

    // 4. Valid rti_edit_image with source_take_id + second reference image + 8-step LoRA
    const completedImg = db.createCompletedTake({
      tenant_id: 'default-tenant',
      label: 'Base Portrait',
      prompt: 'Portrait',
      action: 'Generate Image',
      image: 'sensenova_base_portrait.png'
    });
    const editRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 914,
        method: 'tools/call',
        params: {
          name: 'rti_edit_image',
          arguments: {
            prompt: 'Place the astronaut from Image-1 inside the control room from Image-2',
            source_take_id: completedImg.id,
            reference_image_paths: ['control_room_ref.png'],
            fast_lora: '8step',
            img_cfg_scale: 1.5,
            cfg_norm: 'channel'
          }
        }
      })
    });
    assert.equal(editRes.status, 200);
    const editJson = (await editRes.json()) as {
      result?: { structuredContent?: { take?: { id: string }; job?: { payload?: Record<string, unknown> } } };
    };
    const ep = editJson.result?.structuredContent?.job?.payload;
    assert.equal(ep?.source_asset_id, 'sensenova_base_portrait.png');
    assert.deepEqual(ep?.reference_image_paths, ['sensenova_base_portrait.png', 'control_room_ref.png']);
    assert.equal(ep?.fast_lora, '8step');
    assert.equal(ep?.steps, 8);
    assert.equal(ep?.img_cfg_scale, 1.5);
    assert.equal(ep?.cfg_norm, 'channel');
    assert.equal(ep?.enable_video, false);

    // 5. Reject rti_edit_image when no input image is provided
    const noRefRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 915,
        method: 'tools/call',
        params: {
          name: 'rti_edit_image',
          arguments: { prompt: 'Make the sky purple' }
        }
      })
    });
    const noRefJson = (await noRefRes.json()) as { error?: { message: string }; result?: { isError?: boolean } };
    assert.ok(noRefJson.error || noRefJson.result?.isError, 'Expected rti_edit_image without reference image to fail');
  });

  it('fails closed when RTI_ALLOW_TEST_AUTH=false and honors timing-safe RTI_API_KEY', async () => {
    const prevKey = process.env.RTI_API_KEY;
    process.env.RTI_ALLOW_TEST_AUTH = 'false';
    process.env.RTI_API_KEY = 'rti-super-secret-api-key-01';
    try {
      assert.equal((await fetch(`${baseUrl}/takes`)).status, 401);
      assert.equal((await fetch(`${baseUrl}/mcp`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).status, 401);
      assert.equal((await fetch(`${baseUrl}/takes`, { headers: { Authorization: 'Bearer wrong-key' } })).status, 401);
      assert.equal((await fetch(`${baseUrl}/auth/token`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).status, 403);
      assert.equal((await fetch(`${baseUrl}/auth/runner-exchange`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).status, 403);

      const okRes = await fetch(`${baseUrl}/takes`, {
        headers: { Authorization: 'Bearer rti-super-secret-api-key-01', 'x-rti-tenant-id': 'tenant-api' }
      });
      assert.equal(okRes.status, 200);
    } finally {
      process.env.RTI_ALLOW_TEST_AUTH = 'true';
      if (prevKey === undefined) delete process.env.RTI_API_KEY;
      else process.env.RTI_API_KEY = prevKey;
    }
  });

  it('enforces strict tenant isolation across REST, MCP, profiles, signal, and assets', async () => {
    const headersA = { 'Content-Type': 'application/json', Authorization: 'Bearer test-token:user-a', 'x-rti-tenant-id': 'tenant-iso-a' };
    const headersB = { 'Content-Type': 'application/json', Authorization: 'Bearer test-token:user-b', 'x-rti-tenant-id': 'tenant-iso-b' };

    const runnerRes = await fetch(`${baseUrl}/runners/register`, {
      method: 'POST',
      headers: headersA,
      body: JSON.stringify({ name: 'Tenant-A-Runner', inventory: [{ model_id: 'minimax-h3-fl2va-int8.safetensors', quantization: 'int8', size_bytes: 100, status: 'ready' }] })
    });
    assert.equal(runnerRes.status, 201);
    const { runner } = (await runnerRes.json()) as { runner: { id: string } };

    const profRes = await fetch(`${baseUrl}/profiles`, {
      method: 'POST',
      headers: headersA,
      body: JSON.stringify({ id: 'iso-shared-id', name: 'A Bible' })
    });
    assert.equal(profRes.status, 201);

    // Tenant B cannot overwrite Tenant A's profile ID
    const profCol = await fetch(`${baseUrl}/profiles`, {
      method: 'POST',
      headers: headersB,
      body: JSON.stringify({ id: 'iso-shared-id', name: 'Hijack' })
    });
    assert.equal(profCol.status, 400);

    const assetName = `iso_secret_${Date.now()}.mp4`;
    fs.writeFileSync(path.join(tempAssetsDir, assetName), Buffer.from('secret-mp4'));
    const completedA = db.createCompletedTake({
      tenant_id: 'tenant-iso-a',
      label: 'Secret A Take',
      prompt: 'Secret',
      action: 'Generate',
      image: assetName
    });

    await fetch(`${baseUrl}/signal/messages`, {
      method: 'POST',
      headers: headersA,
      body: JSON.stringify({ from_peer: 'a', to_peer: runner.id, msg_type: 'offer', payload: {} })
    });

    assert.equal((await (await fetch(`${baseUrl}/runners`, { headers: headersB })).json() as unknown[]).length, 0);
    assert.equal((await fetch(`${baseUrl}/runners/${runner.id}`, { headers: headersB })).status, 404);
    assert.equal((await fetch(`${baseUrl}/takes/${completedA.id}`, { headers: headersB })).status, 404);
    assert.equal((await fetch(`${baseUrl}/profiles/iso-shared-id`, { headers: headersB })).status, 404);
    assert.equal((await (await fetch(`${baseUrl}/signal/messages`, { headers: headersB })).json() as unknown[]).length, 0);
    assert.equal((await fetch(`${baseUrl}/assets/${encodeURIComponent(assetName)}`, { headers: headersB })).status, 403);
    assert.equal((await fetch(`${baseUrl}/assets/${encodeURIComponent(assetName)}`, { headers: headersA })).status, 200);

    const mcpReadRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: headersB,
      body: JSON.stringify({ jsonrpc: '2.0', id: 700, method: 'resources/read', params: { uri: `rti://takes/${completedA.id}` } })
    });
    const mcpRead = (await mcpReadRes.json()) as { result?: { isError?: boolean } };
    assert.equal(mcpRead.result?.isError, true);
  });

  it('escapes XSS payloads in widgets, uses dynamic catalog options, nests timeline payload, and wakes targeted runner', async () => {
    const evilPrompt = '</script><img src=x onerror=alert(1)>';
    const xssTake = db.createCompletedTake({
      tenant_id: 'default-tenant',
      label: 'Evil <b>Label</b>',
      prompt: evilPrompt,
      action: 'Generate',
      image: `xss_${Date.now()}.mp4`
    });
    fs.writeFileSync(path.join(tempAssetsDir, xssTake.image!), Buffer.from('mp4'));

    const cfgRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 801, method: 'tools/call', params: { name: 'rti_render_widget', arguments: { widget: 'take-config' } } })
    });
    const cfgHtml = ((await cfgRes.json()) as { result: { structuredContent: { html: string } } }).result.structuredContent.html;
    assert.ok(cfgHtml.includes('ace-music-v1-flash.safetensors'));

    const tlRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 802, method: 'tools/call', params: { name: 'rti_generate_timeline', arguments: { take_ids: [xssTake.id], title: evilPrompt } } })
    });
    const tlHtml = ((await tlRes.json()) as { result: { structuredContent: { html: string } } }).result.structuredContent.html;
    assert.ok(!tlHtml.includes('</script><img'), 'Raw </script> must be escaped inside inline JSON');
    assert.ok(tlHtml.includes('\\u003c/script\\u003e'));
    assert.ok(tlHtml.includes('first_frame_path: contData.frame_asset_id'));

    // Strictly reject unsafe continuation extensions & non-safetensors latent paths
    const badLatentRes = await fetch(`${baseUrl}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 803,
        method: 'tools/call',
        params: { name: 'rti_generate_take', arguments: { prompt: 'Test', latent_tail_path: 'bad_tail.pt' } }
      })
    });
    const badLatent = (await badLatentRes.json()) as { result?: { isError?: boolean } };
    assert.equal(badLatent.result?.isError, true);

    // Targeted inbox listener notification wakes only matching runner
    let wokeA = 0;
    let wokeB = 0;
    const unsubA = db.subscribeRunnerInbox('runner-wake-a', () => { wokeA += 1; });
    const unsubB = db.subscribeRunnerInbox('runner-wake-b', () => { wokeB += 1; });
    try {
      db.notifyRunnerInbox('runner-wake-a');
      assert.equal(wokeA, 1);
      assert.equal(wokeB, 0);
    } finally {
      unsubA();
      unsubB();
    }
  });

  it('supports rti_prepare_webrtc_upload, rti_inspect_take QA, HD width/height + loras, and burned-in subtitles on rti_stitch_takes', async () => {
    const clipPath = path.join(tempAssetsDir, `qa_clip_${Date.now()}.mp4`);
    const created: string[] = [clipPath];
    try {
      execFileSync('ffmpeg', [
        '-y',
        '-f',
        'lavfi',
        '-i',
        'testsrc=duration=2:size=320x192:rate=24',
        '-f',
        'lavfi',
        '-i',
        'sine=frequency=440:duration=2:sample_rate=32000',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'aac',
        clipPath
      ]);
      const clipName = path.basename(clipPath);
      const take = db.createCompletedTake({
        tenant_id: 'default-tenant',
        label: 'QA Sample Clip',
        prompt: 'Test clip',
        action: 'Generate',
        image: clipName
      });

      // 1) WebRTC P2P upload staging descriptor (zero media bytes through MCP)
      const webrtcRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 901,
          method: 'tools/call',
          params: {
            name: 'rti_prepare_webrtc_upload',
            arguments: { asset_id: 'voice_ref.wav', all_runners: true, normalize_audio_32k: true }
          }
        })
      });
      assert.equal(webrtcRes.status, 200);
      const webrtcJson = (await webrtcRes.json()) as {
        result: { isError: boolean; structuredContent: Record<string, unknown> };
      };
      assert.equal(webrtcJson.result.isError, false);
      assert.equal(webrtcJson.result.structuredContent.transport, 'webrtc_datachannel_p2p');
      assert.equal(webrtcJson.result.structuredContent.zero_server_data_transfer, true);

      // 2) Closed-loop QA inspection via rti_inspect_take
      const inspectRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 902,
          method: 'tools/call',
          params: {
            name: 'rti_inspect_take',
            arguments: { take_id: take.id, grid_cols: 3, grid_rows: 2 }
          }
        })
      });
      assert.equal(inspectRes.status, 200);
      const inspectJson = (await inspectRes.json()) as {
        result: { isError: boolean; structuredContent: Record<string, unknown> };
      };
      assert.equal(inspectJson.result.isError, false);
      assert.ok(String(inspectJson.result.structuredContent.contact_sheet_asset_id).endsWith('.png'));
      assert.equal(inspectJson.result.structuredContent.width, 320);
      assert.equal(inspectJson.result.structuredContent.height, 192);
      assert.equal(typeof inspectJson.result.structuredContent.motion_yavg, 'number');

      // 3) Stitch with post-production ASS subtitles
      const subStitchRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 903,
          method: 'tools/call',
          params: {
            name: 'rti_stitch_takes',
            arguments: {
              take_ids: [take.id],
              label: 'Subtitled QA Cut',
              subtitles: [
                { start_sec: 0.2, end_sec: 1.8, text: 'Arise.', speaker: 'Jinwoo', style: 'emphasis' }
              ]
            }
          }
        })
      });
      assert.equal(subStitchRes.status, 200);
      const subStitchJson = (await subStitchRes.json()) as {
        result: { isError: boolean; structuredContent: { asset_id: string; local_path: string } };
      };
      assert.equal(subStitchJson.result.isError, false);
      assert.ok(subStitchJson.result.structuredContent.asset_id.endsWith('.mp4'));
      assert.ok(fs.existsSync(subStitchJson.result.structuredContent.local_path));
      created.push(subStitchJson.result.structuredContent.local_path);

      // 4) HD width/height + loras + video_shift forwarded cleanly on self-hosted server
      const hdRes = await fetch(`${baseUrl}/mcp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 904,
          method: 'tools/call',
          params: {
            name: 'rti_generate_take',
            arguments: {
              prompt: 'HD anime clash',
              width: 1280,
              height: 704,
              video_shift: 12.0,
              audio_shift: 3.0,
              sampler: 'res_multistep',
              loras: [{ name: 'h3_anime_lora.safetensors', strength: 0.6 }]
            }
          }
        })
      });
      assert.equal(hdRes.status, 200);
      const hdJson = (await hdRes.json()) as {
        result: { isError: boolean; structuredContent: { job: { payload: Record<string, unknown> } } };
      };
      assert.equal(hdJson.result.isError, false);
      assert.equal(hdJson.result.structuredContent.job.payload.width, 1280);
      assert.equal(hdJson.result.structuredContent.job.payload.height, 704);
      assert.equal(hdJson.result.structuredContent.job.payload.video_shift, 12);
      assert.equal(hdJson.result.structuredContent.job.payload.sampler, 'res_multistep');
      assert.ok(Array.isArray(hdJson.result.structuredContent.job.payload.loras));
    } finally {
      for (const f of created) {
        try {
          if (fs.existsSync(f)) fs.unlinkSync(f);
        } catch {
          // ignore
        }
      }
    }
  });
});
