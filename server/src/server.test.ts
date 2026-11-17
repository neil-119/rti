import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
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
            speech_prompt: 'Speak clearly',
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
    assert.equal(p.speech_prompt, 'Speak clearly');
    assert.equal(p.voice_description, 'Deep broadcaster');
    assert.equal(p.quant, 'bf16');
  });
});
