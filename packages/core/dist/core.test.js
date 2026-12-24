import assert from 'node:assert/strict';
import test from 'node:test';
import { Hono } from 'hono';
import { clearFirebaseJwksCacheForTest, sha256Base64Url, sha256Hex, timingSafeEqualStr, verifyFirebaseIdToken } from './auth.js';
import { contentTypeForAsset, parseByteRange, readJsonObject, safeDecodeSegment } from './http.js';
import { createMcpJsonRpcHandler, resolveDefaultModelId } from './mcp.js';
import { registerCoreControlPlaneRoutes } from './routes.js';
function b64UrlJson(value) {
    return Buffer.from(JSON.stringify(value), 'utf8').toString('base64url');
}
test('parseByteRange handles valid, open-ended, suffix, and invalid ranges', () => {
    assert.equal(parseByteRange(null, 100), null);
    assert.deepEqual(parseByteRange('bytes=0-9', 100), { offset: 0, length: 10, start: 0, end: 9 });
    assert.deepEqual(parseByteRange('bytes=90-', 100), { offset: 90, length: 10, start: 90, end: 99 });
    assert.deepEqual(parseByteRange('bytes=-10', 100), { offset: 90, length: 10, start: 90, end: 99 });
    assert.deepEqual(parseByteRange('bytes=50-999', 100), { offset: 50, length: 50, start: 50, end: 99 });
    assert.equal(parseByteRange('bytes=100-110', 100), 'unsatisfiable');
    assert.equal(parseByteRange('bytes=20-10', 100), 'unsatisfiable');
    assert.equal(parseByteRange('bytes=0-1,2-3', 100), 'unsatisfiable');
    assert.equal(parseByteRange('items=0-5', 100), 'unsatisfiable');
    assert.equal(parseByteRange('bytes=-0', 100), 'unsatisfiable');
});
test('contentTypeForAsset and safeDecodeSegment behave safely', () => {
    assert.equal(contentTypeForAsset('clip.MP4'), 'video/mp4');
    assert.equal(contentTypeForAsset('score.wav'), 'audio/wav');
    assert.equal(contentTypeForAsset('frame.png'), 'image/png');
    assert.equal(contentTypeForAsset('unknown.xyz'), 'application/octet-stream');
    assert.equal(safeDecodeSegment('runner%201'), 'runner 1');
    assert.equal(safeDecodeSegment('%E0%A4%A'), null);
});
test('timingSafeEqualStr and sha256 helpers work via Web Crypto', async () => {
    assert.equal(await timingSafeEqualStr('secret-a', 'secret-a'), true);
    assert.equal(await timingSafeEqualStr('secret-a', 'secret-b'), false);
    assert.equal((await sha256Hex('abc')).length, 64);
    assert.equal(await sha256Base64Url('abc'), 'ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0');
});
test('resolveDefaultModelId returns strictly .safetensors defaults', () => {
    assert.equal(resolveDefaultModelId('rti_generate_image'), 'sensenova-u1.6-int8-convrot.safetensors');
    assert.equal(resolveDefaultModelId('rti_edit_image'), 'sensenova-u1.6-int8-convrot.safetensors');
    assert.equal(resolveDefaultModelId('rti_generate_music'), 'ace-music-v1-flash.safetensors');
    assert.equal(resolveDefaultModelId('rti_upscale_take'), 'seedvr2-3b-int8-convrot.safetensors');
    assert.equal(resolveDefaultModelId('rti_generate_take'), 'minimax-h3-pi-4step-dwd-int8.safetensors');
    assert.equal(resolveDefaultModelId('rti_generate_take', undefined, { reference_audio_path: 'maomao.wav' }), 'minimax-h3-ref2va-turbo-4step-int8.safetensors');
    assert.equal(resolveDefaultModelId('rti_generate_take', undefined, { reference_image_paths: ['ref.png'] }), 'minimax-h3-ref2va-turbo-4step-int8.safetensors');
    assert.equal(resolveDefaultModelId('rti_generate_take', 'custom.safetensors'), 'custom.safetensors');
});
test('createMcpJsonRpcHandler returns RTI_MCP_INSTRUCTIONS on initialize', async () => {
    const handler = createMcpJsonRpcHandler({
        serverName: 'test-mcp',
        serverVersion: '1.0.0',
        tools: [],
        resources: [],
        executeTool: () => ({}),
        readResource: () => ({ uri: 'rti://test', mimeType: 'text/plain', text: '' })
    });
    const resp = await handler({}, { jsonrpc: '2.0', id: 1, method: 'initialize' });
    const result = resp.result;
    assert.equal(typeof result.instructions, 'string');
    assert.match(String(result.instructions), /minimax-h3-ref2va-turbo-4step-int8\.safetensors/);
    assert.match(String(result.instructions), /minimax-h3-pi-4step-dwd-int8\.safetensors/);
    assert.match(String(result.instructions), /subject_definitions:/);
});
test('verifyFirebaseIdToken validates RS256 signatures and claims via Web Crypto', async () => {
    clearFirebaseJwksCacheForTest();
    const keyPair = await globalThis.crypto.subtle.generateKey({
        name: 'RSASSA-PKCS1-v1_5',
        modulusLength: 2048,
        publicExponent: new Uint8Array([1, 0, 1]),
        hash: 'SHA-256'
    }, true, ['sign', 'verify']);
    const pubJwk = (await globalThis.crypto.subtle.exportKey('jwk', keyPair.publicKey));
    pubJwk.kid = 'k-test';
    pubJwk.alg = 'RS256';
    pubJwk.use = 'sig';
    const now = Math.floor(Date.now() / 1000);
    const header = b64UrlJson({ alg: 'RS256', kid: 'k-test' });
    const payload = b64UrlJson({
        aud: 'rti-test-proj',
        iss: 'https://securetoken.google.com/rti-test-proj',
        sub: 'uid-123',
        email: 'dev@rti.ai',
        iat: now - 5,
        exp: now + 300
    });
    const sigBuf = await globalThis.crypto.subtle.sign('RSASSA-PKCS1-v1_5', keyPair.privateKey, new TextEncoder().encode(`${header}.${payload}`));
    const token = `${header}.${payload}.${Buffer.from(sigBuf).toString('base64url')}`;
    const ok = await verifyFirebaseIdToken(token, 'rti-test-proj', [pubJwk]);
    assert.deepEqual(ok, { uid: 'uid-123', email: 'dev@rti.ai' });
    const wrongProj = await verifyFirebaseIdToken(token, 'other-proj', [pubJwk]);
    assert.equal(wrongProj, null);
    const tampered = `${header}.${payload}.${Buffer.from(sigBuf).toString('base64url').slice(0, -2)}AA`;
    assert.equal(await verifyFirebaseIdToken(tampered, 'rti-test-proj', [pubJwk]), null);
});
test('registerCoreControlPlaneRoutes registers shared Hono routes and validates safetensors', async () => {
    const runners = new Map();
    const store = {
        async listRunners(tenantId) {
            return [...runners.values()].filter((r) => r.tenant_id === tenantId);
        },
        async getRunner(id, tenantId) {
            const r = runners.get(id);
            return r && r.tenant_id === tenantId ? r : null;
        },
        async registerRunner(input) {
            const rec = {
                id: input.id || 'r-1',
                tenant_id: input.tenant_id,
                name: input.name,
                status: 'online',
                capabilities: input.capabilities,
                inventory: input.inventory,
                auto_unload_models: Boolean(input.auto_unload_models)
            };
            runners.set(rec.id, rec);
            return rec;
        },
        async updateRunner(id, tenantId, patch) {
            const r = runners.get(id);
            if (!r || r.tenant_id !== tenantId)
                return null;
            const next = { ...r, ...patch };
            runners.set(id, next);
            return next;
        },
        async heartbeatRunner(id, tenantId) {
            const r = runners.get(id);
            return r && r.tenant_id === tenantId ? r : null;
        },
        async ackRunnerInbox() {
            return { jobs_acked: 0, messages_acked: 0 };
        },
        async recordRunnerMessage(input) {
            return { id: 'm-1', client_message_id: input.client_message_id, created: true };
        },
        async listRunnerReceipts() {
            return [];
        },
        async createTakeAndJob() { },
        async getTake() {
            return null;
        },
        async listTakes() {
            return [];
        },
        async cancelJobOrTake() {
            return false;
        },
        async upsertProfile(p) {
            return p;
        },
        async getProfile() {
            return null;
        },
        async listProfiles() {
            return [];
        }
    };
    const app = new Hono({ strict: false });
    registerCoreControlPlaneRoutes(app, {
        authenticate: async () => ({ uid: 'u1', tenantId: 't1', isTestAuth: true }),
        getStore: () => store
    });
    const badReg = await app.request('http://localhost/runners/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            name: 'bad',
            inventory: [{ model_id: 'evil.ckpt' }]
        })
    });
    assert.equal(badReg.status, 400);
    const okReg = await app.request('http://localhost/runners/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            name: 'good-gpu',
            inventory: [{ model_id: 'minimax-h3.safetensors' }]
        })
    });
    assert.equal(okReg.status, 201);
    const listed = await app.request('http://localhost/runners');
    assert.equal(listed.status, 200);
    const rows = (await listed.json());
    assert.equal(rows.length, 1);
    assert.equal(rows[0].name, 'good-gpu');
});
test('readJsonObject enforces maxBytes and rejects non-object JSON', async () => {
    const oversized = new Request('http://localhost/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: 'x'.repeat(1024) })
    });
    const res413 = await readJsonObject(oversized, 128);
    assert.equal(res413.ok, false);
    if (!res413.ok)
        assert.equal(res413.status, 413);
    const arrayBody = new Request('http://localhost/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify([1, 2, 3])
    });
    const res400 = await readJsonObject(arrayBody, 128);
    assert.equal(res400.ok, false);
    if (!res400.ok)
        assert.equal(res400.status, 400);
    const emptyAllowed = new Request('http://localhost/test', { method: 'POST' });
    const resOk = await readJsonObject(emptyAllowed, 128, { allowEmpty: true });
    assert.deepEqual(resOk, { ok: true, data: {} });
});
test('rti_generate_take validates swappable loras and rejects traversal or legacy formats', async () => {
    const { executeCoreMcpTool } = await import('./mcp.js');
    const queued = [];
    const store = {
        async listRunners() { return []; },
        async getRunner() { return null; },
        async registerRunner(input) {
            return {
                id: 'r1',
                tenant_id: input.tenant_id,
                name: input.name,
                status: 'online',
                capabilities: input.capabilities,
                inventory: input.inventory,
                auto_unload_models: false
            };
        },
        async updateRunner() { return null; },
        async heartbeatRunner() { return null; },
        async ackRunnerInbox() { return { jobs_acked: 0, messages_acked: 0 }; },
        async recordRunnerMessage(input) {
            return { id: 'm-1', client_message_id: input.client_message_id, created: true };
        },
        async listRunnerReceipts() { return []; },
        async createTakeAndJob(take, job) { queued.push({ take, job }); },
        async getTake() { return null; },
        async listTakes() { return []; },
        async cancelJobOrTake() { return false; },
        async upsertProfile(p) { return p; },
        async getProfile() { return null; },
        async listProfiles() { return []; }
    };
    const auth = { uid: 'u1', tenantId: 't1', isTestAuth: true };
    await assert.rejects(() => executeCoreMcpTool(store, auth, 'http://localhost:8081', 'rti_generate_take', {
        prompt: 'test',
        loras: [{ name: '../evil.safetensors', strength: 0.5 }]
    }), /filename-only/i);
    await assert.rejects(() => executeCoreMcpTool(store, auth, 'http://localhost:8081', 'rti_generate_take', {
        prompt: 'test',
        loras: [{ name: 'bad_lora.ckpt', strength: 0.5 }]
    }), /safetensors/i);
    await assert.rejects(() => executeCoreMcpTool(store, auth, 'http://localhost:8081', 'rti_generate_take', {
        prompt: 'test',
        loras: [{ name: 'H3_Combat_V2.safetensors', strength: 0.7, start_step: 5, end_step: 3 }]
    }), /step range/i);
    await executeCoreMcpTool(store, auth, 'http://localhost:8081', 'rti_generate_take', {
        prompt: 'prfight2 test action beat',
        reference_audio_paths: ['jinwoo.wav', 'hisoka.wav'],
        video_shift: 12.0,
        audio_shift: 3.0,
        loras: [
            { name: 'H3_Combat_V2.safetensors', strength: 0.7, start_step: 0, end_step: 5 },
            { name: 'h3_anime_lora.safetensors', strength: 0.6 }
        ]
    });
    assert.equal(queued.length, 1);
    assert.equal(queued[0].take.model_id, 'minimax-h3-ref2va-turbo-4step-int8.safetensors');
});
test('capability-aware routing, HD width/height, WebRTC upload plan, and runner-side stitch/inspect', async () => {
    const { executeCoreMcpTool } = await import('./mcp.js');
    const queued = [];
    const runners = [
        {
            id: 'spark-head',
            tenant_id: 't1',
            name: 'DGX Spark Head',
            status: 'online',
            capabilities: {
                vram_gb: 128,
                available_loras: ['h3_anime_lora.safetensors', 'H3_Combat_V2.safetensors']
            },
            inventory: [
                { model_id: 'minimax-h3', quantization: 'int8' },
                { model_id: 'ace-music-v1-flash', quantization: 'bf16' }
            ],
            auto_unload_models: false
        },
        {
            id: 'spark-worker',
            tenant_id: 't1',
            name: 'DGX Spark Worker',
            status: 'online',
            capabilities: {
                vram_gb: 128,
                available_loras: ['h3_anime_lora.safetensors']
            },
            inventory: [{ model_id: 'minimax-h3', quantization: 'int8' }],
            auto_unload_models: false
        }
    ];
    const store = {
        async listRunners() { return runners; },
        async getRunner(id) { return runners.find((r) => r.id === id) ?? null; },
        async registerRunner(input) { return runners[0]; },
        async updateRunner() { return null; },
        async heartbeatRunner() { return null; },
        async ackRunnerInbox() { return { jobs_acked: 0, messages_acked: 0 }; },
        async recordRunnerMessage(input) {
            return { id: 'm-1', client_message_id: input.client_message_id, created: true };
        },
        async listRunnerReceipts() { return []; },
        async createTakeAndJob(take, job) { queued.push({ take: take, job: job }); },
        async getTake() { return null; },
        async listTakes() { return []; },
        async cancelJobOrTake() { return false; },
        async upsertProfile(p) { return p; },
        async getProfile() { return null; },
        async listProfiles() { return []; }
    };
    const auth = { uid: 'u1', tenantId: 't1', isTestAuth: true };
    // 1) Music job auto-routes strictly to spark-head (the only runner with ace-music-v1-flash)
    await executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_generate_music', {
        prompt: 'Epic dark anime battle score',
        duration_sec: 72
    });
    assert.equal(queued[0].job.runner_id, 'spark-head');
    // 2) Combat V2 LoRA auto-routes to spark-head; width/height snap to 32px multiples
    await executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_generate_take', {
        prompt: 'High-speed fight',
        width: 1285,
        height: 700,
        loras: [{ name: 'H3_Combat_V2.safetensors', strength: 0.65 }]
    });
    assert.equal(queued[1].job.runner_id, 'spark-head');
    const p1 = queued[1].job.payload;
    assert.equal(p1.width, 1280);
    assert.equal(p1.height, 704);
    // 3) Missing LoRA fails fast with LORA_NOT_INSTALLED
    await assert.rejects(() => executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_generate_take', {
        prompt: 'test',
        loras: [{ name: 'missing_custom_lora.safetensors', strength: 0.5 }]
    }), /LORA_NOT_INSTALLED/);
    // 4) WebRTC P2P upload plan transfers zero bytes through MCP and targets all online runners
    const uploadPlan = (await executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_prepare_webrtc_upload', {
        asset_id: 'hisoka_ref.wav',
        all_runners: true,
        normalize_audio_32k: true
    }));
    assert.equal(uploadPlan.transport, 'webrtc_datachannel_p2p');
    assert.equal(uploadPlan.zero_server_data_transfer, true);
    assert.equal(uploadPlan.targets.length, 2);
    assert.ok(String(uploadPlan.cli_command).includes('--normalize-audio-32k'));
    // 5) Cloud Worker rti_stitch_takes & rti_inspect_take enqueue runner-side FFmpeg jobs
    const stitchOut = (await executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_stitch_takes', {
        clips: [
            { asset_id: 'shot_01.mp4', fade_out_sec: 0.3 },
            { type: 'title_card', duration_sec: 2.5, title: 'FAN-MADE AI CONTENT DISCLAIMER', body: 'Parody\nNot endorsed', bg_color: '#08080D' },
            { asset_id: 'shot_02.mp4', trim_start: 0.042, fade_in_sec: 0.2 }
        ],
        score_audio_asset_id: 'ost.wav',
        score_start_sec: 9.083,
        score_trim_start_sec: 2.5,
        subtitles: [{ start_sec: 1.0, end_sec: 3.5, text: 'Arise.', speaker: 'Jinwoo', style: 'emphasis' }]
    }));
    assert.equal(stitchOut.mode, 'runner_job');
    const stitchJob = stitchOut.job;
    assert.equal(stitchJob.job_type, 'stitch_takes');
    const stitchPayload = stitchJob.payload;
    const stitchClips = stitchPayload.clips;
    assert.equal(stitchClips.length, 3);
    assert.equal(stitchClips[1].type, 'title_card');
    assert.equal(stitchClips[1].duration_sec, 2.5);
    assert.equal(stitchClips[0].fade_out_sec, 0.3);
    assert.equal(stitchClips[2].fade_in_sec, 0.2);
    assert.equal(stitchPayload.score_start_sec, 9.083);
    assert.equal(stitchPayload.score_trim_start_sec, 2.5);
    const inspectOut = (await executeCoreMcpTool(store, auth, 'https://rti.ai', 'rti_inspect_take', {
        asset_id: 'shot_01.mp4',
        grid_cols: 4,
        grid_rows: 3,
        start_sec: 3.4,
        end_sec: 4.85,
        burn_timestamps: true
    }));
    assert.equal(inspectOut.mode, 'runner_job');
    const inspectJob = inspectOut.job;
    assert.equal(inspectJob.job_type, 'inspect_take');
    const inspectPayload = inspectJob.payload;
    assert.equal(inspectPayload.start_sec, 3.4);
    assert.equal(inspectPayload.end_sec, 4.85);
    assert.equal(inspectPayload.burn_timestamps, true);
});
