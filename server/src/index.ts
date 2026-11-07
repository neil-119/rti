import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { Request, Response } from 'express';
import { WebSocketServer, WebSocket } from 'ws';
import { RtiDatabase, validateSafetensorsPolicy } from './db.js';
import { executeMcpTool, handleMcpJsonRpc, MCP_RESOURCES, MCP_TOOLS, SAFETENSORS_MODEL_CATALOG } from './mcp.js';
import { extractLastFrame, getStitchedOutputDir, resolveAssetPath, stitchVideoFiles } from './stitcher.js';
import {
  renderSequenceStitcherWidget,
  renderTakeConfigWidget,
  renderTakePlayerWidget
} from './widgets.js';

export interface AuthContext {
  uid: string;
  tenantId: string;
}

function resolveAuthContext(req: Request, db: RtiDatabase): AuthContext {
  const authHeader = req.headers.authorization || '';
  const tenantHeader =
    (typeof req.headers['x-rti-tenant-id'] === 'string' && req.headers['x-rti-tenant-id'].trim()) ||
    'default-tenant';

  let uid = 'local-user';
  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice('Bearer '.length).trim();
    if (token.startsWith('test-token:')) {
      uid = token.slice('test-token:'.length).trim() || 'local-user';
    } else if (token) {
      uid = token.length <= 64 ? token : 'local-user';
    }
  }

  db.ensureTenantMembership(uid, tenantHeader);
  return { uid, tenantId: tenantHeader };
}

function getBaseUrl(req: Request): string {
  const proto = (req.headers['x-forwarded-proto'] as string) || req.protocol || 'http';
  const host = req.headers['x-forwarded-host'] || req.headers.host || 'localhost:8081';
  return `${proto}://${host}`;
}

export function createRtiServer(dbInstance?: RtiDatabase): {
  app: express.Express;
  server: http.Server;
  db: RtiDatabase;
} {
  const db = dbInstance || new RtiDatabase();
  const app = express();

  app.use((req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, PATCH, DELETE, OPTIONS');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization, x-rti-tenant-id, Range'
    );
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true }));

  // ---------------------------------------------------------------------------
  // 1. Health & Landing Dashboard
  // ---------------------------------------------------------------------------
  app.get('/healthz', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'rti-mcp-server',
      database: 'sqlite',
      safetensors_policy: 'strict'
    });
  });

  app.get('/', (req, res) => {
    const takes = db.listTakes();
    res.type('html').send(
      renderSequenceStitcherWidget({
        baseUrl: getBaseUrl(req),
        takes
      })
    );
  });

  // ---------------------------------------------------------------------------
  // 2. Auth, Session Bootstrap & Local Runner PKCE Flow
  // ---------------------------------------------------------------------------
  app.get('/auth/session', (req, res) => {
    const { uid, tenantId } = resolveAuthContext(req, db);
    const memberships = db.ensureUserSession(uid, tenantId);
    res.json({ uid, memberships });
  });

  app.get('/login', (req, res) => {
    const runnerCallback = String(req.query.runner_callback || '');
    const codeChallenge = String(req.query.code_challenge || '');
    const state = String(req.query.state || '');
    const { uid, tenantId } = resolveAuthContext(req, db);

    const code = db.createRunnerCode(tenantId, uid, codeChallenge || undefined, state || undefined);
    const redirectUrl = runnerCallback
      ? `${runnerCallback}${runnerCallback.includes('?') ? '&' : '?'}code=${encodeURIComponent(code)}&state=${encodeURIComponent(state)}`
      : '';

    res.type('html').send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>RTI Runner Authentication</title>
  <style>
    body { background:#0c0e14; color:#f3f4f6; font-family:Inter, sans-serif; display:flex; align-items:center; justify-content:center; height:100vh; margin:0; }
    .box { background:#141824; border:1px solid #262d42; padding:28px; border-radius:14px; max-width:440px; text-align:center; }
    a.btn { display:inline-block; margin-top:16px; background:#6366f1; color:#fff; padding:10px 18px; border-radius:8px; text-decoration:none; font-weight:600; }
  </style>
</head>
<body>
  <div class="box">
    <h2 style="margin-top:0">Authorize Local GPU Runner</h2>
    <p style="color:#9ca3af;font-size:14px;">Connect your local Tauri GPU Runner to the RTI Control-Plane.</p>
    ${
      redirectUrl
        ? `<a id="authBtn" class="btn" href="${redirectUrl}">Approve &amp; Connect Runner</a>
           <script>setTimeout(() => { window.location.href = ${JSON.stringify(redirectUrl)}; }, 250);</script>`
        : `<p>Authorization Code: <code>${code}</code></p>`
    }
  </div>
</body>
</html>`);
  });

  app.post('/auth/runner-code', (req, res) => {
    const { uid, tenantId } = resolveAuthContext(req, db);
    const codeChallenge = typeof req.body?.code_challenge === 'string' ? req.body.code_challenge : undefined;
    const state = typeof req.body?.state === 'string' ? req.body.state : undefined;
    const code = db.createRunnerCode(tenantId, uid, codeChallenge, state);
    res.json({ code });
  });

  app.post('/auth/runner-exchange', (req, res) => {
    const code = String(req.body?.code || '');
    const codeVerifier = typeof req.body?.code_verifier === 'string' ? req.body.code_verifier : undefined;
    const state = typeof req.body?.state === 'string' ? req.body.state : undefined;
    const exchanged = db.exchangeRunnerCode(code, codeVerifier, state);
    if (!exchanged) {
      res.status(400).json({ error: 'Invalid or expired runner authorization code' });
      return;
    }
    res.json({
      id_token: `test-token:${exchanged.firebase_uid}`,
      refresh_token: `refresh-token:${exchanged.firebase_uid}`,
      user_uid: exchanged.firebase_uid,
      tenant_id: exchanged.tenant_id
    });
  });

  // ---------------------------------------------------------------------------
  // 3. Runner Control-Plane REST Endpoints (100% Tauri Runner Compatible)
  // ---------------------------------------------------------------------------
  app.get('/runners', (req, res) => {
    const { tenantId } = resolveAuthContext(req, db);
    res.json(db.listRunners(tenantId));
  });

  app.post('/runners/register', (req, res) => {
    try {
      const { uid, tenantId } = resolveAuthContext(req, db);
      const name = String(req.body?.name || 'Local Runner').trim();
      const capabilities =
        req.body?.capabilities && typeof req.body.capabilities === 'object' ? req.body.capabilities : {};
      const inventory = Array.isArray(req.body?.inventory) ? req.body.inventory : [];

      const runner = db.registerRunner({
        tenant_id: tenantId,
        firebase_uid: uid,
        name,
        capabilities,
        inventory
      });
      res.status(201).json({ runner });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/runners/:id', (req, res) => {
    const runner = db.getRunner(req.params.id);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(runner);
  });

  app.patch('/runners/:id', (req, res) => {
    try {
      const updated = db.updateRunner(req.params.id, {
        name: typeof req.body?.name === 'string' ? req.body.name : undefined,
        status: typeof req.body?.status === 'string' ? req.body.status : undefined,
        capabilities:
          req.body?.capabilities && typeof req.body.capabilities === 'object'
            ? req.body.capabilities
            : undefined,
        inventory: Array.isArray(req.body?.inventory) ? req.body.inventory : undefined,
        auto_unload_models:
          typeof req.body?.auto_unload_models === 'boolean' ? req.body.auto_unload_models : undefined
      });
      if (!updated) {
        res.status(404).json({ error: 'Runner not found' });
        return;
      }
      res.json(updated);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.delete('/runners/:id', (req, res) => {
    db.deleteRunner(req.params.id);
    res.status(204).end();
  });

  app.post('/runners/:id/heartbeat', (req, res) => {
    const status = typeof req.body?.status === 'string' ? req.body.status : 'online';
    const updated = db.touchRunnerHeartbeat(req.params.id, status);
    if (!updated) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(updated);
  });

  app.get('/runners/:id/inbox', async (req, res) => {
    const runnerId = req.params.id;
    db.touchRunnerHeartbeat(runnerId, 'online');

    const rawTimeout = Number(req.query.timeout_ms ?? 0);
    const timeoutMs = Number.isFinite(rawTimeout) ? Math.min(30000, Math.max(0, rawTimeout)) : 0;

    const initial = db.fetchRunnerInbox(runnerId);
    if (initial.jobs.length > 0 || initial.messages.length > 0 || timeoutMs <= 0) {
      res.json(initial);
      return;
    }

    let resolved = false;
    let unsubscribe: () => void = () => {};
    const timer = setTimeout(() => {
      if (resolved) return;
      resolved = true;
      unsubscribe();
      res.json(db.fetchRunnerInbox(runnerId));
    }, timeoutMs);

    unsubscribe = db.subscribeRunnerInbox(runnerId, () => {
      if (resolved) return;
      const next = db.fetchRunnerInbox(runnerId);
      if (next.jobs.length > 0 || next.messages.length > 0) {
        resolved = true;
        clearTimeout(timer);
        unsubscribe();
        res.json(next);
      }
    });

    req.on('close', () => {
      if (!resolved) {
        resolved = true;
        clearTimeout(timer);
        unsubscribe();
      }
    });
  });

  app.post('/runners/:id/ack', (req, res) => {
    const jobIds = Array.isArray(req.body?.job_ids) ? req.body.job_ids.map(String) : [];
    const messageIds = Array.isArray(req.body?.message_ids) ? req.body.message_ids.map(String) : [];
    const result = db.ackRunnerInbox(req.params.id, jobIds, messageIds);
    res.json(result);
  });

  app.post('/runners/:id/messages', (req, res) => {
    const clientMessageId = String(req.body?.client_message_id || crypto.randomUUID());
    const kind = String(req.body?.kind || 'status');
    const payload =
      req.body?.payload && typeof req.body.payload === 'object' ? req.body.payload : {};

    const receipt = db.recordRunnerMessage({
      runner_id: req.params.id,
      client_message_id: clientMessageId,
      kind,
      payload
    });
    res.status(201).json(receipt);
  });

  app.get('/runners/:id/receipts', (req, res) => {
    res.json(db.listRunnerReceipts(req.params.id));
  });

  app.get('/runners/:id/queue', (req, res) => {
    res.json(db.listRunnerJobs(req.params.id));
  });

  app.get('/runners/:id/stats', (req, res) => {
    const jobs = db.listRunnerJobs(req.params.id);
    const queued = jobs.filter((j) => j.status === 'queued').length;
    const running = jobs.filter((j) => j.status === 'running').length;
    const completed = jobs.filter((j) => j.status === 'completed').length;
    const failed = jobs.filter((j) => j.status === 'failed').length;
    res.json({
      runner_id: req.params.id,
      queued_jobs: queued,
      running_jobs: running,
      completed_jobs: completed,
      failed_jobs: failed
    });
  });

  // ---------------------------------------------------------------------------
  // 4. Flat Takes CRUD & Multi-Take Sequence Stitcher
  // ---------------------------------------------------------------------------
  app.get('/takes', (req, res) => {
    const statusFilter = typeof req.query.status === 'string' ? req.query.status : undefined;
    res.json(db.listTakes(undefined, statusFilter));
  });

  app.post('/takes', (req, res) => {
    try {
      const { tenantId } = resolveAuthContext(req, db);
      const label = String(req.body?.label || 'Take').trim();
      const prompt = String(req.body?.prompt || '').trim();
      if (!prompt) {
        res.status(400).json({ error: 'prompt is required' });
        return;
      }
      const action = typeof req.body?.action === 'string' ? req.body.action : 'Generate';
      const runnerId = typeof req.body?.runner_id === 'string' ? req.body.runner_id : null;
      const payload =
        req.body?.payload && typeof req.body.payload === 'object' ? req.body.payload : {};

      const check = validateSafetensorsPolicy(payload);
      if (!check.valid) {
        res.status(400).json({ error: check.reason });
        return;
      }

      const { take, job } = db.createTakeAndJob({
        tenant_id: tenantId,
        label,
        prompt,
        action,
        runner_id: runnerId,
        payload
      });
      res.status(201).json({ ...take, job_id: job.id });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/takes/stitch', async (req, res) => {
    try {
      const { tenantId } = resolveAuthContext(req, db);
      const result = await executeMcpTool(
        db,
        getBaseUrl(req),
        'rti_stitch_takes',
        req.body || {},
        tenantId
      );
      res.status(201).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/takes/:id', (req, res) => {
    const take = db.getTake(req.params.id);
    if (!take) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    res.json(take);
  });

  app.patch('/takes/:id', (req, res) => {
    const updated = db.updateTake(req.params.id, req.body || {});
    if (!updated) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    res.json(updated);
  });

  app.delete('/takes/:id', (req, res) => {
    db.deleteTake(req.params.id);
    res.status(204).end();
  });

  app.post('/takes/:id/prioritize', (req, res) => {
    const { job, take } = db.getJobByIdOrTakeId(req.params.id);
    if (!take) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    if (job) {
      db.db
        .prepare(`UPDATE jobs SET priority = priority + 10, updated_at = ? WHERE id = ?`)
        .run(db.nowEpochSeconds(), job.id);
    }
    res.json(take);
  });

  // ---------------------------------------------------------------------------
  // 5. Enclave & Media Asset Streaming (Range Request Support)
  // ---------------------------------------------------------------------------
  const handleAssetUpload = (req: Request, res: Response) => {
    const safeName = path.basename(req.params.asset_id);
    const outDir = getStitchedOutputDir();
    const targetPath = path.join(outDir, safeName);
    const bodyBuf = Buffer.isBuffer(req.body) ? req.body : Buffer.from(req.body || '');
    fs.writeFileSync(targetPath, bodyBuf);
    res.status(201).json({
      asset_id: safeName,
      size_bytes: bodyBuf.length,
      url: `${getBaseUrl(req)}/assets/${encodeURIComponent(safeName)}`
    });
  };

  app.put('/runners/:id/assets/:asset_id', express.raw({ type: '*/*', limit: '250mb' }), handleAssetUpload);
  app.put('/assets/:asset_id', express.raw({ type: '*/*', limit: '250mb' }), handleAssetUpload);

  app.post('/takes/:id/last-frame', async (req, res) => {
    const take = db.getTake(req.params.id);
    if (!take) {
      res.status(404).json({ error: `Take '${req.params.id}' not found` });
      return;
    }
    if (!take.image) {
      res.status(400).json({ error: `Take '${req.params.id}' has no completed output asset` });
      return;
    }
    const videoPath = resolveAssetPath(take.image);
    if (!videoPath) {
      res.status(404).json({ error: `Media asset '${take.image}' not found on server` });
      return;
    }
    try {
      const result = await extractLastFrame(videoPath);
      res.json({
        asset_id: result.assetId,
        path: result.outputPath,
        url: `${getBaseUrl(req)}/assets/${encodeURIComponent(result.assetId)}`
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/assets/:asset_id', (req, res) => {
    const filePath = resolveAssetPath(req.params.asset_id);
    if (!filePath) {
      res.status(404).json({ error: `Asset '${req.params.asset_id}' not found` });
      return;
    }

    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    const mimeMap: Record<string, string> = {
      '.mp4': 'video/mp4',
      '.webm': 'video/webm',
      '.wav': 'audio/wav',
      '.mp3': 'audio/mpeg',
      '.png': 'image/png',
      '.jpg': 'image/jpeg',
      '.jpeg': 'image/jpeg'
    };
    const contentType = mimeMap[ext] || 'application/octet-stream';
    const range = req.headers.range;

    if (range) {
      const parts = range.replace(/bytes=/, '').split('-');
      const start = parseInt(parts[0], 10);
      const end = parts[1] ? parseInt(parts[1], 10) : stat.size - 1;
      const chunksize = end - start + 1;
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
        'Accept-Ranges': 'bytes',
        'Content-Length': chunksize,
        'Content-Type': contentType
      });
      fs.createReadStream(filePath, { start, end }).pipe(res);
    } else {
      res.writeHead(200, {
        'Content-Length': stat.size,
        'Accept-Ranges': 'bytes',
        'Content-Type': contentType
      });
      fs.createReadStream(filePath).pipe(res);
    }
  });

  // ---------------------------------------------------------------------------
  // 6. Interactive Generative UI Widgets
  // ---------------------------------------------------------------------------
  app.get('/widgets/take-config', (req, res) => {
    res.type('html').send(
      renderTakeConfigWidget({
        baseUrl: getBaseUrl(req),
        defaultPrompt:
          typeof req.query.prompt === 'string'
            ? req.query.prompt
            : typeof req.query.default_prompt === 'string'
            ? req.query.default_prompt
            : '',
        defaultLabel: typeof req.query.label === 'string' ? req.query.label : 'Take 1',
        firstFramePath: typeof req.query.first_frame_path === 'string' ? req.query.first_frame_path : '',
        referenceImagePath: typeof req.query.ref_img === 'string' ? req.query.ref_img : '',
        referenceAudioPath: typeof req.query.ref_audio === 'string' ? req.query.ref_audio : '',
        aspectRatio: typeof req.query.aspect_ratio === 'string' ? req.query.aspect_ratio : undefined,
        cameraMovement: typeof req.query.camera === 'string' ? req.query.camera : undefined,
        durationSec: req.query.duration ? parseFloat(String(req.query.duration)) : undefined
      })
    );
  });

  app.get('/widgets/take-player', (req, res) => {
    const takeId = typeof req.query.take_id === 'string' ? req.query.take_id : '';
    const take = takeId ? db.getTake(takeId) : db.listTakes()[0] ?? null;
    res.type('html').send(
      renderTakePlayerWidget({
        baseUrl: getBaseUrl(req),
        take
      })
    );
  });

  app.get('/widgets/sequence-stitcher', (req, res) => {
    const takes = db.listTakes();
    const selectedIds =
      typeof req.query.take_ids === 'string'
        ? req.query.take_ids.split(',').map((s) => s.trim()).filter(Boolean)
        : undefined;
    res.type('html').send(
      renderSequenceStitcherWidget({
        baseUrl: getBaseUrl(req),
        takes,
        selectedTakeIds: selectedIds
      })
    );
  });

  // ---------------------------------------------------------------------------
  // 7. WebRTC Signaling Endpoints (Compatible with Tauri Runner Gateway)
  // ---------------------------------------------------------------------------
  const handleSignalTicket = (req: Request, res: Response) => {
    const { uid, tenantId } = resolveAuthContext(req, db);
    res.json({
      ticket: crypto.randomUUID(),
      uid,
      tenant_id: tenantId,
      expires_in: 300
    });
  };
  app.post('/signal/ticket', handleSignalTicket);
  app.post('/api/v1/signal/ticket', handleSignalTicket);

  app.get('/signal/messages', (req, res) => {
    const toPeer = String(req.query.to_peer || req.query.peer_id || '');
    const rows = toPeer
      ? db.db.prepare(`SELECT * FROM signal_messages WHERE to_peer = ? ORDER BY created_at ASC`).all(toPeer)
      : db.db.prepare(`SELECT * FROM signal_messages ORDER BY created_at ASC LIMIT 50`).all();
    res.json(rows);
  });

  app.post('/signal/messages', (req, res) => {
    const { tenantId } = resolveAuthContext(req, db);
    const id = crypto.randomUUID();
    const fromPeer = String(req.body?.from_peer || 'client');
    const toPeer = String(req.body?.to_peer || 'runner');
    const msgType = String(req.body?.msg_type || 'signal');
    const payload = req.body?.payload && typeof req.body.payload === 'object' ? req.body.payload : {};
    db.db
      .prepare(
        `INSERT INTO signal_messages (id, tenant_id, from_peer, to_peer, msg_type, payload_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .run(id, tenantId, fromPeer, toPeer, msgType, JSON.stringify(payload), db.nowEpochSeconds());
    res.status(201).json({ id });
  });

  // ---------------------------------------------------------------------------
  // 8. Model Context Protocol (MCP) Server Endpoints (HTTP JSON-RPC & SSE)
  // ---------------------------------------------------------------------------
  const sseSessions = new Map<string, Response>();

  app.get('/mcp', (req, res) => {
    res.json({
      name: 'rti-mcp-server',
      version: '1.0.0',
      protocolVersion: '2024-11-05',
      safetensors_policy: 'ONLY .safetensors model weights are permitted.',
      capabilities: {
        tools: { listChanged: false },
        resources: { listChanged: false, subscribe: false }
      },
      tools: MCP_TOOLS,
      resources: MCP_RESOURCES,
      models: SAFETENSORS_MODEL_CATALOG,
      sse_url: `${getBaseUrl(req)}/mcp/sse`,
      widgets: {
        take_config: `${getBaseUrl(req)}/widgets/take-config`,
        take_player: `${getBaseUrl(req)}/widgets/take-player`,
        sequence_stitcher: `${getBaseUrl(req)}/widgets/sequence-stitcher`
      }
    });
  });

  app.get('/mcp/sse', (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sessionId = crypto.randomUUID();
    sseSessions.set(sessionId, res);

    const postEndpoint = `${getBaseUrl(req)}/mcp/messages?sessionId=${sessionId}`;
    res.write(`event: endpoint\ndata: ${postEndpoint}\n\n`);

    req.on('close', () => {
      sseSessions.delete(sessionId);
    });
  });

  app.post('/mcp/messages', async (req, res) => {
    const sessionId = String(req.query.sessionId || '');
    const sseRes = sseSessions.get(sessionId);
    const baseUrl = getBaseUrl(req);
    const body = req.body;

    const response = await handleMcpJsonRpc(db, baseUrl, (body || {}) as Record<string, unknown>);

    if (sseRes && !sseRes.writableEnded) {
      sseRes.write(`event: message\ndata: ${JSON.stringify(response)}\n\n`);
      res.status(202).json({ status: 'accepted' });
    } else {
      res.json(response);
    }
  });

  app.post('/mcp', async (req, res) => {
    const body = req.body;
    const baseUrl = getBaseUrl(req);
    if (Array.isArray(body)) {
      const responses = await Promise.all(
        body.map((item) => handleMcpJsonRpc(db, baseUrl, item as Record<string, unknown>))
      );
      res.json(responses);
      return;
    }
    const response = await handleMcpJsonRpc(db, baseUrl, (body || {}) as Record<string, unknown>);
    res.json(response);
  });

  const server = http.createServer(app);

  // WebSocket signaling server for `/signal/ws` and `/api/v1/signal/ws`
  const wss = new WebSocketServer({ noServer: true });
  const peers = new Set<WebSocket>();

  wss.on('connection', (ws) => {
    peers.add(ws);
    ws.on('message', (data) => {
      const text = data.toString();
      for (const client of peers) {
        if (client !== ws && client.readyState === WebSocket.OPEN) {
          client.send(text);
        }
      }
    });
    ws.on('close', () => {
      peers.delete(ws);
    });
  });

  server.on('upgrade', (request, socket, head) => {
    const pathname = new URL(request.url || '/', 'http://localhost').pathname;
    if (pathname === '/signal/ws' || pathname === '/api/v1/signal/ws') {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit('connection', ws, request);
      });
    } else {
      socket.destroy();
    }
  });

  return { app, server, db };
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMain) {
  const port = Number(process.env.PORT || 8080);
  const { server } = createRtiServer();
  server.listen(port, '0.0.0.0', () => {
    console.log(`[RTI MCP Server] Listening on http://0.0.0.0:${port} (SQLite: ${process.env.RTI_SQLITE_PATH || ':memory:'})`);
  });
}
