import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { Request, Response } from 'express';
import { WebSocketServer, WebSocket } from 'ws';
import {
  applyProfileAudioPolicy,
  RtiDatabase,
  validatePromptAgainstProfile,
  validateSafetensorsPolicy
} from './db.js';
import { executeMcpTool, handleMcpJsonRpc, MCP_RESOURCES, MCP_TOOLS, SAFETENSORS_MODEL_CATALOG } from './mcp.js';
import {
  extractContinuationState,
  getStitchedOutputDir,
  resolveAssetPath,
  stitchVideoFiles
} from './stitcher.js';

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
  const publicBase = (process.env.RTI_PUBLIC_BASE_URL || '').trim().replace(/\/+$/, '');
  if (publicBase) {
    return publicBase;
  }
  const proto = (req.headers['x-forwarded-proto'] as string) || req.protocol || 'http';
  const defaultHost = `${process.env.HOST && process.env.HOST !== '0.0.0.0' ? process.env.HOST : 'localhost'}:${process.env.PORT || 8081}`;
  const host = req.headers['x-forwarded-host'] || req.headers.host || defaultHost;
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
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization, x-rti-tenant-id, Range, Accept, X-Requested-With'
    );
    res.setHeader('Access-Control-Expose-Headers', 'Content-Range, Accept-Ranges, Content-Length');
    res.setHeader('Access-Control-Allow-Private-Network', 'true');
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

  app.get('/', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'rti-mcp-server',
      mode: 'chat-first-mcp',
      mcp_endpoint: '/mcp'
    });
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
    const rawCallback = String(req.query.runner_callback || '').trim();
    const codeChallenge = String(req.query.code_challenge || '');
    const state = String(req.query.state || '');
    const { uid, tenantId } = resolveAuthContext(req, db);

    // Strictly allowlist loopback / Tauri runner callbacks to prevent open-redirect & javascript: XSS
    let safeCallback = '';
    if (rawCallback) {
      try {
        const parsed = new URL(rawCallback);
        const isAllowedLoopback =
          parsed.protocol === 'http:' &&
          (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost' || parsed.hostname === '[::1]');
        const isAllowedTauri = parsed.protocol === 'tauri:';
        if (isAllowedLoopback || isAllowedTauri) {
          safeCallback = parsed.toString();
        }
      } catch {
        safeCallback = '';
      }
    }

    const code = db.createRunnerCode(tenantId, uid, codeChallenge || undefined, state || undefined);
    const redirectUrl = safeCallback
      ? `${safeCallback}${safeCallback.includes('?') ? '&' : '?'}code=${encodeURIComponent(code)}&state=${encodeURIComponent(state)}`
      : '';
    const escHtml = (s: string) =>
      s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    const safeJsonScript = (v: unknown) => JSON.stringify(v).replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/&/g, '\\u0026');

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
        ? `<a id="authBtn" class="btn" href="${escHtml(redirectUrl)}">Approve &amp; Connect Runner</a>
           <script>setTimeout(() => { window.location.href = ${safeJsonScript(redirectUrl)}; }, 250);</script>`
        : `<p>Authorization Code: <code>${escHtml(code)}</code></p>`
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

  app.post('/auth/token', (req, res) => {
    const refreshToken = String(req.body?.refresh_token || '');
    let uid = 'local-user';
    if (refreshToken.startsWith('refresh-token:')) {
      uid = refreshToken.slice('refresh-token:'.length).trim() || 'local-user';
    } else if (refreshToken) {
      uid = refreshToken;
    }
    res.json({
      access_token: `test-token:${uid}`,
      expires_in: '3600',
      token_type: 'Bearer',
      refresh_token: refreshToken || `refresh-token:${uid}`,
      id_token: `test-token:${uid}`,
      user_id: uid,
      project_id: 'rti-local'
    });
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
  // 3.5 Continuity Profiles (Character/Set Bible & Guardrails)
  // ---------------------------------------------------------------------------
  app.get('/profiles', (req, res) => {
    const { tenantId } = resolveAuthContext(req, db);
    const profiles = db.listProfiles(tenantId);
    res.json({ profiles, count: profiles.length });
  });

  app.post('/profiles', async (req, res) => {
    try {
      const { tenantId } = resolveAuthContext(req, db);
      const result = await executeMcpTool(
        db,
        getBaseUrl(req),
        'rti_upsert_profile',
        req.body || {},
        tenantId
      );
      res.status(201).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/profiles/:id', (req, res) => {
    const profile = db.getProfile(req.params.id);
    if (!profile) {
      res.status(404).json({ error: `Continuity Profile '${req.params.id}' not found` });
      return;
    }
    res.json({ profile });
  });

  app.delete('/profiles/:id', (req, res) => {
    db.deleteProfile(req.params.id);
    res.status(204).end();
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
      let prompt = String(req.body?.prompt || '').trim();
      if (!prompt) {
        res.status(400).json({ error: 'prompt is required' });
        return;
      }
      const action = typeof req.body?.action === 'string' ? req.body.action : 'Generate';
      const runnerId = typeof req.body?.runner_id === 'string' ? req.body.runner_id : null;
      const payload =
        req.body?.payload && typeof req.body.payload === 'object' ? { ...req.body.payload } : {};

      const profileId =
        typeof req.body?.profile_id === 'string' && req.body.profile_id.trim()
          ? req.body.profile_id.trim()
          : typeof payload.profile_id === 'string' && payload.profile_id.trim()
            ? payload.profile_id.trim()
            : null;
      if (profileId) {
        const profile = db.getProfile(profileId);
        if (!profile) {
          res.status(404).json({ error: `Continuity Profile '${profileId}' not found` });
          return;
        }
        const promptCheck = validatePromptAgainstProfile(prompt, profile);
        if (!promptCheck.valid) {
          res.status(400).json({ error: promptCheck.reason, violations: promptCheck.violations });
          return;
        }
        const targetModelLower = String(payload.model_id || '').toLowerCase();
        const isAudioOnlyMusicOrTts =
          targetModelLower.includes('ace-step') ||
          targetModelLower.includes('acestep') ||
          targetModelLower.includes('ace-music') ||
          targetModelLower.includes('acemusic') ||
          targetModelLower.includes('ming');
        if (!isAudioOnlyMusicOrTts) {
          prompt = applyProfileAudioPolicy(prompt, profile);
        }
        payload.profile_id = profile.id;
        if (payload.seed === undefined && profile.default_seed != null) {
          payload.seed = profile.default_seed;
        }
      }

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

  app.post('/takes/timeline', async (req, res) => {
    try {
      const { tenantId } = resolveAuthContext(req, db);
      const result = await executeMcpTool(
        db,
        getBaseUrl(req),
        'rti_generate_timeline',
        req.body || {},
        tenantId
      );
      res.status(200).json(result);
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
  const ALLOWED_UPLOAD_EXTS = new Set([
    '.mp4',
    '.webm',
    '.wav',
    '.mp3',
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.safetensors'
  ]);
  const handleAssetUpload = (req: Request, res: Response) => {
    const safeName = path.basename(req.params.asset_id || '').trim();
    const ext = path.extname(safeName).toLowerCase();
    if (!safeName || safeName === '.' || safeName === '..' || !ALLOWED_UPLOAD_EXTS.has(ext)) {
      res.status(400).json({ error: `Disallowed or invalid asset filename: '${safeName}'` });
      return;
    }
    const outDir = getStitchedOutputDir();
    const targetPath = path.join(outDir, safeName);
    const bodyBuf = Buffer.isBuffer(req.body)
      ? req.body
      : typeof req.body === 'string'
        ? Buffer.from(req.body)
        : Buffer.alloc(0);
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
      const result = await extractContinuationState(videoPath);
      const base = getBaseUrl(req);
      res.json({
        asset_id: result.frameAssetId,
        path: result.frameOutputPath,
        url: `${base}/assets/${encodeURIComponent(result.frameAssetId)}`,
        audio_tail_asset_id: result.audioTailAssetId,
        audio_tail_url: result.audioTailAssetId
          ? `${base}/assets/${encodeURIComponent(result.audioTailAssetId)}`
          : null
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/takes/:id/continuation', async (req, res) => {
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
    const rawTailSec = Number(req.body?.tail_audio_sec);
    const tailAudioSec = Number.isFinite(rawTailSec) ? rawTailSec : 0.25;
    try {
      const result = await extractContinuationState(videoPath, tailAudioSec);
      const base = getBaseUrl(req);
      res.json({
        take_id: take.id,
        frame_asset_id: result.frameAssetId,
        frame_path: result.frameOutputPath,
        frame_url: `${base}/assets/${encodeURIComponent(result.frameAssetId)}`,
        audio_tail_asset_id: result.audioTailAssetId,
        audio_tail_path: result.audioTailOutputPath,
        audio_tail_url: result.audioTailAssetId
          ? `${base}/assets/${encodeURIComponent(result.audioTailAssetId)}`
          : null
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  const serveFileWithRange = (req: Request, res: Response, filePath: string) => {
    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    const mimeMap: Record<string, string> = {
      '.mp4': 'video/mp4',
      '.webm': 'video/webm',
      '.wav': 'audio/wav',
      '.mp3': 'audio/mpeg',
      '.png': 'image/png',
      '.jpg': 'image/jpeg',
      '.jpeg': 'image/jpeg',
      '.json': 'application/json',
      '.txt': 'text/plain; charset=utf-8'
    };
    const contentType = mimeMap[ext] || 'application/octet-stream';
    const range = req.headers.range;

    const wantsDownload = req.query.download === '1' || req.query.download === 'true';
    const downloadName = path.basename(filePath).replace(/["\\\r\n]/g, '_');
    const commonHeaders: Record<string, string | number> = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
      'Access-Control-Allow-Headers': 'Range, Content-Type, Accept, X-Requested-With',
      'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length, Content-Disposition',
      'Access-Control-Allow-Private-Network': 'true',
      'Accept-Ranges': 'bytes',
      'Content-Type': contentType,
      ...(wantsDownload ? { 'Content-Disposition': `attachment; filename="${downloadName}"` } : {})
    };

    if (range && range.startsWith('bytes=')) {
      const rangeSpec = range.slice('bytes='.length).trim();
      const parts = rangeSpec.split('-');
      let start: number;
      let end: number;

      if (parts[0] === '') {
        // Suffix range: bytes=-500 (last 500 bytes of the file)
        const suffixLen = parseInt(parts[1], 10);
        if (isNaN(suffixLen) || suffixLen <= 0) {
          res.writeHead(416, { 'Content-Range': `bytes */${stat.size}`, ...commonHeaders });
          res.end();
          return;
        }
        start = Math.max(0, stat.size - suffixLen);
        end = stat.size - 1;
      } else {
        start = parseInt(parts[0], 10);
        if (parts[1] && parts[1].trim() !== '') {
          end = parseInt(parts[1], 10);
        } else {
          end = stat.size - 1;
        }
      }

      if (isNaN(start) || isNaN(end) || start > end || start >= stat.size) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}`, ...commonHeaders });
        res.end();
        return;
      }

      end = Math.min(end, stat.size - 1);
      const chunkSize = end - start + 1;

      res.writeHead(206, {
        ...commonHeaders,
        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
        'Content-Length': chunkSize
      });

      if (req.method === 'HEAD') {
        res.end();
      } else {
        fs.createReadStream(filePath, { start, end }).pipe(res);
      }
    } else {
      res.writeHead(200, {
        ...commonHeaders,
        'Content-Length': stat.size
      });
      if (req.method === 'HEAD') {
        res.end();
      } else {
        fs.createReadStream(filePath).pipe(res);
      }
    }
  };

  const handleAssetServe = (req: Request, res: Response) => {
    const filePath = resolveAssetPath(req.params.asset_id);
    if (!filePath) {
      res.status(404).json({ error: `Asset '${req.params.asset_id}' not found` });
      return;
    }
    serveFileWithRange(req, res, filePath);
  };

  app.get('/assets/:asset_id', handleAssetServe);
  app.head('/assets/:asset_id', handleAssetServe);

  // Strict .safetensors LAN model mirror for air-gapped GPU runners on the LAN
  const ALLOWED_MODEL_FILE_EXTS = new Set(['.safetensors', '.json', '.model', '.txt']);
  const resolveLocalModelsRoot = (): string | null => {
    const candidates = [
      process.env.RTI_LOCAL_MODELS_DIR,
      '/app/models',
      path.resolve(process.cwd(), 'models'),
      path.resolve(process.cwd(), '..', 'models')
    ].filter((v): v is string => typeof v === 'string' && v.trim().length > 0);
    for (const candidate of candidates) {
      if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
        return path.resolve(candidate);
      }
    }
    return null;
  };

  app.get('/models-cache', (req, res) => {
    resolveAuthContext(req, db);
    const root = resolveLocalModelsRoot();
    if (!root) {
      res.json({ policy: 'ONLY .safetensors model weights are permitted.', files: [] });
      return;
    }
    const familyFilter = typeof req.query.family === 'string' ? req.query.family.trim() : '';
    const files: Array<{ rel_path: string; size_bytes: number }> = [];
    const walk = (dir: string, relBase: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === '.cache' || entry.name.startsWith('.')) continue;
        const full = path.join(dir, entry.name);
        const rel = relBase ? `${relBase}/${entry.name}` : entry.name;
        if (entry.isDirectory()) {
          if (familyFilter && !relBase && entry.name !== familyFilter) continue;
          walk(full, rel);
        } else if (entry.isFile()) {
          const ext = path.extname(entry.name).toLowerCase();
          if (!ALLOWED_MODEL_FILE_EXTS.has(ext)) continue;
          const check = validateSafetensorsPolicy(rel);
          if (!check.valid) continue;
          files.push({ rel_path: rel, size_bytes: fs.statSync(full).size });
        }
      }
    };
    walk(root, '');
    res.json({ policy: 'ONLY .safetensors model weights are permitted.', files });
  });

  const handleModelCacheServe = (req: Request, res: Response) => {
    resolveAuthContext(req, db);
    const root = resolveLocalModelsRoot();
    if (!root) {
      res.status(404).json({ error: 'Local model cache directory not configured' });
      return;
    }
    const relPath = String(req.params[0] || '').replace(/\\/g, '/').replace(/^\/+/, '');
    if (!relPath || relPath.includes('..') || relPath.includes('.cache')) {
      res.status(400).json({ error: 'Invalid model cache file path' });
      return;
    }
    const policyCheck = validateSafetensorsPolicy(relPath);
    if (!policyCheck.valid) {
      res.status(400).json({ error: policyCheck.reason });
      return;
    }
    const ext = path.extname(relPath).toLowerCase();
    if (!ALLOWED_MODEL_FILE_EXTS.has(ext)) {
      res.status(400).json({ error: `Unsupported model cache file extension '${ext}'. Only .safetensors and tokenizer configs are permitted.` });
      return;
    }
    const resolved = path.resolve(root, relPath);
    if (!resolved.startsWith(root + path.sep) && resolved !== root) {
      res.status(403).json({ error: 'Forbidden model cache path' });
      return;
    }
    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      res.status(404).json({ error: `Model cache file not found: ${relPath}` });
      return;
    }
    serveFileWithRange(req, res, resolved);
  };

  app.get('/models-cache/*', handleModelCacheServe);
  app.head('/models-cache/*', handleModelCacheServe);

  // ---------------------------------------------------------------------------
  // 6. WebRTC Signaling Endpoints (Compatible with Tauri Runner Gateway)
  // ---------------------------------------------------------------------------
  interface SignalTicketEntry {
    uid: string;
    tenantId: string;
    peerId: string;
    isRunner: boolean;
    expiresAt: number;
  }
  const signalTickets = new Map<string, SignalTicketEntry>();

  const pruneExpiredSignalTickets = () => {
    const now = Date.now();
    for (const [k, v] of signalTickets) {
      if (v.expiresAt <= now) signalTickets.delete(k);
    }
  };

  const handleSignalTicket = (req: Request, res: Response) => {
    pruneExpiredSignalTickets();
    const { uid, tenantId } = resolveAuthContext(req, db);
    const runnerId =
      typeof req.body?.runner_id === 'string' && req.body.runner_id.trim().length > 0
        ? req.body.runner_id.trim()
        : '';
    const isRunner = runnerId.length > 0;
    const peerId = isRunner ? runnerId : uid;
    const ticket = crypto.randomUUID();
    signalTickets.set(ticket, {
      uid,
      tenantId,
      peerId,
      isRunner,
      expiresAt: Date.now() + 300_000
    });
    res.json({
      ticket,
      uid,
      tenant_id: tenantId,
      peer_id: peerId,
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
      sse_url: `${getBaseUrl(req)}/mcp/sse`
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
  const peers = new Map<WebSocket, SignalTicketEntry>();

  wss.on('connection', (ws, request) => {
    pruneExpiredSignalTickets();
    const reqUrl = new URL(request.url || '/', 'http://localhost');
    const ticket = reqUrl.searchParams.get('ticket') || '';
    const ticketEntry = ticket ? signalTickets.get(ticket) : undefined;
    if (ticket) {
      signalTickets.delete(ticket);
    }

    let senderMeta: SignalTicketEntry;
    if (ticketEntry && ticketEntry.expiresAt > Date.now()) {
      senderMeta = ticketEntry;
    } else if (!ticket && process.env.RTI_ALLOW_TEST_AUTH === 'true') {
      senderMeta = {
        uid: 'local-user',
        tenantId: 'default-tenant',
        peerId: 'local-user',
        isRunner: false,
        expiresAt: Date.now() + 300_000
      };
    } else {
      ws.close(1008, 'Invalid or expired signaling ticket');
      return;
    }

    peers.set(ws, senderMeta);
    ws.on('message', (data) => {
      const raw = data.toString();
      let payloadText = raw;
      let targetPeer: string | null = null;
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          if (typeof parsed.target_peer === 'string' && parsed.target_peer.trim().length > 0) {
            targetPeer = parsed.target_peer.trim();
          }
          parsed.from_peer = senderMeta.peerId;
          payloadText = JSON.stringify(parsed);
        }
      } catch {
        // Non-JSON payload; relay unchanged within the same tenant
      }

      for (const [client, meta] of peers.entries()) {
        if (client === ws || client.readyState !== WebSocket.OPEN) continue;
        if (meta.tenantId !== senderMeta.tenantId) continue;
        if (targetPeer && meta.peerId !== targetPeer) continue;
        client.send(payloadText);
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
  const host = process.env.HOST || '0.0.0.0';
  const { server } = createRtiServer();
  server.listen(port, host, () => {
    console.log(`[RTI MCP Server] Listening on http://${host}:${port} (SQLite: ${process.env.RTI_SQLITE_PATH || ':memory:'})`);
  });
}
