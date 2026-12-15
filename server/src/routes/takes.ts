import type { Express } from 'express';
import { requireAuth } from '../auth.js';
import {
  applyProfileAudioPolicy,
  RtiDatabase,
  validatePromptAgainstProfile,
  validateSafetensorsPolicy
} from '../db.js';
import { executeMcpTool } from '../mcp.js';
import { extractContinuationState, resolveAssetPath } from '../stitcher.js';
import { getBaseUrl } from './http.js';

export function registerTakeRoutes(app: Express, db: RtiDatabase): void {
  app.get('/takes', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const statusFilter = typeof req.query.status === 'string' ? req.query.status : undefined;
    res.json(db.listTakes(auth.tenantId, statusFilter));
  });

  app.post('/takes', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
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
        const profile = db.getProfile(profileId, auth.tenantId);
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
        tenant_id: auth.tenantId,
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
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const result = await executeMcpTool(db, getBaseUrl(req), 'rti_stitch_takes', req.body || {}, auth);
      res.status(201).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.post('/takes/timeline', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const result = await executeMcpTool(db, getBaseUrl(req), 'rti_generate_timeline', req.body || {}, auth);
      res.status(200).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/takes/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const take = db.getTake(req.params.id, auth.tenantId);
    if (!take) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    res.json(take);
  });

  app.patch('/takes/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const updated = db.updateTake(req.params.id, req.body || {}, auth.tenantId);
      if (!updated) {
        res.status(404).json({ error: 'Take not found' });
        return;
      }
      res.json(updated);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.delete('/takes/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const deleted = db.deleteTake(req.params.id, auth.tenantId);
    if (!deleted) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    res.status(204).end();
  });

  app.post('/takes/:id/prioritize', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const { job, take } = db.getJobByIdOrTakeId(req.params.id, auth.tenantId);
    if (!take) {
      res.status(404).json({ error: 'Take not found' });
      return;
    }
    if (job) {
      db.db
        .prepare(`UPDATE jobs SET priority = priority + 10, updated_at = ? WHERE id = ? AND tenant_id = ?`)
        .run(db.nowEpochSeconds(), job.id, auth.tenantId);
    }
    res.json(take);
  });

  app.post('/takes/:id/last-frame', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const take = db.getTake(req.params.id, auth.tenantId);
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
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const take = db.getTake(req.params.id, auth.tenantId);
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
}
