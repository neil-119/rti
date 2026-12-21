import type { Hono } from 'hono';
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

export function registerTakeRoutes(app: Hono, db: RtiDatabase): void {
  // GET /takes and GET /takes/:id are registered via @rti/core.
  app.post('/takes', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    try {
      const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
      const label = String(body.label || 'Take').trim();
      let prompt = String(body.prompt || '').trim();
      if (!prompt) {
        return c.json({ error: 'prompt is required' }, 400);
      }
      const action = typeof body.action === 'string' ? body.action : 'Generate';
      const runnerId = typeof body.runner_id === 'string' ? body.runner_id : null;
      const payload =
        body.payload && typeof body.payload === 'object' ? { ...(body.payload as Record<string, unknown>) } : {};

      const profileId =
        typeof body.profile_id === 'string' && body.profile_id.trim()
          ? body.profile_id.trim()
          : typeof payload.profile_id === 'string' && payload.profile_id.trim()
            ? payload.profile_id.trim()
            : null;
      if (profileId) {
        const profile = db.getProfile(profileId, auth.tenantId);
        if (!profile) {
          return c.json({ error: `Continuity Profile '${profileId}' not found` }, 404);
        }
        const promptCheck = validatePromptAgainstProfile(prompt, profile);
        if (!promptCheck.valid) {
          return c.json({ error: promptCheck.reason, violations: promptCheck.violations }, 400);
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
        return c.json({ error: check.reason }, 400);
      }

      const { take, job } = db.createTakeAndJob({
        tenant_id: auth.tenantId,
        label,
        prompt,
        action,
        runner_id: runnerId,
        payload
      });
      return c.json({ ...take, job_id: job.id }, 201);
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post('/takes/stitch', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    try {
      const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
      const result = await executeMcpTool(db, getBaseUrl(c.req.raw), 'rti_stitch_takes', body, auth);
      return c.json(result, 201);
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.post('/takes/timeline', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    try {
      const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
      const result = await executeMcpTool(db, getBaseUrl(c.req.raw), 'rti_generate_timeline', body, auth);
      return c.json(result, 200);
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.patch('/takes/:id', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    try {
      const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
      const updated = db.updateTake(c.req.param('id'), body, auth.tenantId);
      if (!updated) {
        return c.json({ error: 'Take not found' }, 404);
      }
      return c.json(updated);
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });

  app.delete('/takes/:id', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const deleted = db.deleteTake(c.req.param('id'), auth.tenantId);
    if (!deleted) {
      return c.json({ error: 'Take not found' }, 404);
    }
    return c.body(null, 204);
  });

  app.post('/takes/:id/prioritize', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const { job, take } = db.getJobByIdOrTakeId(c.req.param('id'), auth.tenantId);
    if (!take) {
      return c.json({ error: 'Take not found' }, 404);
    }
    if (job) {
      db.db
        .prepare(`UPDATE jobs SET priority = priority + 10, updated_at = ? WHERE id = ? AND tenant_id = ?`)
        .run(db.nowEpochSeconds(), job.id, auth.tenantId);
    }
    return c.json(take);
  });

  app.post('/takes/:id/last-frame', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const takeId = c.req.param('id');
    const take = db.getTake(takeId, auth.tenantId);
    if (!take) {
      return c.json({ error: `Take '${takeId}' not found` }, 404);
    }
    if (!take.image) {
      return c.json({ error: `Take '${takeId}' has no completed output asset` }, 400);
    }
    const videoPath = resolveAssetPath(take.image);
    if (!videoPath) {
      return c.json({ error: `Media asset '${take.image}' not found on server` }, 404);
    }
    try {
      const result = await extractContinuationState(videoPath);
      const base = getBaseUrl(c.req.raw);
      return c.json({
        asset_id: result.frameAssetId,
        path: result.frameOutputPath,
        url: `${base}/assets/${encodeURIComponent(result.frameAssetId)}`,
        audio_tail_asset_id: result.audioTailAssetId,
        audio_tail_url: result.audioTailAssetId
          ? `${base}/assets/${encodeURIComponent(result.audioTailAssetId)}`
          : null
      });
    } catch (err) {
      return c.json({ error: (err as Error).message }, 500);
    }
  });

  app.post('/takes/:id/continuation', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const takeId = c.req.param('id');
    const take = db.getTake(takeId, auth.tenantId);
    if (!take) {
      return c.json({ error: `Take '${takeId}' not found` }, 404);
    }
    if (!take.image) {
      return c.json({ error: `Take '${takeId}' has no completed output asset` }, 400);
    }
    const videoPath = resolveAssetPath(take.image);
    if (!videoPath) {
      return c.json({ error: `Media asset '${take.image}' not found on server` }, 404);
    }
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const rawTailSec = Number(body.tail_audio_sec);
    const tailAudioSec = Number.isFinite(rawTailSec) ? rawTailSec : 0.25;
    try {
      const result = await extractContinuationState(videoPath, tailAudioSec);
      const base = getBaseUrl(c.req.raw);
      return c.json({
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
      return c.json({ error: (err as Error).message }, 500);
    }
  });
}
