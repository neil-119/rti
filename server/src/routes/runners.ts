import crypto from 'node:crypto';
import type { Express } from 'express';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';

export function registerRunnerRoutes(app: Express, db: RtiDatabase): void {
  app.get('/runners', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    res.json(db.listRunners(auth.tenantId));
  });

  app.post('/runners/register', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const name = String(req.body?.name || 'Local Runner').trim();
      const capabilities =
        req.body?.capabilities && typeof req.body.capabilities === 'object' ? req.body.capabilities : {};
      const inventory = Array.isArray(req.body?.inventory) ? req.body.inventory : [];

      const runner = db.registerRunner({
        tenant_id: auth.tenantId,
        firebase_uid: auth.uid,
        name,
        capabilities,
        inventory
      });
      res.status(201).json({ runner });
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/runners/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runner = db.getRunner(req.params.id, auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(runner);
  });

  app.patch('/runners/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const updated = db.updateRunner(
        req.params.id,
        {
          name: typeof req.body?.name === 'string' ? req.body.name : undefined,
          status: typeof req.body?.status === 'string' ? req.body.status : undefined,
          capabilities:
            req.body?.capabilities && typeof req.body.capabilities === 'object'
              ? req.body.capabilities
              : undefined,
          inventory: Array.isArray(req.body?.inventory) ? req.body.inventory : undefined,
          auto_unload_models:
            typeof req.body?.auto_unload_models === 'boolean' ? req.body.auto_unload_models : undefined
        },
        auth.tenantId
      );
      if (!updated) {
        res.status(404).json({ error: 'Runner not found' });
        return;
      }
      res.json(updated);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.delete('/runners/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const deleted = db.deleteRunner(req.params.id, auth.tenantId);
    if (!deleted) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.status(204).end();
  });

  app.post('/runners/:id/heartbeat', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const status = typeof req.body?.status === 'string' ? req.body.status : 'online';
    const updated = db.touchRunnerHeartbeat(req.params.id, status, auth.tenantId);
    if (!updated) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(updated);
  });

  app.get('/runners/:id/inbox', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runnerId = req.params.id;
    const runner = db.touchRunnerHeartbeat(runnerId, 'online', auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }

    const rawTimeout = Number(req.query.timeout_ms ?? 0);
    const timeoutMs = Number.isFinite(rawTimeout) ? Math.min(30000, Math.max(0, rawTimeout)) : 0;

    const initial = db.fetchRunnerInbox(runnerId, auth.tenantId);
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
      res.json(db.fetchRunnerInbox(runnerId, auth.tenantId));
    }, timeoutMs);

    unsubscribe = db.subscribeRunnerInbox(runnerId, () => {
      if (resolved) return;
      const next = db.fetchRunnerInbox(runnerId, auth.tenantId);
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

  app.post('/runners/:id/ack', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runner = db.getRunner(req.params.id, auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    const jobIds = Array.isArray(req.body?.job_ids) ? req.body.job_ids.map(String) : [];
    const messageIds = Array.isArray(req.body?.message_ids) ? req.body.message_ids.map(String) : [];
    const result = db.ackRunnerInbox(req.params.id, jobIds, messageIds, auth.tenantId);
    res.json(result);
  });

  app.post('/runners/:id/messages', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const clientMessageId = String(req.body?.client_message_id || crypto.randomUUID());
      const kind = String(req.body?.kind || 'status');
      const payload = req.body?.payload && typeof req.body.payload === 'object' ? req.body.payload : {};

      const receipt = db.recordRunnerMessage({
        runner_id: req.params.id,
        tenant_id: auth.tenantId,
        client_message_id: clientMessageId,
        kind,
        payload
      });
      res.status(201).json(receipt);
    } catch (err) {
      res.status(404).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/runners/:id/receipts', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runner = db.getRunner(req.params.id, auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(db.listRunnerReceipts(req.params.id, auth.tenantId));
  });

  app.get('/runners/:id/queue', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runner = db.getRunner(req.params.id, auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    res.json(db.listRunnerJobs(req.params.id, auth.tenantId));
  });

  app.get('/runners/:id/stats', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const runner = db.getRunner(req.params.id, auth.tenantId);
    if (!runner) {
      res.status(404).json({ error: 'Runner not found' });
      return;
    }
    const jobs = db.listRunnerJobs(req.params.id, auth.tenantId);
    res.json({
      runner_id: req.params.id,
      queued_jobs: jobs.filter((j) => j.status === 'queued').length,
      running_jobs: jobs.filter((j) => j.status === 'running').length,
      completed_jobs: jobs.filter((j) => j.status === 'completed').length,
      failed_jobs: jobs.filter((j) => j.status === 'failed').length
    });
  });
}
