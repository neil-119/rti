import type { Hono } from 'hono';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';

export function registerRunnerRoutes(app: Hono, db: RtiDatabase): void {
  // Server-specific long-polling inbox, queue, and stats routes.
  // Runner CRUD, heartbeat, ack, messages, and receipts are registered via @rti/core.
  app.get('/runners/:id/inbox', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const runnerId = c.req.param('id');
    const runner = db.touchRunnerHeartbeat(runnerId, 'online', auth.tenantId);
    if (!runner) {
      return c.json({ error: 'Runner not found' }, 404);
    }

    const rawTimeout = Number(c.req.query('timeout_ms') ?? 0);
    const timeoutMs = Number.isFinite(rawTimeout) ? Math.min(30000, Math.max(0, rawTimeout)) : 0;

    const initial = db.fetchRunnerInbox(runnerId, auth.tenantId);
    if (initial.jobs.length > 0 || initial.messages.length > 0 || timeoutMs <= 0) {
      return c.json(initial);
    }

    return await new Promise<Response>((resolve) => {
      let resolved = false;
      let unsubscribe: () => void = () => {};
      const signal = c.req.raw.signal;

      const finish = (body: unknown) => {
        if (resolved) return;
        resolved = true;
        clearTimeout(timer);
        unsubscribe();
        signal?.removeEventListener('abort', onAbort);
        resolve(c.json(body));
      };

      const onAbort = () => {
        if (resolved) return;
        resolved = true;
        clearTimeout(timer);
        unsubscribe();
        resolve(c.json({ jobs: [], messages: [] }));
      };

      const timer = setTimeout(() => {
        finish(db.fetchRunnerInbox(runnerId, auth.tenantId));
      }, timeoutMs);

      unsubscribe = db.subscribeRunnerInbox(runnerId, () => {
        if (resolved) return;
        const next = db.fetchRunnerInbox(runnerId, auth.tenantId);
        if (next.jobs.length > 0 || next.messages.length > 0) {
          finish(next);
        }
      });

      if (signal?.aborted) {
        onAbort();
      } else {
        signal?.addEventListener('abort', onAbort, { once: true });
      }
    });
  });

  app.get('/runners/:id/queue', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const runnerId = c.req.param('id');
    const runner = db.getRunner(runnerId, auth.tenantId);
    if (!runner) return c.json({ error: 'Runner not found' }, 404);
    return c.json(db.listRunnerJobs(runnerId, auth.tenantId));
  });

  app.get('/runners/:id/stats', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const runnerId = c.req.param('id');
    const runner = db.getRunner(runnerId, auth.tenantId);
    if (!runner) return c.json({ error: 'Runner not found' }, 404);
    const jobs = db.listRunnerJobs(runnerId, auth.tenantId);
    return c.json({
      runner_id: runnerId,
      queued_jobs: jobs.filter((j) => j.status === 'queued').length,
      running_jobs: jobs.filter((j) => j.status === 'running').length,
      completed_jobs: jobs.filter((j) => j.status === 'completed').length,
      failed_jobs: jobs.filter((j) => j.status === 'failed').length
    });
  });
}
