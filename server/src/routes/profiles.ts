import type { Hono } from 'hono';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import { executeMcpTool } from '../mcp.js';
import { getBaseUrl } from './http.js';

export function registerProfileRoutes(app: Hono, db: RtiDatabase): void {
  // GET /profiles, GET /profiles/:id, DELETE /profiles/:id are registered via @rti/core.
  app.post('/profiles', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    try {
      const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
      const result = await executeMcpTool(db, getBaseUrl(c.req.raw), 'rti_upsert_profile', body, auth);
      return c.json(result, 201);
    } catch (err) {
      return c.json({ error: err instanceof Error ? err.message : String(err) }, 400);
    }
  });
}
