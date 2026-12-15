import type { Express } from 'express';
import { requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import { executeMcpTool } from '../mcp.js';
import { getBaseUrl } from './http.js';

export function registerProfileRoutes(app: Express, db: RtiDatabase): void {
  app.get('/profiles', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const profiles = db.listProfiles(auth.tenantId);
    res.json({ profiles, count: profiles.length });
  });

  app.post('/profiles', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    try {
      const result = await executeMcpTool(db, getBaseUrl(req), 'rti_upsert_profile', req.body || {}, auth);
      res.status(201).json(result);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  app.get('/profiles/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const profile = db.getProfile(req.params.id, auth.tenantId);
    if (!profile) {
      res.status(404).json({ error: `Continuity Profile '${req.params.id}' not found` });
      return;
    }
    res.json({ profile });
  });

  app.delete('/profiles/:id', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const deleted = db.deleteProfile(req.params.id, auth.tenantId);
    if (!deleted) {
      res.status(404).json({ error: `Continuity Profile '${req.params.id}' not found` });
      return;
    }
    res.status(204).end();
  });
}
