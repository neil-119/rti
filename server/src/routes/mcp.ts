import crypto from 'node:crypto';
import type { Express, Response } from 'express';
import { MCP_PROTOCOL_VERSION } from '@rti/protocol';
import { AuthContext, requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import {
  handleMcpJsonRpc,
  MCP_RESOURCES,
  MCP_TOOLS,
  SAFETENSORS_MODEL_CATALOG
} from '../mcp.js';
import { getBaseUrl } from './http.js';

export function registerMcpRoutes(app: Express, db: RtiDatabase): void {
  const sseSessions = new Map<string, { res: Response; auth: AuthContext }>();

  app.get('/mcp', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    res.json({
      name: 'rti-mcp-server',
      version: '1.0.0',
      protocolVersion: MCP_PROTOCOL_VERSION,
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

  app.get('/mcp/sse', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sessionId = crypto.randomUUID();
    sseSessions.set(sessionId, { res, auth });

    const postEndpoint = `${getBaseUrl(req)}/mcp/messages?sessionId=${sessionId}`;
    res.write(`event: endpoint\ndata: ${postEndpoint}\n\n`);

    req.on('close', () => {
      sseSessions.delete(sessionId);
    });
  });

  app.post('/mcp/messages', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;

    const sessionId = String(req.query.sessionId || '');
    const session = sseSessions.get(sessionId);
    if (session && session.auth.tenantId !== auth.tenantId) {
      res.status(403).json({ error: 'Forbidden: SSE session belongs to another tenant' });
      return;
    }

    const baseUrl = getBaseUrl(req);
    const body = req.body;
    const response = await handleMcpJsonRpc(db, baseUrl, (body || {}) as Record<string, unknown>, auth);

    if (session && !session.res.writableEnded) {
      session.res.write(`event: message\ndata: ${JSON.stringify(response)}\n\n`);
      res.status(202).json({ status: 'accepted' });
    } else {
      res.json(response);
    }
  });

  app.post('/mcp', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;

    const body = req.body;
    const baseUrl = getBaseUrl(req);
    if (Array.isArray(body)) {
      const responses = await Promise.all(
        body.map((item) => handleMcpJsonRpc(db, baseUrl, item as Record<string, unknown>, auth))
      );
      res.json(responses);
      return;
    }
    const response = await handleMcpJsonRpc(db, baseUrl, (body || {}) as Record<string, unknown>, auth);
    res.json(response);
  });
}
