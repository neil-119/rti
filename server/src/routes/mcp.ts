import crypto from 'node:crypto';
import { MCP_PROTOCOL_VERSION } from '@rti/protocol';
import type { Hono } from 'hono';
import { AuthContext, requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';
import {
  handleMcpJsonRpc,
  MCP_RESOURCES,
  MCP_TOOLS,
  SAFETENSORS_MODEL_CATALOG
} from '../mcp.js';
import { getBaseUrl } from './http.js';

interface SseSession {
  send: (chunk: string) => boolean;
  auth: AuthContext;
}

export function registerMcpRoutes(app: Hono, db: RtiDatabase): void {
  const sseSessions = new Map<string, SseSession>();
  const encoder = new TextEncoder();

  app.get('/mcp', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    return c.json({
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
      sse_url: `${getBaseUrl(c.req.raw)}/mcp/sse`
    });
  });

  app.get('/mcp/sse', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const sessionId = crypto.randomUUID();
    const postEndpoint = `${getBaseUrl(c.req.raw)}/mcp/messages?sessionId=${sessionId}`;
    let closed = false;

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const send = (chunk: string): boolean => {
          if (closed) return false;
          try {
            controller.enqueue(encoder.encode(chunk));
            return true;
          } catch {
            closed = true;
            sseSessions.delete(sessionId);
            return false;
          }
        };
        sseSessions.set(sessionId, { send, auth });
        send(`event: endpoint\ndata: ${postEndpoint}\n\n`);

        const onAbort = () => {
          closed = true;
          sseSessions.delete(sessionId);
          try {
            controller.close();
          } catch {
            // already closed
          }
        };
        if (c.req.raw.signal?.aborted) {
          onAbort();
        } else {
          c.req.raw.signal?.addEventListener('abort', onAbort, { once: true });
        }
      },
      cancel() {
        closed = true;
        sseSessions.delete(sessionId);
      }
    });

    return new Response(stream, {
      status: 200,
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no'
      }
    });
  });

  app.post('/mcp/messages', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const sessionId = c.req.query('sessionId') || '';
    const session = sseSessions.get(sessionId);
    if (session && session.auth.tenantId !== auth.tenantId) {
      return c.json({ error: 'Forbidden: SSE session belongs to another tenant' }, 403);
    }

    const baseUrl = getBaseUrl(c.req.raw);
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const response = await handleMcpJsonRpc(db, baseUrl, body, auth);

    if (session && session.send(`event: message\ndata: ${JSON.stringify(response)}\n\n`)) {
      return c.json({ status: 'accepted' }, 202);
    }
    return c.json(response);
  });

  app.post('/mcp', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const body = (await c.req.json().catch(() => ({}))) as unknown;
    const baseUrl = getBaseUrl(c.req.raw);
    if (Array.isArray(body)) {
      const responses = await Promise.all(
        body.map((item) => handleMcpJsonRpc(db, baseUrl, item as Record<string, unknown>, auth))
      );
      return c.json(responses);
    }
    const response = await handleMcpJsonRpc(db, baseUrl, (body || {}) as Record<string, unknown>, auth);
    return c.json(response);
  });
}
