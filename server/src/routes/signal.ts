import crypto from 'node:crypto';
import type http from 'node:http';
import type { Context, Hono } from 'hono';
import { WebSocket, WebSocketServer } from 'ws';
import { isTestAuthEnabled, requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';

interface SignalTicketEntry {
  uid: string;
  tenantId: string;
  peerId: string;
  isRunner: boolean;
  expiresAt: number;
}

export function registerSignalRoutes(
  app: Hono,
  db: RtiDatabase
): {
  attachUpgrade: (server: http.Server) => void;
} {
  const signalTickets = new Map<string, SignalTicketEntry>();

  const pruneExpiredSignalTickets = () => {
    const now = Date.now();
    for (const [k, v] of signalTickets) {
      if (v.expiresAt <= now) signalTickets.delete(k);
    }
  };

  const handleSignalTicket = async (c: Context) => {
    pruneExpiredSignalTickets();
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;

    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const runnerId =
      typeof body.runner_id === 'string' && body.runner_id.trim().length > 0
        ? body.runner_id.trim()
        : '';
    if (runnerId) {
      const runner = db.getRunner(runnerId, auth.tenantId);
      if (!runner) {
        return c.json({ error: `Runner '${runnerId}' not found` }, 404);
      }
    }
    const isRunner = runnerId.length > 0;
    const peerId = isRunner ? runnerId : auth.uid;
    const ticket = crypto.randomUUID();
    signalTickets.set(ticket, {
      uid: auth.uid,
      tenantId: auth.tenantId,
      peerId,
      isRunner,
      expiresAt: Date.now() + 300_000
    });
    return c.json({
      ticket,
      uid: auth.uid,
      tenant_id: auth.tenantId,
      peer_id: peerId,
      expires_in: 300
    });
  };

  app.post('/signal/ticket', handleSignalTicket);
  app.post('/api/v1/signal/ticket', handleSignalTicket);

  app.get('/signal/messages', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const toPeer = String(c.req.query('to_peer') || c.req.query('peer_id') || '');
    const rows = toPeer
      ? db.db
          .prepare(`SELECT * FROM signal_messages WHERE tenant_id = ? AND to_peer = ? ORDER BY created_at ASC`)
          .all(auth.tenantId, toPeer)
      : db.db
          .prepare(`SELECT * FROM signal_messages WHERE tenant_id = ? ORDER BY created_at ASC LIMIT 50`)
          .all(auth.tenantId);
    return c.json(rows);
  });

  app.post('/signal/messages', async (c) => {
    const auth = await requireAuth(c, db);
    if (auth instanceof Response) return auth;
    const body = (await c.req.json().catch(() => ({}))) as Record<string, unknown>;
    const id = crypto.randomUUID();
    const fromPeer = String(body.from_peer || 'client');
    const toPeer = String(body.to_peer || 'runner');
    const msgType = String(body.msg_type || 'signal');
    const payload = body.payload && typeof body.payload === 'object' ? body.payload : {};
    db.db
      .prepare(
        `INSERT INTO signal_messages (id, tenant_id, from_peer, to_peer, msg_type, payload_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .run(id, auth.tenantId, fromPeer, toPeer, msgType, JSON.stringify(payload), db.nowEpochSeconds());
    return c.json({ id }, 201);
  });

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
    } else if (!ticket && isTestAuthEnabled()) {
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

  const attachUpgrade = (server: http.Server) => {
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
  };

  return { attachUpgrade };
}
