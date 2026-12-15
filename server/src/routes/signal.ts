import crypto from 'node:crypto';
import type http from 'node:http';
import type { Express, Request, Response } from 'express';
import { WebSocketServer, WebSocket } from 'ws';
import { isTestAuthEnabled, requireAuth } from '../auth.js';
import type { RtiDatabase } from '../db.js';

interface SignalTicketEntry {
  uid: string;
  tenantId: string;
  peerId: string;
  isRunner: boolean;
  expiresAt: number;
}

export function registerSignalRoutes(app: Express, db: RtiDatabase): {
  attachUpgrade: (server: http.Server) => void;
} {
  const signalTickets = new Map<string, SignalTicketEntry>();

  const pruneExpiredSignalTickets = () => {
    const now = Date.now();
    for (const [k, v] of signalTickets) {
      if (v.expiresAt <= now) signalTickets.delete(k);
    }
  };

  const handleSignalTicket = async (req: Request, res: Response) => {
    pruneExpiredSignalTickets();
    const auth = await requireAuth(req, res, db);
    if (!auth) return;

    const runnerId =
      typeof req.body?.runner_id === 'string' && req.body.runner_id.trim().length > 0
        ? req.body.runner_id.trim()
        : '';
    if (runnerId) {
      const runner = db.getRunner(runnerId, auth.tenantId);
      if (!runner) {
        res.status(404).json({ error: `Runner '${runnerId}' not found` });
        return;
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
    res.json({
      ticket,
      uid: auth.uid,
      tenant_id: auth.tenantId,
      peer_id: peerId,
      expires_in: 300
    });
  };

  app.post('/signal/ticket', handleSignalTicket);
  app.post('/api/v1/signal/ticket', handleSignalTicket);

  app.get('/signal/messages', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
    const toPeer = String(req.query.to_peer || req.query.peer_id || '');
    const rows = toPeer
      ? db.db
          .prepare(`SELECT * FROM signal_messages WHERE tenant_id = ? AND to_peer = ? ORDER BY created_at ASC`)
          .all(auth.tenantId, toPeer)
      : db.db
          .prepare(`SELECT * FROM signal_messages WHERE tenant_id = ? ORDER BY created_at ASC LIMIT 50`)
          .all(auth.tenantId);
    res.json(rows);
  });

  app.post('/signal/messages', async (req, res) => {
    const auth = await requireAuth(req, res, db);
    if (!auth) return;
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
      .run(id, auth.tenantId, fromPeer, toPeer, msgType, JSON.stringify(payload), db.nowEpochSeconds());
    res.status(201).json({ id });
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
