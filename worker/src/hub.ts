/**
 * RunnerHubDO — Ephemeral WebRTC SDP/ICE Signaling Hub (WebSocket Hibernation).
 *
 * Strictly relays SDP offers/answers and ICE candidates between authenticated
 * peers in the same tenant so local `rti-runner mcp` clients and GPU runners
 * establish direct peer-to-peer WebRTC DataChannels.
 *
 * Zero storage writes. Zero prompts, jobs, takes, RPCs, or media bytes.
 */

const ALLOWED_SIGNAL_TYPES = new Set(['offer', 'answer', 'ice', 'ice-candidate']);
const MAX_SIGNAL_BYTES = 64 * 1024;

function jsonReply(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' }
  });
}

export class RunnerHubDO {
  private readonly ctx: DurableObjectState;

  constructor(ctx: DurableObjectState) {
    this.ctx = ctx;
  }

  private getPeerMeta(ws: WebSocket): { peerId: string; role: string } {
    try {
      const tags = this.ctx.getTags(ws);
      const peerId = tags[0] || '';
      const role = tags[1] || 'runner';
      return { peerId, role };
    } catch {
      return { peerId: '', role: 'runner' };
    }
  }

  private listConnectedRunnerIds(): string[] {
    const seen = new Set<string>();
    for (const ws of this.ctx.getWebSockets()) {
      const { peerId, role } = this.getPeerMeta(ws);
      if (role === 'runner' && peerId) {
        seen.add(peerId);
      }
    }
    return [...seen];
  }

  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);

    // Ephemeral signaling WebSocket upgrade: GET /ws?peer_id=<id>&role=runner|client
    if (url.pathname === '/ws' && req.headers.get('Upgrade')?.toLowerCase() === 'websocket') {
      const peerId = (url.searchParams.get('peer_id') || url.searchParams.get('runner_id') || '')
        .trim()
        .slice(0, 128);
      if (!peerId) {
        return jsonReply({ error: 'Missing peer_id' }, 400);
      }
      const rawRole = (url.searchParams.get('role') || 'runner').trim().toLowerCase();
      const role = rawRole === 'client' ? 'client' : 'runner';

      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);

      // Hibernatable WebSocket: Cloudflare puts this DO to sleep when idle ($0 cost).
      this.ctx.acceptWebSocket(server, [peerId, role]);
      return new Response(null, { status: 101, webSocket: client });
    }

    // Connected runner IDs (ephemeral presence)
    if (url.pathname === '/connected' && req.method === 'GET') {
      return jsonReply({ connected_runner_ids: this.listConnectedRunnerIds() });
    }

    return new Response('Not found', { status: 404 });
  }

  webSocketMessage(ws: WebSocket, message: string | ArrayBuffer): void {
    if (typeof message === 'string' && message === 'ping') {
      try {
        ws.send('pong');
      } catch {
        // ignore
      }
      return;
    }

    const raw = typeof message === 'string' ? message : new TextDecoder().decode(message);
    if (raw.length > MAX_SIGNAL_BYTES) {
      return;
    }

    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(raw) as Record<string, unknown>;
    } catch {
      return;
    }

    const msgType = typeof parsed.type === 'string' ? parsed.type.trim() : '';
    const targetPeer = typeof parsed.target_peer === 'string' ? parsed.target_peer.trim() : '';
    if (!ALLOWED_SIGNAL_TYPES.has(msgType) || !targetPeer) {
      return;
    }

    // Derive authenticated from_peer strictly from server-assigned WebSocket tag.
    const { peerId: fromPeer } = this.getPeerMeta(ws);
    if (!fromPeer) {
      return;
    }

    const forward = JSON.stringify({
      type: msgType,
      from_peer: fromPeer,
      target_peer: targetPeer,
      payload: parsed.payload ?? null
    });

    for (const candidate of this.ctx.getWebSockets(targetPeer)) {
      if (candidate === ws) continue;
      try {
        candidate.send(forward);
      } catch {
        try {
          candidate.close(1011, 'send failed');
        } catch {
          // ignore close error
        }
      }
    }
  }

  webSocketClose(ws: WebSocket, code: number, reason: string): void {
    try {
      ws.close(code, reason);
    } catch {
      // ignore
    }
  }

  webSocketError(ws: WebSocket, _error: unknown): void {
    try {
      ws.close(1011, 'websocket error');
    } catch {
      // ignore
    }
  }
}
