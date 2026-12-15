/**
 * RunnerHubDO — Cloudflare Durable Object with WebSocket Hibernation.
 *
 * Keeps idle GPU runners connected at $0/month (zero Worker requests, zero CPU,
 * zero D1 reads while sleeping) and wakes the target runner in <50ms the instant
 * a chat agent enqueues a job via POST /mcp.
 */
export class RunnerHubDO {
  private readonly ctx: DurableObjectState;

  constructor(ctx: DurableObjectState) {
    this.ctx = ctx;
  }

  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);

    // Runner WebSocket upgrade: GET /ws?runner_id=<id>
    if (url.pathname === '/ws' && req.headers.get('Upgrade')?.toLowerCase() === 'websocket') {
      const runnerId = (url.searchParams.get('runner_id') || 'default').slice(0, 128);
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);

      // Hibernatable WebSocket: Cloudflare puts this DO to sleep when idle ($0 cost)
      this.ctx.acceptWebSocket(server, [runnerId]);
      return new Response(null, { status: 101, webSocket: client });
    }

    // Internal wake-up notification from POST /mcp: POST /notify
    if (url.pathname === '/notify' && req.method === 'POST') {
      const body = (await req.json().catch(() => ({}))) as {
        runner_id?: string | null;
        event?: string;
        take_id?: string;
      };
      const payload = JSON.stringify({
        type: body.event || 'job_available',
        take_id: body.take_id || null,
        ts: Math.floor(Date.now() / 1000)
      });

      const sockets = body.runner_id
        ? this.ctx.getWebSockets(body.runner_id)
        : this.ctx.getWebSockets();

      let delivered = 0;
      for (const ws of sockets) {
        try {
          ws.send(payload);
          delivered++;
        } catch {
          try {
            ws.close(1011, 'send failed');
          } catch {
            // ignore close error
          }
        }
      }
      return new Response(JSON.stringify({ ok: true, delivered }), {
        headers: { 'Content-Type': 'application/json' }
      });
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
