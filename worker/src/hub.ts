/**
 * RunnerHubDO — Cloudflare Durable Object with WebSocket Hibernation + Stateless RPC Relay.
 *
 * Keeps idle GPU runners connected at $0/month (zero Worker requests, zero CPU,
 * zero D1 reads/writes while sleeping) and relays MCP tool calls directly to the
 * connected runner's WebSocket so NO jobs, takes, prompts, or profiles are stored
 * in Cloudflare D1.
 */

interface RpcReply {
  ok: boolean;
  result?: unknown;
  error?: string;
}

interface PendingRpc {
  ws: WebSocket;
  resolve: (value: RpcReply) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

const DEFAULT_RPC_TIMEOUT_MS = 15_000;
const MIN_RPC_TIMEOUT_MS = 500;
const MAX_RPC_TIMEOUT_MS = 25_000;

function clampTimeout(raw: unknown): number {
  const n = Number(raw);
  if (!Number.isFinite(n)) return DEFAULT_RPC_TIMEOUT_MS;
  return Math.min(Math.max(Math.floor(n), MIN_RPC_TIMEOUT_MS), MAX_RPC_TIMEOUT_MS);
}

function jsonReply(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' }
  });
}

export class RunnerHubDO {
  private readonly ctx: DurableObjectState;
  private readonly pending = new Map<string, PendingRpc>();

  constructor(ctx: DurableObjectState) {
    this.ctx = ctx;
  }

  private getRunnerTag(ws: WebSocket): string {
    try {
      const tags = this.ctx.getTags(ws);
      return tags[0] || 'default';
    } catch {
      return 'default';
    }
  }

  private listConnectedSocketsByRunner(): Map<string, WebSocket> {
    const byRunner = new Map<string, WebSocket>();
    for (const ws of this.ctx.getWebSockets()) {
      const tag = this.getRunnerTag(ws);
      // Prefer latest socket if a runner reconnected before the old socket finished closing.
      byRunner.set(tag, ws);
    }
    return byRunner;
  }

  private sendRpc(
    ws: WebSocket,
    method: string,
    params: Record<string, unknown>,
    timeoutMs: number
  ): Promise<RpcReply> {
    const reqId = crypto.randomUUID();
    const payload = JSON.stringify({
      type: 'rpc_request',
      req_id: reqId,
      method,
      params
    });

    return new Promise<RpcReply>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(reqId);
        reject(new Error(`RPC timeout after ${timeoutMs}ms waiting for runner response to '${method}'`));
      }, timeoutMs);

      this.pending.set(reqId, { ws, resolve, reject, timer });

      try {
        ws.send(payload);
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(reqId);
        try {
          ws.close(1011, 'send failed');
        } catch {
          // ignore close error
        }
        reject(err instanceof Error ? err : new Error('WebSocket send failed'));
      }
    });
  }

  private failPendingForSocket(ws: WebSocket, reason: string): void {
    for (const [reqId, entry] of this.pending.entries()) {
      if (entry.ws === ws) {
        clearTimeout(entry.timer);
        this.pending.delete(reqId);
        entry.reject(new Error(reason));
      }
    }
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

    // Connected runner IDs (ephemeral presence)
    if (url.pathname === '/connected' && req.method === 'GET') {
      const connectedRunnerIds = [...this.listConnectedSocketsByRunner().keys()];
      return jsonReply({ connected_runner_ids: connectedRunnerIds });
    }

    // Stateless RPC relay: POST /rpc
    if (url.pathname === '/rpc' && req.method === 'POST') {
      const body = (await req.json().catch(() => null)) as {
        runner_id?: string | null;
        method?: string;
        params?: Record<string, unknown>;
        timeout_ms?: number;
        fanout?: boolean;
      } | null;

      if (!body || typeof body.method !== 'string' || !body.method.trim()) {
        return jsonReply({ ok: false, error: 'Missing RPC method' }, 400);
      }

      const method = body.method.trim();
      const params =
        body.params && typeof body.params === 'object' && !Array.isArray(body.params)
          ? body.params
          : {};
      const timeoutMs = clampTimeout(body.timeout_ms);
      const socketsByRunner = this.listConnectedSocketsByRunner();

      if (body.fanout === true) {
        const targets = [...socketsByRunner.entries()];
        if (targets.length === 0) {
          return jsonReply({ ok: true, results: [] });
        }
        const settled = await Promise.allSettled(
          targets.map(async ([runnerId, ws]) => {
            const reply = await this.sendRpc(ws, method, params, timeoutMs);
            return { runner_id: runnerId, ...reply };
          })
        );
        const results = settled.map((entry, idx) => {
          const runnerId = targets[idx][0];
          if (entry.status === 'fulfilled') {
            return entry.value;
          }
          return {
            runner_id: runnerId,
            ok: false,
            error: entry.reason instanceof Error ? entry.reason.message : String(entry.reason)
          };
        });
        return jsonReply({ ok: true, results });
      }

      const requestedRunner =
        typeof body.runner_id === 'string' && body.runner_id.trim() ? body.runner_id.trim() : null;
      let targetRunnerId: string | null = null;
      let targetWs: WebSocket | undefined;

      if (requestedRunner) {
        targetWs = socketsByRunner.get(requestedRunner);
        targetRunnerId = targetWs ? requestedRunner : null;
      } else {
        const first = socketsByRunner.entries().next();
        if (!first.done) {
          targetRunnerId = first.value[0];
          targetWs = first.value[1];
        }
      }

      if (!targetWs || !targetRunnerId) {
        return jsonReply(
          {
            ok: false,
            code: 'runner_offline',
            error: requestedRunner
              ? `Runner '${requestedRunner}' is offline (no active WebSocket connection).`
              : 'No online GPU runner connected via WebSocket.'
          },
          503
        );
      }

      try {
        const reply = await this.sendRpc(targetWs, method, params, timeoutMs);
        if (!reply.ok) {
          return jsonReply(
            { ok: false, runner_id: targetRunnerId, error: reply.error || 'Runner rejected RPC request' },
            400
          );
        }
        return jsonReply({ ok: true, runner_id: targetRunnerId, result: reply.result });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        const isTimeout = msg.includes('RPC timeout');
        return jsonReply({ ok: false, runner_id: targetRunnerId, error: msg }, isTimeout ? 504 : 502);
      }
    }

    // Internal wake-up notification (kept for backward compatibility)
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
      return jsonReply({ ok: true, delivered });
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
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(raw) as Record<string, unknown>;
    } catch {
      return;
    }

    if (parsed.type === 'rpc_response' && typeof parsed.req_id === 'string') {
      const entry = this.pending.get(parsed.req_id);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.pending.delete(parsed.req_id);
      entry.resolve({
        ok: parsed.ok !== false,
        result: parsed.result,
        error: typeof parsed.error === 'string' ? parsed.error : undefined
      });
    }
  }

  webSocketClose(ws: WebSocket, code: number, reason: string): void {
    this.failPendingForSocket(ws, 'Runner WebSocket disconnected');
    try {
      ws.close(code, reason);
    } catch {
      // ignore
    }
  }

  webSocketError(ws: WebSocket, _error: unknown): void {
    this.failPendingForSocket(ws, 'Runner WebSocket error');
    try {
      ws.close(1011, 'websocket error');
    } catch {
      // ignore
    }
  }
}
