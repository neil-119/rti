import type http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAdaptorServer } from '@hono/node-server';
import { registerCoreControlPlaneRoutes } from '@rti/core';
import { Hono } from 'hono';
import { AuthContext, requireAuth } from './auth.js';
import { RtiDatabase } from './db.js';
import { registerAssetRoutes } from './routes/assets.js';
import { registerAuthRoutes } from './routes/auth.js';
import { registerMcpRoutes } from './routes/mcp.js';
import { registerProfileRoutes } from './routes/profiles.js';
import { registerRunnerRoutes } from './routes/runners.js';
import { registerSignalRoutes } from './routes/signal.js';
import { registerTakeRoutes } from './routes/takes.js';
import { createSqliteCoreStore } from './store-adapter.js';

export type { AuthContext };

export function createRtiServer(dbInstance?: RtiDatabase): {
  app: Hono;
  server: http.Server;
  db: RtiDatabase;
} {
  const db = dbInstance || new RtiDatabase();
  const coreStore = createSqliteCoreStore(db);
  const app = new Hono({ strict: false });

  app.use('*', async (c, next) => {
    const cors: Record<string, string> = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD',
      'Access-Control-Allow-Headers':
        'Content-Type, Authorization, x-rti-tenant-id, Range, Accept, X-Requested-With',
      'Access-Control-Expose-Headers': 'Content-Range, Accept-Ranges, Content-Length',
      'Access-Control-Allow-Private-Network': 'true'
    };
    if (c.req.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }
    await next();
    for (const [k, v] of Object.entries(cors)) {
      if (!c.res.headers.has(k)) {
        c.res.headers.set(k, v);
      }
    }
  });

  app.get('/healthz', (c) =>
    c.json({
      status: 'ok',
      service: 'rti-mcp-server',
      database: 'sqlite',
      safetensors_policy: 'strict'
    })
  );

  app.get('/', (c) =>
    c.json({
      status: 'ok',
      service: 'rti-mcp-server',
      mode: 'chat-first-mcp',
      mcp_endpoint: '/mcp'
    })
  );

  // Register server-specific static paths BEFORE shared parameterized routes where needed
  registerAuthRoutes(app, db);
  registerProfileRoutes(app, db);
  registerTakeRoutes(app, db);
  registerRunnerRoutes(app, db);
  registerCoreControlPlaneRoutes(app, {
    authenticate: (c) => requireAuth(c, db),
    getStore: () => coreStore,
    requireRunnerExistsOnAck: true,
    defaultRunnerName: 'Local Runner'
  });
  registerAssetRoutes(app, db);
  const { attachUpgrade } = registerSignalRoutes(app, db);
  registerMcpRoutes(app, db);

  const server = createAdaptorServer({ fetch: app.fetch }) as http.Server;
  attachUpgrade(server);

  return { app, server, db };
}

const isMain =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMain) {
  const port = Number(process.env.PORT || 8080);
  const host = process.env.HOST || '0.0.0.0';
  const { server } = createRtiServer();
  server.listen(port, host, () => {
    console.log(
      `[RTI MCP Server] Listening on http://${host}:${port} (SQLite: ${process.env.RTI_SQLITE_PATH || ':memory:'})`
    );
  });
}
