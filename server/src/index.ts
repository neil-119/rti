import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { AuthContext } from './auth.js';
import { RtiDatabase } from './db.js';
import { registerAssetRoutes } from './routes/assets.js';
import { registerAuthRoutes } from './routes/auth.js';
import { registerMcpRoutes } from './routes/mcp.js';
import { registerProfileRoutes } from './routes/profiles.js';
import { registerRunnerRoutes } from './routes/runners.js';
import { registerSignalRoutes } from './routes/signal.js';
import { registerTakeRoutes } from './routes/takes.js';

export type { AuthContext };

export function createRtiServer(dbInstance?: RtiDatabase): {
  app: express.Express;
  server: http.Server;
  db: RtiDatabase;
} {
  const db = dbInstance || new RtiDatabase();
  const app = express();

  app.use((req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD');
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization, x-rti-tenant-id, Range, Accept, X-Requested-With'
    );
    res.setHeader('Access-Control-Expose-Headers', 'Content-Range, Accept-Ranges, Content-Length');
    res.setHeader('Access-Control-Allow-Private-Network', 'true');
    if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }
    next();
  });

  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true }));

  app.get('/healthz', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'rti-mcp-server',
      database: 'sqlite',
      safetensors_policy: 'strict'
    });
  });

  app.get('/', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'rti-mcp-server',
      mode: 'chat-first-mcp',
      mcp_endpoint: '/mcp'
    });
  });

  registerAuthRoutes(app, db);
  registerRunnerRoutes(app, db);
  registerProfileRoutes(app, db);
  registerTakeRoutes(app, db);
  registerAssetRoutes(app, db);
  const { attachUpgrade } = registerSignalRoutes(app, db);
  registerMcpRoutes(app, db);

  const server = http.createServer(app);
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
