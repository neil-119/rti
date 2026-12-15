import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { RtiDatabase } from './db.js';
import { handleMcpJsonRpc } from './mcp.js';

const defaultDbPath =
  process.env.RTI_SQLITE_PATH ||
  (process.platform === 'win32'
    ? path.join(os.homedir(), '.rti', 'rti.sqlite')
    : '/data/rti.sqlite');

const db = new RtiDatabase(defaultDbPath);
const baseUrl = process.env.RTI_SERVER_URL || 'http://localhost:8081';

const rl = readline.createInterface({
  input: process.stdin,
  terminal: false
});

rl.on('line', async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    const response = await handleMcpJsonRpc(db, baseUrl, parsed, {
      uid: 'local-user',
      tenantId: process.env.RTI_TENANT_ID || 'default-tenant',
      isTestAuth: true
    });
    process.stdout.write(JSON.stringify(response) + '\n');
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    process.stdout.write(
      JSON.stringify({
        jsonrpc: '2.0',
        id: null,
        error: { code: -32700, message: `Parse error: ${message}` }
      }) + '\n'
    );
  }
});
