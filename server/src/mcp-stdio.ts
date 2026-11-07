import readline from 'node:readline';
import { RtiDatabase } from './db.js';
import { handleMcpJsonRpc } from './mcp.js';

const db = new RtiDatabase(process.env.RTI_SQLITE_PATH || '/data/rti.sqlite');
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
    const response = await handleMcpJsonRpc(db, baseUrl, parsed);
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
