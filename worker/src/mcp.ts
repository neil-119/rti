import {
  CORE_MCP_TOOLS,
  createMcpJsonRpcHandler,
  executeCoreMcpTool
} from '@rti/core';
import { MCP_PROTOCOL_VERSION, MCP_TOOLS, SAFETENSORS_MODEL_CATALOG } from '@rti/protocol';
import type { AuthContext, RtiStore, WorkerAuthContext } from './types.ts';

export { MCP_PROTOCOL_VERSION, MCP_TOOLS };
export const WORKER_MCP_TOOLS = CORE_MCP_TOOLS;

const REQUIRED_SCOPE_BY_METHOD = new Map<string, string>([
  ['tools/list', 'mcp:tools'],
  ['tools/call', 'mcp:tools'],
  ['resources/list', 'mcp:resources'],
  ['resources/read', 'mcp:resources']
]);

export function getRequiredScopeForMcpMethod(method: string): string | null {
  return REQUIRED_SCOPE_BY_METHOD.get(method) ?? null;
}

export async function executeMcpTool(
  store: RtiStore,
  auth: AuthContext,
  baseUrl: string,
  name: string,
  args: Record<string, unknown>
): Promise<unknown> {
  return executeCoreMcpTool(store, auth, baseUrl, name, args);
}

const dispatchMcpJsonRpc = createMcpJsonRpcHandler<{
  store: RtiStore;
  auth: WorkerAuthContext;
  baseUrl: string;
}>({
  serverName: 'rti-mcp-worker',
  serverVersion: '1.0.0',
  tools: WORKER_MCP_TOOLS,
  resources: [
    { uri: 'rti://runners', name: 'Connected GPU Runners', description: 'List of connected GPU runners for this tenant.', mimeType: 'application/json' },
    { uri: 'rti://catalog', name: 'SafeTensors Model Catalog', description: 'Catalog of approved .safetensors models.', mimeType: 'application/json' },
    { uri: 'rti://takes', name: 'Recent Takes', description: 'Recent generation takes for this tenant.', mimeType: 'application/json' }
  ],
  executeTool: (ctx, name, args) => executeCoreMcpTool(ctx.store, ctx.auth, ctx.baseUrl, name, args),
  readResource: async (ctx, uri) => {
    let data: unknown;
    if (uri === 'rti://runners') data = await ctx.store.listRunners(ctx.auth.tenantId);
    else if (uri === 'rti://catalog') data = SAFETENSORS_MODEL_CATALOG;
    else if (uri === 'rti://takes') data = await ctx.store.listTakes(ctx.auth.tenantId);
    else throw new Error(`Unknown resource URI: ${uri}`);
    return {
      uri,
      mimeType: 'application/json',
      text: JSON.stringify(data, null, 2)
    };
  }
});

export async function handleMcpJsonRpc(
  store: RtiStore,
  auth: WorkerAuthContext,
  baseUrl: string,
  body: Record<string, unknown>
): Promise<Record<string, unknown>> {
  if (auth.authMethod === 'oauth') {
    const method = String(body.method || '');
    const requiredScope = getRequiredScopeForMcpMethod(method);
    const grantedScopes = Array.isArray(auth.scopes) ? auth.scopes : [];
    if (requiredScope && !grantedScopes.includes(requiredScope)) {
      return {
        jsonrpc: '2.0',
        id: body.id ?? null,
        error: {
          code: -32003,
          message: `Insufficient OAuth scope: requires ${requiredScope}`
        }
      };
    }
  }
  return dispatchMcpJsonRpc({ store, auth, baseUrl }, body);
}
