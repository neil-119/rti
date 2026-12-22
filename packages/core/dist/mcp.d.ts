import { type AuthContext, type McpResourceDefinition, type McpToolDefinition } from '@rti/protocol';
import type { CoreRtiStore } from './store.js';
export declare const CORE_MCP_TOOL_NAMES: Set<string>;
export declare const JOB_QUEUE_TOOLS: Set<string>;
export declare const CORE_MCP_TOOLS: McpToolDefinition[];
export declare function resolveDefaultModelId(toolName: string, rawModelId?: unknown, args?: Record<string, unknown>): string;
export declare function executeCoreMcpTool(store: CoreRtiStore, auth: AuthContext, baseUrl: string, name: string, args: Record<string, unknown>): Promise<unknown>;
export interface McpResourceReadResult {
    uri: string;
    mimeType: string;
    text: string;
}
export interface CreateMcpJsonRpcHandlerOptions<TCtx> {
    serverName: string;
    serverVersion: string;
    instructions?: string;
    tools: McpToolDefinition[];
    resources: McpResourceDefinition[];
    executeTool: (ctx: TCtx, name: string, args: Record<string, unknown>) => Promise<unknown> | unknown;
    readResource: (ctx: TCtx, uri: string) => Promise<McpResourceReadResult> | McpResourceReadResult;
}
export declare function createMcpJsonRpcHandler<TCtx>(opts: CreateMcpJsonRpcHandlerOptions<TCtx>): (ctx: TCtx, body: Record<string, unknown>) => Promise<Record<string, unknown>>;
