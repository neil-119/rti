export const MCP_PROTOCOL_VERSION = '2025-03-26';

export type TakeStatus =
  | 'pending'
  | 'queued'
  | 'generating'
  | 'completed'
  | 'failed'
  | 'cancelled';

export const ALLOWED_TAKE_STATUSES: readonly TakeStatus[] = [
  'pending',
  'queued',
  'generating',
  'completed',
  'failed',
  'cancelled'
];

export interface AuthContext {
  uid: string;
  tenantId: string;
  role?: 'owner' | 'member';
  isTestAuth?: boolean;
}

export interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface McpResourceDefinition {
  uri: string;
  name: string;
  description: string;
  mimeType: string;
}

export interface McpToolResult {
  content: Array<{ type: 'text'; text: string }>;
  structuredContent?: Record<string, unknown>;
  isError?: boolean;
}

export function mcpToolError(message: string): McpToolResult {
  return {
    content: [{ type: 'text', text: JSON.stringify({ error: message }, null, 2) }],
    isError: true
  };
}
