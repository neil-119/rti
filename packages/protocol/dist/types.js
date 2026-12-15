export const MCP_PROTOCOL_VERSION = '2025-03-26';
export const ALLOWED_TAKE_STATUSES = [
    'pending',
    'queued',
    'generating',
    'completed',
    'failed',
    'cancelled'
];
export function mcpToolError(message) {
    return {
        content: [{ type: 'text', text: JSON.stringify({ error: message }, null, 2) }],
        isError: true
    };
}
