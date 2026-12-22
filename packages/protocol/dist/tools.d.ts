import type { McpResourceDefinition, McpToolDefinition } from './types.js';
export declare const RTI_MCP_INSTRUCTIONS: string;
export declare const VALID_CLIP_TRANSITIONS: readonly ["cut", "dissolve", "wipeleft", "wiperight", "smoothleft", "smoothright", "slideleft", "slideright", "circleopen", "circleclose", "fadeblack"];
export declare const MCP_RESOURCES: McpResourceDefinition[];
export declare const MCP_TOOLS: McpToolDefinition[];
/**
 * Lightweight schema validator driven by each tool's JSON Schema in `MCP_TOOLS`.
 */
export declare function validateToolArgs(schema: Record<string, unknown>, args: Record<string, unknown>): string | null;
