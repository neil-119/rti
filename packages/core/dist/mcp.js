import { MCP_PROTOCOL_VERSION, MCP_TOOLS, mcpToolError, RTI_MCP_INSTRUCTIONS, SAFETENSORS_MODEL_CATALOG, validateSafetensorsModelId, validateSafetensorsPolicy, validateToolArgs } from '@rti/protocol';
export const CORE_MCP_TOOL_NAMES = new Set([
    'rti_list_runners',
    'rti_get_model_catalog',
    'rti_generate_take',
    'rti_generate_image',
    'rti_edit_image',
    'rti_generate_music',
    'rti_upscale_take',
    'rti_get_job_status',
    'rti_list_takes',
    'rti_get_asset',
    'rti_cancel_job',
    'rti_upsert_profile',
    'rti_get_profile',
    'rti_list_profiles'
]);
export const JOB_QUEUE_TOOLS = new Set([
    'rti_generate_take',
    'rti_generate_image',
    'rti_edit_image',
    'rti_generate_music',
    'rti_upscale_take'
]);
export const CORE_MCP_TOOLS = MCP_TOOLS.filter((t) => CORE_MCP_TOOL_NAMES.has(t.name));
const TOOL_SCHEMA_MAP = new Map(MCP_TOOLS.map((t) => [t.name, t]));
function nowSec() {
    return Math.floor(Date.now() / 1000);
}
export function resolveDefaultModelId(toolName, rawModelId, args) {
    if (typeof rawModelId === 'string' && rawModelId.trim()) {
        return rawModelId.trim();
    }
    switch (toolName) {
        case 'rti_generate_image':
        case 'rti_edit_image':
            return 'sensenova-u1.6-int8-convrot.safetensors';
        case 'rti_generate_music':
            return 'ace-music-v1-flash.safetensors';
        case 'rti_upscale_take':
            return 'seedvr2-3b-int8-convrot.safetensors';
        default: {
            const hasRefAudio = (typeof args?.reference_audio_path === 'string' && args.reference_audio_path.trim().length > 0) ||
                (Array.isArray(args?.reference_audio_paths) &&
                    args.reference_audio_paths.some((v) => typeof v === 'string' && v.trim().length > 0));
            const hasRefImages = Array.isArray(args?.reference_image_paths) &&
                args.reference_image_paths.some((v) => typeof v === 'string' && v.trim().length > 0);
            if (hasRefAudio || hasRefImages) {
                return 'minimax-h3-ref2va-turbo-4step-int8.safetensors';
            }
            return 'minimax-h3-pi-4step-dwd-int8.safetensors';
        }
    }
}
export async function executeCoreMcpTool(store, auth, baseUrl, name, args) {
    if (!CORE_MCP_TOOL_NAMES.has(name)) {
        const known = TOOL_SCHEMA_MAP.has(name);
        throw new Error(known
            ? `Tool '${name}' requires local FFmpeg/HTML control-plane execution and is unavailable on stateless Workers.`
            : `Unknown MCP tool: ${name}`);
    }
    const schemaDef = TOOL_SCHEMA_MAP.get(name);
    if (schemaDef) {
        const err = validateToolArgs(schemaDef.inputSchema, args);
        if (err) {
            throw new Error(err);
        }
    }
    switch (name) {
        case 'rti_list_runners': {
            const runners = await store.listRunners(auth.tenantId);
            return { runners, count: runners.length };
        }
        case 'rti_get_model_catalog': {
            return { models: SAFETENSORS_MODEL_CATALOG, policy: 'strictly_safetensors_only' };
        }
        case 'rti_generate_take':
        case 'rti_generate_image':
        case 'rti_edit_image':
        case 'rti_generate_music':
        case 'rti_upscale_take': {
            const now = nowSec();
            const takeId = globalThis.crypto.randomUUID();
            const jobId = globalThis.crypto.randomUUID();
            const modelId = resolveDefaultModelId(name, args.model_id, args);
            validateSafetensorsModelId(modelId);
            validateSafetensorsPolicy({ ...args, model_id: modelId });
            if (Array.isArray(args.loras)) {
                for (const entry of args.loras) {
                    if (!entry || typeof entry !== 'object') {
                        throw new Error('Each entry in loras must be an object with a .safetensors name');
                    }
                    const lora = entry;
                    const loraName = typeof lora.name === 'string' ? lora.name.trim() : '';
                    if (!loraName || loraName.includes('/') || loraName.includes('\\') || loraName.includes('..')) {
                        throw new Error(`Invalid LoRA name '${loraName}': filename-only .safetensors names are required`);
                    }
                    validateSafetensorsModelId(loraName);
                    if (lora.strength !== undefined) {
                        const st = Number(lora.strength);
                        if (!Number.isFinite(st) || st < -2.0 || st > 2.0) {
                            throw new Error(`Invalid strength for LoRA '${loraName}': must be between -2.0 and 2.0`);
                        }
                    }
                    if (lora.start_step !== undefined && lora.end_step !== undefined) {
                        const s = Number(lora.start_step);
                        const e = Number(lora.end_step);
                        if (!Number.isInteger(s) || !Number.isInteger(e) || s < 0 || e <= s) {
                            throw new Error(`Invalid step range for LoRA '${loraName}': end_step must be > start_step >= 0`);
                        }
                    }
                }
            }
            let sourceAssetId = typeof args.source_asset_id === 'string' ? args.source_asset_id.trim() : '';
            if (!sourceAssetId && typeof args.source_take_id === 'string' && args.source_take_id.trim()) {
                const src = await store.getTake(args.source_take_id.trim(), auth.tenantId);
                if (!src || !src.image) {
                    throw new Error(`Source take '${args.source_take_id}' not found or has no completed asset`);
                }
                sourceAssetId = String(src.image);
            }
            if ((name === 'rti_edit_image' || name === 'rti_upscale_take') &&
                !sourceAssetId &&
                !Array.isArray(args.reference_image_paths)) {
                throw new Error(`${name} requires source_take_id or source_asset_id`);
            }
            const prompt = String(args.prompt || (name === 'rti_upscale_take' ? 'SeedVR2 upscale' : '')).trim();
            if (!prompt) {
                throw new Error(`prompt is required for ${name}`);
            }
            const label = typeof args.label === 'string' && args.label.trim()
                ? args.label.trim()
                : `${name.replace('rti_', '')} (${takeId.slice(0, 8)})`;
            const payload = {
                ...args,
                take_id: takeId,
                model_id: modelId,
                weights_format: 'safetensors',
                prompt,
                label,
                ...(sourceAssetId ? { source_asset_id: sourceAssetId } : {})
            };
            const take = {
                id: takeId,
                tenant_id: auth.tenantId,
                uid: auth.uid,
                label,
                prompt,
                model_id: modelId,
                status: 'queued',
                stage: 'Queued for runner',
                progress: 0,
                image: null,
                error_message: null,
                elapsed_seconds: null,
                metadata: { tool: name },
                created_at: now,
                updated_at: now
            };
            const job = {
                id: jobId,
                tenant_id: auth.tenantId,
                runner_id: typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null,
                take_id: takeId,
                job_type: name === 'rti_generate_image' || name === 'rti_edit_image' ? 'image_generate' : 'generate_take',
                status: 'queued',
                priority: 0,
                payload,
                created_at: now,
                updated_at: now
            };
            await store.createTakeAndJob(take, job);
            return { take, job, status_url: `${baseUrl}/takes/${takeId}` };
        }
        case 'rti_get_job_status': {
            const id = String(args.id || '').trim();
            const take = await store.getTake(id, auth.tenantId);
            if (!take) {
                throw new Error(`Job or Take not found for ID: ${id}`);
            }
            return {
                take,
                asset_url: take.image ? `${baseUrl}/assets/${encodeURIComponent(String(take.image))}` : null
            };
        }
        case 'rti_list_takes': {
            const limit = typeof args.limit === 'number' ? args.limit : 50;
            const takes = await store.listTakes(auth.tenantId, { limit });
            return {
                takes: takes.map((t) => ({
                    ...t,
                    asset_url: t.image ? `${baseUrl}/assets/${encodeURIComponent(String(t.image))}` : null
                })),
                count: takes.length
            };
        }
        case 'rti_get_asset': {
            const assetId = String(args.asset_id || args.id || '').trim();
            return { asset_id: assetId, url: `${baseUrl}/assets/${encodeURIComponent(assetId)}` };
        }
        case 'rti_cancel_job': {
            const id = String(args.id || '').trim();
            const cancelled = await store.cancelJobOrTake(id, auth.tenantId);
            return { id, cancelled };
        }
        case 'rti_upsert_profile': {
            const now = nowSec();
            const id = typeof args.id === 'string' && args.id.trim() ? args.id.trim() : globalThis.crypto.randomUUID();
            const profile = await store.upsertProfile({
                id,
                tenant_id: auth.tenantId,
                name: String(args.name || id).trim(),
                data: { ...args, id },
                created_at: now,
                updated_at: now
            });
            return { profile };
        }
        case 'rti_get_profile': {
            const id = String(args.id || '').trim();
            const profile = await store.getProfile(id, auth.tenantId);
            if (!profile) {
                throw new Error(`Profile '${id}' not found`);
            }
            return { profile };
        }
        case 'rti_list_profiles': {
            const profiles = await store.listProfiles(auth.tenantId);
            return { profiles, count: profiles.length };
        }
        default:
            throw new Error(`Unknown MCP tool: ${name}`);
    }
}
export function createMcpJsonRpcHandler(opts) {
    return async function handleMcpJsonRpc(ctx, body) {
        const id = body.id ?? null;
        const method = String(body.method || '');
        const params = body.params || {};
        try {
            if (method === 'initialize') {
                return {
                    jsonrpc: '2.0',
                    id,
                    result: {
                        protocolVersion: MCP_PROTOCOL_VERSION,
                        capabilities: { tools: {}, resources: {} },
                        serverInfo: { name: opts.serverName, version: opts.serverVersion },
                        instructions: opts.instructions ?? RTI_MCP_INSTRUCTIONS
                    }
                };
            }
            if (method === 'notifications/initialized' || method === 'ping') {
                return { jsonrpc: '2.0', id, result: {} };
            }
            if (method === 'tools/list') {
                return { jsonrpc: '2.0', id, result: { tools: opts.tools } };
            }
            if (method === 'resources/list') {
                return { jsonrpc: '2.0', id, result: { resources: opts.resources } };
            }
            if (method === 'resources/read') {
                const uri = String(params.uri || '');
                const content = await opts.readResource(ctx, uri);
                return {
                    jsonrpc: '2.0',
                    id,
                    result: { contents: [content] }
                };
            }
            if (method === 'tools/call') {
                const toolName = String(params.name || '');
                const toolArgs = params.arguments || {};
                const output = await opts.executeTool(ctx, toolName, toolArgs);
                return {
                    jsonrpc: '2.0',
                    id,
                    result: {
                        content: [{ type: 'text', text: JSON.stringify(output, null, 2) }],
                        structuredContent: output,
                        isError: false
                    }
                };
            }
            return {
                jsonrpc: '2.0',
                id,
                error: { code: -32601, message: `Method not found: ${method}` }
            };
        }
        catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            return {
                jsonrpc: '2.0',
                id,
                result: mcpToolError(message)
            };
        }
    };
}
