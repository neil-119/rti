import { MCP_PROTOCOL_VERSION, MCP_TOOLS, mcpToolError, RTI_MCP_INSTRUCTIONS, SAFETENSORS_MODEL_CATALOG, validateSafetensorsModelId, validateSafetensorsPolicy, validateToolArgs } from '@rti/protocol';
import { buildWebRtcUploadPlan, selectRunnerForJob } from './routing.js';
export const CORE_MCP_TOOL_NAMES = new Set([
    'rti_list_runners',
    'rti_get_model_catalog',
    'rti_generate_take',
    'rti_generate_image',
    'rti_edit_image',
    'rti_generate_music',
    'rti_upscale_take',
    'rti_face_fix',
    'rti_prepare_webrtc_upload',
    'rti_inspect_take',
    'rti_stitch_takes',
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
    'rti_upscale_take',
    'rti_face_fix',
    'rti_inspect_take',
    'rti_stitch_takes'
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
        case 'rti_face_fix':
            return 'minimax-h3-ref2va-turbo-8step-int8.safetensors';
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
        case 'rti_upscale_take':
        case 'rti_face_fix': {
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
            if (name === 'rti_face_fix' && args.enabled === false) {
                return {
                    skipped: true,
                    reason: 'face_fix_disabled',
                    source_take_id: args.source_take_id ?? null,
                    source_asset_id: sourceAssetId || null
                };
            }
            if ((name === 'rti_edit_image' || name === 'rti_upscale_take' || name === 'rti_face_fix') &&
                !sourceAssetId &&
                !Array.isArray(args.reference_image_paths)) {
                throw new Error(`${name} requires source_take_id or source_asset_id`);
            }
            const prompt = String(args.prompt ||
                (name === 'rti_upscale_take'
                    ? 'SeedVR2 upscale'
                    : name === 'rti_face_fix'
                        ? 'H3 Face Fix portrait refinement'
                        : '')).trim();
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
                ...(name === 'rti_face_fix' ? { action: 'face_fix' } : {}),
                ...(sourceAssetId ? { source_asset_id: sourceAssetId } : {})
            };
            if (name === 'rti_generate_take') {
                if (typeof args.width === 'number' && Number.isFinite(args.width)) {
                    const snappedW = Math.min(2048, Math.max(256, Math.round(args.width / 32) * 32));
                    payload.width = snappedW;
                }
                if (typeof args.height === 'number' && Number.isFinite(args.height)) {
                    const snappedH = Math.min(2048, Math.max(256, Math.round(args.height / 32) * 32));
                    payload.height = snappedH;
                }
            }
            const requestedLoras = Array.isArray(args.loras)
                ? args.loras
                    .filter((l) => l && typeof l.name === 'string')
                    .map((l) => ({ name: String(l.name) }))
                : undefined;
            const explicitRunnerId = typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
            const runners = await store.listRunners(auth.tenantId);
            const routing = selectRunnerForJob(runners, {
                modelId,
                loras: requestedLoras,
                jobType: name === 'rti_generate_image' || name === 'rti_edit_image' ? 'image_generate' : 'generate_take',
                explicitRunnerId
            });
            if (routing.missingLoras && routing.missingLoras.length > 0) {
                throw new Error(routing.reason || `LORA_NOT_INSTALLED: ${routing.missingLoras.join(', ')}`);
            }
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
                metadata: { tool: name, routed_runner_id: routing.runnerId },
                created_at: now,
                updated_at: now
            };
            const job = {
                id: jobId,
                tenant_id: auth.tenantId,
                runner_id: routing.runnerId,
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
        case 'rti_prepare_webrtc_upload': {
            const runners = await store.listRunners(auth.tenantId);
            return buildWebRtcUploadPlan(runners, baseUrl, args);
        }
        case 'rti_inspect_take': {
            const now = nowSec();
            const takeId = globalThis.crypto.randomUUID();
            const jobId = globalThis.crypto.randomUUID();
            let sourceAssetId = typeof args.asset_id === 'string' && args.asset_id.trim() ? args.asset_id.trim() : '';
            const sourceTakeId = typeof args.take_id === 'string' && args.take_id.trim() ? args.take_id.trim() : '';
            if (!sourceAssetId && sourceTakeId) {
                const src = await store.getTake(sourceTakeId, auth.tenantId);
                if (!src || !src.image) {
                    throw new Error(`Source take '${sourceTakeId}' not found or has no completed asset`);
                }
                sourceAssetId = String(src.image);
            }
            if (!sourceAssetId) {
                throw new Error('Either take_id or asset_id is required for rti_inspect_take');
            }
            const runners = await store.listRunners(auth.tenantId);
            const explicitRunnerId = typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
            const routing = selectRunnerForJob(runners, { jobType: 'inspect_take', explicitRunnerId });
            const payload = {
                take_id: takeId,
                source_take_id: sourceTakeId || null,
                asset_id: sourceAssetId,
                grid_cols: typeof args.grid_cols === 'number' ? Math.max(2, Math.min(8, Math.round(args.grid_cols))) : 4,
                grid_rows: typeof args.grid_rows === 'number' ? Math.max(2, Math.min(6, Math.round(args.grid_rows))) : 3,
                ...(typeof args.start_sec === 'number' && Number.isFinite(args.start_sec)
                    ? { start_sec: Math.max(0, args.start_sec) }
                    : {}),
                ...(typeof args.end_sec === 'number' && Number.isFinite(args.end_sec)
                    ? { end_sec: Math.max(0, args.end_sec) }
                    : {}),
                burn_timestamps: args.burn_timestamps === true,
                extract_audio: args.extract_audio !== false,
                compute_motion: args.compute_motion !== false
            };
            const take = {
                id: takeId,
                tenant_id: auth.tenantId,
                uid: auth.uid,
                label: `Inspect QA (${sourceAssetId})`,
                prompt: `QA inspection for ${sourceAssetId}`,
                model_id: 'ffmpeg-qa.safetensors',
                status: 'queued',
                stage: 'Queued for runner QA inspection',
                progress: 0,
                image: null,
                error_message: null,
                elapsed_seconds: null,
                metadata: { tool: name, source_asset_id: sourceAssetId, routed_runner_id: routing.runnerId },
                created_at: now,
                updated_at: now
            };
            const job = {
                id: jobId,
                tenant_id: auth.tenantId,
                runner_id: routing.runnerId,
                take_id: takeId,
                job_type: 'inspect_take',
                status: 'queued',
                priority: 1,
                payload,
                created_at: now,
                updated_at: now
            };
            await store.createTakeAndJob(take, job);
            return {
                mode: 'runner_job',
                take,
                job,
                status_url: `${baseUrl}/takes/${takeId}`,
                note: 'QA artifacts (contact sheet PNG & MP3 audio preview) stay on your GPU runner enclave and stream P2P via WebRTC.'
            };
        }
        case 'rti_stitch_takes': {
            const now = nowSec();
            const takeId = globalThis.crypto.randomUUID();
            const jobId = globalThis.crypto.randomUUID();
            const rawClips = Array.isArray(args.clips) ? args.clips : [];
            const rawTakeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : [];
            if (rawClips.length === 0 && rawTakeIds.length === 0) {
                throw new Error('Either take_ids or clips array must contain at least one take ID or asset.');
            }
            const resolvedClips = [];
            if (rawClips.length > 0) {
                for (const c of rawClips) {
                    if (c.type === 'title_card') {
                        resolvedClips.push({ ...c, type: 'title_card' });
                        continue;
                    }
                    let assetId = typeof c.asset_id === 'string' && c.asset_id.trim() ? c.asset_id.trim() : '';
                    const refTake = typeof c.take_id === 'string' && c.take_id.trim() ? c.take_id.trim() : '';
                    if (!assetId && refTake) {
                        const src = await store.getTake(refTake, auth.tenantId);
                        assetId = src?.image ? String(src.image) : refTake;
                    }
                    if (!assetId)
                        throw new Error('Each clip must specify take_id or asset_id (or type="title_card")');
                    resolvedClips.push({ ...c, asset_id: assetId });
                }
            }
            else {
                for (const id of rawTakeIds) {
                    const src = await store.getTake(id, auth.tenantId);
                    resolvedClips.push({ asset_id: src?.image ? String(src.image) : id });
                }
            }
            let scoreAssetId;
            if (typeof args.score_audio_asset_id === 'string' && args.score_audio_asset_id.trim()) {
                const ref = args.score_audio_asset_id.trim();
                const src = await store.getTake(ref, auth.tenantId);
                scoreAssetId = src?.image ? String(src.image) : ref;
            }
            const runners = await store.listRunners(auth.tenantId);
            const explicitRunnerId = typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
            const routing = selectRunnerForJob(runners, { jobType: 'stitch_takes', explicitRunnerId });
            const label = typeof args.label === 'string' && args.label.trim() ? args.label.trim() : 'Stitched Master Cut';
            const payload = {
                ...args,
                take_id: takeId,
                label,
                clips: resolvedClips,
                ...(scoreAssetId ? { score_audio_asset_id: scoreAssetId } : {})
            };
            const take = {
                id: takeId,
                tenant_id: auth.tenantId,
                uid: auth.uid,
                label,
                prompt: `Runner-side FFmpeg stitch (${resolvedClips.length} clips)`,
                model_id: 'ffmpeg-stitch.safetensors',
                status: 'queued',
                stage: 'Queued for runner FFmpeg stitch',
                progress: 0,
                image: null,
                error_message: null,
                elapsed_seconds: null,
                metadata: { tool: name, clip_count: resolvedClips.length, routed_runner_id: routing.runnerId },
                created_at: now,
                updated_at: now
            };
            const job = {
                id: jobId,
                tenant_id: auth.tenantId,
                runner_id: routing.runnerId,
                take_id: takeId,
                job_type: 'stitch_takes',
                status: 'queued',
                priority: 1,
                payload,
                created_at: now,
                updated_at: now
            };
            await store.createTakeAndJob(take, job);
            return {
                mode: 'runner_job',
                take,
                job,
                status_url: `${baseUrl}/takes/${takeId}`,
                note: 'Stitching runs locally via FFmpeg on your GPU runner (zero media bytes traverse the Cloud MCP server).'
            };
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
