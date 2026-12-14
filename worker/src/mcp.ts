import { assertSafetensorsModelId, RTI_MODEL_CATALOG } from './catalog.ts';
import type { AuthContext, JobRecord, ProfileRecord, RtiStore, TakeRecord } from './types.ts';

export const MCP_PROTOCOL_VERSION = '2025-03-26';

export const MCP_TOOLS = [
  {
    name: 'rti_list_runners',
    description: 'List connected local GPU runners, their online status, and installed .safetensors model inventory.',
    inputSchema: { type: 'object', properties: {} }
  },
  {
    name: 'rti_get_model_catalog',
    description: 'List supported RTI .safetensors-only models and recommended GPU-tiered defaults.',
    inputSchema: { type: 'object', properties: {} }
  },
  {
    name: 'rti_generate_take',
    description:
      'Queue a video+audio, voice, or keyframe take on a local GPU runner (pi-H3 4-step DWD, MiniMax-H3, Ming 3.0 TTS). Strictly .safetensors-only.',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: { type: 'string' },
        label: { type: 'string' },
        model_id: { type: 'string' },
        aspect_ratio: { type: 'string' },
        duration_sec: { type: 'number' },
        seed: { type: 'integer' },
        profile_id: { type: 'string' },
        first_frame_path: { type: 'string' },
        last_frame_path: { type: 'string' },
        reference_image_paths: { type: 'array', items: { type: 'string' } },
        reference_audio_path: { type: 'string' },
        runner_id: { type: 'string' }
      }
    }
  },
  {
    name: 'rti_generate_image',
    description: 'Generate a still image via pure-Rust Candle SenseNova-U1.6-8B-MoT (.safetensors-only).',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: { type: 'string' },
        label: { type: 'string' },
        model_id: { type: 'string' },
        fast_lora: { type: 'string', enum: ['4step', '8step', 'none'] },
        aspect_ratio: { type: 'string' },
        width: { type: 'integer' },
        height: { type: 'integer' },
        steps: { type: 'integer' },
        seed: { type: 'integer' },
        runner_id: { type: 'string' }
      }
    }
  },
  {
    name: 'rti_edit_image',
    description: 'Edit an existing image using SenseNova-U1.6-8B-MoT single or multi-reference conditioning.',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: { type: 'string' },
        source_take_id: { type: 'string' },
        source_asset_id: { type: 'string' },
        reference_image_paths: { type: 'array', items: { type: 'string' } },
        model_id: { type: 'string' },
        fast_lora: { type: 'string', enum: ['4step', '8step', 'none'] },
        width: { type: 'integer' },
        height: { type: 'integer' },
        aspect_ratio: { type: 'string' },
        label: { type: 'string' },
        runner_id: { type: 'string' }
      }
    }
  },
  {
    name: 'rti_generate_music',
    description: 'Generate 48 kHz stereo music or film score via ACE-Step 1.5 (.safetensors-only).',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: { type: 'string' },
        lyrics: { type: 'string' },
        duration_sec: { type: 'number' },
        bpm: { type: 'integer' },
        keyscale: { type: 'string' },
        seed: { type: 'integer' },
        label: { type: 'string' },
        runner_id: { type: 'string' }
      }
    }
  },
  {
    name: 'rti_upscale_take',
    description:
      'Upscale and restore a video or image take with pure-Rust + CUDA SeedVR2 (always-on causal temporal VAE slicing). Recommended for video: batch_size=49, temporal_overlap=9, tile_size=1024, color_fix="wavelet".',
    inputSchema: {
      type: 'object',
      properties: {
        source_take_id: { type: 'string' },
        source_asset_id: { type: 'string' },
        model_id: { type: 'string' },
        target_resolution: { type: 'integer' },
        aspect_ratio: { type: 'string' },
        batch_size: { type: 'integer', minimum: 1, maximum: 97 },
        temporal_overlap: { type: 'integer', minimum: 0, maximum: 32 },
        tile_size: { type: 'integer', minimum: 256, maximum: 2048 },
        tile_overlap: { type: 'integer' },
        color_fix: { type: 'string', enum: ['wavelet', 'adain', 'none'] },
        steps: { type: 'integer' },
        label: { type: 'string' },
        runner_id: { type: 'string' }
      }
    }
  },
  {
    name: 'rti_get_job_status',
    description: 'Inspect status, progress, and output asset URL of a take or job.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: { id: { type: 'string' } }
    }
  },
  {
    name: 'rti_list_takes',
    description: 'List recent generated takes and their asset URLs.',
    inputSchema: {
      type: 'object',
      properties: { limit: { type: 'integer' } }
    }
  },
  {
    name: 'rti_get_asset',
    description: 'Return the streamable asset URL for a completed take or filename.',
    inputSchema: {
      type: 'object',
      required: ['asset_id'],
      properties: { asset_id: { type: 'string' } }
    }
  },
  {
    name: 'rti_cancel_job',
    description: 'Cancel a queued or running job/take.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: { id: { type: 'string' } }
    }
  },
  {
    name: 'rti_upsert_profile',
    description: 'Create or update a Continuity Profile (character/set bible, forbidden_terms, audio_policy).',
    inputSchema: {
      type: 'object',
      required: ['name'],
      properties: {
        id: { type: 'string' },
        name: { type: 'string' },
        character_bible: { type: 'string' },
        forbidden_terms: { type: 'array', items: { type: 'string' } },
        audio_policy: { type: 'string' },
        reference_image_paths: { type: 'array', items: { type: 'string' } }
      }
    }
  },
  {
    name: 'rti_list_profiles',
    description: 'List saved Continuity Profiles.',
    inputSchema: { type: 'object', properties: {} }
  }
];

function nowSec(): number {
  return Math.floor(Date.now() / 1000);
}

export async function executeMcpTool(
  store: RtiStore,
  auth: AuthContext,
  baseUrl: string,
  name: string,
  args: Record<string, unknown>
): Promise<unknown> {
  switch (name) {
    case 'rti_list_runners': {
      const runners = await store.listRunners(auth.tenantId);
      return { runners, count: runners.length };
    }
    case 'rti_get_model_catalog': {
      return { models: RTI_MODEL_CATALOG, policy: 'strictly_safetensors_only' };
    }
    case 'rti_generate_take':
    case 'rti_generate_image':
    case 'rti_edit_image':
    case 'rti_generate_music':
    case 'rti_upscale_take': {
      const now = nowSec();
      const takeId = crypto.randomUUID();
      const jobId = crypto.randomUUID();
      let modelId =
        typeof args.model_id === 'string' && args.model_id.trim()
          ? args.model_id.trim()
          : name === 'rti_generate_image' || name === 'rti_edit_image'
            ? 'sensenova-u1.6-int8-convrot.safetensors'
            : name === 'rti_generate_music'
              ? 'ace-music-v1-flash.safetensors'
              : name === 'rti_upscale_take'
                ? 'seedvr2-3b-int8-convrot.safetensors'
                : 'minimax-h3-pi-4step-dwd.safetensors';

      assertSafetensorsModelId(modelId);

      let sourceAssetId = typeof args.source_asset_id === 'string' ? args.source_asset_id.trim() : '';
      if (!sourceAssetId && typeof args.source_take_id === 'string' && args.source_take_id.trim()) {
        const src = await store.getTake(args.source_take_id.trim(), auth.tenantId);
        if (!src || !src.image) {
          throw new Error(`Source take '${args.source_take_id}' not found or has no completed asset`);
        }
        sourceAssetId = src.image;
      }

      if ((name === 'rti_edit_image' || name === 'rti_upscale_take') && !sourceAssetId && !Array.isArray(args.reference_image_paths)) {
        throw new Error(`${name} requires source_take_id or source_asset_id`);
      }

      const prompt = String(args.prompt || (name === 'rti_upscale_take' ? 'SeedVR2 upscale' : '')).trim();
      if (!prompt) {
        throw new Error(`prompt is required for ${name}`);
      }

      const label =
        typeof args.label === 'string' && args.label.trim()
          ? args.label.trim()
          : `${name.replace('rti_', '')} (${takeId.slice(0, 8)})`;

      const payload: Record<string, unknown> = {
        ...args,
        take_id: takeId,
        model_id: modelId,
        weights_format: 'safetensors',
        prompt,
        label,
        ...(sourceAssetId ? { source_asset_id: sourceAssetId } : {})
      };

      const take: TakeRecord = {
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

      const job: JobRecord = {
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
        return { error: `Job or Take not found for ID: ${id}` };
      }
      return {
        take,
        asset_url: take.image ? `${baseUrl}/assets/${take.image}` : null
      };
    }
    case 'rti_list_takes': {
      const limit = typeof args.limit === 'number' ? args.limit : 50;
      const takes = await store.listTakes(auth.tenantId, limit);
      return {
        takes: takes.map((t) => ({ ...t, asset_url: t.image ? `${baseUrl}/assets/${t.image}` : null })),
        count: takes.length
      };
    }
    case 'rti_get_asset': {
      const assetId = String(args.asset_id || '').trim();
      return { asset_id: assetId, url: `${baseUrl}/assets/${encodeURIComponent(assetId)}` };
    }
    case 'rti_cancel_job': {
      const id = String(args.id || '').trim();
      const cancelled = await store.cancelJobOrTake(id, auth.tenantId);
      return { id, cancelled };
    }
    case 'rti_upsert_profile': {
      const now = nowSec();
      const id = typeof args.id === 'string' && args.id.trim() ? args.id.trim() : crypto.randomUUID();
      const profile: ProfileRecord = {
        id,
        tenant_id: auth.tenantId,
        name: String(args.name || 'Untitled Profile').trim(),
        data: { ...args, id },
        created_at: now,
        updated_at: now
      };
      await store.upsertProfile(profile);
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

export async function handleMcpJsonRpc(
  store: RtiStore,
  auth: AuthContext,
  baseUrl: string,
  body: Record<string, unknown>
): Promise<Record<string, unknown>> {
  const id = body.id ?? null;
  const method = String(body.method || '');
  const params = (body.params as Record<string, unknown>) || {};

  try {
    if (method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: MCP_PROTOCOL_VERSION,
          capabilities: { tools: {}, resources: {} },
          serverInfo: { name: 'rti-mcp-worker', version: '1.0.0' }
        }
      };
    }

    if (method === 'notifications/initialized' || method === 'ping') {
      return { jsonrpc: '2.0', id, result: {} };
    }

    if (method === 'tools/list') {
      return { jsonrpc: '2.0', id, result: { tools: MCP_TOOLS } };
    }

    if (method === 'resources/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          resources: [
            { uri: 'rti://runners', name: 'Connected GPU Runners', mimeType: 'application/json' },
            { uri: 'rti://catalog', name: 'SafeTensors Model Catalog', mimeType: 'application/json' },
            { uri: 'rti://takes', name: 'Recent Takes', mimeType: 'application/json' }
          ]
        }
      };
    }

    if (method === 'resources/read') {
      const uri = String(params.uri || '');
      let data: unknown;
      if (uri === 'rti://runners') data = await store.listRunners(auth.tenantId);
      else if (uri === 'rti://catalog') data = RTI_MODEL_CATALOG;
      else if (uri === 'rti://takes') data = await store.listTakes(auth.tenantId);
      else throw new Error(`Unknown resource URI: ${uri}`);
      return {
        jsonrpc: '2.0',
        id,
        result: {
          contents: [{ uri, mimeType: 'application/json', text: JSON.stringify(data, null, 2) }]
        }
      };
    }

    if (method === 'tools/call') {
      const toolName = String(params.name || '');
      const toolArgs = (params.arguments as Record<string, unknown>) || {};
      const output = await executeMcpTool(store, auth, baseUrl, toolName, toolArgs);
      return {
        jsonrpc: '2.0',
        id,
        result: {
          content: [{ type: 'text', text: JSON.stringify(output, null, 2) }]
        }
      };
    }

    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${method}` }
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32000, message }
    };
  }
}
