import { RtiDatabase, validateSafetensorsPolicy } from './db.js';
import { ClipTrimOptions, resolveAssetPath, stitchVideoFiles } from './stitcher.js';
import {
  renderSequenceStitcherWidget,
  renderTakeConfigWidget,
  renderTakePlayerWidget
} from './widgets.js';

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

export const SAFETENSORS_MODEL_CATALOG = [
  {
    model_id: 'minimax-h3-fl2va-int8.safetensors',
    family: 'MiniMax H3 Video+Audio',
    weights_format: 'safetensors',
    quantization: 'INT8 + FP8 safetensors bundle',
    files: [
      'minimax_h3_dit_fl2va_int8.safetensors',
      'minimax_h3_video_vae_int8_convrot.safetensors',
      'minimax_h3_audio_vae_fp16.safetensors',
      'qwen25_omni_7b_thinker_fp8.safetensors'
    ],
    capabilities: ['text-to-video-audio', 'first-frame-conditioning', 'reference-voice-lipsync']
  },
  {
    model_id: 'minimax-h3-fastvideo-8step.safetensors',
    family: 'FastVideo FastH3 8-Step Distilled',
    weights_format: 'safetensors',
    quantization: 'INT8 Distilled safetensors',
    files: ['fastvideo_fasth3_8step_int8.safetensors'],
    capabilities: ['fast-text-to-video-audio', 'rapid-prototyping']
  },
  {
    model_id: 'wan-2.1-t2v-14b-fp8.safetensors',
    family: 'Wan 2.1 14B Cinema',
    weights_format: 'safetensors',
    quantization: 'FP8 Scaled safetensors',
    files: ['wan2.1_t2v_14B_fp8_e4m3fn.safetensors'],
    capabilities: ['high-resolution-video', 'complex-motion']
  },
  {
    model_id: 'ming-3.0-tts-0.5b.safetensors',
    family: 'Ming 3.0 TTS Voice Synth',
    weights_format: 'safetensors',
    quantization: 'FP16 safetensors',
    files: ['ming3.0_tts_0.5b.safetensors', 'campplus.safetensors'],
    capabilities: ['zero-shot-voice-cloning', '44.1khz-speech-synthesis']
  },
  {
    model_id: 'sdxl-base-1.0.safetensors',
    family: 'Stable Diffusion XL 1.0',
    weights_format: 'safetensors',
    quantization: 'FP16 safetensors',
    files: ['sd_xl_base_1.0.safetensors'],
    capabilities: ['text-to-image', 'keyframe-generation']
  }
];

export const MCP_RESOURCES: McpResourceDefinition[] = [
  {
    uri: 'rti://runners',
    name: 'Active GPU Runners',
    description: 'List of active local GPU runners, VRAM metrics, and verified .safetensors model inventory.',
    mimeType: 'application/json'
  },
  {
    uri: 'rti://takes',
    name: 'Takes Library',
    description: 'Flat media library of all generated and in-progress takes, prompts, and output asset links.',
    mimeType: 'application/json'
  },
  {
    uri: 'rti://catalog',
    name: 'Model Weights Catalog',
    description: 'Supported .safetensors model checkpoints and quantization profiles.',
    mimeType: 'application/json'
  }
];

export const MCP_TOOLS: McpToolDefinition[] = [
  {
    name: 'rti_list_runners',
    description:
      'List registered local GPU desktop runners, their online/offline status, VRAM/GPU capabilities, and verified .safetensors model inventory.',
    inputSchema: {
      type: 'object',
      properties: {
        tenant_id: { type: 'string', description: 'Optional tenant ID filter' }
      }
    }
  },
  {
    name: 'rti_get_model_catalog',
    description:
      'Return the catalog of supported .safetensors model checkpoints and quantization presets. Strictly enforces the .safetensors-only policy.',
    inputSchema: {
      type: 'object',
      properties: {}
    }
  },
  {
    name: 'rti_generate_take',
    description:
      'Enqueue a video/audio/keyframe generation take on an available local GPU runner. Automatically validates .safetensors model policy and returns the created take_id and job_id.',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        label: { type: 'string', description: 'Human-readable shot title (e.g., "Shot 1 - Opening Pitch")' },
        prompt: {
          type: 'string',
          description:
            'Detailed visual & audio prompt. Use "Act 1: ... -> Act 2: ... -> Act 3: ..." for multi-beat scenes.'
        },
        action: { type: 'string', description: 'Generation action (default: "Generate")' },
        runner_id: { type: 'string', description: 'Optional specific runner ID' },
        model_id: {
          type: 'string',
          description: 'Model checkpoint (.safetensors only, default: minimax-h3-fl2va-int8.safetensors)'
        },
        aspect_ratio: {
          type: 'string',
          enum: ['16:9', '9:16', '1:1', '2.39:1'],
          description: 'Aspect ratio framing (default: "16:9")'
        },
        camera_movement: {
          type: 'string',
          enum: ['static', 'pan_right', 'pan_left', 'zoom_in', 'tracking'],
          description: 'Camera framing & movement preset (default: "static")'
        },
        reference_image_paths: {
          type: 'array',
          items: { type: 'string' },
          description: 'Optional character/style reference image filenames or paths'
        },
        reference_audio_path: {
          type: 'string',
          description: 'Optional voice/lip-sync WAV filename or path'
        },
        first_frame_path: {
          type: 'string',
          description: 'Optional initial frame image/video path for seamless shot continuation'
        },
        duration_sec: {
          type: 'number',
          description: 'Optional target clip duration in seconds (up to 8.0s per take)'
        }
      }
    }
  },
  {
    name: 'rti_get_job_status',
    description:
      'Check live generation progress, current pipeline stage, step/chunk counters, ETA, and output asset_id for a job_id or take_id.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: { type: 'string', description: 'The job_id or take_id to inspect' }
      }
    }
  },
  {
    name: 'rti_list_takes',
    description: 'List generated and in-progress takes in the flat media library.',
    inputSchema: {
      type: 'object',
      properties: {
        status: {
          type: 'string',
          description: 'Optional status filter (pending, generating, completed, failed, cancelled)'
        }
      }
    }
  },
  {
    name: 'rti_get_asset',
    description:
      'Retrieve playback URL, local file path, and interactive player widget URL for a completed take or asset_id.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: { type: 'string', description: 'A take_id or asset filename (e.g. take_xxx.mp4)' }
      }
    }
  },
  {
    name: 'rti_stitch_takes',
    description:
      'Stitch an ordered list of preferred take IDs or asset filenames into a single rendered master MP4 via FFmpeg, and return the new master Take and interactive player/stitcher URLs.',
    inputSchema: {
      type: 'object',
      properties: {
        take_ids: {
          type: 'array',
          items: { type: 'string' },
          description: 'Ordered array of take IDs or asset filenames to stitch together'
        },
        clips: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              take_id: { type: 'string' },
              asset_id: { type: 'string' },
              trim_start: { type: 'number' },
              trim_end: { type: 'number' }
            }
          },
          description: 'Optional array of clips with per-clip trim in/out handles'
        },
        label: {
          type: 'string',
          description: 'Title for the stitched master take (default: "Stitched Master Cut")'
        },
        transition: {
          type: 'string',
          enum: ['cut', 'crossfade'],
          description: 'Transition mode between clips (default: "cut")'
        },
        crossfade_duration_sec: {
          type: 'number',
          description: 'Crossfade duration in seconds when transition is "crossfade"'
        }
      }
    }
  },
  {
    name: 'rti_cancel_job',
    description: 'Cancel a queued or running generation job or take.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: { type: 'string', description: 'The job_id or take_id to cancel' }
      }
    }
  },
  {
    name: 'rti_render_widget',
    description:
      'Render an interactive Generative UI HTML5 widget (take-config, take-player, or sequence-stitcher) for embedding in chat or opening in the browser.',
    inputSchema: {
      type: 'object',
      required: ['widget'],
      properties: {
        widget: {
          type: 'string',
          enum: ['take-config', 'take-player', 'sequence-stitcher'],
          description: 'Widget type to render'
        },
        take_id: { type: 'string', description: 'Optional take_id for take-player' },
        take_ids: {
          type: 'array',
          items: { type: 'string' },
          description: 'Optional pre-selected take_ids for sequence-stitcher'
        },
        default_prompt: { type: 'string', description: 'Optional initial prompt for take-config' },
        first_frame_path: { type: 'string', description: 'Optional continuation frame for take-config' }
      }
    }
  }
];

export async function executeMcpTool(
  db: RtiDatabase,
  baseUrl: string,
  toolName: string,
  args: Record<string, unknown> = {},
  tenantId = 'default-tenant'
): Promise<unknown> {
  switch (toolName) {
    case 'rti_list_runners': {
      const runners = db.listRunners(typeof args.tenant_id === 'string' ? args.tenant_id : undefined);
      return { runners };
    }

    case 'rti_get_model_catalog': {
      return {
        policy: 'ONLY .safetensors model weights are permitted.',
        models: SAFETENSORS_MODEL_CATALOG
      };
    }

    case 'rti_generate_take': {
      const prompt = String(args.prompt || '').trim();
      if (!prompt) {
        throw new Error('prompt is required');
      }
      const label = String(args.label || 'Take').trim();
      const modelId = String(args.model_id || 'minimax-h3-fl2va-int8.safetensors');
      const policyCheck = validateSafetensorsPolicy({ model_id: modelId, ...args });
      if (!policyCheck.valid) {
        throw new Error(policyCheck.reason);
      }

      const payload: Record<string, unknown> = {
        model_id: modelId,
        weights_format: 'safetensors'
      };
      if (typeof args.aspect_ratio === 'string') {
        payload.aspect_ratio = args.aspect_ratio;
      }
      if (typeof args.camera_movement === 'string') {
        payload.camera_movement = args.camera_movement;
      }
      if (Array.isArray(args.reference_image_paths)) {
        payload.reference_image_paths = args.reference_image_paths;
      }
      if (typeof args.reference_audio_path === 'string') {
        payload.reference_audio_path = args.reference_audio_path;
      }
      if (typeof args.first_frame_path === 'string') {
        payload.first_frame_path = args.first_frame_path;
      }
      if (typeof args.duration_sec === 'number') {
        payload.duration_sec = Math.min(8.0, Math.max(1.0, args.duration_sec));
      }

      const { take, job } = db.createTakeAndJob({
        tenant_id: tenantId,
        label,
        prompt,
        action: typeof args.action === 'string' ? args.action : 'Generate',
        runner_id: typeof args.runner_id === 'string' ? args.runner_id : null,
        payload
      });

      return {
        take,
        job,
        player_widget_url: `${baseUrl}/widgets/take-player?take_id=${encodeURIComponent(take.id)}`,
        config_widget_url: `${baseUrl}/widgets/take-config`
      };
    }

    case 'rti_get_job_status': {
      const id = String(args.id || '');
      const { job, take } = db.getJobByIdOrTakeId(id);
      if (!job && !take) {
        throw new Error(`Job or Take not found for ID: ${id}`);
      }
      return {
        job,
        take,
        asset_url: take?.image ? `${baseUrl}/assets/${encodeURIComponent(take.image)}` : null,
        player_widget_url: take
          ? `${baseUrl}/widgets/take-player?take_id=${encodeURIComponent(take.id)}`
          : null
      };
    }

    case 'rti_list_takes': {
      const status = typeof args.status === 'string' ? args.status : undefined;
      const takes = db.listTakes(status);
      return { takes, count: takes.length };
    }

    case 'rti_get_asset': {
      const id = String(args.id || '');
      const take = db.getTake(id);
      const assetName = take?.image || id;
      const localPath = resolveAssetPath(assetName);
      return {
        asset_id: assetName,
        take_id: take?.id || null,
        url: `${baseUrl}/assets/${encodeURIComponent(assetName)}`,
        local_path: localPath,
        exists_on_disk: Boolean(localPath),
        player_widget_url: take
          ? `${baseUrl}/widgets/take-player?take_id=${encodeURIComponent(take.id)}`
          : `${baseUrl}/widgets/sequence-stitcher`
      };
    }

    case 'rti_stitch_takes': {
      const clipsInput = Array.isArray(args.clips) ? (args.clips as Array<Record<string, unknown>>) : [];
      const takeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : [];

      const stitchClips: ClipTrimOptions[] = [];
      const resolvedLabels: string[] = [];

      if (clipsInput.length > 0) {
        for (const c of clipsInput) {
          const item = String(c.take_id || c.asset_id || '');
          const take = db.getTake(item);
          const assetName = take?.image || item;
          const resolved = resolveAssetPath(assetName);
          if (!resolved) {
            throw new Error(`Media file not found for clip '${item}' (asset '${assetName}')`);
          }
          stitchClips.push({
            file: resolved,
            trimStartSec: typeof c.trim_start === 'number' ? c.trim_start : undefined,
            trimEndSec: typeof c.trim_end === 'number' ? c.trim_end : undefined
          });
          resolvedLabels.push(take ? take.label : assetName);
        }
      } else if (takeIds.length > 0) {
        for (const item of takeIds) {
          const take = db.getTake(item);
          const assetName = take?.image || item;
          const resolved = resolveAssetPath(assetName);
          if (!resolved) {
            throw new Error(`Media file not found for take/asset '${item}' (asset '${assetName}')`);
          }
          stitchClips.push({ file: resolved });
          resolvedLabels.push(take ? take.label : assetName);
        }
      } else {
        throw new Error('Either take_ids or clips array must contain at least one take ID or asset.');
      }

      const label = typeof args.label === 'string' && args.label.trim() ? args.label.trim() : 'Stitched Master Cut';
      const transition = args.transition === 'crossfade' ? 'crossfade' : 'cut';
      const crossfadeDurationSec =
        typeof args.crossfade_duration_sec === 'number' ? args.crossfade_duration_sec : 0.25;

      const { assetId, outputPath } = await stitchVideoFiles({
        clips: stitchClips,
        transition,
        crossfadeDurationSec
      });

      const stitchedTake = db.createCompletedTake({
        tenant_id: tenantId,
        label,
        prompt: `Stitched sequence (${resolvedLabels.join(' -> ')})`,
        action: 'Stitch',
        image: assetId
      });

      return {
        take: stitchedTake,
        asset_id: assetId,
        asset_url: `${baseUrl}/assets/${encodeURIComponent(assetId)}`,
        local_path: outputPath,
        player_widget_url: `${baseUrl}/widgets/take-player?take_id=${encodeURIComponent(stitchedTake.id)}`,
        sequence_stitcher_url: `${baseUrl}/widgets/sequence-stitcher`
      };
    }

    case 'rti_cancel_job': {
      const id = String(args.id || '');
      return db.cancelJobOrTake(id);
    }

    case 'rti_render_widget': {
      const widget = String(args.widget || 'sequence-stitcher');
      if (widget === 'take-config') {
        const html = renderTakeConfigWidget({
          baseUrl,
          defaultPrompt: typeof args.default_prompt === 'string' ? args.default_prompt : '',
          firstFramePath: typeof args.first_frame_path === 'string' ? args.first_frame_path : ''
        });
        return {
          widget: 'take-config',
          widget_url: `${baseUrl}/widgets/take-config`,
          html
        };
      }
      if (widget === 'take-player') {
        const takeId = typeof args.take_id === 'string' ? args.take_id : '';
        const take = takeId ? db.getTake(takeId) : db.listTakes()[0] ?? null;
        const html = renderTakePlayerWidget({ baseUrl, take });
        return {
          widget: 'take-player',
          widget_url: `${baseUrl}/widgets/take-player${take ? `?take_id=${encodeURIComponent(take.id)}` : ''}`,
          html
        };
      }
      const takes = db.listTakes();
      const selectedTakeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : undefined;
      const html = renderSequenceStitcherWidget({ baseUrl, takes, selectedTakeIds });
      return {
        widget: 'sequence-stitcher',
        widget_url: `${baseUrl}/widgets/sequence-stitcher`,
        html
      };
    }

    default:
      throw new Error(`Unknown MCP tool: ${toolName}`);
  }
}

export async function handleMcpJsonRpc(
  db: RtiDatabase,
  baseUrl: string,
  rpcRequest: Record<string, unknown>
): Promise<Record<string, unknown>> {
  const id = rpcRequest.id ?? null;
  const method = String(rpcRequest.method || '');
  const params = (rpcRequest.params as Record<string, unknown>) || {};

  try {
    if (method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: {
            tools: { listChanged: false },
            resources: { listChanged: false, subscribe: false }
          },
          serverInfo: {
            name: 'rti-mcp-server',
            version: '1.0.0'
          }
        }
      };
    }

    if (method === 'notifications/initialized' || method === 'ping') {
      return {
        jsonrpc: '2.0',
        id,
        result: {}
      };
    }

    if (method === 'tools/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          tools: MCP_TOOLS
        }
      };
    }

    if (method === 'tools/call') {
      const toolName = String(params.name || '');
      const toolArgs = (params.arguments as Record<string, unknown>) || {};
      const output = await executeMcpTool(db, baseUrl, toolName, toolArgs);
      return {
        jsonrpc: '2.0',
        id,
        result: {
          content: [
            {
              type: 'text',
              text: JSON.stringify(output, null, 2)
            }
          ],
          structuredContent: output,
          isError: false
        }
      };
    }

    // -------------------------------------------------------------------------
    // MCP Resources Support
    // -------------------------------------------------------------------------
    if (method === 'resources/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          resources: MCP_RESOURCES
        }
      };
    }

    if (method === 'resources/read') {
      const uri = String(params.uri || '').trim();
      if (!uri) {
        throw new Error('params.uri is required for resources/read');
      }

      if (uri === 'rti://runners') {
        const runners = db.listRunners();
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: 'application/json',
                text: JSON.stringify(runners, null, 2)
              }
            ]
          }
        };
      }

      if (uri === 'rti://takes') {
        const takes = db.listTakes();
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: 'application/json',
                text: JSON.stringify(takes, null, 2)
              }
            ]
          }
        };
      }

      if (uri === 'rti://catalog') {
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: 'application/json',
                text: JSON.stringify(
                  {
                    policy: 'ONLY .safetensors model weights are permitted.',
                    models: SAFETENSORS_MODEL_CATALOG
                  },
                  null,
                  2
                )
              }
            ]
          }
        };
      }

      if (uri.startsWith('rti://takes/')) {
        const takeId = uri.slice('rti://takes/'.length);
        const take = db.getTake(takeId);
        if (!take) {
          throw new Error(`Take not found: ${takeId}`);
        }
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [
              {
                uri,
                mimeType: 'application/json',
                text: JSON.stringify(take, null, 2)
              }
            ]
          }
        };
      }

      throw new Error(`Unknown resource URI: ${uri}`);
    }

    return {
      jsonrpc: '2.0',
      id,
      error: {
        code: -32601,
        message: `Method not found: ${method}`
      }
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      jsonrpc: '2.0',
      id,
      result: {
        content: [
          {
            type: 'text',
            text: JSON.stringify({ error: message }, null, 2)
          }
        ],
        isError: true
      }
    };
  }
}
