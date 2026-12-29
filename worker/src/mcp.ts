import {
  buildWebRtcUploadPlan,
  CORE_MCP_TOOLS,
  createMcpJsonRpcHandler,
  resolveDefaultModelId,
  selectRunnerForJob
} from '@rti/core';
import {
  MCP_PROTOCOL_VERSION,
  MCP_TOOLS,
  SAFETENSORS_MODEL_CATALOG,
  validateSafetensorsModelId,
  validateSafetensorsPolicy,
  validateToolArgs
} from '@rti/protocol';
import type { AuthContext, Env, RtiStore, WorkerAuthContext } from './types.ts';

export { MCP_PROTOCOL_VERSION, MCP_TOOLS };
export const WORKER_MCP_TOOLS = CORE_MCP_TOOLS;

const TOOL_SCHEMA_MAP = new Map(MCP_TOOLS.map((t) => [t.name, t]));
const CORE_TOOL_NAMES = new Set(CORE_MCP_TOOLS.map((t) => t.name));

const REQUIRED_SCOPE_BY_METHOD = new Map<string, string>([
  ['tools/list', 'mcp:tools'],
  ['tools/call', 'mcp:tools'],
  ['resources/list', 'mcp:resources'],
  ['resources/read', 'mcp:resources']
]);

export function getRequiredScopeForMcpMethod(method: string): string | null {
  return REQUIRED_SCOPE_BY_METHOD.get(method) ?? null;
}

export interface RunnerRpcResult {
  runner_id: string;
  ok: boolean;
  result?: unknown;
  error?: string;
}

export interface RunnerRpcBridge {
  callRunner(
    tenantId: string,
    runnerId: string | null,
    method: string,
    params: Record<string, unknown>,
    timeoutMs?: number
  ): Promise<{ runner_id: string; result: unknown }>;
  fanoutRunners(
    tenantId: string,
    method: string,
    params: Record<string, unknown>,
    timeoutMs?: number
  ): Promise<RunnerRpcResult[]>;
  listConnectedRunnerIds(tenantId: string): Promise<string[]>;
}

export function createHubRpcBridge(env: Env): RunnerRpcBridge {
  const getStub = (tenantId: string): DurableObjectStub | null => {
    if (!env.RUNNER_HUB) return null;
    const id = env.RUNNER_HUB.idFromName(tenantId);
    return env.RUNNER_HUB.get(id);
  };

  return {
    async callRunner(tenantId, runnerId, method, params, timeoutMs = 15_000) {
      const stub = getStub(tenantId);
      if (!stub) {
        throw new Error('No online GPU runner connected via WebSocket (RUNNER_HUB is not bound).');
      }
      const res = await stub.fetch('https://hub.internal/rpc', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          runner_id: runnerId,
          method,
          params,
          timeout_ms: timeoutMs,
          fanout: false
        })
      });
      const json = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        runner_id?: string;
        result?: unknown;
        error?: string;
      };
      if (!res.ok || !json.ok) {
        throw new Error(json.error || `Runner RPC failed with status ${res.status}`);
      }
      return {
        runner_id: json.runner_id || runnerId || 'unknown',
        result: json.result
      };
    },

    async fanoutRunners(tenantId, method, params, timeoutMs = 10_000) {
      const stub = getStub(tenantId);
      if (!stub) return [];
      const res = await stub.fetch('https://hub.internal/rpc', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          method,
          params,
          timeout_ms: timeoutMs,
          fanout: true
        })
      });
      if (!res.ok) return [];
      const json = (await res.json().catch(() => ({}))) as { results?: RunnerRpcResult[] };
      return Array.isArray(json.results) ? json.results : [];
    },

    async listConnectedRunnerIds(tenantId) {
      const stub = getStub(tenantId);
      if (!stub) return [];
      try {
        const res = await stub.fetch('https://hub.internal/connected', { method: 'GET' });
        if (!res.ok) return [];
        const json = (await res.json().catch(() => ({}))) as { connected_runner_ids?: string[] };
        return Array.isArray(json.connected_runner_ids) ? json.connected_runner_ids : [];
      } catch {
        return [];
      }
    }
  };
}

function nowSec(): number {
  return Math.floor(Date.now() / 1000);
}

function validateLoras(rawLoras: unknown): void {
  if (!Array.isArray(rawLoras)) return;
  for (const entry of rawLoras) {
    if (!entry || typeof entry !== 'object') {
      throw new Error('Each entry in loras must be an object with a .safetensors name');
    }
    const lora = entry as Record<string, unknown>;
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

async function resolveTakeImageAcrossRunners(
  rpc: RunnerRpcBridge,
  tenantId: string,
  takeId: string
): Promise<string | null> {
  const results = await rpc.fanoutRunners(tenantId, 'get_take', { id: takeId });
  for (const r of results) {
    if (!r.ok || !r.result || typeof r.result !== 'object') continue;
    const take = (r.result as { take?: Record<string, unknown> }).take;
    if (take && typeof take.image === 'string' && take.image.trim()) {
      return take.image.trim();
    }
  }
  return null;
}

export async function listTakesFromRunners(
  rpc: RunnerRpcBridge,
  tenantId: string,
  limit = 50
): Promise<Array<Record<string, unknown>>> {
  const bounded = Math.min(Math.max(Number(limit) || 50, 1), 200);
  const results = await rpc.fanoutRunners(tenantId, 'list_takes', { limit: bounded });
  const merged: Array<Record<string, unknown>> = [];
  for (const r of results) {
    if (!r.ok || !r.result || typeof r.result !== 'object') continue;
    const takes = (r.result as { takes?: unknown }).takes;
    if (Array.isArray(takes)) {
      for (const t of takes) {
        if (t && typeof t === 'object') {
          merged.push({ ...(t as Record<string, unknown>), runner_id: r.runner_id });
        }
      }
    }
  }
  merged.sort((a, b) => Number(b.created_at || 0) - Number(a.created_at || 0));
  return merged.slice(0, bounded);
}

export async function getTakeFromRunners(
  rpc: RunnerRpcBridge,
  tenantId: string,
  id: string
): Promise<{ runner_id: string; take: Record<string, unknown> } | null> {
  const results = await rpc.fanoutRunners(tenantId, 'get_take', { id });
  for (const r of results) {
    if (!r.ok || !r.result || typeof r.result !== 'object') continue;
    const take = (r.result as { take?: unknown }).take;
    if (take && typeof take === 'object') {
      return { runner_id: r.runner_id, take: take as Record<string, unknown> };
    }
  }
  return null;
}

export async function executeMcpTool(
  store: RtiStore,
  rpc: RunnerRpcBridge,
  auth: AuthContext,
  baseUrl: string,
  name: string,
  args: Record<string, unknown>
): Promise<unknown> {
  if (!CORE_TOOL_NAMES.has(name)) {
    const known = TOOL_SCHEMA_MAP.has(name);
    throw new Error(
      known
        ? `Tool '${name}' requires local FFmpeg/HTML control-plane execution and is unavailable on stateless Workers.`
        : `Unknown MCP tool: ${name}`
    );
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
      const [runners, connectedIds] = await Promise.all([
        store.listRunners(auth.tenantId),
        rpc.listConnectedRunnerIds(auth.tenantId)
      ]);
      const connectedSet = new Set(connectedIds);
      const annotated = runners.map((r) => ({
        ...r,
        ws_connected: connectedSet.has(r.id)
      }));
      return { runners: annotated, count: annotated.length };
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
      const takeId = crypto.randomUUID();
      const jobId = crypto.randomUUID();
      const modelId = resolveDefaultModelId(name, args.model_id, args);

      validateSafetensorsModelId(modelId);
      validateSafetensorsPolicy({ ...args, model_id: modelId });
      validateLoras(args.loras);

      let sourceAssetId = typeof args.source_asset_id === 'string' ? args.source_asset_id.trim() : '';
      const sourceTakeId = typeof args.source_take_id === 'string' ? args.source_take_id.trim() : '';
      if (!sourceAssetId && sourceTakeId) {
        sourceAssetId = (await resolveTakeImageAcrossRunners(rpc, auth.tenantId, sourceTakeId)) || '';
      }

      if (name === 'rti_face_fix' && args.enabled === false) {
        return {
          skipped: true,
          reason: 'face_fix_disabled',
          source_take_id: args.source_take_id ?? null,
          source_asset_id: sourceAssetId || null
        };
      }

      if (
        (name === 'rti_edit_image' || name === 'rti_upscale_take' || name === 'rti_face_fix') &&
        !sourceAssetId &&
        !sourceTakeId &&
        !Array.isArray(args.reference_image_paths)
      ) {
        throw new Error(`${name} requires source_take_id or source_asset_id`);
      }

      const prompt = String(
        args.prompt ||
          (name === 'rti_upscale_take'
            ? 'SeedVR2 upscale'
            : name === 'rti_face_fix'
              ? 'H3 Face Fix portrait refinement'
              : '')
      ).trim();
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
        ...(name === 'rti_face_fix' ? { action: 'face_fix' } : {}),
        ...(sourceAssetId ? { source_asset_id: sourceAssetId } : {}),
        ...(sourceTakeId && !sourceAssetId ? { source_take_id: sourceTakeId } : {})
      };

      if (name === 'rti_generate_take') {
        if (typeof args.width === 'number' && Number.isFinite(args.width)) {
          payload.width = Math.min(2048, Math.max(256, Math.round(args.width / 32) * 32));
        }
        if (typeof args.height === 'number' && Number.isFinite(args.height)) {
          payload.height = Math.min(2048, Math.max(256, Math.round(args.height / 32) * 32));
        }
      }

      const requestedLoras = Array.isArray(args.loras)
        ? (args.loras as Array<Record<string, unknown>>)
            .filter((l) => l && typeof l.name === 'string')
            .map((l) => ({ name: String(l.name) }))
        : undefined;
      const explicitRunnerId =
        typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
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
        stage: 'Dispatched to runner via RPC',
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

      const rpcRes = await rpc.callRunner(auth.tenantId, routing.runnerId, 'enqueue_job', { take, job });
      const body = rpcRes.result && typeof rpcRes.result === 'object' ? (rpcRes.result as Record<string, unknown>) : {};
      return {
        mode: 'runner_rpc',
        runner_id: rpcRes.runner_id,
        take,
        job,
        ...body,
        status_url: `${baseUrl}/takes/${takeId}`
      };
    }
    case 'rti_prepare_webrtc_upload': {
      const runners = await store.listRunners(auth.tenantId);
      return buildWebRtcUploadPlan(runners, baseUrl, args);
    }
    case 'rti_inspect_take': {
      const now = nowSec();
      const takeId = crypto.randomUUID();
      const jobId = crypto.randomUUID();
      let sourceAssetId = typeof args.asset_id === 'string' && args.asset_id.trim() ? args.asset_id.trim() : '';
      const sourceTakeId = typeof args.take_id === 'string' && args.take_id.trim() ? args.take_id.trim() : '';
      if (!sourceAssetId && sourceTakeId) {
        sourceAssetId = (await resolveTakeImageAcrossRunners(rpc, auth.tenantId, sourceTakeId)) || '';
      }
      if (!sourceAssetId && !sourceTakeId) {
        throw new Error('Either take_id or asset_id is required for rti_inspect_take');
      }
      const runners = await store.listRunners(auth.tenantId);
      const explicitRunnerId =
        typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
      const routing = selectRunnerForJob(runners, { jobType: 'inspect_take', explicitRunnerId });
      const payload: Record<string, unknown> = {
        take_id: takeId,
        source_take_id: sourceTakeId || null,
        ...(sourceAssetId ? { asset_id: sourceAssetId } : {}),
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
        label: `Inspect QA (${sourceAssetId || sourceTakeId})`,
        prompt: `QA inspection for ${sourceAssetId || sourceTakeId}`,
        model_id: 'ffmpeg-qa.safetensors',
        status: 'queued',
        stage: 'Dispatched to runner for QA inspection',
        progress: 0,
        image: null,
        error_message: null,
        elapsed_seconds: null,
        metadata: { tool: name, source_asset_id: sourceAssetId || null, routed_runner_id: routing.runnerId },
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
      const rpcRes = await rpc.callRunner(auth.tenantId, routing.runnerId, 'enqueue_job', { take, job });
      const body = rpcRes.result && typeof rpcRes.result === 'object' ? (rpcRes.result as Record<string, unknown>) : {};
      return {
        mode: 'runner_rpc',
        runner_id: rpcRes.runner_id,
        take,
        job,
        ...body,
        status_url: `${baseUrl}/takes/${takeId}`,
        note: 'QA artifacts (contact sheet PNG & MP3 audio preview) stay on your GPU runner enclave and stream P2P via WebRTC.'
      };
    }
    case 'rti_stitch_takes': {
      const now = nowSec();
      const takeId = crypto.randomUUID();
      const jobId = crypto.randomUUID();
      const rawClips = Array.isArray(args.clips) ? (args.clips as Array<Record<string, unknown>>) : [];
      const rawTakeIds = Array.isArray(args.take_ids) ? (args.take_ids as unknown[]).map(String) : [];
      if (rawClips.length === 0 && rawTakeIds.length === 0) {
        throw new Error('Either take_ids or clips array must contain at least one take ID or asset.');
      }

      const resolvedClips: Array<Record<string, unknown>> = [];
      if (rawClips.length > 0) {
        for (const c of rawClips) {
          if (c.type === 'title_card') {
            resolvedClips.push({ ...c, type: 'title_card' });
            continue;
          }
          let assetId = typeof c.asset_id === 'string' && c.asset_id.trim() ? c.asset_id.trim() : '';
          const refTake = typeof c.take_id === 'string' && c.take_id.trim() ? c.take_id.trim() : '';
          if (!assetId && refTake) {
            assetId = (await resolveTakeImageAcrossRunners(rpc, auth.tenantId, refTake)) || refTake;
          }
          if (!assetId) throw new Error('Each clip must specify take_id or asset_id (or type="title_card")');
          resolvedClips.push({ ...c, asset_id: assetId });
        }
      } else {
        for (const id of rawTakeIds) {
          const resolved = await resolveTakeImageAcrossRunners(rpc, auth.tenantId, id);
          resolvedClips.push({ asset_id: resolved || id });
        }
      }

      let scoreAssetId: string | undefined;
      if (typeof args.score_audio_asset_id === 'string' && args.score_audio_asset_id.trim()) {
        const ref = args.score_audio_asset_id.trim();
        const resolved = await resolveTakeImageAcrossRunners(rpc, auth.tenantId, ref);
        scoreAssetId = resolved || ref;
      }

      const runners = await store.listRunners(auth.tenantId);
      const explicitRunnerId =
        typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
      const routing = selectRunnerForJob(runners, { jobType: 'stitch_takes', explicitRunnerId });
      const label = typeof args.label === 'string' && args.label.trim() ? args.label.trim() : 'Stitched Master Cut';
      const payload: Record<string, unknown> = {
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
        stage: 'Dispatched to runner for FFmpeg stitch',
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
      const rpcRes = await rpc.callRunner(auth.tenantId, routing.runnerId, 'enqueue_job', { take, job });
      const body = rpcRes.result && typeof rpcRes.result === 'object' ? (rpcRes.result as Record<string, unknown>) : {};
      return {
        mode: 'runner_rpc',
        runner_id: rpcRes.runner_id,
        take,
        job,
        ...body,
        status_url: `${baseUrl}/takes/${takeId}`,
        note: 'Stitching runs locally via FFmpeg on your GPU runner (zero media bytes or metadata stored in D1).'
      };
    }
    case 'rti_get_job_status': {
      const id = String(args.id || '').trim();
      const found = await getTakeFromRunners(rpc, auth.tenantId, id);
      if (!found) {
        throw new Error(`Job or Take not found on any connected runner for ID: ${id}`);
      }
      const image = typeof found.take.image === 'string' && found.take.image ? found.take.image : null;
      return {
        take: found.take,
        runner_id: found.runner_id,
        asset_url: image ? `${baseUrl}/assets/${encodeURIComponent(image)}` : null
      };
    }
    case 'rti_list_takes': {
      const limit = typeof args.limit === 'number' ? args.limit : 50;
      const takes = await listTakesFromRunners(rpc, auth.tenantId, limit);
      return {
        takes: takes.map((t) => ({
          ...t,
          asset_url: typeof t.image === 'string' && t.image ? `${baseUrl}/assets/${encodeURIComponent(t.image)}` : null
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
      const results = await rpc.fanoutRunners(auth.tenantId, 'cancel_job', { id });
      const cancelled = results.some(
        (r) => r.ok && Boolean((r.result as { cancelled?: boolean } | undefined)?.cancelled)
      );
      return { id, cancelled };
    }
    case 'rti_upsert_profile': {
      const now = nowSec();
      const id = typeof args.id === 'string' && args.id.trim() ? args.id.trim() : crypto.randomUUID();
      const explicitRunnerId =
        typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
      const profile = {
        id,
        tenant_id: auth.tenantId,
        name: String(args.name || id).trim(),
        data: { ...args, id },
        created_at: now,
        updated_at: now
      };
      const rpcRes = await rpc.callRunner(auth.tenantId, explicitRunnerId, 'upsert_profile', { profile });
      const body = rpcRes.result && typeof rpcRes.result === 'object' ? (rpcRes.result as Record<string, unknown>) : {};
      return { profile, runner_id: rpcRes.runner_id, ...body };
    }
    case 'rti_get_profile': {
      const id = String(args.id || '').trim();
      const results = await rpc.fanoutRunners(auth.tenantId, 'get_profile', { id });
      for (const r of results) {
        if (!r.ok || !r.result || typeof r.result !== 'object') continue;
        const profile = (r.result as { profile?: unknown }).profile;
        if (profile && typeof profile === 'object') {
          return { profile, runner_id: r.runner_id };
        }
      }
      throw new Error(`Profile '${id}' not found on any connected runner`);
    }
    case 'rti_list_profiles': {
      const results = await rpc.fanoutRunners(auth.tenantId, 'list_profiles', {});
      const byId = new Map<string, Record<string, unknown>>();
      for (const r of results) {
        if (!r.ok || !r.result || typeof r.result !== 'object') continue;
        const list = (r.result as { profiles?: unknown }).profiles;
        if (!Array.isArray(list)) continue;
        for (const p of list) {
          if (!p || typeof p !== 'object') continue;
          const rec = p as Record<string, unknown>;
          const pid = String(rec.id || '');
          if (!pid) continue;
          const prev = byId.get(pid);
          if (!prev || Number(rec.updated_at || 0) >= Number(prev.updated_at || 0)) {
            byId.set(pid, rec);
          }
        }
      }
      const profiles = [...byId.values()].sort((a, b) => Number(b.updated_at || 0) - Number(a.updated_at || 0));
      return { profiles, count: profiles.length };
    }
    default:
      throw new Error(`Unknown MCP tool: ${name}`);
  }
}

const dispatchMcpJsonRpc = createMcpJsonRpcHandler<{
  store: RtiStore;
  rpc: RunnerRpcBridge;
  auth: WorkerAuthContext;
  baseUrl: string;
}>({
  serverName: 'rti-mcp-worker',
  serverVersion: '1.0.0',
  tools: WORKER_MCP_TOOLS,
  resources: [
    { uri: 'rti://runners', name: 'Connected GPU Runners', description: 'List of connected GPU runners for this tenant.', mimeType: 'application/json' },
    { uri: 'rti://catalog', name: 'SafeTensors Model Catalog', description: 'Catalog of approved .safetensors models.', mimeType: 'application/json' },
    { uri: 'rti://takes', name: 'Recent Takes', description: 'Recent generation takes relayed live from connected GPU runners.', mimeType: 'application/json' }
  ],
  executeTool: (ctx, name, args) => executeMcpTool(ctx.store, ctx.rpc, ctx.auth, ctx.baseUrl, name, args),
  readResource: async (ctx, uri) => {
    let data: unknown;
    if (uri === 'rti://runners') {
      const [runners, connectedIds] = await Promise.all([
        ctx.store.listRunners(ctx.auth.tenantId),
        ctx.rpc.listConnectedRunnerIds(ctx.auth.tenantId)
      ]);
      const connectedSet = new Set(connectedIds);
      data = runners.map((r) => ({ ...r, ws_connected: connectedSet.has(r.id) }));
    } else if (uri === 'rti://catalog') {
      data = SAFETENSORS_MODEL_CATALOG;
    } else if (uri === 'rti://takes') {
      data = await listTakesFromRunners(ctx.rpc, ctx.auth.tenantId, 50);
    } else {
      throw new Error(`Unknown resource URI: ${uri}`);
    }
    return {
      uri,
      mimeType: 'application/json',
      text: JSON.stringify(data, null, 2)
    };
  }
});

export async function handleMcpJsonRpc(
  store: RtiStore,
  rpc: RunnerRpcBridge,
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
  return dispatchMcpJsonRpc({ store, rpc, auth, baseUrl }, body);
}
