export interface RoutableRunner {
  id: string;
  name: string;
  status: string;
  capabilities: Record<string, unknown>;
  inventory: ReadonlyArray<object>;
}

export interface LoraRequirement {
  name: string;
  strength?: number;
  start_step?: number;
  end_step?: number;
}

export interface JobRoutingRequirements {
  modelId?: string;
  loras?: LoraRequirement[];
  jobType?: string;
  explicitRunnerId?: string | null;
}

export interface RunnerRoutingResult {
  runnerId: string | null;
  routed: boolean;
  reason?: string;
  missingLoras?: string[];
}

export function canonicalModelFamily(rawModelId: string): string {
  const m = rawModelId.trim().toLowerCase();
  if (
    m === 'minimax-h3' ||
    m.startsWith('minimax-h3-fl2va') ||
    m.startsWith('minimax-h3-ref2va') ||
    m.startsWith('minimax-h3-pi') ||
    m.startsWith('pi-h3') ||
    m.startsWith('minimax_h3_')
  ) {
    return 'minimax-h3';
  }
  if (m.includes('fastvideo')) return 'minimax-h3-fastvideo';
  if (m.startsWith('ace-music') || m.includes('acemusic')) return 'ace-music-v1-flash';
  if (m.startsWith('ace-step') || m.includes('acestep')) return 'ace-step-1.5';
  if (m.startsWith('seedvr2') || m.includes('seedvr2')) return 'seedvr2';
  if (m.startsWith('sensenova') || m.includes('sensenova')) return 'sensenova-u1.6-8b-mot';
  if (m.includes('ming') || m.includes('tts')) return 'ming-3.0-tts-0.5b';
  if (m.startsWith('wan-2.1')) return 'wan-2.1';
  if (m.startsWith('ltx-video')) return 'ltx-video';
  return m;
}

function extractRunnerModelFamilies(runner: RoutableRunner): Set<string> {
  const families = new Set<string>();
  const inv = Array.isArray(runner.inventory) ? runner.inventory : [];
  for (const rawItem of inv) {
    if (!rawItem || typeof rawItem !== 'object') continue;
    const item = rawItem as Record<string, unknown>;
    const rawId = item.model_id ?? item.id ?? item.name;
    if (typeof rawId === 'string' && rawId.trim()) {
      families.add(rawId.trim().toLowerCase());
      families.add(canonicalModelFamily(rawId));
    }
    const files = item.safetensor_files ?? item.files;
    if (Array.isArray(files)) {
      for (const f of files) {
        if (typeof f === 'string' && f.trim()) {
          families.add(f.trim().toLowerCase());
        }
      }
    }
  }
  const capModels = runner.capabilities?.models;
  if (Array.isArray(capModels)) {
    for (const m of capModels) {
      if (typeof m === 'string' && m.trim()) {
        families.add(m.trim().toLowerCase());
        families.add(canonicalModelFamily(m));
      }
    }
  }
  return families;
}

function extractRunnerAvailableLoras(runner: RoutableRunner): Set<string> | null {
  const cap = runner.capabilities;
  if (!cap || typeof cap !== 'object') return null;
  if (!Array.isArray(cap.available_loras)) return null;
  const set = new Set<string>();
  for (const entry of cap.available_loras) {
    if (typeof entry === 'string' && entry.trim()) {
      set.add(entry.trim().toLowerCase());
    } else if (entry && typeof entry === 'object') {
      const name = (entry as Record<string, unknown>).name ?? (entry as Record<string, unknown>).filename;
      if (typeof name === 'string' && name.trim()) {
        set.add(name.trim().toLowerCase());
      }
    }
  }
  return set;
}

export function runnerSupportsJob(
  runner: RoutableRunner,
  req: { modelId?: string; loras?: LoraRequirement[]; jobType?: string }
): { ok: boolean; missingModel?: string; missingLoras?: string[] } {
  const jobType = req.jobType || 'generate_take';
  if (jobType === 'stitch_takes' || jobType === 'inspect_take') {
    if (runner.capabilities?.ffmpeg === false) {
      return { ok: false, missingModel: 'ffmpeg' };
    }
    return { ok: true };
  }

  const families = extractRunnerModelFamilies(runner);
  if (req.modelId && families.size > 0) {
    const raw = req.modelId.trim().toLowerCase();
    const fam = canonicalModelFamily(raw);
    if (!families.has(raw) && !families.has(fam)) {
      return { ok: false, missingModel: fam };
    }
  }

  const requestedLoras = Array.isArray(req.loras) ? req.loras : [];
  if (requestedLoras.length > 0) {
    const availLoras = extractRunnerAvailableLoras(runner);
    if (availLoras !== null) {
      const missing: string[] = [];
      for (const lora of requestedLoras) {
        const lower = lora.name.trim().toLowerCase();
        if (lower && !availLoras.has(lower)) {
          missing.push(lora.name.trim());
        }
      }
      if (missing.length > 0) {
        return { ok: false, missingLoras: missing };
      }
    }
  }

  return { ok: true };
}

function runnerScore(runner: RoutableRunner): number {
  const cap = runner.capabilities || {};
  const vramGb = Number(cap.vram_gb ?? cap.vramGb ?? cap.gpu_memory_gb ?? 0);
  const vramMb = Number(cap.vram_mb ?? cap.vramMb ?? 0);
  const totalGb = Number.isFinite(vramGb) && vramGb > 0 ? vramGb : Number.isFinite(vramMb) ? vramMb / 1024 : 0;
  const invBonus = Array.isArray(runner.inventory) && runner.inventory.length > 0 ? 1 : 0;
  return totalGb * 10 + invBonus;
}

let rrCursor = 0;

/**
 * Capability- & LoRA-aware runner selector.
 * - Preserves explicit `runner_id` when supplied.
 * - Filters online runners by installed `.safetensors` model family and `available_loras`.
 * - Spreads eligible equal-tier runners round-robin so multi-GPU clusters parallelize automatically.
 */
export function selectRunnerForJob(
  runners: ReadonlyArray<RoutableRunner>,
  req: JobRoutingRequirements
): RunnerRoutingResult {
  const explicit = typeof req.explicitRunnerId === 'string' && req.explicitRunnerId.trim()
    ? req.explicitRunnerId.trim()
    : null;
  if (explicit) {
    const match = runners.find((r) => r.id === explicit);
    if (match && match.status === 'online') {
      const check = runnerSupportsJob(match, req);
      if (!check.ok && check.missingLoras && check.missingLoras.length > 0) {
        return {
          runnerId: explicit,
          routed: false,
          missingLoras: check.missingLoras,
          reason: `LORA_NOT_INSTALLED: Runner '${match.name}' (${explicit}) is missing required .safetensors LoRA(s): ${check.missingLoras.join(', ')}. Install them from the RTI Runner UI (LoRAs / Action & Anime Pack).`
        };
      }
    }
    return { runnerId: explicit, routed: true };
  }

  const online = runners.filter((r) => String(r.status || '').toLowerCase() === 'online');
  if (online.length === 0) {
    return { runnerId: null, routed: false };
  }

  const eligible: RoutableRunner[] = [];
  const allMissingLoras = new Set<string>();
  let anyModelCapable = false;

  for (const runner of online) {
    const check = runnerSupportsJob(runner, req);
    if (check.ok) {
      eligible.push(runner);
      anyModelCapable = true;
    } else if (!check.missingModel && check.missingLoras && check.missingLoras.length > 0) {
      anyModelCapable = true;
      for (const m of check.missingLoras) allMissingLoras.add(m);
    }
  }

  if (eligible.length === 0) {
    if (anyModelCapable && allMissingLoras.size > 0) {
      const missingList = Array.from(allMissingLoras);
      return {
        runnerId: null,
        routed: false,
        missingLoras: missingList,
        reason: `LORA_NOT_INSTALLED: No online runner has required .safetensors LoRA(s): ${missingList.join(', ')}. Prompt the user to install them via RTI Runner UI (LoRAs / Action & Anime Pack).`
      };
    }
    return { runnerId: null, routed: false };
  }

  eligible.sort((a, b) => runnerScore(b) - runnerScore(a));
  const topScore = runnerScore(eligible[0]);
  const topTier = eligible.filter((r) => Math.abs(runnerScore(r) - topScore) < 1e-6);
  const chosen = topTier[rrCursor % topTier.length];
  rrCursor = (rrCursor + 1) >>> 0;

  return { runnerId: chosen.id, routed: true };
}

export function isJobCompatibleWithRunner(
  runner: RoutableRunner,
  job: { job_type: string; payload: Record<string, unknown> }
): boolean {
  const modelId = typeof job.payload?.model_id === 'string' ? job.payload.model_id : undefined;
  const rawLoras = Array.isArray(job.payload?.loras)
    ? (job.payload.loras as Array<Record<string, unknown>>)
        .filter((l) => l && typeof l.name === 'string')
        .map((l) => ({ name: String(l.name) }))
    : undefined;
  return runnerSupportsJob(runner, {
    modelId,
    loras: rawLoras,
    jobType: job.job_type
  }).ok;
}

export function sanitizeUploadAssetId(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 128) {
    throw new Error('asset_id must be 1-128 characters');
  }
  if (trimmed.includes('/') || trimmed.includes('\\') || trimmed.includes('..') || trimmed.startsWith('.')) {
    throw new Error('asset_id must be a safe filename without path separators or leading dots');
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(trimmed)) {
    throw new Error('asset_id may only contain alphanumeric characters, dots, underscores, and hyphens');
  }
  return trimmed;
}

export function buildWebRtcUploadPlan(
  runners: ReadonlyArray<RoutableRunner>,
  baseUrl: string,
  args: Record<string, unknown>
): Record<string, unknown> {
  const assetId = sanitizeUploadAssetId(String(args.asset_id || ''));
  const normalizeAudio32k = Boolean(args.normalize_audio_32k);
  const contentType = typeof args.content_type === 'string' && args.content_type.trim()
    ? args.content_type.trim()
    : undefined;

  const online = runners.filter((r) => String(r.status || '').toLowerCase() === 'online');
  const requestedIds = new Set<string>();
  if (typeof args.runner_id === 'string' && args.runner_id.trim()) {
    requestedIds.add(args.runner_id.trim());
  }
  if (Array.isArray(args.runner_ids)) {
    for (const id of args.runner_ids) {
      if (typeof id === 'string' && id.trim()) requestedIds.add(id.trim());
    }
  }

  let targets: ReadonlyArray<RoutableRunner>;
  if (requestedIds.size > 0) {
    targets = runners.filter((r) => requestedIds.has(r.id));
    if (targets.length === 0) {
      throw new Error(`No matching runner(s) found for ID(s): ${Array.from(requestedIds).join(', ')}`);
    }
  } else if (args.all_runners === true) {
    targets = online.length > 0 ? online : runners;
  } else {
    targets = online.length > 0 ? [online[0]] : runners.slice(0, 1);
  }

  if (targets.length === 0) {
    throw new Error('No online GPU runners available for WebRTC P2P asset upload.');
  }

  const wsBase = baseUrl.replace(/^https:\/\//i, 'wss://').replace(/^http:\/\//i, 'ws://').replace(/\/+$/, '');
  const normFlag = normalizeAudio32k ? ' --normalize-audio-32k' : '';
  const targetFlags =
    args.all_runners === true
      ? '--all-runners'
      : targets.map((t) => `--runner-id ${t.id}`).join(' ');

  return {
    transport: 'webrtc_datachannel_p2p',
    zero_server_data_transfer: true,
    asset_id: assetId,
    content_type: contentType ?? null,
    normalize_audio_32k: normalizeAudio32k,
    stun_servers: ['stun:stun.cloudflare.com:3478'],
    signaling_url: `${wsBase}/api/v1/signal/ws`,
    targets: targets.map((t) => ({
      runner_id: t.id,
      name: t.name,
      status: t.status,
      hub_ws_url: `${wsBase}/runners/${encodeURIComponent(t.id)}/ws`
    })),
    datachannel_protocol: {
      channel_label: 'rti-assets',
      max_chunk_bytes: 65536,
      max_transfer_bytes: 100 * 1024 * 1024,
      start_frame: {
        action: 'upload_start',
        id: assetId,
        size: '<byte_length>',
        sha256: '<64_hex_sha256>',
        ...(normalizeAudio32k ? { normalize_audio_32k: true } : {})
      },
      finish_frame: {
        action: 'upload_finish',
        id: assetId
      }
    },
    cli_command: `rti-runner upload --file <local_file_path> --asset-id ${assetId} ${targetFlags}${normFlag}`,
    note: 'Transfer media bytes ONLY over the peer-to-peer WebRTC DataChannel. Never send binary or base64 media payloads through the MCP server.'
  };
}
