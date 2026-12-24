import {
  buildWebRtcUploadPlan,
  createMcpJsonRpcHandler,
  resolveDefaultModelId,
  selectRunnerForJob
} from '@rti/core';
import {
  AuthContext,
  MCP_PROTOCOL_VERSION,
  MCP_RESOURCES,
  MCP_TOOLS,
  McpResourceDefinition,
  McpToolDefinition,
  mcpToolError,
  SAFETENSORS_MODEL_CATALOG,
  validateSafetensorsPolicy as assertSafetensorsPolicy,
  validateToolArgs
} from '@rti/protocol';
import {
  applyProfileAudioPolicy,
  AudioPolicyMode,
  RtiDatabase,
  validatePromptAgainstProfile
} from './db.js';
import {
  ClipTransitionType,
  ClipTrimOptions,
  extractContinuationState,
  extractThumbnailFrame,
  inspectMediaFile,
  normalizeClipTransition,
  probeClipInfo,
  resolveAssetPath,
  ScoreMuteRange,
  stitchVideoFiles,
  SubtitleCue
} from './stitcher.js';
import {
  renderSequenceStitcherWidget,
  renderTakeConfigWidget,
  renderTakePlayerWidget,
  renderTimelineWidget,
  TimelineShotItem
} from './widgets.js';

export {
  SAFETENSORS_MODEL_CATALOG,
  MCP_RESOURCES,
  MCP_TOOLS,
  type McpResourceDefinition,
  type McpToolDefinition
};

interface McpExecutionContext {
  db: RtiDatabase;
  baseUrl: string;
  auth: AuthContext;
  tenantId: string;
}

type McpToolHandler = (
  ctx: McpExecutionContext,
  args: Record<string, unknown>
) => Promise<unknown> | unknown;

const TOOL_SCHEMA_MAP = new Map<string, McpToolDefinition>(MCP_TOOLS.map((t) => [t.name, t]));

function toAuthContext(authOrTenantId: AuthContext | string): AuthContext {
  if (typeof authOrTenantId === 'string') {
    return {
      uid: 'local-user',
      tenantId: authOrTenantId || 'default-tenant',
      isTestAuth: true
    };
  }
  return authOrTenantId;
}

function assertTakeVisibleOrDirectAsset(
  db: RtiDatabase,
  ref: string,
  tenantId: string
): { take: ReturnType<RtiDatabase['getTake']>; assetName: string } {
  const scopedTake = db.getTake(ref, tenantId);
  if (scopedTake) {
    return { take: scopedTake, assetName: scopedTake.image || ref };
  }
  const anyTake = db.getTake(ref);
  if (anyTake && anyTake.tenant_id !== tenantId) {
    throw new Error(`Take '${ref}' not found in tenant '${tenantId}'`);
  }
  const owners = db.db
    .prepare(`SELECT DISTINCT tenant_id FROM takes WHERE image = ?`)
    .all(ref) as Array<{ tenant_id: string }>;
  if (owners.length > 0 && !owners.some((row) => row.tenant_id === tenantId)) {
    throw new Error(`Asset '${ref}' belongs to another tenant`);
  }
  return { take: null, assetName: ref };
}

function resolveScopedSourceAssetId(
  db: RtiDatabase,
  args: Record<string, unknown>,
  tenantId: string,
  toolName: string
): { sourceAssetId: string; sourceTakeId: string } {
  let sourceAssetId =
    typeof args.source_asset_id === 'string' && args.source_asset_id.trim()
      ? args.source_asset_id.trim()
      : '';
  const sourceTakeId =
    typeof args.source_take_id === 'string' && args.source_take_id.trim()
      ? args.source_take_id.trim()
      : '';

  if (!sourceAssetId && sourceTakeId) {
    const srcTake = db.getTake(sourceTakeId, tenantId);
    if (!srcTake) {
      throw new Error(`Source take '${sourceTakeId}' not found`);
    }
    if (srcTake.status !== 'completed' || !srcTake.image) {
      throw new Error(`Source take '${sourceTakeId}' is not completed or has no asset`);
    }
    sourceAssetId = srcTake.image;
  } else if (sourceAssetId) {
    assertTakeVisibleOrDirectAsset(db, sourceAssetId, tenantId);
  }

  if (!sourceAssetId && toolName === 'rti_upscale_take') {
    throw new Error('Either source_take_id or source_asset_id is required for rti_upscale_take');
  }
  return { sourceAssetId, sourceTakeId };
}

function handleListRunners(ctx: McpExecutionContext) {
  return { runners: ctx.db.listRunners(ctx.tenantId) };
}

function handleGetModelCatalog() {
  return {
    policy: 'ONLY .safetensors model weights are permitted.',
    models: SAFETENSORS_MODEL_CATALOG
  };
}

function handleUpsertProfile(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.id || '').trim();
  if (!id) {
    throw new Error('id is required');
  }
  const audioPolicy: AudioPolicyMode | undefined =
    args.audio_policy === 'diegetic_only'
      ? 'diegetic_only'
      : args.audio_policy === 'default'
        ? 'default'
        : undefined;
  const profile = ctx.db.upsertProfile({
    id,
    tenant_id: ctx.tenantId,
    name: typeof args.name === 'string' ? args.name : undefined,
    character_bible: typeof args.character_bible === 'string' ? args.character_bible : undefined,
    set_bible: typeof args.set_bible === 'string' ? args.set_bible : undefined,
    audio_policy: audioPolicy,
    forbidden_terms: Array.isArray(args.forbidden_terms) ? args.forbidden_terms.map(String) : undefined,
    reference_image_paths: Array.isArray(args.reference_image_paths)
      ? args.reference_image_paths.map(String)
      : undefined,
    voice_ref_audio:
      typeof args.voice_ref_audio === 'string'
        ? args.voice_ref_audio
        : args.voice_ref_audio === null
          ? null
          : undefined,
    default_seed:
      typeof args.default_seed === 'number' && Number.isFinite(args.default_seed)
        ? Math.floor(args.default_seed)
        : args.default_seed === null
          ? null
          : undefined
  });
  return { profile };
}

function handleGetProfile(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.id || '').trim();
  const profile = ctx.db.getProfile(id, ctx.tenantId);
  if (!profile) {
    throw new Error(`Continuity Profile '${id}' not found`);
  }
  return { profile };
}

function handleListProfiles(ctx: McpExecutionContext) {
  const profiles = ctx.db.listProfiles(ctx.tenantId);
  return { profiles, count: profiles.length };
}

function handleGenerateTake(ctx: McpExecutionContext, args: Record<string, unknown>) {
  let prompt = String(args.prompt || '').trim();
  if (!prompt) {
    throw new Error('prompt is required');
  }
  const label = String(args.label || 'Take').trim();
  const modelId = resolveDefaultModelId('rti_generate_take', args.model_id, args);
  const modelLower = modelId.toLowerCase();
  const isAceStep =
    modelLower.includes('ace-step') ||
    modelLower.includes('acestep') ||
    modelLower.includes('ace-music') ||
    modelLower.includes('acemusic');
  const isSenseNova = modelLower.includes('sensenova');
  const isAudioOnlyModel = isAceStep || modelLower.includes('ming');
  const isNonVideoModel = isAudioOnlyModel || isSenseNova;

  const profileId = typeof args.profile_id === 'string' && args.profile_id.trim() ? args.profile_id.trim() : null;
  const profile = profileId ? ctx.db.getProfile(profileId, ctx.tenantId) : null;
  if (profileId && !profile) {
    throw new Error(`Continuity Profile '${profileId}' not found`);
  }
  if (profile) {
    const promptCheck = validatePromptAgainstProfile(prompt, profile);
    if (!promptCheck.valid) {
      throw new Error(promptCheck.reason);
    }
    if (!isNonVideoModel) {
      prompt = applyProfileAudioPolicy(prompt, profile);
    }
  }

  assertSafetensorsPolicy({ model_id: modelId, ...args });

  const payload: Record<string, unknown> = {
    model_id: modelId,
    weights_format: 'safetensors'
  };
  if (profile) payload.profile_id = profile.id;
  if (typeof args.aspect_ratio === 'string') payload.aspect_ratio = args.aspect_ratio;
  if (typeof args.camera_movement === 'string') payload.camera_movement = args.camera_movement;
  if (typeof args.seed === 'number' && Number.isFinite(args.seed) && args.seed >= 0) {
    payload.seed = Math.floor(args.seed);
  } else if (profile?.default_seed != null && profile.default_seed >= 0) {
    payload.seed = profile.default_seed;
  }
  if (Array.isArray(args.reference_image_paths)) {
    payload.reference_image_paths = args.reference_image_paths;
    payload.references = args.reference_image_paths;
  }
  if (typeof args.reference_audio_path === 'string') {
    payload.reference_audio_path = args.reference_audio_path;
    payload.reference_audio = args.reference_audio_path;
  }
  if (Array.isArray(args.reference_audio_paths) && args.reference_audio_paths.length > 0) {
    payload.reference_audio_paths = args.reference_audio_paths
      .map((v) => String(v).trim())
      .filter(Boolean)
      .slice(0, 3);
  }
  if (Array.isArray(args.loras) && args.loras.length > 0) {
    for (const entry of args.loras) {
      if (!entry || typeof entry !== 'object') {
        throw new Error('Each entry in loras must be an object with a .safetensors name');
      }
      const lora = entry as Record<string, unknown>;
      const loraName = typeof lora.name === 'string' ? lora.name.trim() : '';
      if (!loraName || loraName.includes('/') || loraName.includes('\\') || loraName.includes('..')) {
        throw new Error(`Invalid LoRA name '${loraName}': filename-only .safetensors names are required`);
      }
      assertSafetensorsPolicy({ model_id: loraName });
    }
    payload.loras = args.loras;
  }
  if (typeof args.video_shift === 'number' && Number.isFinite(args.video_shift)) {
    payload.video_shift = Math.min(20.0, Math.max(1.0, args.video_shift));
  }
  if (typeof args.audio_shift === 'number' && Number.isFinite(args.audio_shift)) {
    payload.audio_shift = Math.min(10.0, Math.max(1.0, args.audio_shift));
  }
  if (typeof args.sampler === 'string' && args.sampler.trim()) {
    payload.sampler = args.sampler.trim().toLowerCase();
  }
  if (typeof args.reference_audio_tail_path === 'string') {
    payload.reference_audio_tail_path = args.reference_audio_tail_path;
    payload.reference_audio_tail = args.reference_audio_tail_path;
  }
  if (typeof args.first_frame_path === 'string') {
    payload.first_frame_path = args.first_frame_path;
    payload.first_frame = args.first_frame_path;
  }
  if (typeof args.last_frame_path === 'string') {
    payload.last_frame_path = args.last_frame_path;
    payload.last_frame = args.last_frame_path;
  }
  if (typeof args.context_noise_sigma === 'number' && Number.isFinite(args.context_noise_sigma)) {
    payload.context_noise_sigma = Math.min(0.25, Math.max(0.0, args.context_noise_sigma));
  }
  if (typeof args.latent_tail_path === 'string' && args.latent_tail_path.trim()) {
    payload.latent_tail_path = args.latent_tail_path.trim();
  }
  if (typeof args.latent_tail_frames === 'number' && Number.isFinite(args.latent_tail_frames)) {
    payload.latent_tail_frames = Math.max(1, Math.min(39, Math.round(args.latent_tail_frames)));
  }
  if (typeof args.emit_latent_tail === 'boolean') {
    payload.emit_latent_tail = args.emit_latent_tail;
  }
  if (typeof args.sink_frame_path === 'string' && args.sink_frame_path.trim()) {
    payload.sink_frame_path = args.sink_frame_path.trim();
  }
  if (Array.isArray(args.mid_anchor_paths) && args.mid_anchor_paths.length > 0) {
    payload.mid_anchor_paths = args.mid_anchor_paths.map((v) => String(v).trim()).filter(Boolean);
  }
  if (typeof args.hierakv_shallow_blocks === 'number' && Number.isFinite(args.hierakv_shallow_blocks)) {
    payload.hierakv_shallow_blocks = Math.max(1, Math.min(49, Math.round(args.hierakv_shallow_blocks)));
  }
  if (Array.isArray(args.window_prompts) && args.window_prompts.length > 0) {
    payload.window_prompts = args.window_prompts.map((v) => String(v).trim()).filter(Boolean);
  }
  if (typeof args.window_overlap_sec === 'number' && Number.isFinite(args.window_overlap_sec)) {
    payload.window_overlap_sec = Math.min(4.0, Math.max(0.7, args.window_overlap_sec));
  }
  if (typeof args.enable_scene_cuts === 'boolean') {
    payload.enable_scene_cuts = args.enable_scene_cuts;
  }
  if (typeof args.duration_sec === 'number' && Number.isFinite(args.duration_sec)) {
    const clampedDur = isAceStep
      ? Math.min(600.0, Math.max(10.0, args.duration_sec))
      : Math.min(60.0, Math.max(1.0, args.duration_sec));
    payload.duration_sec = clampedDur;
    payload.duration = clampedDur;
  }
  if (typeof args.steps === 'number' && Number.isFinite(args.steps)) {
    const minSteps =
      modelLower.includes('pi-2step-dwd') ||
      modelLower.includes('pi-4step-dwd') ||
      modelLower.includes('pi-h3') ||
      modelLower.includes('ref2va-turbo') ||
      modelLower.includes('ref2v_turbo') ||
      modelLower.includes('seedvr2') ||
      isSenseNova
        ? 1
        : 2;
    const maxSteps = isSenseNova ? 100 : 50;
    payload.steps = Math.min(maxSteps, Math.max(minSteps, Math.floor(args.steps)));
  } else if (modelLower.includes('seedvr2')) {
    payload.steps = 1;
  } else if (modelLower.includes('ref2va-turbo-8step') || modelLower.includes('ref2v_turbo_8step')) {
    payload.steps = 8;
  } else if (modelLower.includes('ref2va-turbo') || modelLower.includes('ref2v_turbo')) {
    payload.steps = 4;
  } else if (modelLower.includes('pi-4step-dwd')) {
    payload.steps = 4;
  } else if (modelLower.includes('pi-2step-dwd')) {
    payload.steps = 2;
  } else if (isSenseNova) {
    const fl = typeof args.fast_lora === 'string' ? args.fast_lora.trim().toLowerCase() : '';
    payload.steps = fl === '4step' ? 4 : fl === '8step' ? 8 : 50;
  }
  if (typeof args.width === 'number' && Number.isFinite(args.width)) {
    payload.width = isNonVideoModel
      ? Math.min(4096, Math.max(256, Math.round(args.width)))
      : Math.min(2048, Math.max(256, Math.round(args.width / 32) * 32));
  }
  if (typeof args.height === 'number' && Number.isFinite(args.height)) {
    payload.height = isNonVideoModel
      ? Math.min(4096, Math.max(256, Math.round(args.height)))
      : Math.min(2048, Math.max(256, Math.round(args.height / 32) * 32));
  }
  if (typeof args.pixel_budget === 'number' && Number.isFinite(args.pixel_budget)) {
    payload.pixel_budget = Math.min(4096 * 4096, Math.max(256 * 256, Math.round(args.pixel_budget)));
  }
  if (typeof args.cfg_scale === 'number' && Number.isFinite(args.cfg_scale)) {
    payload.cfg_scale = Math.min(20.0, Math.max(0.0, args.cfg_scale));
  }
  if (typeof args.img_cfg_scale === 'number' && Number.isFinite(args.img_cfg_scale)) {
    payload.img_cfg_scale = Math.min(20.0, Math.max(0.0, args.img_cfg_scale));
  }
  if (typeof args.cfg_norm === 'string' && args.cfg_norm.trim()) {
    payload.cfg_norm = args.cfg_norm.trim().toLowerCase();
  }
  if (typeof args.timestep_shift === 'number' && Number.isFinite(args.timestep_shift)) {
    payload.timestep_shift = Math.min(10.0, Math.max(0.1, args.timestep_shift));
  }
  if (typeof args.fast_lora === 'string' && args.fast_lora.trim()) {
    payload.fast_lora = args.fast_lora.trim().toLowerCase();
  }
  if (typeof args.lora_strength === 'number' && Number.isFinite(args.lora_strength)) {
    payload.lora_strength = Math.min(2.0, Math.max(0.0, args.lora_strength));
  }
  if (typeof args.source_asset_id === 'string' && args.source_asset_id.trim()) {
    payload.source_asset_id = args.source_asset_id.trim();
  }
  if (typeof args.upscale_factor === 'number' && Number.isFinite(args.upscale_factor)) {
    payload.upscale_factor = Math.min(4.0, Math.max(1.0, args.upscale_factor));
  }
  if (typeof args.target_resolution === 'number' && Number.isFinite(args.target_resolution)) {
    payload.target_resolution = Math.min(4320, Math.max(256, Math.round(args.target_resolution)));
  }
  if (typeof args.color_fix === 'string' && args.color_fix.trim()) {
    payload.color_fix = args.color_fix.trim().toLowerCase();
  }
  if (typeof args.batch_size === 'number' && Number.isFinite(args.batch_size)) {
    payload.batch_size = Math.min(97, Math.max(1, Math.round(args.batch_size)));
  }
  if (typeof args.temporal_overlap === 'number' && Number.isFinite(args.temporal_overlap)) {
    payload.temporal_overlap = Math.min(32, Math.max(0, Math.round(args.temporal_overlap)));
  }
  if (typeof args.tile_size === 'number' && Number.isFinite(args.tile_size)) {
    payload.tile_size = Math.min(2048, Math.max(256, Math.round(args.tile_size)));
  }
  if (typeof args.tile_overlap === 'number' && Number.isFinite(args.tile_overlap)) {
    payload.tile_overlap = Math.min(256, Math.max(0, Math.round(args.tile_overlap)));
  }
  if (typeof args.enable_video === 'boolean') {
    payload.enable_video = args.enable_video;
  } else if (isAceStep || isSenseNova) {
    payload.enable_video = false;
  }
  if (typeof args.lyrics === 'string') payload.lyrics = args.lyrics;
  if (typeof args.bpm === 'number' && Number.isFinite(args.bpm)) {
    payload.bpm = Math.min(300, Math.max(30, Math.round(args.bpm)));
  }
  if (typeof args.keyscale === 'string' && args.keyscale.trim()) payload.keyscale = args.keyscale.trim();
  if (typeof args.timesignature === 'string' && args.timesignature.trim()) {
    payload.timesignature = args.timesignature.trim();
  }
  if (typeof args.vocal_language === 'string' && args.vocal_language.trim()) {
    payload.vocal_language = args.vocal_language.trim();
  }
  if (typeof args.shift === 'number' && Number.isFinite(args.shift)) payload.shift = args.shift;
  if (typeof args.infer_method === 'string' && args.infer_method.trim()) {
    payload.infer_method = args.infer_method.trim();
  }
  if (typeof args.enable_speech === 'boolean') payload.enable_speech = args.enable_speech;
  if (typeof args.speech_prompt === 'string' && args.speech_prompt.trim()) {
    payload.speech_prompt = args.speech_prompt.trim();
  }
  if (typeof args.speech_speed === 'string' && args.speech_speed.trim()) {
    payload.speech_speed = args.speech_speed.trim();
  }
  if (typeof args.speed === 'number' && Number.isFinite(args.speed)) {
    payload.speed = Math.min(4.0, Math.max(0.25, args.speed));
  } else if (typeof args.speed === 'string' && args.speed.trim()) {
    payload.speech_speed = args.speed.trim();
  }
  if (typeof args.speech_pitch === 'string' && args.speech_pitch.trim()) {
    payload.speech_pitch = args.speech_pitch.trim();
  }
  if (typeof args.speech_volume === 'string' && args.speech_volume.trim()) {
    payload.speech_volume = args.speech_volume.trim();
  }
  if (typeof args.emotion === 'string' && args.emotion.trim()) payload.emotion = args.emotion.trim();
  if (typeof args.speech_style === 'string' && args.speech_style.trim()) {
    payload.speech_style = args.speech_style.trim();
  }
  if (typeof args.voice_id === 'string' && args.voice_id.trim()) payload.voice_id = args.voice_id.trim();
  if (typeof args.reference_text === 'string' && args.reference_text.trim()) {
    payload.reference_text = args.reference_text.trim();
  }
  if (typeof args.voice_description === 'string' && args.voice_description.trim()) {
    payload.voice_description = args.voice_description.trim();
  }
  if (typeof args.quant === 'string' && args.quant.trim()) payload.quant = args.quant.trim();

  const requestedLoras = Array.isArray(payload.loras)
    ? (payload.loras as Array<Record<string, unknown>>)
        .filter((l) => l && typeof l.name === 'string')
        .map((l) => ({ name: String(l.name) }))
    : undefined;
  const explicitRunnerId =
    typeof args.runner_id === 'string' && args.runner_id.trim() ? args.runner_id.trim() : null;
  const routing = selectRunnerForJob(ctx.db.listRunners(ctx.tenantId), {
    modelId,
    loras: requestedLoras,
    jobType: isSenseNova ? 'image_generate' : 'generate_take',
    explicitRunnerId
  });
  if (routing.missingLoras && routing.missingLoras.length > 0) {
    throw new Error(routing.reason || `LORA_NOT_INSTALLED: ${routing.missingLoras.join(', ')}`);
  }

  const { take, job } = ctx.db.createTakeAndJob({
    tenant_id: ctx.tenantId,
    label,
    prompt,
    action: typeof args.action === 'string' ? args.action : 'Generate',
    runner_id: routing.runnerId,
    payload
  });
  return { take, job };
}

function handleGenerateMusic(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const chosenModel =
    typeof args.model_id === 'string' && args.model_id.trim()
      ? args.model_id.trim()
      : 'ace-music-v1-flash.safetensors';
  const musicArgs: Record<string, unknown> = {
    ...args,
    model_id: chosenModel,
    action: 'Music',
    label:
      typeof args.label === 'string' && args.label.trim()
        ? args.label.trim()
        : chosenModel.toLowerCase().includes('ace-step') || chosenModel.toLowerCase().includes('acestep')
          ? 'ACE-Step 1.5 Music Track'
          : 'ACE Music V1 Flash Track',
    enable_video: false,
    duration_sec: typeof args.duration_sec === 'number' ? args.duration_sec : 60.0
  };
  return handleGenerateTake(ctx, musicArgs);
}

function handleUpscaleTake(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const { sourceAssetId, sourceTakeId } = resolveScopedSourceAssetId(
    ctx.db,
    args,
    ctx.tenantId,
    'rti_upscale_take'
  );
  const modelId =
    typeof args.model_id === 'string' && args.model_id.trim()
      ? args.model_id.trim()
      : 'seedvr2-3b-int8-convrot.safetensors';
  if (!modelId.toLowerCase().includes('seedvr2')) {
    throw new Error(`rti_upscale_take requires a SeedVR2 .safetensors model_id (got '${modelId}')`);
  }

  return handleGenerateTake(ctx, {
    ...args,
    source_asset_id: sourceAssetId,
    model_id: modelId,
    action: 'Upscale',
    label:
      typeof args.label === 'string' && args.label.trim()
        ? args.label.trim()
        : `SeedVR2 Upscale (${sourceTakeId || sourceAssetId})`,
    prompt:
      typeof args.prompt === 'string' && args.prompt.trim()
        ? args.prompt.trim()
        : `SeedVR2 super-resolution upscale of ${sourceAssetId}`,
    steps: typeof args.steps === 'number' ? args.steps : 1
  });
}

function handleGenerateImage(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const prompt = String(args.prompt || '').trim();
  if (!prompt) {
    throw new Error('prompt is required for rti_generate_image');
  }
  const modelId =
    typeof args.model_id === 'string' && args.model_id.trim()
      ? args.model_id.trim()
      : 'sensenova-u1.6-int8-convrot.safetensors';
  if (!modelId.toLowerCase().includes('sensenova')) {
    throw new Error(`rti_generate_image requires a SenseNova .safetensors model_id (got '${modelId}')`);
  }

  return handleGenerateTake(ctx, {
    ...args,
    prompt,
    model_id: modelId,
    action: 'Generate Image',
    label: typeof args.label === 'string' && args.label.trim() ? args.label.trim() : 'SenseNova-U1.6 Image',
    enable_video: false
  });
}

function handleEditImage(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const prompt = String(args.prompt || '').trim();
  if (!prompt) {
    throw new Error('prompt is required for rti_edit_image');
  }
  const { sourceAssetId: primaryAsset, sourceTakeId } = resolveScopedSourceAssetId(
    ctx.db,
    args,
    ctx.tenantId,
    'rti_edit_image'
  );

  const refs: string[] = [];
  if (primaryAsset) refs.push(primaryAsset);
  if (Array.isArray(args.reference_image_paths)) {
    for (const item of args.reference_image_paths) {
      const s = String(item || '').trim();
      if (s && !refs.includes(s)) refs.push(s);
    }
  }
  if (refs.length === 0) {
    throw new Error(
      'At least one input image is required for rti_edit_image (provide source_take_id, source_asset_id, or reference_image_paths)'
    );
  }

  const modelId =
    typeof args.model_id === 'string' && args.model_id.trim()
      ? args.model_id.trim()
      : 'sensenova-u1.6-int8-convrot.safetensors';
  if (!modelId.toLowerCase().includes('sensenova')) {
    throw new Error(`rti_edit_image requires a SenseNova .safetensors model_id (got '${modelId}')`);
  }

  return handleGenerateTake(ctx, {
    ...args,
    prompt,
    source_asset_id: refs[0],
    reference_image_paths: refs,
    model_id: modelId,
    action: 'Edit Image',
    label:
      typeof args.label === 'string' && args.label.trim()
        ? args.label.trim()
        : `SenseNova-U1.6 Edit (${sourceTakeId || refs[0]})`,
    enable_video: false
  });
}

function handleGetJobStatus(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.id || '');
  const { job, take } = ctx.db.getJobByIdOrTakeId(id, ctx.tenantId);
  if (!job && !take) {
    throw new Error(`Job or Take not found for ID: ${id}`);
  }
  return {
    job,
    take,
    asset_url: take?.image ? `${ctx.baseUrl}/assets/${encodeURIComponent(take.image)}` : null,
    latent_tail_asset_id: take?.latent_tail_asset_id ?? null,
    latent_tail_url: take?.latent_tail_asset_id
      ? `${ctx.baseUrl}/assets/${encodeURIComponent(take.latent_tail_asset_id)}`
      : null
  };
}

function handleListTakes(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const status = typeof args.status === 'string' ? args.status : undefined;
  const takes = ctx.db.listTakes(ctx.tenantId, status);
  return { takes, count: takes.length };
}

function handleGetAsset(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.id || args.asset_id || '');
  const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, id, ctx.tenantId);
  const localPath = resolveAssetPath(assetName);
  return {
    asset_id: assetName,
    take_id: take?.id || null,
    url: `${ctx.baseUrl}/assets/${encodeURIComponent(assetName)}`,
    local_path: localPath,
    exists_on_disk: Boolean(localPath)
  };
}

async function handleExtractContinuation(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.take_id || args.id || '').trim();
  if (!id) {
    throw new Error('take_id is required');
  }
  const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, id, ctx.tenantId);
  const videoPath = resolveAssetPath(assetName);
  if (!videoPath) {
    throw new Error(`Media file not found for take/asset '${id}' (asset '${assetName}')`);
  }
  const tailAudioSec = typeof args.tail_audio_sec === 'number' ? args.tail_audio_sec : 0.25;
  const state = await extractContinuationState(videoPath, tailAudioSec);
  return {
    take_id: take?.id || null,
    frame_asset_id: state.frameAssetId,
    frame_path: state.frameOutputPath,
    frame_url: `${ctx.baseUrl}/assets/${encodeURIComponent(state.frameAssetId)}`,
    audio_tail_asset_id: state.audioTailAssetId,
    audio_tail_path: state.audioTailOutputPath,
    audio_tail_url: state.audioTailAssetId
      ? `${ctx.baseUrl}/assets/${encodeURIComponent(state.audioTailAssetId)}`
      : null,
    latent_tail_asset_id: take?.latent_tail_asset_id ?? null,
    latent_tail_url: take?.latent_tail_asset_id
      ? `${ctx.baseUrl}/assets/${encodeURIComponent(take.latent_tail_asset_id)}`
      : null
  };
}

async function handleStitchTakes(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const clipsInput = Array.isArray(args.clips) ? (args.clips as Array<Record<string, unknown>>) : [];
  const takeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : [];

  const stitchClips: ClipTrimOptions[] = [];
  const resolvedLabels: string[] = [];

  if (clipsInput.length > 0) {
    for (const c of clipsInput) {
      if (c.type === 'title_card') {
        const title = typeof c.title === 'string' ? c.title : '';
        stitchClips.push({
          type: 'title_card',
          durationSec: typeof c.duration_sec === 'number' ? c.duration_sec : 2.5,
          title,
          body: typeof c.body === 'string' ? c.body : '',
          bgColor: typeof c.bg_color === 'string' ? c.bg_color : '#08080D',
          muteAudio: true
        });
        resolvedLabels.push(title.trim() || 'Title Card');
        continue;
      }
      const item = String(c.take_id || c.asset_id || '');
      const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, item, ctx.tenantId);
      const resolved = resolveAssetPath(assetName);
      if (!resolved) {
        throw new Error(`Media file not found for clip '${item}' (asset '${assetName}')`);
      }
      const clipTransition: ClipTransitionType | undefined = normalizeClipTransition(c.transition);
      stitchClips.push({
        file: resolved,
        trimStartSec: typeof c.trim_start === 'number' ? c.trim_start : undefined,
        trimEndSec: typeof c.trim_end === 'number' ? c.trim_end : undefined,
        fadeInSec: typeof c.fade_in_sec === 'number' ? c.fade_in_sec : undefined,
        fadeOutSec: typeof c.fade_out_sec === 'number' ? c.fade_out_sec : undefined,
        transition: clipTransition,
        transitionDurationSec:
          typeof c.transition_duration_sec === 'number'
            ? c.transition_duration_sec
            : typeof c.transitionDurationSec === 'number'
              ? c.transitionDurationSec
              : undefined,
        dedupFirstFrame: Boolean(c.dedup_first_frame ?? c.dedupFirstFrame),
        muteAudio: Boolean(c.mute_audio ?? c.muteAudio)
      });
      resolvedLabels.push(take ? take.label : assetName);
    }
  } else if (takeIds.length > 0) {
    for (const item of takeIds) {
      const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, item, ctx.tenantId);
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
  const transition: ClipTransitionType = normalizeClipTransition(args.transition) ?? 'cut';
  const crossfadeDurationSec =
    typeof args.crossfade_duration_sec === 'number'
      ? args.crossfade_duration_sec
      : typeof args.crossfadeDurationSec === 'number'
        ? args.crossfadeDurationSec
        : 0.5;
  const normalizeAudio = Boolean(args.normalize_audio ?? args.normalizeAudio);
  const audioMicroFadeSec =
    typeof args.audio_micro_fade_sec === 'number'
      ? args.audio_micro_fade_sec
      : typeof args.audioMicroFadeSec === 'number'
        ? args.audioMicroFadeSec
        : undefined;

  let scoreAudioFile: string | undefined;
  const scoreRef =
    typeof args.score_audio_asset_id === 'string' && args.score_audio_asset_id.trim()
      ? args.score_audio_asset_id.trim()
      : typeof args.scoreAudioAssetId === 'string' && args.scoreAudioAssetId.trim()
        ? args.scoreAudioAssetId.trim()
        : null;
  if (scoreRef) {
    const { assetName: scoreAsset } = assertTakeVisibleOrDirectAsset(ctx.db, scoreRef, ctx.tenantId);
    const resolvedScore = resolveAssetPath(scoreAsset);
    if (!resolvedScore) {
      throw new Error(`Score audio asset not found: '${scoreRef}' (resolved name '${scoreAsset}')`);
    }
    scoreAudioFile = resolvedScore;
  }

  const scoreVolumeDb =
    typeof args.score_volume_db === 'number'
      ? args.score_volume_db
      : typeof args.scoreVolumeDb === 'number'
        ? args.scoreVolumeDb
        : undefined;
  const ducking = typeof args.ducking === 'boolean' ? args.ducking : undefined;
  const rawMuteRanges = Array.isArray(args.score_mute_ranges)
    ? (args.score_mute_ranges as Array<Record<string, unknown>>)
    : Array.isArray(args.scoreMuteRanges)
      ? (args.scoreMuteRanges as Array<Record<string, unknown>>)
      : [];
  const scoreMuteRanges: ScoreMuteRange[] = rawMuteRanges
    .map((r) => ({
      startSec: Number(r.start_sec ?? r.startSec),
      endSec: Number(r.end_sec ?? r.endSec)
    }))
    .filter((r) => Number.isFinite(r.startSec) && Number.isFinite(r.endSec) && r.endSec > r.startSec);

  const rawSubtitles = Array.isArray(args.subtitles) ? (args.subtitles as Array<Record<string, unknown>>) : [];
  const subtitles: SubtitleCue[] = rawSubtitles
    .map((s) => ({
      startSec: Number(s.start_sec ?? s.startSec),
      endSec: Number(s.end_sec ?? s.endSec),
      text: String(s.text || '').trim(),
      speaker: typeof s.speaker === 'string' && s.speaker.trim() ? s.speaker.trim() : undefined,
      style:
        s.style === 'emphasis' || s.style === 'whisper' || s.style === 'default'
          ? (s.style as 'default' | 'emphasis' | 'whisper')
          : undefined
    }))
    .filter((s) => Number.isFinite(s.startSec) && Number.isFinite(s.endSec) && s.endSec > s.startSec && s.text.length > 0);
  const subtitleFontSize =
    typeof args.subtitle_font_size === 'number' && Number.isFinite(args.subtitle_font_size)
      ? Math.round(args.subtitle_font_size)
      : undefined;

  const scoreStartSec =
    typeof args.score_start_sec === 'number' && Number.isFinite(args.score_start_sec)
      ? Math.max(0, args.score_start_sec)
      : undefined;
  const scoreTrimStartSec =
    typeof args.score_trim_start_sec === 'number' && Number.isFinite(args.score_trim_start_sec)
      ? Math.max(0, args.score_trim_start_sec)
      : undefined;

  const { assetId, outputPath } = await stitchVideoFiles({
    clips: stitchClips,
    transition,
    crossfadeDurationSec,
    normalizeAudio,
    audioMicroFadeSec,
    scoreAudioFile,
    scoreStartSec,
    scoreTrimStartSec,
    scoreVolumeDb,
    ducking,
    scoreMuteRanges,
    subtitles: subtitles.length > 0 ? subtitles : undefined,
    subtitleFontSize
  });

  const stitchedTake = ctx.db.createCompletedTake({
    tenant_id: ctx.tenantId,
    label,
    prompt: `Stitched sequence (${resolvedLabels.join(' -> ')})`,
    action: 'Stitch',
    image: assetId
  });

  const want4k169 = Boolean(args.upscale_4k_16_9 ?? args.upscale4k169);
  const wantSeedvr2 = want4k169 || Boolean(args.upscale_with_seedvr2 ?? args.upscaleWithSeedvr2);
  if (wantSeedvr2) {
    const upscaleRes = handleUpscaleTake(ctx, {
      source_asset_id: assetId,
      label: `${label} (SeedVR2 ${want4k169 ? '16:9 4K' : 'Upscaled'})`,
      model_id:
        typeof args.upscale_model_id === 'string' && args.upscale_model_id.trim()
          ? args.upscale_model_id.trim()
          : 'seedvr2-3b-int8-convrot.safetensors',
      target_resolution:
        typeof args.upscale_target_resolution === 'number' && Number.isFinite(args.upscale_target_resolution)
          ? Math.round(args.upscale_target_resolution)
          : want4k169
            ? 2160
            : 1080,
      aspect_ratio:
        typeof args.upscale_aspect_ratio === 'string' && args.upscale_aspect_ratio.trim()
          ? args.upscale_aspect_ratio.trim()
          : want4k169
            ? '16:9'
            : undefined,
      tile_size:
        typeof args.upscale_tile_size === 'number' && Number.isFinite(args.upscale_tile_size)
          ? Math.round(args.upscale_tile_size)
          : 768,
      color_fix:
        typeof args.upscale_color_fix === 'string' && args.upscale_color_fix.trim()
          ? args.upscale_color_fix.trim()
          : 'wavelet',
      runner_id:
        typeof args.upscale_runner_id === 'string' && args.upscale_runner_id.trim()
          ? args.upscale_runner_id.trim()
          : undefined
    }) as { take: unknown; job: unknown };

    return {
      take: stitchedTake,
      asset_id: assetId,
      asset_url: `${ctx.baseUrl}/assets/${encodeURIComponent(assetId)}`,
      local_path: outputPath,
      upscale_take: upscaleRes.take,
      upscale_job: upscaleRes.job
    };
  }

  return {
    take: stitchedTake,
    asset_id: assetId,
    asset_url: `${ctx.baseUrl}/assets/${encodeURIComponent(assetId)}`,
    local_path: outputPath
  };
}

function handleCancelJob(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const id = String(args.id || '');
  return ctx.db.cancelJobOrTake(id, ctx.tenantId);
}

async function handleGenerateTimeline(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const rawIds = Array.isArray(args.take_ids)
    ? args.take_ids.map((v) => String(v || '').trim()).filter(Boolean)
    : [];
  if (rawIds.length === 0) {
    throw new Error('take_ids must be a non-empty ordered array of take IDs or asset filenames.');
  }
  const title = typeof args.title === 'string' && args.title.trim().length > 0 ? args.title.trim() : 'Timeline';
  const transition = args.transition === 'crossfade' ? 'crossfade' : 'cut';
  const crossfadeSec =
    typeof args.crossfade_duration_sec === 'number' && Number.isFinite(args.crossfade_duration_sec)
      ? Math.max(0, Math.min(2.0, args.crossfade_duration_sec))
      : 0.25;

  const shots: TimelineShotItem[] = [];
  let cursor = 0;

  for (let i = 0; i < rawIds.length; i++) {
    const ref = rawIds[i];
    const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, ref, ctx.tenantId);
    const resolvedAssetName = take ? take.image : assetName;
    const resolvedPath = resolvedAssetName ? resolveAssetPath(resolvedAssetName) : null;
    let durationSec: number | null = null;
    let width: number | null = null;
    let height: number | null = null;
    let hasAudio = false;
    let thumbnailUrl: string | null = null;

    if (resolvedPath) {
      const info = await probeClipInfo(resolvedPath);
      durationSec = Number(info.duration.toFixed(3));
      width = info.width;
      height = info.height;
      hasAudio = info.hasAudio;
      const thumbAsset = await extractThumbnailFrame(resolvedPath, take ? take.id : ref);
      if (thumbAsset) {
        thumbnailUrl = `${ctx.baseUrl}/assets/${encodeURIComponent(thumbAsset)}`;
      }
    }

    const startSec = Number(cursor.toFixed(3));
    const endSec = durationSec != null ? Number((cursor + durationSec).toFixed(3)) : startSec;
    if (durationSec != null && durationSec > 0) {
      cursor += durationSec;
      if (transition === 'crossfade' && i < rawIds.length - 1 && durationSec > crossfadeSec) {
        cursor = Math.max(0, cursor - crossfadeSec);
      }
    }

    shots.push({
      index: i,
      take_id: take ? take.id : ref,
      label: take ? take.label : resolvedAssetName || `Shot ${i + 1}`,
      prompt: take ? take.prompt : '',
      status: take ? take.status : resolvedPath ? 'completed' : 'missing',
      image: resolvedAssetName ?? null,
      asset_url: resolvedAssetName ? `${ctx.baseUrl}/assets/${encodeURIComponent(resolvedAssetName)}` : null,
      thumbnail_url: thumbnailUrl,
      duration_sec: durationSec,
      start_sec: startSec,
      end_sec: endSec,
      width,
      height,
      has_audio: hasAudio,
      progress: take ? take.progress : resolvedPath ? 100 : 0,
      step: take ? take.step : null,
      total_steps: take ? take.total_steps : null,
      stage: take ? take.stage : resolvedPath ? 'Complete' : 'Not found',
      elapsed_seconds: take ? take.elapsed_seconds : 0,
      eta_seconds: take ? take.eta_seconds : null,
      created_at: take ? take.created_at : ctx.db.nowEpochSeconds()
    });
  }

  const completedTakeIds = shots.filter((s) => s.status === 'completed' && Boolean(s.image)).map((s) => s.take_id);
  const totalDurationSec = Number(cursor.toFixed(3));
  const stitchArgs = {
    take_ids: completedTakeIds,
    label: `${title} (Master Cut)`,
    transition,
    crossfade_duration_sec: transition === 'crossfade' ? crossfadeSec : 0
  };
  const html = renderTimelineWidget({
    baseUrl: ctx.baseUrl,
    timelineTitle: title,
    timelineTransition: transition,
    timelineCrossfadeSec: crossfadeSec,
    timelineShots: shots
  });

  return {
    widget: 'timeline',
    title,
    shot_count: shots.length,
    completed_count: completedTakeIds.length,
    total_duration_sec: totalDurationSec,
    transition,
    crossfade_duration_sec: crossfadeSec,
    stitch_ready: completedTakeIds.length > 0,
    shots,
    stitch_args: stitchArgs,
    html
  };
}

async function handleRenderWidget(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const widget = String(args.widget || 'sequence-stitcher');
  if (widget === 'timeline') {
    const ids =
      Array.isArray(args.take_ids) && args.take_ids.length > 0
        ? args.take_ids.map(String)
        : ctx.db.listTakes(ctx.tenantId).map((t) => t.id).reverse();
    return handleGenerateTimeline(ctx, {
      take_ids: ids,
      title: typeof args.title === 'string' ? args.title : 'Timeline',
      transition: args.transition === 'crossfade' ? 'crossfade' : 'cut'
    });
  }
  if (widget === 'take-config') {
    const html = renderTakeConfigWidget({
      baseUrl: ctx.baseUrl,
      defaultPrompt: typeof args.default_prompt === 'string' ? args.default_prompt : '',
      firstFramePath: typeof args.first_frame_path === 'string' ? args.first_frame_path : ''
    });
    return { widget: 'take-config', html };
  }
  if (widget === 'take-player') {
    const takeId = typeof args.take_id === 'string' ? args.take_id : '';
    const take = takeId ? ctx.db.getTake(takeId, ctx.tenantId) : ctx.db.listTakes(ctx.tenantId)[0] ?? null;
    const runners = ctx.db.listRunners(ctx.tenantId);
    const preferredRunner = runners.find((r) => r.status === 'online') ?? runners[0] ?? null;
    const html = renderTakePlayerWidget({
      baseUrl: ctx.baseUrl,
      take,
      runnerId: preferredRunner ? preferredRunner.id : undefined
    });
    return { widget: 'take-player', html };
  }
  const takes = ctx.db.listTakes(ctx.tenantId);
  const selectedTakeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : undefined;
  const html = renderSequenceStitcherWidget({ baseUrl: ctx.baseUrl, takes, selectedTakeIds });
  return { widget: 'sequence-stitcher', html };
}

function handlePrepareWebRtcUpload(ctx: McpExecutionContext, args: Record<string, unknown>) {
  return buildWebRtcUploadPlan(ctx.db.listRunners(ctx.tenantId), ctx.baseUrl, args);
}

async function handleInspectTake(ctx: McpExecutionContext, args: Record<string, unknown>) {
  const ref =
    typeof args.take_id === 'string' && args.take_id.trim()
      ? args.take_id.trim()
      : typeof args.asset_id === 'string' && args.asset_id.trim()
        ? args.asset_id.trim()
        : '';
  if (!ref) {
    throw new Error('Either take_id or asset_id is required for rti_inspect_take');
  }
  const { take, assetName } = assertTakeVisibleOrDirectAsset(ctx.db, ref, ctx.tenantId);
  const resolved = resolveAssetPath(assetName);
  if (!resolved) {
    throw new Error(`Media file not found for '${ref}' (resolved '${assetName}')`);
  }
  const result = await inspectMediaFile(resolved, {
    gridCols: typeof args.grid_cols === 'number' ? args.grid_cols : undefined,
    gridRows: typeof args.grid_rows === 'number' ? args.grid_rows : undefined,
    startSec: typeof args.start_sec === 'number' ? args.start_sec : undefined,
    endSec: typeof args.end_sec === 'number' ? args.end_sec : undefined,
    burnTimestamps: args.burn_timestamps === true,
    extractAudio: args.extract_audio !== false,
    computeMotion: args.compute_motion !== false
  });
  return {
    take_id: take?.id ?? null,
    asset_id: assetName,
    contact_sheet_asset_id: result.contactSheetAssetId,
    contact_sheet_url: `${ctx.baseUrl}/assets/${encodeURIComponent(result.contactSheetAssetId)}`,
    audio_preview_asset_id: result.audioPreviewAssetId,
    audio_preview_url: result.audioPreviewAssetId
      ? `${ctx.baseUrl}/assets/${encodeURIComponent(result.audioPreviewAssetId)}`
      : null,
    duration_sec: result.durationSec,
    width: result.width,
    height: result.height,
    has_audio: result.hasAudio,
    size_bytes: result.sizeBytes,
    motion_yavg: result.motionYavg
  };
}

const TOOL_HANDLERS: Record<string, McpToolHandler> = {
  rti_list_runners: handleListRunners,
  rti_get_model_catalog: handleGetModelCatalog,
  rti_upsert_profile: handleUpsertProfile,
  rti_get_profile: handleGetProfile,
  rti_list_profiles: handleListProfiles,
  rti_generate_music: handleGenerateMusic,
  rti_upscale_take: handleUpscaleTake,
  rti_generate_image: handleGenerateImage,
  rti_edit_image: handleEditImage,
  rti_generate_take: handleGenerateTake,
  rti_prepare_webrtc_upload: handlePrepareWebRtcUpload,
  rti_inspect_take: handleInspectTake,
  rti_get_job_status: handleGetJobStatus,
  rti_list_takes: handleListTakes,
  rti_get_asset: handleGetAsset,
  rti_extract_continuation: handleExtractContinuation,
  rti_stitch_takes: handleStitchTakes,
  rti_cancel_job: handleCancelJob,
  rti_generate_timeline: handleGenerateTimeline,
  rti_render_widget: handleRenderWidget
};

export async function executeMcpTool(
  db: RtiDatabase,
  baseUrl: string,
  toolName: string,
  args: Record<string, unknown> = {},
  authOrTenantId: AuthContext | string = 'default-tenant'
): Promise<unknown> {
  const handler = TOOL_HANDLERS[toolName];
  if (!handler) {
    throw new Error(`Unknown MCP tool: ${toolName}`);
  }
  const toolDef = TOOL_SCHEMA_MAP.get(toolName);
  if (toolDef) {
    const validationErr = validateToolArgs(toolDef.inputSchema, args);
    if (validationErr) {
      throw new Error(validationErr);
    }
  }
  const auth = toAuthContext(authOrTenantId);
  return handler({ db, baseUrl, auth, tenantId: auth.tenantId }, args);
}

const dispatchMcpJsonRpc = createMcpJsonRpcHandler<{
  db: RtiDatabase;
  baseUrl: string;
  auth: AuthContext;
}>({
  serverName: 'rti-mcp-server',
  serverVersion: '1.0.0',
  tools: MCP_TOOLS,
  resources: MCP_RESOURCES,
  executeTool: (ctx, toolName, toolArgs) =>
    executeMcpTool(ctx.db, ctx.baseUrl, toolName, toolArgs, ctx.auth),
  readResource: (ctx, uriRaw) => {
    const uri = uriRaw.trim();
    if (!uri) {
      throw new Error('params.uri is required for resources/read');
    }
    if (uri === 'rti://runners') {
      return {
        uri,
        mimeType: 'application/json',
        text: JSON.stringify(ctx.db.listRunners(ctx.auth.tenantId), null, 2)
      };
    }
    if (uri === 'rti://takes') {
      return {
        uri,
        mimeType: 'application/json',
        text: JSON.stringify(ctx.db.listTakes(ctx.auth.tenantId), null, 2)
      };
    }
    if (uri === 'rti://catalog') {
      return {
        uri,
        mimeType: 'application/json',
        text: JSON.stringify(
          { policy: 'ONLY .safetensors model weights are permitted.', models: SAFETENSORS_MODEL_CATALOG },
          null,
          2
        )
      };
    }
    if (uri.startsWith('rti://takes/')) {
      const takeId = uri.slice('rti://takes/'.length);
      const take = ctx.db.getTake(takeId, ctx.auth.tenantId);
      if (!take) {
        throw new Error(`Take not found: ${takeId}`);
      }
      return {
        uri,
        mimeType: 'application/json',
        text: JSON.stringify(take, null, 2)
      };
    }
    throw new Error(`Unknown resource URI: ${uri}`);
  }
});

export async function handleMcpJsonRpc(
  db: RtiDatabase,
  baseUrl: string,
  rpcRequest: Record<string, unknown>,
  auth: AuthContext = { uid: 'local-user', tenantId: 'default-tenant', isTestAuth: true }
): Promise<Record<string, unknown>> {
  return dispatchMcpJsonRpc({ db, baseUrl, auth }, rpcRequest);
}
