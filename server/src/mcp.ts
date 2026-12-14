import {
  applyProfileAudioPolicy,
  AudioPolicyMode,
  RtiDatabase,
  validatePromptAgainstProfile,
  validateSafetensorsPolicy
} from './db.js';
import {
  ClipTransitionType,
  ClipTrimOptions,
  extractContinuationState,
  extractThumbnailFrame,
  normalizeClipTransition,
  probeClipInfo,
  resolveAssetPath,
  ScoreMuteRange,
  stitchVideoFiles,
  VALID_CLIP_TRANSITIONS
} from './stitcher.js';
import {
  renderSequenceStitcherWidget,
  renderTakeConfigWidget,
  renderTakePlayerWidget,
  renderTimelineWidget,
  TimelineShotItem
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
    family: 'MiniMax H3 Video+Audio (T2VA / FL2VA)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot safetensors bundle',
    files: [
      'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
      'minimax_h3_video_vae_int8_convrot.safetensors',
      'minimax_h3_audio_vae_fp32.safetensors',
      'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
    ],
    capabilities: ['text-to-video-audio', 'first-last-frame-conditioning', 'native-speech-audio']
  },
  {
    model_id: 'minimax-h3-pi-4step-dwd-int8.safetensors',
    family: 'Lakonik pi-H3 4-Step DWD (High-Fidelity MiniMax H3 without Video VAE Decoder)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot base + pi-H3 4-step DWD INT8 ConvRot adapter safetensors',
    files: [
      'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
      'pi_h3_4step_dwd_adapter_int8_convrot.safetensors',
      'minimax_h3_audio_vae_fp32.safetensors',
      'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
    ],
    capabilities: [
      '4-step-dwd-video-audio',
      'high-fidelity-cinema',
      'text-to-video-audio',
      'first-last-frame-conditioning',
      'native-speech-audio',
      'decoder-free-video',
      'dual-head-latent-continuation',
      'movieroll-context-noise',
      'hierakv-sink-recent',
      'multidiffusion-long-take'
    ]
  },
  {
    model_id: 'minimax-h3-pi-2step-dwd-int8.safetensors',
    family: 'Lakonik pi-H3 2-Step DWD (MiniMax H3 without Video VAE Decoder)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot base + pi-H3 2-step DWD INT8 ConvRot adapter safetensors',
    files: [
      'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
      'pi_h3_2step_dwd_adapter_int8_convrot.safetensors',
      'minimax_h3_audio_vae_fp32.safetensors',
      'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
    ],
    capabilities: [
      '2-step-dwd-video-audio',
      'text-to-video-audio',
      'first-last-frame-conditioning',
      'native-speech-audio',
      'decoder-free-video'
    ]
  },
  {
    model_id: 'minimax-h3-ref2va-int8.safetensors',
    family: 'MiniMax H3 Ref2VA Multi-Reference Video+Audio',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot safetensors bundle',
    files: [
      'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
      'minimax_h3_video_vae_int8_convrot.safetensors',
      'minimax_h3_audio_vae_fp32.safetensors',
      'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
    ],
    capabilities: ['reference-to-video-audio', 'multi-image-reference', 'reference-voice-lipsync', 'native-speech-audio']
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
    model_id: 'ace-music-v1-flash.safetensors',
    family: 'ACE Music V1 Flash Music Generator (48 kHz Stereo · Default)',
    weights_format: 'safetensors',
    quantization: 'BF16 Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT + EAR_VAE2 SpecDecoder safetensors bundle',
    files: [
      'lm/model.safetensors',
      'lm/loop/weights.safetensors',
      'dit/weights.safetensors',
      'decoder/weights.safetensors'
    ],
    capabilities: [
      'text-to-music',
      '48khz-stereo-music',
      'instrumental-score',
      'vocal-song-synthesis',
      'abc-musical-score',
      'streaming-windows'
    ]
  },
  {
    model_id: 'ace-step-1.5-turbo.safetensors',
    family: 'ACE-Step 1.5 Turbo Music Generator (48 kHz Stereo)',
    weights_format: 'safetensors',
    quantization: 'BF16 Turbo DiT + Qwen3-Embedding-0.6B + FP32 AutoencoderOobleck safetensors bundle',
    files: [
      'acestep_v15_turbo.safetensors',
      'acestep_qwen3_embedding_0.6b.safetensors',
      'acestep_oobleck_vae.safetensors'
    ],
    capabilities: [
      'text-to-music',
      '48khz-stereo-music',
      'instrumental-score',
      'vocal-song-synthesis',
      'reference-timbre-conditioning'
    ]
  },
  {
    model_id: 'seedvr2-3b-int8-convrot.safetensors',
    family: 'SeedVR2 3B Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot 3B NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
    files: [
      'seedvr2_3b_int8_convrot.safetensors',
      'seedvr2_ema_vae_fp16.safetensors'
    ],
    capabilities: [
      'video-super-resolution',
      'image-super-resolution',
      '1-step-diffusion-restoration',
      'wavelet-color-fix'
    ]
  },
  {
    model_id: 'seedvr2-7b-int8-convrot.safetensors',
    family: 'SeedVR2 7B Studio Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot 7B NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
    files: [
      'seedvr2_7b_int8_convrot.safetensors',
      'seedvr2_ema_vae_fp16.safetensors'
    ],
    capabilities: [
      'video-super-resolution',
      'image-super-resolution',
      '1-step-diffusion-restoration',
      'wavelet-color-fix'
    ]
  },
  {
    model_id: 'seedvr2-7b-sharp-int8-convrot.safetensors',
    family: 'SeedVR2 7B Sharp Video & Image Super-Resolution (Comfy-Org/SeedVR2)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot 7B Sharp NaDiT + FP16 3D Causal EMA VAE safetensors bundle',
    files: [
      'seedvr2_7b_sharp_int8_convrot.safetensors',
      'seedvr2_ema_vae_fp16.safetensors'
    ],
    capabilities: [
      'video-super-resolution',
      'image-super-resolution',
      'crisp-detail-restoration',
      '1-step-diffusion-restoration',
      'wavelet-color-fix'
    ]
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
    model_id: 'sensenova-u1.6-int8-convrot.safetensors',
    family: 'SenseNova-U1.6 8B MoT Unified Image Gen & Editing (Apache 2.0)',
    weights_format: 'safetensors',
    quantization: 'INT8 ConvRot W8A8 (18.9 GB) + optional 4-step / 8-step distilled LoRA safetensors',
    files: [
      'SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors',
      'SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors',
      'SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors'
    ],
    capabilities: [
      'text-to-image',
      'image-editing',
      'multi-reference-editing',
      '4k-native-resolution',
      '4-step-turbo-lora',
      '8-step-fast-lora',
      'vae-free-mot'
    ]
  },
  {
    model_id: 'sensenova-u1.6-fp8-e4m3fn.safetensors',
    family: 'SenseNova-U1.6 8B MoT FP8 W8A8 Image Gen & Editing (Apache 2.0)',
    weights_format: 'safetensors',
    quantization: 'FP8 E4M3FN W8A8 (18.9 GB) safetensors',
    files: ['SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors'],
    capabilities: ['text-to-image', 'image-editing', 'multi-reference-editing', '4k-native-resolution', 'vae-free-mot']
  },
  {
    model_id: 'sensenova-u1.6-bf16.safetensors',
    family: 'SenseNova-U1.6 8B MoT Full BF16 Image Gen & Editing (Apache 2.0)',
    weights_format: 'safetensors',
    quantization: 'BF16 Consolidated (35.1 GB) or 8-shard HF safetensors',
    files: ['SenseNova-U1.6-BF16.safetensors'],
    capabilities: ['text-to-image', 'image-editing', 'multi-reference-editing', '4k-native-resolution', 'vae-free-mot']
  },
  {
    model_id: 'sensenova-u1.5-8b-mot-tailsteer.safetensors',
    family: 'SenseNova-U1.5 8B MoT TailSteer Multi-Turn Image Editing (Apache 2.0)',
    weights_format: 'safetensors',
    quantization: 'BF16 sharded safetensors',
    files: ['SenseNova-U1.5-8B-MoT-TailSteer'],
    capabilities: ['image-editing', 'multi-turn-editing', 'multi-reference-editing', 'vae-free-mot']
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
            'Detailed continuous visual & audio prompt describing one coherent camera shot (use separate takes + rti_extract_continuation for multi-shot sequences).'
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
        seed: {
          type: 'integer',
          description: 'Optional deterministic seed for visual style consistency across chained takes'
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
        reference_audio_tail_path: {
          type: 'string',
          description: 'Optional trailing ~0.25s WAV audio tail from previous take for seamless SFX/room-tone continuity'
        },
        first_frame_path: {
          type: 'string',
          description: 'Optional initial frame image/video path for seamless shot continuation'
        },
        last_frame_path: {
          type: 'string',
          description: 'Optional final frame image/video path for first-last-frame-to-video (FL2VA / pi-H3 DWD) conditioning'
        },
        context_noise_sigma: {
          type: 'number',
          description:
            'MovieRoll P5 context noise sigma (0.0–0.25) applied to clean visual history latents while pinning AdaLN timestep at 0.999 to suppress long-horizon drift (recommended 0.02–0.05 on chained clips).'
        },
        latent_tail_path: {
          type: 'string',
          description:
            'Dual-head zero-roundtrip continuation: `.safetensors` latent tail asset ID from previous take (bypasses H.264 + Video VAE re-encoding).'
        },
        latent_tail_frames: {
          type: 'integer',
          description:
            'Modulo-5 aligned trailing frames to condition from latent_tail_path (`5` = 2 latents / 0.21s default, or `22` = 7 latents / 0.92s).'
        },
        emit_latent_tail: {
          type: 'boolean',
          description:
            'Save a `.safetensors` dual-head latent tail checkpoint alongside the output MP4 (default: true for pi-H3 DWD).'
        },
        sink_frame_path: {
          type: 'string',
          description:
            'MovieRoll Sink+Recent: immutable Shot-0 anchor image or `.safetensors` checkpoint locking long-horizon character/set identity.'
        },
        mid_anchor_paths: {
          type: 'array',
          items: { type: 'string' },
          description:
            'MovieRoll HieraKV: optional event-middle anchor images or `.safetensors` checkpoints attended by shallow blocks only.'
        },
        hierakv_shallow_blocks: {
          type: 'integer',
          description:
            'MovieRoll HieraKV shallow block cutoff (1–49; default 6 when mid_anchor_paths is provided). Deep blocks drop mid-anchors to attend only to {Sink, Recent}.'
        },
        window_prompts: {
          type: 'array',
          items: { type: 'string' },
          description:
            'Continuous MultiDiffusion: optional ordered per-window event prompts for uninterrupted >15s single-take videos.'
        },
        window_overlap_sec: {
          type: 'number',
          description:
            'Continuous MultiDiffusion: raised-cosine overlap duration in seconds between adjacent windows (default 2.33s, snapped to modulo-5 latent boundaries).'
        },
        enable_scene_cuts: {
          type: 'boolean',
          description: 'Allow internal scene cuts on non-continuation takes (default: false — single continuous camera shot)'
        },
        duration_sec: {
          type: 'number',
          description:
            'Optional target clip duration in seconds (5.0s–15.0s native MiniMax H3; 16.0s–60.0s via continuous MultiDiffusion on pi-H3; 10.0s–600.0s on ACE-Step 1.5 music)'
        },
        lyrics: {
          type: 'string',
          description:
            'Optional lyrics for ACE-Step 1.5 music generation (omit or pass "[Instrumental]" for pure orchestral/cinematic scores)'
        },
        bpm: {
          type: 'integer',
          description: 'Optional tempo in BPM (30–300) for ACE-Step 1.5 music generation'
        },
        keyscale: {
          type: 'string',
          description: 'Optional musical key & mode (e.g. "D minor", "C major", "F# minor") for ACE-Step 1.5'
        },
        timesignature: {
          type: 'string',
          description: 'Optional time signature ("2", "3", "4", "6") for ACE-Step 1.5'
        },
        vocal_language: {
          type: 'string',
          description: 'Optional vocal language code (e.g. "en", "zh", or "unknown" for instrumental) for ACE-Step 1.5'
        },
        shift: {
          type: 'number',
          description: 'Optional flow-matching shift (1.0, 2.0, or 3.0; default 3.0) for ACE-Step 1.5 Turbo'
        },
        infer_method: {
          type: 'string',
          enum: ['ode', 'sde'],
          description: 'Optional sampling method for ACE-Step 1.5 ("ode" default, or "sde")'
        },
        steps: {
          type: 'integer',
          description:
            'Optional denoising step count (default: 4 for minimax-h3-pi-4step-dwd-int8.safetensors, 2 for minimax-h3-pi-2step-dwd-int8.safetensors, 20 for standard MiniMax H3; 1-50 supported)'
        },
        enable_video: {
          type: 'boolean',
          description: 'Generate video frames (default: true; set false for audio-only speech synthesis takes)'
        },
        enable_speech: {
          type: 'boolean',
          description: 'Generate dialogue/speech audio track (default: false)'
        },
        speech_prompt: {
          type: 'string',
          description:
            'Spoken dialogue text when enable_speech is true. For Ming 3.0 TTS, supports trained inline paralinguistic tags ([Breathing], [Laughter], [Sigh], [Cough], [Uhm], [Surprise-ah], [Surprise-oh], [Dissatisfaction-hnn], [Confirmation-en], [Question-ei], [Question-ah], [Question-en], [Question-oh], [Question-huh]). Use normal casing with punctuation/pauses rather than ALL-CAPS for clean emphasis.'
        },
        speech_speed: {
          type: 'string',
          enum: ['slow', 'medium', 'fast'],
          description:
            'Native Ming 3.0 TTS speaking speed preset (maps to trained "语速": "慢速" | "中速" | "快速"). Works with zero-shot reference audio cloning and built-in voices.'
        },
        speed: {
          type: 'number',
          description:
            'Optional fine-grained numeric tempo multiplier (0.25 to 4.0, e.g. 0.85 for slower cadence, 1.0 = normal). Can be combined with speech_speed for extra-slow delivery.'
        },
        speech_pitch: {
          type: 'string',
          enum: ['low', 'medium', 'high'],
          description: 'Native Ming 3.0 TTS pitch preset (maps to trained "基频": "低" | "中" | "高").'
        },
        speech_volume: {
          type: 'string',
          enum: ['low', 'medium', 'high'],
          description: 'Native Ming 3.0 TTS volume preset (maps to trained "音量": "低" | "中" | "高").'
        },
        emotion: {
          type: 'string',
          description:
            'Optional Ming 3.0 TTS emotion label (e.g. "happy", "sad", "angry", "surprised", "fearful", "disgusted", "calm", "neutral", or custom label).'
        },
        speech_style: {
          type: 'string',
          description:
            'Optional Ming 3.0 TTS delivery style ("风格") that works alongside zero-shot reference audio cloning (e.g. "slow deliberate campaign speech").'
        },
        voice_id: {
          type: 'string',
          enum: ['US_Emma', 'US_James', 'UK_George', 'UK_Charlotte', 'US_Stella'],
          description:
            'Built-in Ming 3.0 TTS voice preset when not using reference_audio_path for zero-shot cloning.'
        },
        reference_text: {
          type: 'string',
          description:
            'Optional exact transcript of reference_audio_path to enable acoustic prompt-latent continuation during Ming 3.0 zero-shot voice cloning.'
        },
        voice_description: {
          type: 'string',
          description:
            'Optional free-form voice/delivery description (Director Mode when no reference_audio_path/voice_id, or folded into "风格" when cloning with reference_audio_path).'
        },
        quant: {
          type: 'string',
          description: 'Optional .safetensors quantization profile identifier (e.g. int8, fp8, fp16, fp32)'
        },
        profile_id: {
          type: 'string',
          description:
            'Optional Continuity Profile ID (created via rti_upsert_profile). Enforces forbidden_terms guardrails, diegetic_only audio policy (`non_diegetic_music: N/A`), and optional default_seed.'
        }
      }
    }
  },
  {
    name: 'rti_generate_music',
    description:
      'Generate a cohesive 48 kHz stereo soundtrack, cinematic score, or vocal song using the pure-Rust Candle ACE-Step 1.5 Turbo model (`ace-step-1.5-turbo.safetensors`). Use this for ALL music generation instead of relying on MiniMax-H3 background music; mix the resulting WAV under video takes via rti_stitch_takes (`score_audio_asset_id`).',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        label: { type: 'string', description: 'Human-readable track title (e.g., "The Last Orbit - Main Score")' },
        prompt: {
          type: 'string',
          description:
            'Rich musical caption describing instrumentation, atmosphere, dynamics, genre, texture, and emotional arc'
        },
        lyrics: {
          type: 'string',
          description: 'Optional lyrics; omit or pass "[Instrumental]" for pure instrumental film scores'
        },
        duration_sec: {
          type: 'number',
          description: 'Target music track duration in seconds (10.0 to 600.0; default: 60.0)'
        },
        bpm: {
          type: 'integer',
          description: 'Optional tempo in BPM (30 to 300)'
        },
        keyscale: {
          type: 'string',
          description: 'Optional musical key & scale (e.g., "D minor", "C minor", "A minor")'
        },
        timesignature: {
          type: 'string',
          description: 'Optional time signature ("2", "3", "4", or "6")'
        },
        vocal_language: {
          type: 'string',
          description: 'Optional vocal language code (defaults to "unknown" for instrumental, "en" for lyrics)'
        },
        shift: {
          type: 'number',
          description: 'Flow-matching shift (1.0, 2.0, or 3.0; default: 3.0)'
        },
        infer_method: {
          type: 'string',
          enum: ['ode', 'sde'],
          description: 'Sampling method ("ode" default, or "sde")'
        },
        seed: {
          type: 'integer',
          description: 'Optional deterministic seed for reproducible music generation'
        },
        reference_audio_path: {
          type: 'string',
          description: 'Optional reference audio WAV filename for timbre conditioning'
        },
        runner_id: {
          type: 'string',
          description: 'Optional specific runner ID with ace-step-1.5 installed'
        }
      }
    }
  },
  {
    name: 'rti_upscale_take',
    description:
      'Upscale and restore a generated video or image take using the pure-Rust Candle SeedVR2 1-step diffusion super-resolution model (`Comfy-Org/SeedVR2`, strictly `.safetensors`-only, zero Python). Accepts either `source_take_id` or `source_asset_id` and preserves the original audio track for video takes.',
    inputSchema: {
      type: 'object',
      properties: {
        source_take_id: {
          type: 'string',
          description: 'ID of an existing completed RTI take whose video or image asset should be upscaled'
        },
        source_asset_id: {
          type: 'string',
          description: 'Direct asset filename (e.g., "minimax_h3_...mp4" or "frame_...png") to upscale'
        },
        label: {
          type: 'string',
          description: 'Human-readable label for the upscaled output take'
        },
        model_id: {
          type: 'string',
          description:
            'SeedVR2 .safetensors variant (default: "seedvr2-3b-int8-convrot.safetensors"; options: "seedvr2-3b-int8-convrot.safetensors", "seedvr2-3b-fp8-e4m3fn.safetensors", "seedvr2-3b-fp16.safetensors", "seedvr2-7b-int8-convrot.safetensors", "seedvr2-7b-sharp-int8-convrot.safetensors", "seedvr2-7b-fp16.safetensors")'
        },
        upscale_factor: {
          type: 'number',
          description: 'Spatial upscale multiplier (1.0 to 4.0; default: 2.0)'
        },
        target_resolution: {
          type: 'integer',
          description: 'Optional target short-side resolution in pixels (e.g., 1080, 1440, or 2160 for 4K; overrides upscale_factor)'
        },
        aspect_ratio: {
          type: 'string',
          description:
            'Optional target output aspect ratio (e.g., "16:9" to center-crop & conform to exact 16:9 widescreen such as 3840x2160 4K or 1920x1080 1080p)'
        },
        tile_size: {
          type: 'integer',
          description: 'Spatial tile size in pixels for constant-VRAM 4K/8K tiled restoration (default: 768)'
        },
        tile_overlap: {
          type: 'integer',
          description: 'Feathered overlap between adjacent spatial tiles in pixels (default: 64)'
        },
        color_fix: {
          type: 'string',
          enum: ['wavelet', 'adain', 'none'],
          description: 'Color preservation method applied after VAE decode (default: "wavelet")'
        },
        batch_size: {
          type: 'integer',
          description: 'Temporal frames per chunk (4k+1 aligned, up to 97 with causal VAE slicing, e.g., 13, 21, 33, 41, 49, 65, 97; default: 5)'
        },
        temporal_overlap: {
          type: 'integer',
          description: 'Overlapping frames blended with raised-cosine cross-fade between adjacent chunks to eliminate temporal pops (default: 4; 5 or 9 aligns 4k+1 chunks on exact 4-frame latent strides)'
        },
        steps: {
          type: 'integer',
          description: 'Diffusion steps (default: 1 for SeedVR2 1-step distillation)'
        },
        seed: {
          type: 'integer',
          description: 'Optional deterministic seed'
        },
        runner_id: {
          type: 'string',
          description: 'Optional specific runner ID with SeedVR2 weights installed'
        }
      }
    }
  },
  {
    name: 'rti_generate_image',
    description:
      'Generate a still image (up to native 4K 4096x4096) using the pure-Rust Candle SenseNova-U1.6-8B-MoT unified Mixture-of-Transformers (NEO-unify, VAE-free, Apache 2.0, zero Python, strictly .safetensors-only). Supports 4-step and 8-step distilled .safetensors LoRAs for ultra-fast keyframe & concept-art synthesis.',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: {
          type: 'string',
          description: 'Detailed image generation prompt (English or Chinese; supports explicit rendered text in quotes)'
        },
        label: {
          type: 'string',
          description: 'Human-readable image title (e.g., "KF01 - Orbital Pod Awakening")'
        },
        model_id: {
          type: 'string',
          description:
            'SenseNova .safetensors variant (default: "sensenova-u1.6-int8-convrot.safetensors"; options: "sensenova-u1.6-int8-convrot.safetensors", "sensenova-u1.6-fp8-e4m3fn.safetensors", "sensenova-u1.6-bf16.safetensors")'
        },
        fast_lora: {
          type: 'string',
          enum: ['4step', '8step', 'none'],
          description:
            'Optional distilled .safetensors LoRA preset ("4step" = 4 steps CFG 1.0, "8step" = 8 steps CFG 1.0, "none" = 50-step base CFG 4.0)'
        },
        lora_strength: {
          type: 'number',
          description: 'Optional LoRA merge strength multiplier (0.0 to 2.0; default: 1.0)'
        },
        aspect_ratio: {
          type: 'string',
          description: 'Target aspect ratio when width/height are omitted (e.g., "16:9", "1:1", "9:16", "3:2", "4:3", "21:9", "2.39:1")'
        },
        width: {
          type: 'integer',
          description: 'Explicit output width in pixels (snapped to 32px cell grid, 256 to 4096)'
        },
        height: {
          type: 'integer',
          description: 'Explicit output height in pixels (snapped to 32px cell grid, 256 to 4096)'
        },
        pixel_budget: {
          type: 'integer',
          description: 'Target pixel budget when using aspect_ratio (default: 1048576 = 1024x1024; supports up to 16777216 = 4096x4096)'
        },
        steps: {
          type: 'integer',
          description: 'Flow-matching Euler denoising steps (auto: 4 for 4step LoRA, 8 for 8step LoRA, 50 for base)'
        },
        cfg_scale: {
          type: 'number',
          description: 'Text classifier-free guidance scale (auto: 1.0 with distilled LoRA, 4.0 for base)'
        },
        cfg_norm: {
          type: 'string',
          enum: ['none', 'global', 'channel', 'cfg_zero_star'],
          description: 'Optional CFG norm rescaling mode (default: "none")'
        },
        timestep_shift: {
          type: 'number',
          description: 'Flow-matching timestep shift factor (default: 3.0)'
        },
        seed: {
          type: 'integer',
          description: 'Optional deterministic seed'
        },
        runner_id: {
          type: 'string',
          description: 'Optional specific runner ID with SenseNova-U1.6 weights installed'
        }
      }
    }
  },
  {
    name: 'rti_edit_image',
    description:
      'Edit an existing image or synthesize a new composition conditioned on 1 or more reference images (Image-1, Image-2, ...) using pure-Rust Candle SenseNova-U1.6-8B-MoT (zero Python, strictly .safetensors-only). Supports instruction-following edits, relighting, wardrobe/object changes, subject transfer, and multi-turn TailSteer editing.',
    inputSchema: {
      type: 'object',
      required: ['prompt'],
      properties: {
        prompt: {
          type: 'string',
          description:
            'Editing instruction describing what to change and what to preserve (for multiple references, refer to Image-1, Image-2, etc.)'
        },
        source_take_id: {
          type: 'string',
          description: 'ID of an existing completed RTI image take to edit as primary input (Image-1)'
        },
        source_asset_id: {
          type: 'string',
          description: 'Direct asset filename (e.g., "sensenova_...png" or "frame_...png") to edit as primary input (Image-1)'
        },
        reference_image_paths: {
          type: 'array',
          items: { type: 'string' },
          description: 'Ordered array of 1+ reference image asset filenames/paths (Image-1, Image-2, ...) for single or multi-reference editing'
        },
        label: {
          type: 'string',
          description: 'Human-readable title for the edited image take'
        },
        model_id: {
          type: 'string',
          description:
            'SenseNova .safetensors variant (default: "sensenova-u1.6-int8-convrot.safetensors"; also supports "sensenova-u1.6-fp8-e4m3fn.safetensors", "sensenova-u1.6-bf16.safetensors", "sensenova-u1.5-8b-mot-tailsteer.safetensors")'
        },
        fast_lora: {
          type: 'string',
          enum: ['4step', '8step', 'none'],
          description: 'Optional distilled .safetensors LoRA preset ("4step", "8step", or "none")'
        },
        lora_strength: {
          type: 'number',
          description: 'Optional LoRA strength multiplier (0.0 to 2.0; default: 1.0)'
        },
        aspect_ratio: {
          type: 'string',
          description: 'Optional output aspect ratio (omit to preserve source image aspect ratio)'
        },
        width: {
          type: 'integer',
          description: 'Optional explicit output width (snapped to 32px cell grid)'
        },
        height: {
          type: 'integer',
          description: 'Optional explicit output height (snapped to 32px cell grid)'
        },
        pixel_budget: {
          type: 'integer',
          description: 'Target pixel budget (default: 1048576 = 1024x1024; supports up to 4096x4096)'
        },
        steps: {
          type: 'integer',
          description: 'Flow-matching Euler denoising steps (auto: 4 for 4step LoRA, 8 for 8step LoRA, 50 for base)'
        },
        cfg_scale: {
          type: 'number',
          description: 'Text guidance scale (auto: 1.0 with distilled LoRA, 4.0 for base)'
        },
        img_cfg_scale: {
          type: 'number',
          description: 'Optional image CFG scale (default: 1.0; values > 1.0 enable dual image+text CFG)'
        },
        cfg_norm: {
          type: 'string',
          enum: ['none', 'global', 'channel', 'cfg_zero_star'],
          description: 'Optional CFG norm rescaling mode (default: "none")'
        },
        timestep_shift: {
          type: 'number',
          description: 'Flow-matching timestep shift factor (default: 3.0)'
        },
        seed: {
          type: 'integer',
          description: 'Optional deterministic seed'
        },
        runner_id: {
          type: 'string',
          description: 'Optional specific runner ID with SenseNova-U1.6 weights installed'
        }
      }
    }
  },
  {
    name: 'rti_upsert_profile',
    description:
      'Create or update a persistent Continuity Profile (character/set bible, forbidden terms guardrail, diegetic-only audio policy, reference images, voice ref, default seed) to prevent character, set, and audio drift across multi-take projects.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: { type: 'string', description: 'Stable profile slug/ID (e.g. "the-last-orbit-v2")' },
        name: { type: 'string', description: 'Human-readable profile title' },
        character_bible: { type: 'string', description: 'Canonical character appearance, wardrobe, and voice notes' },
        set_bible: { type: 'string', description: 'Canonical set/environment geometry and lighting notes' },
        audio_policy: {
          type: 'string',
          enum: ['default', 'diegetic_only'],
          description:
            'When "diegetic_only", prompts automatically enforce zero background music/score so takes stitch cleanly beneath a unified master score bed.'
        },
        forbidden_terms: {
          type: 'array',
          items: { type: 'string' },
          description: 'Words/phrases rejected in rti_generate_take when using this profile (e.g. ["cockpit", "pilot", "controls"])'
        },
        reference_image_paths: {
          type: 'array',
          items: { type: 'string' },
          description: 'Canonical reference image asset IDs/paths for character & set anchors'
        },
        voice_ref_audio: {
          type: 'string',
          description: 'Optional canonical voice reference WAV asset ID/path'
        },
        default_seed: {
          type: 'integer',
          description: 'Optional default deterministic seed'
        }
      }
    }
  },
  {
    name: 'rti_get_profile',
    description: 'Fetch a Continuity Profile by ID.',
    inputSchema: {
      type: 'object',
      required: ['id'],
      properties: {
        id: { type: 'string', description: 'Profile ID' }
      }
    }
  },
  {
    name: 'rti_list_profiles',
    description: 'List all saved Continuity Profiles for the workspace.',
    inputSchema: {
      type: 'object',
      properties: {}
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
      'Retrieve playback URL and local file path for a completed take or asset_id.',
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
      'Stitch an ordered list of preferred take IDs or asset filenames into a single rendered master MP4 via FFmpeg, and return the new master Take and asset URL.',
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
              trim_end: { type: 'number' },
              transition: {
                type: 'string',
                enum: [...VALID_CLIP_TRANSITIONS],
                description:
                  'Per-cut transition INTO this clip from the preceding clip. Prefer cinema cuts ("cut" with dedup_first_frame: true) or motivated dissolves ("dissolve", "smoothleft", "wipeleft") rather than generic fadeblack.'
              },
              transition_duration_sec: {
                type: 'number',
                description: 'Overlap duration in seconds for non-cut transitions (default: 0.5)'
              },
              dedup_first_frame: {
                type: 'boolean',
                description: 'Trim 1 frame (0.042s) from the start of chained I2VA takes to eliminate 1-frame freeze seams'
              },
              mute_audio: {
                type: 'boolean',
                description:
                  'Replace this clip’s audio with digital silence (use true on vacuum space shots, title cards, or non-dialogue visuals scored by ACE-Step 1.5 so H3 ambient noise cannot compete or trigger false ducking)'
              }
            }
          },
          description: 'Optional array of clips with per-clip trim handles, per-cut transitions, and chained-take frame de-duplication'
        },
        label: {
          type: 'string',
          description: 'Title for the stitched master take (default: "Stitched Master Cut")'
        },
        transition: {
          type: 'string',
          enum: [...VALID_CLIP_TRANSITIONS, 'crossfade'],
          description: 'Default transition mode between clips when per-clip transition is omitted (default: "cut")'
        },
        crossfade_duration_sec: {
          type: 'number',
          description: 'Default overlap duration in seconds for non-cut transitions'
        },
        normalize_audio: {
          type: 'boolean',
          description: 'Apply per-clip EBU R128 loudness normalization (loudnorm) so diegetic audio levels match smoothly across takes'
        },
        audio_micro_fade_sec: {
          type: 'number',
          description: 'De-click audio micro-fade (seconds, default: 0.035) at hard-cut seams while preserving exact 0.000s A/V sync'
        },
        score_audio_asset_id: {
          type: 'string',
          description: 'Optional asset filename or take ID (e.g. from rti_generate_music / ACE-Step 1.5) for a continuous master score bed WAV/MP3 mixed underneath diegetic audio'
        },
        score_volume_db: {
          type: 'number',
          description: 'Gain in dB for the score bed (default: -10)'
        },
        ducking: {
          type: 'boolean',
          description: 'Sidechain-duck the score bed whenever diegetic dialogue/SFX peaks (default: true when score_audio_asset_id is set)'
        },
        score_mute_ranges: {
          type: 'array',
          items: {
            type: 'object',
            required: ['start_sec', 'end_sec'],
            properties: {
              start_sec: { type: 'number', description: 'Timeline start timestamp in seconds where score drops silent' },
              end_sec: { type: 'number', description: 'Timeline end timestamp in seconds where score resumes' }
            }
          },
          description: 'Optional timeline intervals where the master score drops to complete silence (e.g. dramatic smash-cut to cold room silence)'
        },
        upscale_4k_16_9: {
          type: 'boolean',
          description:
            'When true, automatically queues a pure-Rust Candle SeedVR2 16:9 4K (3840x2160) super-resolution & widescreen conversion job on the stitched master video.'
        },
        upscale_with_seedvr2: {
          type: 'boolean',
          description:
            'When true, automatically queues a SeedVR2 upscale job on the stitched master video using upscale_target_resolution / upscale_aspect_ratio / upscale_model_id.'
        },
        upscale_model_id: {
          type: 'string',
          description: 'SeedVR2 .safetensors variant for post-stitch upscaling (default: "seedvr2-3b-int8-convrot.safetensors")'
        },
        upscale_target_resolution: {
          type: 'integer',
          description: 'Target short-side resolution for post-stitch SeedVR2 upscale (e.g. 2160 for 4K, 1080 for 1080p)'
        },
        upscale_aspect_ratio: {
          type: 'string',
          description: 'Target aspect ratio for post-stitch SeedVR2 upscale (e.g. "16:9" for 3840x2160 4K)'
        },
        upscale_tile_size: {
          type: 'integer',
          description: 'Spatial tile size in pixels for 4K tiled SeedVR2 restoration (default: 768)'
        },
        upscale_color_fix: {
          type: 'string',
          enum: ['wavelet', 'adain', 'none'],
          description: 'Color preservation method for post-stitch SeedVR2 upscale (default: "wavelet")'
        },
        upscale_runner_id: {
          type: 'string',
          description: 'Optional specific runner ID for the post-stitch SeedVR2 upscale job'
        }
      }
    }
  },
  {
    name: 'rti_extract_continuation',
    description:
      'Extract exact final rendered PNG frame and trailing 0.25s 32 kHz stereo audio WAV from a completed take for seamless shot-to-shot continuation.',
    inputSchema: {
      type: 'object',
      required: ['take_id'],
      properties: {
        take_id: { type: 'string', description: 'Completed take_id or asset filename (e.g. take_xxx.mp4)' },
        tail_audio_sec: {
          type: 'number',
          description: 'Optional trailing audio tail duration in seconds (0.1 to 1.0, default: 0.25)'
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
    name: 'rti_generate_timeline',
    description:
      'Generate an ordered interactive timeline (metadata, probed durations, thumbnails, cumulative timecodes, stitch-ready args, and self-contained HTML widget) from an ordered list of take IDs or asset filenames. Supports sequential playback, live progress for generating shots, 1-click scene continuation, and optional FFmpeg stitching via rti_stitch_takes.',
    inputSchema: {
      type: 'object',
      required: ['take_ids'],
      properties: {
        take_ids: {
          type: 'array',
          items: { type: 'string' },
          description: 'Ordered array of take IDs (or asset filenames) to place on the timeline'
        },
        title: {
          type: 'string',
          description: 'Display title for the timeline (default: "Timeline")'
        },
        transition: {
          type: 'string',
          enum: ['cut', 'crossfade'],
          description: 'Planned transition mode between shots (default: "cut")'
        },
        crossfade_duration_sec: {
          type: 'number',
          description: 'Crossfade overlap duration in seconds when transition is "crossfade" (default: 0.25)'
        }
      }
    }
  },
  {
    name: 'rti_render_widget',
    description:
      'Render a self-contained HTML5 Generative UI widget (take-config, take-player, sequence-stitcher, or timeline) for inline embedding inside chat.',
    inputSchema: {
      type: 'object',
      required: ['widget'],
      properties: {
        widget: {
          type: 'string',
          enum: ['take-config', 'take-player', 'sequence-stitcher', 'timeline'],
          description: 'Widget type to render'
        },
        take_id: { type: 'string', description: 'Optional take_id for take-player' },
        take_ids: {
          type: 'array',
          items: { type: 'string' },
          description: 'Ordered take_ids for timeline or pre-selected take_ids for sequence-stitcher'
        },
        title: { type: 'string', description: 'Optional title for timeline widget' },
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

    case 'rti_upsert_profile': {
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
      const profile = db.upsertProfile({
        id,
        tenant_id: tenantId,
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

    case 'rti_get_profile': {
      const id = String(args.id || '').trim();
      const profile = db.getProfile(id);
      if (!profile) {
        throw new Error(`Continuity Profile '${id}' not found`);
      }
      return { profile };
    }

    case 'rti_list_profiles': {
      const profiles = db.listProfiles(tenantId);
      return { profiles, count: profiles.length };
    }

    case 'rti_generate_music': {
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
      return executeMcpTool(db, baseUrl, 'rti_generate_take', musicArgs, tenantId);
    }

    case 'rti_upscale_take': {
      let sourceAssetId =
        typeof args.source_asset_id === 'string' && args.source_asset_id.trim()
          ? args.source_asset_id.trim()
          : '';
      const sourceTakeId =
        typeof args.source_take_id === 'string' && args.source_take_id.trim()
          ? args.source_take_id.trim()
          : '';
      if (!sourceAssetId && sourceTakeId) {
        const srcTake = db.getTake(sourceTakeId);
        if (!srcTake) {
          throw new Error(`Source take '${sourceTakeId}' not found`);
        }
        if (srcTake.status !== 'completed' || !srcTake.image) {
          throw new Error(`Source take '${sourceTakeId}' is not completed or has no asset`);
        }
        sourceAssetId = srcTake.image;
      }
      if (!sourceAssetId) {
        throw new Error('Either source_take_id or source_asset_id is required for rti_upscale_take');
      }

      const modelId =
        typeof args.model_id === 'string' && args.model_id.trim()
          ? args.model_id.trim()
          : 'seedvr2-3b-int8-convrot.safetensors';
      if (!modelId.toLowerCase().includes('seedvr2')) {
        throw new Error(`rti_upscale_take requires a SeedVR2 .safetensors model_id (got '${modelId}')`);
      }

      const upscaleArgs: Record<string, unknown> = {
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
      };
      return executeMcpTool(db, baseUrl, 'rti_generate_take', upscaleArgs, tenantId);
    }

    case 'rti_generate_image': {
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

      const imageArgs: Record<string, unknown> = {
        ...args,
        prompt,
        model_id: modelId,
        action: 'Generate Image',
        label:
          typeof args.label === 'string' && args.label.trim()
            ? args.label.trim()
            : 'SenseNova-U1.6 Image',
        enable_video: false
      };
      return executeMcpTool(db, baseUrl, 'rti_generate_take', imageArgs, tenantId);
    }

    case 'rti_edit_image': {
      const prompt = String(args.prompt || '').trim();
      if (!prompt) {
        throw new Error('prompt is required for rti_edit_image');
      }
      let primaryAsset =
        typeof args.source_asset_id === 'string' && args.source_asset_id.trim()
          ? args.source_asset_id.trim()
          : '';
      const sourceTakeId =
        typeof args.source_take_id === 'string' && args.source_take_id.trim()
          ? args.source_take_id.trim()
          : '';
      if (!primaryAsset && sourceTakeId) {
        const srcTake = db.getTake(sourceTakeId);
        if (!srcTake) {
          throw new Error(`Source take '${sourceTakeId}' not found`);
        }
        if (srcTake.status !== 'completed' || !srcTake.image) {
          throw new Error(`Source take '${sourceTakeId}' is not completed or has no image asset`);
        }
        primaryAsset = srcTake.image;
      }

      const refs: string[] = [];
      if (primaryAsset) {
        refs.push(primaryAsset);
      }
      if (Array.isArray(args.reference_image_paths)) {
        for (const item of args.reference_image_paths) {
          const s = String(item || '').trim();
          if (s && !refs.includes(s)) {
            refs.push(s);
          }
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

      const editArgs: Record<string, unknown> = {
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
      };
      return executeMcpTool(db, baseUrl, 'rti_generate_take', editArgs, tenantId);
    }

    case 'rti_generate_take': {
      let prompt = String(args.prompt || '').trim();
      if (!prompt) {
        throw new Error('prompt is required');
      }
      const label = String(args.label || 'Take').trim();
      const modelId = String(args.model_id || 'minimax-h3-fl2va-int8.safetensors');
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
      const profile = profileId ? db.getProfile(profileId) : null;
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

      const policyCheck = validateSafetensorsPolicy({ model_id: modelId, ...args });
      if (!policyCheck.valid) {
        throw new Error(policyCheck.reason);
      }

      const payload: Record<string, unknown> = {
        model_id: modelId,
        weights_format: 'safetensors'
      };
      if (profile) {
        payload.profile_id = profile.id;
      }
      if (typeof args.aspect_ratio === 'string') {
        payload.aspect_ratio = args.aspect_ratio;
      }
      if (typeof args.camera_movement === 'string') {
        payload.camera_movement = args.camera_movement;
      }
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
          modelLower.includes('seedvr2') ||
          isSenseNova
            ? 1
            : 2;
        const maxSteps = isSenseNova ? 100 : 50;
        payload.steps = Math.min(maxSteps, Math.max(minSteps, Math.floor(args.steps)));
      } else if (modelLower.includes('seedvr2')) {
        payload.steps = 1;
      } else if (modelLower.includes('pi-4step-dwd')) {
        payload.steps = 4;
      } else if (modelLower.includes('pi-2step-dwd')) {
        payload.steps = 2;
      } else if (isSenseNova) {
        const fl = typeof args.fast_lora === 'string' ? args.fast_lora.trim().toLowerCase() : '';
        payload.steps = fl === '4step' ? 4 : fl === '8step' ? 8 : 50;
      }
      if (typeof args.width === 'number' && Number.isFinite(args.width)) {
        payload.width = Math.min(4096, Math.max(256, Math.round(args.width)));
      }
      if (typeof args.height === 'number' && Number.isFinite(args.height)) {
        payload.height = Math.min(4096, Math.max(256, Math.round(args.height)));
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
      if (typeof args.lyrics === 'string') {
        payload.lyrics = args.lyrics;
      }
      if (typeof args.bpm === 'number' && Number.isFinite(args.bpm)) {
        payload.bpm = Math.min(300, Math.max(30, Math.round(args.bpm)));
      }
      if (typeof args.keyscale === 'string' && args.keyscale.trim()) {
        payload.keyscale = args.keyscale.trim();
      }
      if (typeof args.timesignature === 'string' && args.timesignature.trim()) {
        payload.timesignature = args.timesignature.trim();
      }
      if (typeof args.vocal_language === 'string' && args.vocal_language.trim()) {
        payload.vocal_language = args.vocal_language.trim();
      }
      if (typeof args.shift === 'number' && Number.isFinite(args.shift)) {
        payload.shift = args.shift;
      }
      if (typeof args.infer_method === 'string' && args.infer_method.trim()) {
        payload.infer_method = args.infer_method.trim();
      }
      if (typeof args.enable_speech === 'boolean') {
        payload.enable_speech = args.enable_speech;
      }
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
      if (typeof args.emotion === 'string' && args.emotion.trim()) {
        payload.emotion = args.emotion.trim();
      }
      if (typeof args.speech_style === 'string' && args.speech_style.trim()) {
        payload.speech_style = args.speech_style.trim();
      }
      if (typeof args.voice_id === 'string' && args.voice_id.trim()) {
        payload.voice_id = args.voice_id.trim();
      }
      if (typeof args.reference_text === 'string' && args.reference_text.trim()) {
        payload.reference_text = args.reference_text.trim();
      }
      if (typeof args.voice_description === 'string' && args.voice_description.trim()) {
        payload.voice_description = args.voice_description.trim();
      }
      if (typeof args.quant === 'string' && args.quant.trim()) {
        payload.quant = args.quant.trim();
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
        job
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
        latent_tail_asset_id: take?.latent_tail_asset_id ?? null,
        latent_tail_url: take?.latent_tail_asset_id
          ? `${baseUrl}/assets/${encodeURIComponent(take.latent_tail_asset_id)}`
          : null
      };
    }

    case 'rti_list_takes': {
      const status = typeof args.status === 'string' ? args.status : undefined;
      const takes = db.listTakes(tenantId, status);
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
        exists_on_disk: Boolean(localPath)
      };
    }

    case 'rti_extract_continuation': {
      const id = String(args.take_id || args.id || '').trim();
      if (!id) {
        throw new Error('take_id is required');
      }
      const take = db.getTake(id);
      const assetName = take?.image || id;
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
        frame_url: `${baseUrl}/assets/${encodeURIComponent(state.frameAssetId)}`,
        audio_tail_asset_id: state.audioTailAssetId,
        audio_tail_path: state.audioTailOutputPath,
        audio_tail_url: state.audioTailAssetId
          ? `${baseUrl}/assets/${encodeURIComponent(state.audioTailAssetId)}`
          : null,
        latent_tail_asset_id: take?.latent_tail_asset_id ?? null,
        latent_tail_url: take?.latent_tail_asset_id
          ? `${baseUrl}/assets/${encodeURIComponent(take.latent_tail_asset_id)}`
          : null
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
          const clipTransition: ClipTransitionType | undefined = normalizeClipTransition(c.transition);
          stitchClips.push({
            file: resolved,
            trimStartSec: typeof c.trim_start === 'number' ? c.trim_start : undefined,
            trimEndSec: typeof c.trim_end === 'number' ? c.trim_end : undefined,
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
        const scoreTake = db.getTake(scoreRef);
        const scoreAsset = scoreTake?.image || scoreRef;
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
      const ducking =
        typeof args.ducking === 'boolean' ? args.ducking : undefined;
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

      const { assetId, outputPath } = await stitchVideoFiles({
        clips: stitchClips,
        transition,
        crossfadeDurationSec,
        normalizeAudio,
        audioMicroFadeSec,
        scoreAudioFile,
        scoreVolumeDb,
        ducking,
        scoreMuteRanges
      });

      const stitchedTake = db.createCompletedTake({
        tenant_id: tenantId,
        label,
        prompt: `Stitched sequence (${resolvedLabels.join(' -> ')})`,
        action: 'Stitch',
        image: assetId
      });

      const want4k169 = Boolean(args.upscale_4k_16_9 ?? args.upscale4k169);
      const wantSeedvr2 = want4k169 || Boolean(args.upscale_with_seedvr2 ?? args.upscaleWithSeedvr2);
      if (wantSeedvr2) {
        const upscaleRes = (await executeMcpTool(
          db,
          baseUrl,
          'rti_upscale_take',
          {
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
          },
          tenantId
        )) as { take: unknown; job: unknown };

        return {
          take: stitchedTake,
          asset_id: assetId,
          asset_url: `${baseUrl}/assets/${encodeURIComponent(assetId)}`,
          local_path: outputPath,
          upscale_take: upscaleRes.take,
          upscale_job: upscaleRes.job
        };
      }

      return {
        take: stitchedTake,
        asset_id: assetId,
        asset_url: `${baseUrl}/assets/${encodeURIComponent(assetId)}`,
        local_path: outputPath
      };
    }

    case 'rti_cancel_job': {
      const id = String(args.id || '');
      return db.cancelJobOrTake(id);
    }

    case 'rti_generate_timeline': {
      const rawIds = Array.isArray(args.take_ids)
        ? args.take_ids.map((v) => String(v || '').trim()).filter(Boolean)
        : [];
      if (rawIds.length === 0) {
        throw new Error('take_ids must be a non-empty ordered array of take IDs or asset filenames.');
      }
      const title =
        typeof args.title === 'string' && args.title.trim().length > 0 ? args.title.trim() : 'Timeline';
      const transition = args.transition === 'crossfade' ? 'crossfade' : 'cut';
      const crossfadeSec =
        typeof args.crossfade_duration_sec === 'number' && Number.isFinite(args.crossfade_duration_sec)
          ? Math.max(0, Math.min(2.0, args.crossfade_duration_sec))
          : 0.25;

      const shots: TimelineShotItem[] = [];
      let cursor = 0;

      for (let i = 0; i < rawIds.length; i++) {
        const ref = rawIds[i];
        const take = db.getTake(ref);
        const assetName = take ? take.image : ref;
        const resolvedPath = assetName ? resolveAssetPath(assetName) : null;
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
            thumbnailUrl = `${baseUrl}/assets/${encodeURIComponent(thumbAsset)}`;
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
          label: take ? take.label : assetName || `Shot ${i + 1}`,
          prompt: take ? take.prompt : '',
          status: take ? take.status : resolvedPath ? 'completed' : 'missing',
          image: assetName ?? null,
          asset_url: assetName ? `${baseUrl}/assets/${encodeURIComponent(assetName)}` : null,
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
          created_at: take ? take.created_at : db.nowEpochSeconds()
        });
      }

      const completedTakeIds = shots
        .filter((s) => s.status === 'completed' && Boolean(s.image))
        .map((s) => s.take_id);
      const totalDurationSec = Number(cursor.toFixed(3));
      const stitchArgs = {
        take_ids: completedTakeIds,
        label: `${title} (Master Cut)`,
        transition,
        crossfade_duration_sec: transition === 'crossfade' ? crossfadeSec : 0
      };
      const html = renderTimelineWidget({
        baseUrl,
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

    case 'rti_render_widget': {
      const widget = String(args.widget || 'sequence-stitcher');
      if (widget === 'timeline') {
        const ids = Array.isArray(args.take_ids) && args.take_ids.length > 0
          ? args.take_ids.map(String)
          : db.listTakes().map((t) => t.id).reverse();
        return executeMcpTool(
          db,
          baseUrl,
          'rti_generate_timeline',
          {
            take_ids: ids,
            title: typeof args.title === 'string' ? args.title : 'Timeline',
            transition: args.transition === 'crossfade' ? 'crossfade' : 'cut'
          },
          tenantId
        );
      }
      if (widget === 'take-config') {
        const html = renderTakeConfigWidget({
          baseUrl,
          defaultPrompt: typeof args.default_prompt === 'string' ? args.default_prompt : '',
          firstFramePath: typeof args.first_frame_path === 'string' ? args.first_frame_path : ''
        });
        return {
          widget: 'take-config',
          html
        };
      }
      if (widget === 'take-player') {
        const takeId = typeof args.take_id === 'string' ? args.take_id : '';
        const take = takeId ? db.getTake(takeId) : db.listTakes()[0] ?? null;
        const runners = db.listRunners(take?.tenant_id);
        const preferredRunner = runners.find((r) => r.status === 'online') ?? runners[0] ?? null;
        const html = renderTakePlayerWidget({
          baseUrl,
          take,
          runnerId: preferredRunner ? preferredRunner.id : undefined
        });
        return {
          widget: 'take-player',
          html
        };
      }
      const takes = db.listTakes();
      const selectedTakeIds = Array.isArray(args.take_ids) ? args.take_ids.map(String) : undefined;
      const html = renderSequenceStitcherWidget({ baseUrl, takes, selectedTakeIds });
      return {
        widget: 'sequence-stitcher',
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
