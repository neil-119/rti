export interface CatalogModel {
  id: string;
  family: string;
  modality: 'video+audio' | 'image' | 'upscale' | 'music' | 'speech';
  weights_format: 'safetensors';
  description: string;
  recommended_defaults?: Record<string, unknown>;
}

export const BLOCKED_WEIGHT_EXTENSIONS = ['.ckpt', '.pt', '.bin', '.pth', '.pickle', '.pkl', '.onnx'];

export function assertSafetensorsModelId(modelId: string): void {
  const lower = modelId.trim().toLowerCase();
  if (!lower) {
    throw new Error('model_id must not be empty');
  }
  for (const ext of BLOCKED_WEIGHT_EXTENSIONS) {
    if (lower.endsWith(ext)) {
      throw new Error(
        `Model weight format '${ext}' is strictly prohibited by RTI security policy. Only '.safetensors' weights are permitted.`
      );
    }
  }
}

export const RTI_MODEL_CATALOG: CatalogModel[] = [
  {
    id: 'minimax-h3-pi-4step-dwd.safetensors',
    family: 'minimax-h3',
    modality: 'video+audio',
    weights_format: 'safetensors',
    description:
      'pi-H3 4-step DWD (Direct Wavelet Decoding) synchronized 24 fps video + 32 kHz stereo audio with MovieRoll continuous MultiDiffusion (16-60s), HieraKV, and latent-tail chaining.',
    recommended_defaults: { duration_sec: 10, aspect_ratio: '16:9', steps: 4 }
  },
  {
    id: 'minimax-h3-fl2va-int8.safetensors',
    family: 'minimax-h3',
    modality: 'video+audio',
    weights_format: 'safetensors',
    description: 'MiniMax-H3 FL2VA INT8-ConvRot synchronized video + audio with first/last frame conditioning.'
  },
  {
    id: 'seedvr2-3b-int8-convrot.safetensors',
    family: 'seedvr2',
    modality: 'upscale',
    weights_format: 'safetensors',
    description:
      'Pure-Rust + custom CUDA Winograd SeedVR2 1-step video & image super-resolution with always-on causal temporal VAE slicing and Wavelet color fix.',
    recommended_defaults: {
      target_resolution: 1080,
      aspect_ratio: '16:9',
      batch_size: 49,
      temporal_overlap: 9,
      tile_size: 1024,
      color_fix: 'wavelet',
      steps: 1
    }
  },
  {
    id: 'sensenova-u1.6-int8-convrot.safetensors',
    family: 'sensenova-u1.6-8b-mot',
    modality: 'image',
    weights_format: 'safetensors',
    description:
      'Pure-Rust Candle SenseNova-U1.6-8B-MoT unified Mixture-of-Transformers (VAE-free) text-to-image & single/multi-reference image editor with 4-step/8-step .safetensors LoRAs.',
    recommended_defaults: { fast_lora: '8step', aspect_ratio: '16:9' }
  },
  {
    id: 'ace-music-v1-flash.safetensors',
    family: 'ace-music-v1-flash',
    modality: 'music',
    weights_format: 'safetensors',
    description:
      'Default 48 kHz stereo music & film score generator (Looped Qwen3.5-2B LM + Bidirectional FlowText2Music DiT + EAR_VAE2 SpecDecoder, 16-NFE AB3, streaming windows up to 10 min).',
    recommended_defaults: { duration_sec: 60, shift: 1.0 }
  },
  {
    id: 'acestep-v15-turbo.safetensors',
    family: 'ace-step-1.5',
    modality: 'music',
    weights_format: 'safetensors',
    description: '48 kHz stereo music & film score synthesis (10s to 10 min) with BPM, key, and lyric control.',
    recommended_defaults: { duration_sec: 60, shift: 3.0, infer_method: 'ode' }
  },
  {
    id: 'ming-3.0-tts-0.5b.safetensors',
    family: 'ming-3.0-tts-0.5b',
    modality: 'speech',
    weights_format: 'safetensors',
    description: 'Zero-shot 44.1 kHz voice cloning & prosody-controlled speech synthesis with CAM++ speaker encoder.'
  }
];
