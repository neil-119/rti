pub mod acemusic_decoder;
pub mod acemusic_dit;
pub mod acemusic_lm;
pub mod acemusic_pipeline;
pub mod acemusic_qwen35;
pub mod acestep_dit;
pub mod acestep_oobleck;
pub mod acestep_pipeline;
pub mod acestep_qwen;
pub mod ffmpeg;
pub mod hadamard;
pub mod ltx_video;
pub mod ming_tts;
pub mod minimax_audio_vae;
pub mod minimax_dit;
pub mod minimax_dwd;
pub mod minimax_fastvideo;
pub mod minimax_h3;
pub mod minimax_pipeline;
pub mod minimax_qwen;
pub mod minimax_vae;
pub mod safetensors_loader;
#[cfg(feature = "cuda")]
pub mod seedvr2_cuda;
pub mod seedvr2_dit;
pub mod seedvr2_pipeline;
pub mod seedvr2_vae;
pub mod span_upscaler;
pub mod face_fix;
pub mod sensenova_mot;
pub mod sensenova_pipeline;
pub mod vram_manager;
pub use vram_manager::vram_manager;
pub mod wan2_1;
pub mod wan_dit;
pub mod wan_pipeline;
pub mod wan_t5;
pub mod wan_tokenizer;
pub mod wan_vae;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InferenceError {
    #[error("Candle tensor error: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("Model store error: {0}")]
    ModelStore(#[from] crate::model_store::ModelStoreError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid configuration: {0}")]
    Config(String),
    #[error("Execution Locked: Model inference is currently dormant pending user review and approval")]
    ExecutionLocked,
    #[error("Input mismatch: expected {expected:?} for model {model_id}")]
    InputMismatch {
        expected: Modality,
        model_id: String,
    },
    #[error("Unsupported model: {0}")]
    UnsupportedModel(String),
}

/// Modality supported by RTI runners
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Video,
    Audio,
    Image,
    Llm,
}

// ---------------------------------------------------------------------------
// Modality-specific Request & Response Payloads
// ---------------------------------------------------------------------------

fn default_lora_strength() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraRequestItem {
    pub name: String,
    #[serde(default = "default_lora_strength")]
    pub strength: f32,
    #[serde(default)]
    pub start_step: Option<usize>,
    #[serde(default)]
    pub end_step: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerationRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub seed: Option<u64>,
    pub num_frames: Option<usize>,
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f64>,
    /// Optional first frame for scene continuation / image-to-video (path or asset id)
    #[serde(default)]
    pub first_frame: Option<String>,
    /// Optional last frame for first-last-frame-to-video (FL2VA / pi-H3 DWD) conditioning
    #[serde(default)]
    pub last_frame: Option<String>,
    /// Optional reference frames for character / style conditioning
    #[serde(default)]
    pub reference_frames: Vec<String>,
    /// Whether this generation is continuing from a previous scene
    #[serde(default)]
    pub continuation: bool,
    /// Target model id (e.g. wan-2.1-fast, wan-2.1-quality, ltx-video-fast, minimax-h3)
    #[serde(default)]
    pub model_id: Option<String>,
    /// Specific model variant (e.g. 1.3B, 14B, fast, quality)
    #[serde(default)]
    pub model_variant: Option<String>,
    /// Whether to generate synchronized audio alongside video
    #[serde(default)]
    pub audio: Option<bool>,
    /// Audio duration mode or target duration in seconds (e.g. "match", "0.7", "1.4", "2.0", "4.0", "6.0", "8.0")
    #[serde(default)]
    pub audio_duration: Option<String>,
    /// Target duration in seconds (parsed or explicitly provided)
    #[serde(default)]
    pub duration: Option<f64>,
    /// Optional reference audio path for audio-conditioned video generation / lip-sync
    #[serde(default)]
    pub reference_audio: Option<String>,
    /// Optional camera movement / framing preset (e.g. "static", "pan_right", "pan_left", "zoom_in", "tracking")
    #[serde(default)]
    pub camera_movement: Option<String>,
    /// Optional trailing audio clip from previous take for continuous cross-take audio anchoring
    #[serde(default)]
    pub reference_audio_tail: Option<String>,
    /// Optional flag allowing internal multi-act camera cuts inside one take (default false)
    #[serde(default)]
    pub enable_scene_cuts: Option<bool>,
    /// Whether lip-sync visual conditioning is enabled
    #[serde(default)]
    pub lip_sync: Option<bool>,
    /// MovieRoll P5: optional context noise sigma (0.0..0.25) applied to clean visual history
    /// latents while pinning AdaLN timestep at 0.999 to suppress long-horizon drift.
    #[serde(default)]
    pub context_noise_sigma: Option<f64>,
    /// Dual-head zero-roundtrip continuation: incoming `.safetensors` latent tail checkpoint from previous take.
    #[serde(default)]
    pub latent_tail_path: Option<String>,
    /// Number of trailing frames to condition from `latent_tail_path` (`5` = 2 latents or `22` = 7 latents, modulo-5 aligned).
    #[serde(default)]
    pub latent_tail_frames: Option<usize>,
    /// Emit a `.safetensors` dual-head latent tail checkpoint alongside the MP4 output (default true for pi-H3 DWD).
    #[serde(default)]
    pub emit_latent_tail: Option<bool>,
    /// MovieRoll Sink+Recent: immutable Shot-0 sink image or `.safetensors` latent checkpoint anchoring identity/set.
    #[serde(default)]
    pub sink_frame_path: Option<String>,
    /// MovieRoll HieraKV/KV-Recompute: optional event-middle anchor frames attended by shallow blocks only.
    #[serde(default)]
    pub mid_anchor_paths: Vec<String>,
    /// MovieRoll HieraKV: number of shallow DiT blocks attending to mid-anchors before dropping them (e.g. 6).
    #[serde(default)]
    pub hierakv_shallow_blocks: Option<usize>,
    /// Continuous MultiDiffusion: optional per-window prompts for uninterrupted >15s multi-event single takes.
    #[serde(default)]
    pub window_prompts: Vec<String>,
    /// Continuous MultiDiffusion: overlap duration in seconds between adjacent windows (snapped to modulo-5 grid; default 2.33s).
    #[serde(default)]
    pub window_overlap_sec: Option<f64>,
    /// Optional list of up to 3 reference audio paths (`<Audio 1>`, `<Audio 2>`, `<Audio 3>`).
    #[serde(default)]
    pub reference_audio_paths: Vec<String>,
    /// Optional stackable/step-gated `.safetensors` LoRA adapters (filename-only, resolved inside runner models dir).
    #[serde(default)]
    pub loras: Vec<LoraRequestItem>,
    /// Optional explicit video flow-shift override (default 12.0 for Ref2V/Base, 6.0 for FL2VA 768p Turbo).
    #[serde(default)]
    pub video_shift: Option<f64>,
    /// Optional explicit audio flow-shift override (default 3.0).
    #[serde(default)]
    pub audio_shift: Option<f64>,
    /// Optional explicit sampler override (`"auto"`, `"euler"`, or `"res_multistep"`).
    #[serde(default)]
    pub sampler: Option<String>,
    /// Optional progress callback (reporting progress %, current step, chunk, and stage)
    #[serde(skip)]
    pub progress_callback: Option<ProgressCallback>,
}

/// Resolves and canonicalizes a caller-supplied media asset reference (`asset_id`,
/// `/assets/<id>`, or a file already stored inside `output_dir` or `enclave_dir`).
pub fn resolve_authorized_media_path(
    raw: &str,
    output_dir: &std::path::Path,
) -> Result<std::path::PathBuf, InferenceError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InferenceError::Config("Empty media asset reference".into()));
    }
    let cleaned = trimmed.strip_prefix("/assets/").unwrap_or(trimmed);
    let enclave_root =
        crate::enclave::get_enclave_dir().unwrap_or_else(|_| output_dir.to_path_buf());

    if let Ok(p) = crate::enclave::resolve_safe_path(output_dir, cleaned) {
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(p) = crate::enclave::resolve_safe_path(&enclave_root, cleaned) {
        if p.is_file() {
            return Ok(p);
        }
    }

    let direct = std::path::PathBuf::from(trimmed);
    if direct.is_file() {
        let fname = direct.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !crate::enclave::is_allowed_media_file(fname) {
            return Err(InferenceError::Config(
                "Disallowed media file extension".into(),
            ));
        }
        let canon_file = direct.canonicalize().map_err(InferenceError::Io)?;
        if let Ok(canon_out) = output_dir.canonicalize() {
            if canon_file.starts_with(&canon_out) {
                return Ok(canon_file);
            }
        }
        if let Ok(canon_enc) = enclave_root.canonicalize() {
            if canon_file.starts_with(&canon_enc) {
                return Ok(canon_file);
            }
        }
    }

    Err(InferenceError::Config(format!(
        "Disallowed or missing media path outside enclave: {}",
        cleaned
    )))
}

/// Resolves an array of optional reference asset paths, skipping only invalid/non-existent entries
/// while keeping canonicalized containment enforcement.
pub fn resolve_authorized_media_list(
    raw_items: &[String],
    output_dir: &std::path::Path,
) -> Vec<std::path::PathBuf> {
    raw_items
        .iter()
        .filter_map(|item| resolve_authorized_media_path(item, output_dir).ok())
        .collect()
}

/// Probes actual media duration in seconds via `ffprobe`, falling back gracefully if unavailable.
pub fn probe_media_duration_secs(media_path: &std::path::Path) -> Option<f64> {
    ffmpeg::probe_media_duration_secs(media_path)
}

/// Detailed inference progress update carrying step, chunk, and stage metrics.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProgressUpdate {
    pub progress: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_chunks: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
}

#[derive(Clone)]
pub struct ProgressCallback(pub std::sync::Arc<dyn Fn(ProgressUpdate) + Send + Sync>);

impl std::fmt::Debug for ProgressCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProgressCallback")
    }
}

impl std::ops::Deref for ProgressCallback {
    type Target = dyn Fn(ProgressUpdate) + Send + Sync;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCapabilities {
    pub model_id: String,
    pub display_name: String,
    pub supports_first_frame: bool,
    pub supports_references: bool,
    pub default_quant: String,
    pub available_quants: Vec<String>,
    pub default_resolution: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub model_id: String,
    pub asset_filename: String,
    pub width: usize,
    pub height: usize,
    pub duration_seconds: f64,
    pub format: String,
    pub prompt: String,
    /// Optional dual-head `.safetensors` latent tail checkpoint emitted alongside the MP4 for zero-roundtrip continuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_tail_filename: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AudioGenerationRequest {
    pub prompt: String,
    pub duration_seconds: Option<f64>,
    pub sample_rate: Option<u32>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub voice_description: Option<String>,
    #[serde(default)]
    pub reference_audio: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub speech_speed: Option<String>,
    #[serde(default)]
    pub pitch: Option<f32>,
    #[serde(default)]
    pub speech_pitch: Option<String>,
    #[serde(default)]
    pub volume: Option<String>,
    #[serde(default)]
    pub style: Option<String>,
    #[serde(default)]
    pub emotion: Option<String>,
    /// Optional lyrics for music generation (defaults to "[Instrumental]" for ACE-Step 1.5)
    #[serde(default)]
    pub lyrics: Option<String>,
    /// Optional tempo in BPM (30..=300) for music generation
    #[serde(default)]
    pub bpm: Option<u32>,
    /// Optional musical key/scale (e.g. "D minor", "C major") for music generation
    #[serde(default)]
    pub keyscale: Option<String>,
    /// Optional time signature (e.g. "4", "3", "6") for music generation
    #[serde(default)]
    pub timesignature: Option<String>,
    /// Optional vocal language code (e.g. "en", "zh", "unknown" for instrumental)
    #[serde(default)]
    pub vocal_language: Option<String>,
    /// Optional flow-matching shift (1.0, 2.0, or 3.0; default 3.0 for ACE-Step 1.5 Turbo)
    #[serde(default)]
    pub shift: Option<f64>,
    /// Optional ODE/SDE inference method ("ode" or "sde"; default "ode")
    #[serde(default)]
    pub infer_method: Option<String>,
    #[serde(skip)]
    pub progress_callback: Option<ProgressCallback>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioGenerationResult {
    pub model_id: String,
    pub asset_filename: String,
    pub duration_seconds: f64,
    pub sample_rate: u32,
    pub format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub width: Option<usize>,
    #[serde(default)]
    pub height: Option<usize>,
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    #[serde(default)]
    pub pixel_budget: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub cfg_scale: Option<f64>,
    #[serde(default)]
    pub img_cfg_scale: Option<f64>,
    #[serde(default)]
    pub cfg_norm: Option<String>,
    #[serde(default)]
    pub timestep_shift: Option<f64>,
    #[serde(default)]
    pub fast_lora: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub reference_images: Vec<String>,
    #[serde(skip)]
    pub progress_callback: Option<ProgressCallback>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationResult {
    pub model_id: String,
    pub asset_filename: String,
    pub width: usize,
    pub height: usize,
    pub format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCompletionRequest {
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCompletionResult {
    pub model_id: String,
    pub text: String,
    pub tokens_generated: usize,
    pub finish_reason: String,
}

// ---------------------------------------------------------------------------
// Unified Input / Output Enums
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "modality", content = "payload")]
pub enum InferenceInput {
    Video(GenerationRequest),
    Audio(AudioGenerationRequest),
    Image(ImageGenerationRequest),
    Llm(LlmCompletionRequest),
}

impl InferenceInput {
    pub fn modality(&self) -> Modality {
        match self {
            Self::Video(_) => Modality::Video,
            Self::Audio(_) => Modality::Audio,
            Self::Image(_) => Modality::Image,
            Self::Llm(_) => Modality::Llm,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "modality", content = "payload")]
pub enum InferenceOutput {
    Video(GenerationResult),
    Audio(AudioGenerationResult),
    Image(ImageGenerationResult),
    Llm(LlmCompletionResult),
}

impl InferenceOutput {
    pub fn modality(&self) -> Modality {
        match self {
            Self::Video(_) => Modality::Video,
            Self::Audio(_) => Modality::Audio,
            Self::Image(_) => Modality::Image,
            Self::Llm(_) => Modality::Llm,
        }
    }
}

// ---------------------------------------------------------------------------
// Extensible ModelEngine Trait
// ---------------------------------------------------------------------------

/// Universal trait implemented by all model inference backends across all modalities.
pub trait ModelEngine: Send + Sync {
    /// Canonical model identifier (e.g. "minimax-h3", "flux-1-schnell", "qwen-2.5-7b")
    fn model_id(&self) -> &str;

    /// Primary modality served by this engine
    fn modality(&self) -> Modality;

    /// Whether the engine's inference loop is currently locked
    fn is_locked(&self) -> bool;

    /// Executes inference with unified inputs/outputs
    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_authorized_media_path_security_bounds() {
        let tmp = std::env::temp_dir().join(format!("rti_media_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let valid_png = tmp.join("sample_frame.png");
        let valid_wav = tmp.join("sample_tail.wav");
        let bad_exe = tmp.join("payload.exe");
        let bad_pt = tmp.join("legacy.pt");
        std::fs::write(&valid_png, b"png").unwrap();
        std::fs::write(&valid_wav, b"wav").unwrap();
        std::fs::write(&bad_exe, b"exe").unwrap();
        std::fs::write(&bad_pt, b"pt").unwrap();

        assert!(resolve_authorized_media_path("sample_frame.png", &tmp).is_ok());
        assert!(resolve_authorized_media_path("/assets/sample_tail.wav", &tmp).is_ok());
        assert!(resolve_authorized_media_path("../sample_frame.png", &tmp).is_err());
        assert!(resolve_authorized_media_path("..\\sample_frame.png", &tmp).is_err());
        assert!(resolve_authorized_media_path("payload.exe", &tmp).is_err());
        assert!(resolve_authorized_media_path("legacy.pt", &tmp).is_err());
        assert!(resolve_authorized_media_path(r"C:\Windows\System32\cmd.exe", &tmp).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
