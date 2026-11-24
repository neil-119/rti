//! End-to-end Pure-Rust Candle Pipeline for ACE-Step 1.5 Turbo Music Generation
//! (`ACE-Step/Ace-Step1.5`).
//!
//! Zero Python dependencies. Strictly loads `.safetensors` weights and `.json` configs/tokenizers:
//! 1. `Qwen3-Embedding-0.6B` (`acestep_qwen3_embedding_0.6b.safetensors`, 1.19 GB BF16)
//! 2. `acestep-v15-turbo` DiT (`acestep_v15_turbo.safetensors`, 4.79 GB BF16)
//! 3. `AutoencoderOobleck` 48 kHz Stereo VAE (`acestep_oobleck_vae.safetensors`, 337 MB -> F32)
//!
//! Computes `silence_latent` directly via the pure-Rust `OobleckEncoder` (zero `.pt` files).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::inference::acestep_dit::{AceStepDitConfig, AceStepTurboModel};
use crate::inference::acestep_oobleck::{write_stereo_wav_file, AutoencoderOobleck, OobleckConfig};
use crate::inference::acestep_qwen::{
    format_lyrics_prompt, format_sft_caption_prompt, tokenize_acestep_prompt, AceStepQwenConfig,
    AceStepQwenTextEncoder, ACESTEP_LYRIC_MAX_LEN, ACESTEP_TEXT_MAX_LEN,
};
use crate::inference::minimax_dit::detect_hardware_opt_profile;
use crate::inference::{
    AudioGenerationRequest, AudioGenerationResult, InferenceError, InferenceInput, InferenceOutput,
    Modality, ModelCapabilities, ModelEngine, ProgressUpdate,
};
use crate::model_store::{ModelManifest, ModelStore};

pub const ACESTEP_MODEL_ID: &str = "ace-step-1.5";
pub const ACESTEP_DEFAULT_DURATION_SEC: f64 = 30.0;
pub const ACESTEP_MIN_DURATION_SEC: f64 = 10.0;
pub const ACESTEP_MAX_DURATION_SEC: f64 = 600.0;
pub const ACESTEP_TIMBRE_SILENCE_FRAMES: usize = 750; // 30s @ 25 Hz
pub const ACESTEP_MIN_LATENT_FRAMES: usize = 128;

/// High-level runtime configuration for `AceStepPipeline`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AceStepPipelineConfig {
    pub default_duration_seconds: f64,
    pub default_shift: f64,
    pub vae_decode_chunk_frames: usize,
    pub vae_decode_overlap_frames: usize,
}

impl Default for AceStepPipelineConfig {
    fn default() -> Self {
        Self {
            default_duration_seconds: ACESTEP_DEFAULT_DURATION_SEC,
            default_shift: 3.0,
            vae_decode_chunk_frames: 512,
            vae_decode_overlap_frames: 64,
        }
    }
}

/// Resolved file paths for the 3 `.safetensors` models + JSON configs/tokenizer.
#[derive(Debug, Clone)]
pub struct AceStepAssetPaths {
    pub dit_safetensors: PathBuf,
    pub dit_config_json: Option<PathBuf>,
    pub qwen_safetensors: PathBuf,
    pub qwen_config_json: Option<PathBuf>,
    pub tokenizer_json: PathBuf,
    pub vae_safetensors: PathBuf,
    pub vae_config_json: Option<PathBuf>,
}

struct ResidentAceStepModels {
    cache_key: String,
    tokenizer: Tokenizer,
    qwen: AceStepQwenTextEncoder,
    dit: AceStepTurboModel,
    vae: AutoencoderOobleck,
    silence_latent_750: Tensor, // [1, 750, 64] in DiT dtype
}

static RESIDENT_ACESTEP_CACHE: OnceLock<Mutex<Option<ResidentAceStepModels>>> = OnceLock::new();

/// Evicts cached resident ACE-Step 1.5 models from GPU/unified memory (called when auto-unload is enabled).
pub fn clear_resident_acestep_cache() {
    if let Some(lock) = RESIDENT_ACESTEP_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            if guard.is_some() {
                *guard = None;
                println!("[ACE-Step 1.5] Cleared resident GPU model cache.");
            }
        }
    }
}

fn first_existing(base_dirs: &[PathBuf], rel_candidates: &[&str]) -> Option<PathBuf> {
    for dir in base_dirs {
        for rel in rel_candidates {
            let p = dir.join(rel);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Resolves ACE-Step 1.5 `.safetensors` + `.json` assets across manifest directory and standard model roots.
pub fn resolve_acestep_assets(manifest: &ModelManifest) -> Result<AceStepAssetPaths, InferenceError> {
    let mut roots = vec![manifest.directory.clone()];
    let default_root = ModelStore::default_dir().join(ACESTEP_MODEL_ID);
    if !roots.contains(&default_root) {
        roots.push(default_root);
    }
    let repo_root = PathBuf::from(r"c:\repos\rti\models").join(ACESTEP_MODEL_ID);
    if !roots.contains(&repo_root) {
        roots.push(repo_root);
    }
    resolve_acestep_assets_in_roots(&roots)
}

/// Resolves and validates ACE-Step 1.5 `.safetensors` + `.json` assets strictly within `roots`.
pub fn resolve_acestep_assets_in_roots(roots: &[PathBuf]) -> Result<AceStepAssetPaths, InferenceError> {
    let primary_dir = roots.first().cloned().unwrap_or_default();

    let dit_safetensors = first_existing(
        roots,
        &[
            "acestep_v15_turbo.safetensors",
            "ace-step-1.5-turbo.safetensors",
            "acestep-v15-turbo/model.safetensors",
        ],
    )
    .ok_or_else(|| {
        InferenceError::Config(format!(
            "Missing ACE-Step 1.5 Turbo DiT safetensors (`acestep_v15_turbo.safetensors`) in {:?}",
            primary_dir
        ))
    })?;

    let qwen_safetensors = first_existing(
        roots,
        &[
            "acestep_qwen3_embedding_0.6b.safetensors",
            "Qwen3-Embedding-0.6B/model.safetensors",
        ],
    )
    .ok_or_else(|| {
        InferenceError::Config(format!(
            "Missing ACE-Step 1.5 Qwen3-Embedding-0.6B safetensors (`acestep_qwen3_embedding_0.6b.safetensors`) in {:?}",
            primary_dir
        ))
    })?;

    let vae_safetensors = first_existing(
        roots,
        &[
            "acestep_oobleck_vae.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    )
    .ok_or_else(|| {
        InferenceError::Config(format!(
            "Missing ACE-Step 1.5 Oobleck VAE safetensors (`acestep_oobleck_vae.safetensors`) in {:?}",
            primary_dir
        ))
    })?;

    let tokenizer_json = first_existing(
        roots,
        &[
            "tokenizer.json",
            "Qwen3-Embedding-0.6B/tokenizer.json",
        ],
    )
    .ok_or_else(|| {
        InferenceError::Config(format!(
            "Missing ACE-Step 1.5 Qwen3 `tokenizer.json` in {:?}",
            primary_dir
        ))
    })?;

    // Enforce strict `.safetensors`-only policy + binary header check on all 3 weight files
    for weight_path in [&dit_safetensors, &qwen_safetensors, &vae_safetensors] {
        ModelStore::validate_safetensors_extension(weight_path)?;
        ModelStore::validate_safetensors_binary_header(weight_path)?;
    }

    let dit_config_json = first_existing(roots, &["dit_config.json", "acestep-v15-turbo/config.json"]);
    let qwen_config_json = first_existing(roots, &["qwen_config.json", "Qwen3-Embedding-0.6B/config.json"]);
    let vae_config_json = first_existing(roots, &["vae_config.json", "vae/config.json"]);

    Ok(AceStepAssetPaths {
        dit_safetensors,
        dit_config_json,
        qwen_safetensors,
        qwen_config_json,
        tokenizer_json,
        vae_safetensors,
        vae_config_json,
    })
}

fn load_json_or_default<T: Default + for<'de> Deserialize<'de>>(path: Option<&Path>) -> T {
    if let Some(p) = path {
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(parsed) = serde_json::from_str::<T>(&raw) {
                return parsed;
            }
        }
    }
    T::default()
}

fn load_models(
    assets: &AceStepAssetPaths,
    device: &Device,
    use_flash_attn: bool,
) -> Result<ResidentAceStepModels, InferenceError> {
    let t0 = Instant::now();
    let model_dtype = if device.is_cuda() { DType::BF16 } else { DType::F32 };
    let vae_dtype = DType::F32; // F32 Snake1d & weight-norm convs for audiophile clarity

    let tokenizer = Tokenizer::from_file(&assets.tokenizer_json).map_err(|e| {
        InferenceError::Config(format!(
            "Failed to load ACE-Step tokenizer {:?}: {}",
            assets.tokenizer_json, e
        ))
    })?;

    let qwen_cfg: AceStepQwenConfig = load_json_or_default(assets.qwen_config_json.as_deref());
    let dit_cfg: AceStepDitConfig = load_json_or_default(assets.dit_config_json.as_deref());
    let vae_cfg: OobleckConfig = load_json_or_default(assets.vae_config_json.as_deref());

    println!(
        "[ACE-Step 1.5] Loading Qwen3-Embedding-0.6B ({:?}), Turbo DiT ({:?}), Oobleck VAE ({:?}) on {:?} (flash_attn={})...",
        model_dtype, model_dtype, vae_dtype, device, use_flash_attn
    );

    let qwen = AceStepQwenTextEncoder::from_safetensors(
        &assets.qwen_safetensors,
        qwen_cfg,
        device,
        model_dtype,
        use_flash_attn,
    )?;
    let dit = AceStepTurboModel::from_safetensors(
        &assets.dit_safetensors,
        dit_cfg,
        device,
        model_dtype,
        use_flash_attn,
    )?;
    let vae = AutoencoderOobleck::from_safetensors(&assets.vae_safetensors, vae_cfg, device, vae_dtype)?;

    // Synthesize 750-frame (30s) silence latent purely in Rust via OobleckEncoder (zero `.pt` files!)
    let silence_latent_750 = vae.compute_silence_latent(ACESTEP_TIMBRE_SILENCE_FRAMES, model_dtype)?;

    println!(
        "[ACE-Step 1.5] All 3 safetensors models + pure-Rust silence_latent loaded in {:.2}s.",
        t0.elapsed().as_secs_f64()
    );

    let cache_key = format!(
        "{}|{}|{}|{:?}|{}",
        assets.dit_safetensors.display(),
        assets.qwen_safetensors.display(),
        assets.vae_safetensors.display(),
        device.location(),
        use_flash_attn
    );

    Ok(ResidentAceStepModels {
        cache_key,
        tokenizer,
        qwen,
        dit,
        vae,
        silence_latent_750,
    })
}

/// Tiles `[1, avail, C]` silence latent along dim 1 to exact target length `num_frames`.
fn slice_or_tile_silence_latent(silence_base: &Tensor, num_frames: usize) -> Result<Tensor, InferenceError> {
    let avail = silence_base.dim(1)?;
    if num_frames <= avail {
        Ok(silence_base.narrow(1, 0, num_frames)?.contiguous()?)
    } else {
        let reps = num_frames.div_ceil(avail);
        let tiled = silence_base.repeat((1, reps, 1))?;
        Ok(tiled.narrow(1, 0, num_frames)?.contiguous()?)
    }
}

/// Decodes an optional reference audio file (WAV/MP3/FLAC/etc.) into `[1, 2, S]` 48 kHz stereo F32 tensor
/// via FFmpeg piped f32le stdout (max 30 seconds for timbre extraction).
fn load_reference_audio_48khz_stereo(path: &Path, device: &Device) -> Option<Tensor> {
    let ffmpeg_bin = if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let output = std::process::Command::new(ffmpeg_bin)
        .args([
            "-nostdin",
            "-v",
            "error",
            "-t",
            "30",
            "-i",
            path.to_str()?,
            "-ac",
            "2",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()
        .ok()?;
    if !output.status.success() || output.stdout.len() < 8 {
        return None;
    }
    let bytes = &output.stdout;
    let total_floats = bytes.len() / 4;
    let frames = total_floats / 2;
    if frames == 0 {
        return None;
    }
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        let off = i * 8;
        let l = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let r = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        left.push(l);
        right.push(r);
    }
    let mut planar = Vec::with_capacity(frames * 2);
    planar.extend_from_slice(&left);
    planar.extend_from_slice(&right);
    Tensor::from_vec(planar, (1, 2, frames), device).ok()
}

/// Pure-Rust ACE-Step 1.5 Turbo Music Generation Pipeline.
pub struct AceStepPipeline {
    pub config: AceStepPipelineConfig,
    pub manifest: ModelManifest,
    pub device: Device,
    locked: bool,
}

impl AceStepPipeline {
    pub fn new_with_lock(
        config: AceStepPipelineConfig,
        manifest: ModelManifest,
        device: Device,
        locked: bool,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            config,
            manifest,
            device,
            locked,
        })
    }

    pub fn capabilities() -> ModelCapabilities {
        ModelCapabilities {
            model_id: ACESTEP_MODEL_ID.to_string(),
            display_name: "ACE-Step 1.5 Turbo (48 kHz Stereo Music)".to_string(),
            supports_first_frame: false,
            supports_references: true,
            default_quant: "bf16".to_string(),
            available_quants: vec!["bf16".to_string()],
            default_resolution: "48kHz Stereo".to_string(),
        }
    }

    pub fn generate_to_file(
        &self,
        req: &AudioGenerationRequest,
        output_dir: &Path,
    ) -> Result<AudioGenerationResult, InferenceError> {
        if self.locked {
            return Err(InferenceError::ExecutionLocked);
        }
        let started = Instant::now();
        let report = |progress: u8, step: Option<u32>, total_steps: Option<u32>, stage: &str| {
            if let Some(cb) = &req.progress_callback {
                cb(ProgressUpdate {
                    progress,
                    step,
                    total_steps,
                    chunk: None,
                    total_chunks: None,
                    stage: Some(stage.to_string()),
                });
            }
        };

        report(2, None, Some(8), "Resolving ACE-Step 1.5 safetensors models");
        let assets = resolve_acestep_assets(&self.manifest)?;
        let opt_profile = detect_hardware_opt_profile(&self.device);

        let cache_key = format!(
            "{}|{}|{}|{:?}|{}",
            assets.dit_safetensors.display(),
            assets.qwen_safetensors.display(),
            assets.vae_safetensors.display(),
            self.device.location(),
            opt_profile.use_flash_attn
        );

        let duration_sec = req
            .duration_seconds
            .unwrap_or(self.config.default_duration_seconds)
            .clamp(ACESTEP_MIN_DURATION_SEC, ACESTEP_MAX_DURATION_SEC);
        let shift = req.shift.unwrap_or(self.config.default_shift);
        let infer_method = req.infer_method.as_deref().unwrap_or("ode");
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| (d.as_nanos() as u64) ^ 0xA5A5_5A5A_1234_5678)
                .unwrap_or(42)
        });

        let caption_prompt = format_sft_caption_prompt(
            None,
            &req.prompt,
            req.bpm,
            req.timesignature.as_deref(),
            req.keyscale.as_deref(),
            duration_sec,
        );
        let lyrics_prompt = format_lyrics_prompt(req.lyrics.as_deref(), req.vocal_language.as_deref());

        let run_with_models = |models: &ResidentAceStepModels| -> Result<(Vec<f32>, Vec<f32>, u32), InferenceError> {
            let latent_hz = models.vae.config.latent_hz();
            let target_frames = ((duration_sec * latent_hz).round() as usize).max(ACESTEP_MIN_LATENT_FRAMES);

            report(6, None, Some(8), "Tokenizing & encoding prompt with Qwen3-Embedding-0.6B");
            let text_ids = tokenize_acestep_prompt(&models.tokenizer, &caption_prompt, ACESTEP_TEXT_MAX_LEN)
                .map_err(InferenceError::Config)?;
            let lyric_ids = tokenize_acestep_prompt(&models.tokenizer, &lyrics_prompt, ACESTEP_LYRIC_MAX_LEN)
                .map_err(InferenceError::Config)?;

            let t_qwen = Instant::now();
            let text_hs = models.qwen.encode_text_hidden_states(&text_ids)?;
            let lyric_emb = models.qwen.encode_lyric_embeddings(&lyric_ids)?;
            println!(
                "[ACE-Step 1.5] Qwen3 encoded text ({} tok) & lyrics ({} tok) in {:.2}s",
                text_ids.len(),
                lyric_ids.len(),
                t_qwen.elapsed().as_secs_f64()
            );

            report(14, None, Some(8), "Preparing acoustic silence & timbre conditioning");
            let silence_for_target = slice_or_tile_silence_latent(&models.silence_latent_750, target_frames)?;
            let refer_latents = if let Some(ref_raw) = req.reference_audio.as_deref() {
                let ref_path = crate::inference::resolve_authorized_media_path(ref_raw, output_dir).ok();
                if let Some(p) = ref_path {
                    if let Some(wav_t) = load_reference_audio_48khz_stereo(&p, &self.device) {
                        println!("[ACE-Step 1.5] Encoded reference audio timbre from {:?}", p);
                        models.vae.encode_reference_audio(&wav_t, models.dit.dtype)?
                    } else {
                        models.silence_latent_750.clone()
                    }
                } else {
                    models.silence_latent_750.clone()
                }
            } else {
                models.silence_latent_750.clone()
            };

            let t_dit = Instant::now();
            let target_latents_btc = models.dit.generate_latents(
                &text_hs,
                &lyric_emb,
                &refer_latents,
                &silence_for_target,
                seed,
                shift,
                infer_method,
                |step, total| {
                    let pct = 18 + ((step * 66) / total.max(1)) as u8;
                    report(
                        pct.min(84),
                        Some(step as u32),
                        Some(total as u32),
                        &format!("ACE-Step 1.5 Turbo DiT denoising step {}/{}", step, total),
                    );
                },
            )?;
            println!(
                "[ACE-Step 1.5] DiT 8-step diffusion ({} frames = {:.1}s audio, seed={}) finished in {:.2}s",
                target_frames,
                duration_sec,
                seed,
                t_dit.elapsed().as_secs_f64()
            );

            report(86, Some(8), Some(8), "Decoding 48 kHz stereo waveform via Oobleck VAE");
            let t_vae = Instant::now();
            let latents_bct_f32 = target_latents_btc
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(models.vae.dtype)?;
            let (left, right) = models.vae.decoder.tiled_decode_to_stereo_pcm(
                &latents_bct_f32,
                self.config.vae_decode_chunk_frames,
                self.config.vae_decode_overlap_frames,
                |cur, tot| {
                    let pct = 86 + ((cur * 12) / tot.max(1)) as u8;
                    report(
                        pct.min(98),
                        Some(8),
                        Some(8),
                        &format!("Oobleck 48 kHz VAE decode chunk {}/{}", cur, tot),
                    );
                },
            )?;
            println!(
                "[ACE-Step 1.5] Oobleck VAE decoded {} stereo samples ({:.2}s) in {:.2}s",
                left.len(),
                left.len() as f64 / models.vae.config.sampling_rate as f64,
                t_vae.elapsed().as_secs_f64()
            );
            Ok((left, right, models.vae.config.sampling_rate))
        };

        let (left, right, sample_rate) = if opt_profile.keep_models_resident {
            let lock = RESIDENT_ACESTEP_CACHE.get_or_init(|| Mutex::new(None));
            let mut guard = lock.lock().map_err(|_| {
                InferenceError::Config("ACE-Step resident cache mutex poisoned".into())
            })?;
            let needs_reload = match guard.as_ref() {
                Some(cached) => cached.cache_key != cache_key,
                None => true,
            };
            if needs_reload {
                *guard = Some(load_models(&assets, &self.device, opt_profile.use_flash_attn)?);
            } else {
                println!("[ACE-Step 1.5] Reusing warm resident GPU models (zero load latency).");
            }
            let models = guard.as_ref().unwrap();
            run_with_models(models)?
        } else {
            let models = load_models(&assets, &self.device, opt_profile.use_flash_attn)?;
            run_with_models(&models)?
        };

        // Trim exact sample count to requested duration if VAE rounded up slightly
        let max_samples = (duration_sec * sample_rate as f64).round() as usize;
        let final_len = left.len().min(right.len()).min(max_samples.max(sample_rate as usize));

        report(99, Some(8), Some(8), "Writing 48 kHz 16-bit stereo PCM WAV");
        std::fs::create_dir_all(output_dir)?;
        let filename = format!("acestep_music_{}.wav", uuid::Uuid::new_v4().simple());
        let out_path = output_dir.join(&filename);
        write_stereo_wav_file(&out_path, &left[..final_len], &right[..final_len], sample_rate)?;

        let actual_duration = final_len as f64 / sample_rate as f64;
        println!(
            "[ACE-Step 1.5] Saved {:?} ({:.2}s, {} Hz stereo) in {:.2}s total.",
            out_path,
            actual_duration,
            sample_rate,
            started.elapsed().as_secs_f64()
        );
        report(100, Some(8), Some(8), "ACE-Step 1.5 music generation complete");

        Ok(AudioGenerationResult {
            model_id: ACESTEP_MODEL_ID.to_string(),
            asset_filename: filename,
            duration_seconds: actual_duration,
            sample_rate,
            format: "wav".to_string(),
        })
    }
}

impl ModelEngine for AceStepPipeline {
    fn model_id(&self) -> &str {
        ACESTEP_MODEL_ID
    }

    fn modality(&self) -> Modality {
        Modality::Audio
    }

    fn is_locked(&self) -> bool {
        self.locked
    }

    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError> {
        if self.locked {
            return Err(InferenceError::ExecutionLocked);
        }
        match input {
            InferenceInput::Audio(req) => {
                let out_dir = crate::enclave::get_enclave_dir()
                    .unwrap_or_else(|_| std::env::temp_dir().join("rti_acestep"));
                let res = self.generate_to_file(req, &out_dir)?;
                Ok(InferenceOutput::Audio(res))
            }
            _ => Err(InferenceError::InputMismatch {
                expected: Modality::Audio,
                model_id: self.model_id().to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slice_or_tile_silence_latent_covers_arbitrary_durations() {
        let dev = Device::Cpu;
        let base = Tensor::arange(0u32, 10 * 4, &dev)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((1, 10, 4))
            .unwrap();

        let short = slice_or_tile_silence_latent(&base, 6).unwrap();
        assert_eq!(short.dims3().unwrap(), (1, 6, 4));

        let long = slice_or_tile_silence_latent(&base, 27).unwrap();
        assert_eq!(long.dims3().unwrap(), (1, 27, 4));
    }

    #[test]
    fn test_pipeline_rejects_missing_safetensors_cleanly() {
        let tmp = std::env::temp_dir().join(format!("rti_acestep_missing_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let err = resolve_acestep_assets_in_roots(std::slice::from_ref(&tmp));
        assert!(err.is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
