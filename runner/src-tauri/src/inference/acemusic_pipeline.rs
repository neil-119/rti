//! End-to-end pure-Rust Candle pipeline for **ACE Music V1 Flash** (`ace-music-v1-flash`).
//!
//! 3-Stage Architecture (100% `.safetensors`, zero Python):
//! 1. Looped Qwen3.5-2B LM (`lm/model.safetensors` + `lm/loop/weights.safetensors`) -> 25 Hz music tokens
//! 2. Dual Qwen3.5-0.6B Text Encoders + 24-layer Bidirectional FlowText2Music DiT (`dit/weights.safetensors`,
//!    16-NFE AB3 flow-matching in 768-frame streaming windows) -> 128-ch @ 25 Hz audio latents
//! 3. `EAR_VAE2` SpecDecoder (`decoder/weights.safetensors`) + pure-Rust 4096-pt iSTFT -> 48 kHz stereo WAV

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device};

use crate::model_store::ModelStore;

use super::acemusic_decoder::{AceMusicSpecDecoder, SAMPLE_RATE};
use super::acemusic_dit::AceMusicFlashDiT;
use super::acemusic_lm::AceMusicFlashLm;
use super::acestep_oobleck::write_stereo_wav_file;
use super::{
    AudioGenerationRequest, AudioGenerationResult, InferenceError, InferenceInput, InferenceOutput,
    Modality, ModelEngine, ProgressUpdate,
};

pub const ACEMUSIC_FLASH_MODEL_ID: &str = "ace-music-v1-flash";

struct ResidentAceMusicFlash {
    model_dir: PathBuf,
    lm: AceMusicFlashLm,
    dit: AceMusicFlashDiT,
    decoder: AceMusicSpecDecoder,
}

static RESIDENT_ACEMUSIC_FLASH: OnceLock<Mutex<Option<ResidentAceMusicFlash>>> = OnceLock::new();

pub fn clear_resident_acemusic_flash_cache() {
    if let Some(lock) = RESIDENT_ACEMUSIC_FLASH.get() {
        if let Ok(mut guard) = lock.lock() {
            if guard.take().is_some() {
                eprintln!("[ACE-Music-V1-Flash] Evicted resident LM/DiT/Decoder from VRAM");
            }
        }
    }
}

fn validate_flash_safetensors(model_dir: &Path) -> Result<(), InferenceError> {
    let required = [
        model_dir.join("lm").join("model.safetensors"),
        model_dir.join("lm").join("loop").join("weights.safetensors"),
        model_dir.join("dit").join("weights.safetensors"),
        model_dir.join("decoder").join("weights.safetensors"),
    ];
    for path in &required {
        if !path.is_file() {
            return Err(InferenceError::Config(format!(
                "Missing ACE Music V1 Flash .safetensors checkpoint: {}",
                path.display()
            )));
        }
        ModelStore::validate_safetensors_extension(path)?;
        ModelStore::validate_safetensors_binary_header(path)?;
    }
    Ok(())
}

fn resolve_flash_model_dir() -> Result<PathBuf, InferenceError> {
    if let Ok(env_dir) = std::env::var("RTI_ACEMUSIC_FLASH_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("dit").join("weights.safetensors").is_file() {
            return Ok(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(models_root) = std::env::var("RTI_MODELS_DIR") {
        let root = PathBuf::from(models_root);
        candidates.push(root.join("ace-music-v1-flash"));
        candidates.push(root.join("ACE-Music-V1-Flash"));
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let h = PathBuf::from(home);
        candidates.push(h.join(".rti").join("models").join("ace-music-v1-flash"));
        candidates.push(h.join("rti-models").join("ace-music-v1-flash"));
        candidates.push(h.join("models").join("ace-music-v1-flash"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models").join("ace-music-v1-flash"));
    }
    for cand in candidates {
        if cand.join("dit").join("weights.safetensors").is_file() {
            return Ok(cand);
        }
    }
    Err(InferenceError::Config(
        "ACE Music V1 Flash weights not found. Download ACE-Music/ACE-Music-V1-Flash (.safetensors) into models/ace-music-v1-flash or set RTI_ACEMUSIC_FLASH_DIR.".into()
    ))
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return dev;
        }
    }
    Device::Cpu
}

pub struct AceMusicFlashPipeline {
    output_dir: PathBuf,
}

impl AceMusicFlashPipeline {
    pub fn new(output_dir: PathBuf) -> Self {
        Self { output_dir }
    }

    pub fn generate_music(
        &self,
        req: &AudioGenerationRequest,
    ) -> Result<AudioGenerationResult, InferenceError> {
        let model_dir = resolve_flash_model_dir()?;
        validate_flash_safetensors(&model_dir)?;

        let emit = |progress: u8, step: Option<u32>, total: Option<u32>, stage: &str| {
            if let Some(cb) = &req.progress_callback {
                cb(ProgressUpdate {
                    progress,
                    step,
                    total_steps: total,
                    chunk: None,
                    total_chunks: None,
                    stage: Some(stage.to_string()),
                });
            }
        };

        emit(2, None, None, "Loading ACE Music V1 Flash (.safetensors)");

        // Clear competing large pipelines before loading Flash
        super::vram_manager::vram_manager().prepare_for("acemusic_flash");

        let device = select_device();
        let dtype = if matches!(device, Device::Cpu) {
            DType::F32
        } else {
            DType::BF16
        };

        let cache = RESIDENT_ACEMUSIC_FLASH.get_or_init(|| Mutex::new(None));
        let mut guard = cache
            .lock()
            .map_err(|_| InferenceError::Config("Resident ACE Music V1 Flash lock poisoned".into()))?;

        let need_load = match guard.as_ref() {
            Some(r) => r.model_dir != model_dir,
            None => true,
        };
        if need_load {
            eprintln!(
                "[ACE-Music-V1-Flash] Loading pure-Rust LM + DiT + EAR_VAE2 from {} on {:?} ({:?})",
                model_dir.display(),
                device,
                dtype
            );
            let lm = AceMusicFlashLm::load(&model_dir.join("lm"), &device, dtype)?;
            let dit = AceMusicFlashDiT::load(&model_dir.join("dit"), &device, dtype)?;
            let decoder =
                AceMusicSpecDecoder::load(&model_dir.join("decoder").join("weights.safetensors"), &device, true)?;
            *guard = Some(ResidentAceMusicFlash {
                model_dir: model_dir.clone(),
                lm,
                dit,
                decoder,
            });
        }

        let engine = guard.as_ref().unwrap();
        let duration_secs = req.duration_seconds.unwrap_or(60.0).clamp(5.0, 600.0);
        let lyrics = req
            .lyrics
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("[Instrumental]");
        let seed = req.seed.unwrap_or(42);
        let shift = req.shift.unwrap_or(1.0);
        let steps = 16usize;

        // Stage 1: Looped Qwen3.5-2B LM -> 25 Hz music tokens
        emit(8, Some(0), Some((duration_secs * 25.0) as u32), "Stage 1/3 · Looped Qwen3.5-2B LM composing music tokens");
        let music_tokens = engine.lm.generate_music_tokens(
            &req.prompt,
            lyrics,
            duration_secs,
            req.bpm,
            req.keyscale.as_deref(),
            req.timesignature.as_deref(),
            seed,
            |cur, tot| {
                let pct = 8 + ((cur * 37) / tot.max(1)).min(37) as u8;
                emit(
                    pct,
                    Some(cur as u32),
                    Some(tot as u32),
                    &format!("Stage 1/3 · LM music tokens ({cur}/{tot})"),
                );
            },
        )?;

        if music_tokens.is_empty() {
            return Err(InferenceError::Config(
                "ACE Music V1 Flash LM produced 0 music tokens".into(),
            ));
        }

        // Stage 2: Dual Qwen3.5-0.6B Text Encoders + FlowText2Music DiT (16-NFE AB3)
        emit(46, None, None, "Stage 2/3 · Encoding caption & lyrics conditions");
        let (prompt_h, lyric_h) = engine.dit.encode_conditions(
            &req.prompt,
            lyrics,
            duration_secs,
            req.bpm,
            req.timesignature.as_deref(),
            req.keyscale.as_deref(),
            req.vocal_language.as_deref(),
        )?;

        let latents = engine.dit.generate_full_latents(
            &music_tokens,
            &prompt_h,
            &lyric_h,
            steps,
            shift,
            seed.wrapping_add(1337),
            |w_cur, w_tot| {
                let pct = 48 + ((w_cur * 36) / w_tot.max(1)).min(36) as u8;
                emit(
                    pct,
                    Some(w_cur as u32),
                    Some(w_tot as u32),
                    &format!("Stage 2/3 · FlowText2Music DiT 16-NFE AB3 (window {w_cur}/{w_tot})"),
                );
            },
        )?;

        // Stage 3: EAR_VAE2 SpecDecoder + pure-Rust 4096-pt iSTFT -> 48 kHz stereo WAV
        emit(86, None, None, "Stage 3/3 · EAR_VAE2 SpecDecoder + 4096-pt iSTFT");
        let (left, right) = engine.decoder.decode_stereo(&latents)?;
        let actual_duration = left.len() as f64 / SAMPLE_RATE as f64;

        std::fs::create_dir_all(&self.output_dir)?;
        let asset_filename = format!("acemusic_flash_{}.wav", uuid::Uuid::new_v4().simple());
        let out_path = self.output_dir.join(&asset_filename);
        write_stereo_wav_file(&out_path, &left, &right, SAMPLE_RATE)?;

        emit(100, None, None, "Complete");
        Ok(AudioGenerationResult {
            model_id: ACEMUSIC_FLASH_MODEL_ID.to_string(),
            asset_filename,
            duration_seconds: actual_duration,
            sample_rate: SAMPLE_RATE,
            format: "wav".to_string(),
        })
    }
}

impl ModelEngine for AceMusicFlashPipeline {
    fn model_id(&self) -> &str {
        ACEMUSIC_FLASH_MODEL_ID
    }

    fn modality(&self) -> Modality {
        Modality::Audio
    }

    fn is_locked(&self) -> bool {
        false
    }

    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError> {
        match input {
            InferenceInput::Audio(req) => Ok(InferenceOutput::Audio(self.generate_music(req)?)),
            _ => Err(InferenceError::InputMismatch {
                expected: Modality::Audio,
                model_id: ACEMUSIC_FLASH_MODEL_ID.to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::GenerationRequest;

    #[test]
    fn test_acemusic_pipeline_rejects_empty_prompt_and_video_input() {
        clear_resident_acemusic_flash_cache();
        let out_dir = std::env::temp_dir().join("rti_acemusic_unit");
        let pipe = AceMusicFlashPipeline::new(out_dir);
        assert_eq!(pipe.model_id(), ACEMUSIC_FLASH_MODEL_ID);
        assert_eq!(pipe.modality(), Modality::Audio);

        let empty_req = AudioGenerationRequest {
            prompt: "   ".to_string(),
            ..Default::default()
        };
        assert!(matches!(pipe.generate_music(&empty_req), Err(InferenceError::Config(_))));

        let wrong = InferenceInput::Video(GenerationRequest {
            prompt: "test".to_string(),
            negative_prompt: None,
            seed: None,
            num_frames: None,
            width: None,
            height: None,
            steps: None,
            guidance_scale: None,
            first_frame: None,
            last_frame: None,
            reference_frames: vec![],
            continuation: false,
            model_id: None,
            model_variant: None,
            audio: None,
            audio_duration: None,
            duration: None,
            reference_audio: None,
            lip_sync: None,
            camera_movement: None,
            reference_audio_tail: None,
            enable_scene_cuts: None,
            context_noise_sigma: None,
            latent_tail_path: None,
            latent_tail_frames: None,
            emit_latent_tail: None,
            sink_frame_path: None,
            mid_anchor_paths: vec![],
            hierakv_shallow_blocks: None,
            window_prompts: vec![],
            window_overlap_sec: None,
            progress_callback: None,
            ..Default::default()
        });
        assert!(matches!(pipe.execute(&wrong), Err(InferenceError::InputMismatch { .. })));
    }
}
