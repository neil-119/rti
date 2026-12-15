//! Wan 2.1 Video Architecture Implementation using Hugging Face Candle.
//! Strictly loads weights from .safetensors files and routes to the neural
//! `Wan2_1RealPipeline` (UMT5-XXL + 1.3B DiT + 3D Causal VAE).

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::{
    GenerationRequest, GenerationResult, InferenceError, InferenceInput, InferenceOutput, Modality,
    ModelCapabilities, ModelEngine,
};
use crate::model_store::{ModelManifest, ModelStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wan2_1Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_layers: usize,
    pub patch_size: (usize, usize, usize), // (t, h, w) = (1, 2, 2)
    pub in_channels: usize,                // 16 latent channels
    pub out_channels: usize,               // 16 latent channels
    pub rms_norm_eps: f64,
}

impl Default for Wan2_1Config {
    fn default() -> Self {
        Self {
            hidden_size: 1536,
            intermediate_size: 8960,
            num_attention_heads: 12,
            num_layers: 30,
            patch_size: (1, 2, 2),
            in_channels: 16,
            out_channels: 16,
            rms_norm_eps: 1e-6,
        }
    }
}

pub struct WanRMSNorm {
    weight: Tensor,
    eps: f64,
}

impl WanRMSNorm {
    pub fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let variance = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let x_norm = x.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        x_norm.broadcast_mul(&self.weight)
    }
}

/// Wan 2.1 Video DiT & VAE Inference Pipeline
pub struct Wan2_1Pipeline {
    #[allow(dead_code)]
    config: Wan2_1Config,
    manifest: ModelManifest,
    device: Device,
    execution_locked: bool,
}

fn resolve_weights_in_candidates(candidates: &[PathBuf]) -> Result<PathBuf, InferenceError> {
    candidates
        .iter()
        .find(|d| {
            d.join("wan2.1_t2v_1.3B_fp16.safetensors").exists()
                && d.join("wan_2.1_vae.safetensors").exists()
                && d.join("umt5_xxl_fp8_e4m3fn_scaled.safetensors").exists()
                && d.join("spiece.model").exists()
        })
        .cloned()
        .ok_or_else(|| {
            InferenceError::Config(
                "Wan 2.1 required .safetensors model files (`wan2.1_t2v_1.3B_fp16.safetensors`, \
                 `wan_2.1_vae.safetensors`, `umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `spiece.model`) \
                 were not found. Missing neural weights cannot fall back to synthetic video."
                    .to_string(),
            )
        })
}

impl Wan2_1Pipeline {
    pub fn new(
        config: Wan2_1Config,
        manifest: ModelManifest,
        device: Device,
    ) -> Result<Self, InferenceError> {
        Self::new_with_lock(config, manifest, device, true)
    }

    pub fn new_with_lock(
        config: Wan2_1Config,
        manifest: ModelManifest,
        device: Device,
        execution_locked: bool,
    ) -> Result<Self, InferenceError> {
        if manifest.safetensor_files.is_empty() {
            return Err(InferenceError::ModelStore(
                crate::model_store::ModelStoreError::NotFound(
                    "No SafeTensors weights found for Wan 2.1".into(),
                ),
            ));
        }
        for file in &manifest.safetensor_files {
            ModelStore::validate_safetensors_extension(file)?;
        }
        Ok(Self {
            config,
            manifest,
            device,
            execution_locked,
        })
    }

    pub fn unlock_execution(&mut self) {
        self.execution_locked = false;
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            model_id: "wan-2.1".to_string(),
            display_name: "Wan 2.1 Video (1.3B)".to_string(),
            supports_first_frame: true,
            supports_references: true,
            default_quant: "fp16".to_string(),
            available_quants: vec!["fp16".into(), "bf16".into(), "fp8".into(), "int8".into()],
            default_resolution: "720p".to_string(),
        }
    }

    /// Generates video via the real neural `Wan2_1RealPipeline` and writes an MP4 to `output_dir`.
    pub fn generate_to_file(
        &self,
        req: &GenerationRequest,
        output_dir: &Path,
    ) -> Result<GenerationResult, InferenceError> {
        if self.execution_locked {
            return Err(InferenceError::ExecutionLocked);
        }

        let raw_width = req.width.unwrap_or(640).clamp(64, 1920);
        let raw_height = req.height.unwrap_or(360).clamp(64, 1920);
        let width = (raw_width / 2) * 2;
        let height = (raw_height / 2) * 2;
        let num_frames = req.num_frames.unwrap_or(24).clamp(1, 240);
        let steps = req.steps.unwrap_or(20).clamp(1, 100);
        let guidance_scale = req.guidance_scale.unwrap_or(6.0);
        let seed = req.seed.unwrap_or(42);
        let filename = format!("wan2_1_{}.mp4", uuid::Uuid::new_v4());
        let output_path = output_dir.join(&filename);

        if !output_dir.exists() {
            std::fs::create_dir_all(output_dir)?;
        }

        let mut models_candidates = ModelStore::resolve_model_dir_candidates("wan-2.1");
        models_candidates.push(output_dir.join("models").join("wan-2.1"));
        models_candidates.push(self.manifest.directory.join("models").join("wan-2.1"));
        models_candidates.push(self.manifest.directory.clone());

        let model_dir = resolve_weights_in_candidates(&models_candidates)?;

        super::vram_manager::vram_manager().prepare_for("wan2_1");
        let dtype = if matches!(self.device, Device::Cuda(_)) {
            DType::F16
        } else {
            DType::F32
        };

        let real_pipeline = super::wan_pipeline::Wan2_1RealPipeline::load(&model_dir, &self.device, dtype)?;
        real_pipeline
            .generate(
                &req.prompt,
                req.negative_prompt.as_deref(),
                width,
                height,
                num_frames,
                steps,
                guidance_scale,
                seed,
                &output_path,
            )
            .map_err(InferenceError::Candle)
    }
}

impl ModelEngine for Wan2_1Pipeline {
    fn model_id(&self) -> &str {
        "wan-2.1"
    }

    fn modality(&self) -> Modality {
        Modality::Video
    }

    fn is_locked(&self) -> bool {
        self.execution_locked
    }

    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError> {
        match input {
            InferenceInput::Video(req) => {
                let out_dir = crate::enclave::get_enclave_dir().unwrap_or_else(|_| PathBuf::from("."));
                let res = self.generate_to_file(req, &out_dir)?;
                Ok(InferenceOutput::Video(res))
            }
            _ => Err(InferenceError::InputMismatch {
                expected: Modality::Video,
                model_id: "wan-2.1".to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_manifest(files: Vec<PathBuf>) -> ModelManifest {
        ModelManifest {
            model_id: "wan-2.1".into(),
            directory: PathBuf::from("."),
            safetensor_files: files,
            total_bytes: 1024,
            available_quants: vec![],
            active_quant: Some("fp16".into()),
            is_valid: true,
        }
    }

    #[test]
    fn test_wan2_1_rejects_non_safetensors_and_enforces_lock() {
        let bad = dummy_manifest(vec![PathBuf::from("model.pt")]);
        assert!(Wan2_1Pipeline::new(Wan2_1Config::default(), bad, Device::Cpu).is_err());

        let good = dummy_manifest(vec![PathBuf::from("wan2_1_fp16.safetensors")]);
        let mut pipe = Wan2_1Pipeline::new(Wan2_1Config::default(), good, Device::Cpu).unwrap();
        assert!(pipe.is_locked());
        let req = GenerationRequest::default();
        assert!(matches!(
            pipe.generate_to_file(&req, Path::new(".")),
            Err(InferenceError::ExecutionLocked)
        ));

        pipe.unlock_execution();
        let temp = std::env::temp_dir().join(format!("wan2_1_missing_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let res = resolve_weights_in_candidates(&[temp.clone()]);
        let _ = std::fs::remove_dir_all(&temp);
        assert!(matches!(res, Err(InferenceError::Config(_))));
    }
}
