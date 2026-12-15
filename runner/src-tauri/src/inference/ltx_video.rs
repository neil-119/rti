//! LTX-Video Architecture Definition & SafeTensors Validation.
//! Strictly loads weights from .safetensors files. Fails closed cleanly until a
//! full pure-Rust LTX neural DiT/VAE graph is wired (no procedural fallbacks).

use candle_core::Device;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::{
    GenerationRequest, GenerationResult, InferenceError, InferenceInput, InferenceOutput, Modality,
    ModelCapabilities, ModelEngine,
};
use crate::model_store::ModelManifest;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtxVideoConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_layers: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub cross_attention_dim: usize,
    pub caption_channels: usize,
    pub rms_norm_eps: f64,
}

impl Default for LtxVideoConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_attention_heads: 32,
            num_layers: 28,
            in_channels: 128,
            out_channels: 128,
            cross_attention_dim: 2048,
            caption_channels: 4096,
            rms_norm_eps: 1e-6,
        }
    }
}

/// LTX-Video 3D DiT & Causal VAE Inference Pipeline
pub struct LtxVideoPipeline {
    #[allow(dead_code)]
    config: LtxVideoConfig,
    manifest: ModelManifest,
    #[allow(dead_code)]
    device: Device,
    execution_locked: bool,
}

impl LtxVideoPipeline {
    pub fn new(
        config: LtxVideoConfig,
        manifest: ModelManifest,
        device: Device,
    ) -> Result<Self, InferenceError> {
        Self::new_with_lock(config, manifest, device, true)
    }

    pub fn new_with_lock(
        config: LtxVideoConfig,
        manifest: ModelManifest,
        device: Device,
        execution_locked: bool,
    ) -> Result<Self, InferenceError> {
        if manifest.safetensor_files.is_empty() {
            return Err(InferenceError::ModelStore(
                crate::model_store::ModelStoreError::NotFound(
                    "No SafeTensors weights found for LTX-Video".into(),
                ),
            ));
        }
        for file in &manifest.safetensor_files {
            crate::model_store::ModelStore::validate_safetensors_extension(file)?;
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
            model_id: "ltx-video".to_string(),
            display_name: "LTX-Video 2B (Fast 20s+)".to_string(),
            supports_first_frame: true,
            supports_references: true,
            default_quant: "bf16".to_string(),
            available_quants: vec!["bf16".into(), "fp16".into(), "fp8".into(), "int8".into()],
            default_resolution: "720p".to_string(),
        }
    }

    /// Validates lock state and fails closed because LTX-Video neural DiT/VAE inference is not wired.
    pub fn generate_to_file(
        &self,
        _req: &GenerationRequest,
        _output_dir: &Path,
    ) -> Result<GenerationResult, InferenceError> {
        if self.execution_locked {
            return Err(InferenceError::ExecutionLocked);
        }

        Err(InferenceError::Config(
            "LTX-Video neural DiT/VAE forward pass is not implemented; synthetic fallback has been removed. Use MiniMax-H3 / pi-H3 DWD or Wan 2.1."
                .to_string(),
        ))
    }
}

impl ModelEngine for LtxVideoPipeline {
    fn model_id(&self) -> &str {
        "ltx-video"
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
                model_id: "ltx-video".to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_manifest(files: Vec<PathBuf>) -> ModelManifest {
        ModelManifest {
            model_id: "ltx-video".into(),
            directory: PathBuf::from("."),
            safetensor_files: files,
            total_bytes: 1024,
            available_quants: vec![],
            active_quant: Some("bf16".into()),
            is_valid: true,
        }
    }

    #[test]
    fn test_ltx_video_rejects_non_safetensors_and_enforces_lock() {
        let bad = dummy_manifest(vec![PathBuf::from("model.ckpt")]);
        assert!(LtxVideoPipeline::new(LtxVideoConfig::default(), bad, Device::Cpu).is_err());

        let good = dummy_manifest(vec![PathBuf::from("ltx_video_bf16.safetensors")]);
        let mut pipe = LtxVideoPipeline::new(LtxVideoConfig::default(), good, Device::Cpu).unwrap();
        assert!(pipe.is_locked());
        let req = GenerationRequest::default();
        assert!(matches!(
            pipe.generate_to_file(&req, Path::new(".")),
            Err(InferenceError::ExecutionLocked)
        ));

        pipe.unlock_execution();
        assert!(matches!(
            pipe.generate_to_file(&req, Path::new(".")),
            Err(InferenceError::Config(_))
        ));
    }
}
