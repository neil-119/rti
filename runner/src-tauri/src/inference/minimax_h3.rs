//! MiniMax H3 (Hailuo 3 / MiniMax-01) Architecture Implementation using Hugging Face Candle.
//! Strictly loads weights from .safetensors files.
//!
//! SAFETY MANDATE:
//! - ONLY .safetensors format is permitted.
//! - Execution is strictly gated by `execution_locked = true` until user review.

use candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{linear_no_bias, Linear, VarBuilder};
use serde::{Deserialize, Serialize};

use super::{
    GenerationRequest, GenerationResult, InferenceError, InferenceInput, InferenceOutput, Modality,
    ModelCapabilities, ModelEngine,
};
use crate::model_store::ModelManifest;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniMaxH3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f64,
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub time_embed_dim: usize,
}

impl Default for MiniMaxH3Config {
    fn default() -> Self {
        Self {
            hidden_size: 3072,
            intermediate_size: 8192,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            num_hidden_layers: 28,
            rms_norm_eps: 1e-6,
            patch_size: 2,
            in_channels: 16,
            out_channels: 16,
            time_embed_dim: 1024,
        }
    }
}

impl MiniMaxH3Config {
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.hidden_size == 0 {
            return Err(InferenceError::Config("hidden_size must be > 0".into()));
        }
        if self.num_attention_heads == 0 {
            return Err(InferenceError::Config(
                "num_attention_heads must be > 0".into(),
            ));
        }
        if self.num_key_value_heads == 0 {
            return Err(InferenceError::Config(
                "num_key_value_heads must be > 0".into(),
            ));
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(InferenceError::Config(format!(
                "hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(InferenceError::Config(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.num_hidden_layers == 0 {
            return Err(InferenceError::Config(
                "num_hidden_layers must be > 0".into(),
            ));
        }
        if self.rms_norm_eps <= 0.0 {
            return Err(InferenceError::Config(
                "rms_norm_eps must be strictly positive".into(),
            ));
        }
        Ok(())
    }
}

/// Root Mean Square Layer Normalization
pub struct RMSNorm {
    weight: Tensor,
    eps: f64,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> CandleResult<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = (x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)? + self.eps)?;
        let x_normed = x_f32.broadcast_div(&variance.sqrt()?)?.to_dtype(dtype)?;
        x_normed.broadcast_mul(&self.weight)
    }
}

/// SwiGLU Feed-Forward Network for MiniMax H3
pub struct MiniMaxMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl MiniMaxMlp {
    pub fn new(cfg: &MiniMaxH3Config, vb: VarBuilder) -> CandleResult<Self> {
        let gate_proj =
            linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?;
        let up_proj = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?;
        let down_proj =
            linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        let hidden = (gate * up)?;
        self.down_proj.forward(&hidden)
    }
}

/// Repeat key/value tensors along head dimension for Grouped-Query Attention (GQA)
pub fn repeat_kv(xs: Tensor, n_rep: usize) -> CandleResult<Tensor> {
    if n_rep == 1 {
        Ok(xs)
    } else {
        let (b_sz, n_kv_heads, seq_len, head_dim) = xs.dims4()?;
        xs.unsqueeze(2)?
            .expand((b_sz, n_kv_heads, n_rep, seq_len, head_dim))?
            .contiguous()?
            .reshape((b_sz, n_kv_heads * n_rep, seq_len, head_dim))
    }
}

/// Attention block for MiniMax H3 with multi-head queries and grouped KV
pub struct MiniMaxAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl MiniMaxAttention {
    pub fn new(cfg: &MiniMaxH3Config, vb: VarBuilder) -> CandleResult<Self> {
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let q_proj = linear_no_bias(
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            vb.pp("q_proj"),
        )?;
        let k_proj = linear_no_bias(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            vb.pp("k_proj"),
        )?;
        let v_proj = linear_no_bias(
            cfg.hidden_size,
            cfg.num_key_value_heads * head_dim,
            vb.pp("v_proj"),
        )?;
        let o_proj = linear_no_bias(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            vb.pp("o_proj"),
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Expand Key and Value heads to match Query heads via GQA repeat_kv
        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(k, n_rep)?;
        let v = repeat_kv(v, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let attn_probs = candle_nn::ops::softmax(&attn_weights, candle_core::D::Minus1)?;
        let output = attn_probs.matmul(&v)?;

        let output = output
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&output)
    }
}

/// A single Transformer / DiT block in MiniMax H3
pub struct MiniMaxH3Block {
    attn_norm: RMSNorm,
    attn: MiniMaxAttention,
    mlp_norm: RMSNorm,
    mlp: MiniMaxMlp,
}

impl MiniMaxH3Block {
    pub fn new(cfg: &MiniMaxH3Config, vb: VarBuilder) -> CandleResult<Self> {
        let attn_norm = RMSNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?;
        let attn = MiniMaxAttention::new(cfg, vb.pp("attn"))?;
        let mlp_norm = RMSNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("mlp_norm"))?;
        let mlp = MiniMaxMlp::new(cfg, vb.pp("mlp"))?;

        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let residual = x;
        let normed = self.attn_norm.forward(x)?;
        let attn_out = self.attn.forward(&normed)?;
        let h = (residual + attn_out)?;

        let residual = &h;
        let normed_mlp = self.mlp_norm.forward(&h)?;
        let mlp_out = self.mlp.forward(&normed_mlp)?;
        residual + mlp_out
    }
}

/// MiniMax H3 Core Model loaded purely from .safetensors
pub struct MiniMaxH3Model {
    pub config: MiniMaxH3Config,
    blocks: Vec<MiniMaxH3Block>,
    final_norm: RMSNorm,
}

impl MiniMaxH3Model {
    pub fn new(cfg: MiniMaxH3Config, vb: VarBuilder) -> CandleResult<Self> {
        if let Err(e) = cfg.validate() {
            return Err(candle_core::Error::Msg(e.to_string()));
        }
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        let blocks_vb = vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            blocks.push(MiniMaxH3Block::new(&cfg, blocks_vb.pp(i))?);
        }
        let final_norm = RMSNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("final_norm"))?;

        Ok(Self {
            config: cfg,
            blocks,
            final_norm,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let mut h = x.clone();
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        self.final_norm.forward(&h)
    }
}

/// Generation Pipeline for MiniMax H3.
/// Enforces SafeTensors-only loading and strict execution safety gate.
pub struct MiniMaxH3Pipeline {
    pub config: MiniMaxH3Config,
    pub manifest: ModelManifest,
    pub device: Device,
    /// Execution safety lock: Prevents unauthorized tensor execution until reviewed.
    execution_locked: bool,
}

impl MiniMaxH3Pipeline {
    /// Loads and validates MiniMax H3 from verified .safetensors files.
    pub fn load_safetensors(
        manifest: ModelManifest,
        device: Device,
    ) -> Result<Self, InferenceError> {
        // Strict SafeTensors verification: verify every shard
        for file in &manifest.safetensor_files {
            crate::model_store::ModelStore::validate_safetensors_extension(file)?;
        }

        // Try reading configuration if present
        let config_path = manifest.directory.join("config.json");
        let config = if config_path.exists() {
            let data = std::fs::read_to_string(&config_path)?;
            serde_json::from_str::<MiniMaxH3Config>(&data).unwrap_or_default()
        } else {
            MiniMaxH3Config::default()
        };

        config.validate()?;

        Ok(Self {
            config,
            manifest,
            device,
            // Mandate: Locked by default until reviewed by user
            execution_locked: true,
        })
    }

    pub fn new_with_lock(
        config: MiniMaxH3Config,
        manifest: ModelManifest,
        device: Device,
        locked: bool,
    ) -> Result<Self, InferenceError> {
        config.validate()?;
        Ok(Self {
            config,
            manifest,
            device,
            execution_locked: locked,
        })
    }

    pub fn is_locked(&self) -> bool {
        self.execution_locked
    }

    pub fn unlock(&mut self) {
        self.execution_locked = false;
    }

    pub fn lock(&mut self) {
        self.execution_locked = true;
    }

    pub fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            model_id: "minimax-h3".to_string(),
            display_name: "MiniMax H3 — Studio Cinema (31.7 GB)".to_string(),
            supports_first_frame: true,
            supports_references: true,
            default_quant: "int8".to_string(),
            available_quants: vec!["int8".into(), "bf16".into()],
            default_resolution: "720p".to_string(),
        }
    }

    /// Primary generation entry point routing directly to the real pure-Rust MiniMax H3 pipeline.
    /// Strictly respects `execution_locked` and fails closed when neural `.safetensors` weights are missing.
    pub fn generate(&self, req: &GenerationRequest) -> Result<GenerationResult, InferenceError> {
        if self.execution_locked {
            return Err(InferenceError::ExecutionLocked);
        }
        let out_dir = crate::enclave::get_enclave_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("rti_output"));
        self.generate_to_file(req, &out_dir)
    }

    /// Generates video via the pure-Rust MiniMax H3 / pi-H3 pipeline and writes MP4 to `output_dir`.
    /// Strictly respects `execution_locked` and fails closed when required `.safetensors` weights are missing.
    pub fn generate_to_file(
        &self,
        req: &GenerationRequest,
        output_dir: &std::path::Path,
    ) -> Result<GenerationResult, InferenceError> {
        if self.execution_locked {
            return Err(InferenceError::ExecutionLocked);
        }

        let filename = format!("minimax_h3_{}.mp4", uuid::Uuid::new_v4());
        let output_path = output_dir.join(&filename);

        if !output_dir.exists() {
            std::fs::create_dir_all(output_dir)?;
        }

        let requested_model = req
            .model_id
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let use_pi_4step_dwd = requested_model.contains("pi-4step-dwd")
            || requested_model.contains("4step_dwd")
            || requested_model.contains("4step-dwd");
        let use_pi_dwd = use_pi_4step_dwd
            || requested_model.contains("pi-2step-dwd")
            || requested_model.contains("pi_h3")
            || requested_model.contains("pi-h3")
            || requested_model.contains("dwd");
        let use_ref2va_turbo_8step = requested_model.contains("ref2va-turbo-8step")
            || requested_model.contains("ref2v_turbo_8step")
            || requested_model.contains("ref2va_turbo_8step")
            || requested_model.contains("ref2v-turbo-8step");
        let use_ref2va_turbo_4step = requested_model.contains("ref2va-turbo-4step")
            || requested_model.contains("ref2v_turbo_4step")
            || requested_model.contains("ref2va_turbo_4step")
            || requested_model.contains("ref2v-turbo-4step")
            || ((requested_model.contains("ref2va") || requested_model.contains("ref2v"))
                && requested_model.contains("turbo")
                && !use_ref2va_turbo_8step);
        let use_ref2va_turbo = !use_pi_dwd && (use_ref2va_turbo_4step || use_ref2va_turbo_8step);

        // Resolve and authorize optional first_frame, last_frame, reference_frames, reference_audio, and audio tail
        let resolved_first_frame = req
            .first_frame
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_last_frame = req
            .last_frame
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_ref_images =
            crate::inference::resolve_authorized_media_list(&req.reference_frames, output_dir);
        let resolved_ref_audio = req
            .reference_audio
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_ref_audios =
            crate::inference::resolve_authorized_media_list(&req.reference_audio_paths, output_dir);
        let resolved_ref_audio_tail = req
            .reference_audio_tail
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_latent_tail = req
            .latent_tail_path
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_sink_frame = req
            .sink_frame_path
            .as_deref()
            .and_then(|s| crate::inference::resolve_authorized_media_path(s, output_dir).ok());
        let resolved_mid_anchors =
            crate::inference::resolve_authorized_media_list(&req.mid_anchor_paths, output_dir);

        let is_st = |p: &std::path::Path| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.eq_ignore_ascii_case("safetensors"))
                .unwrap_or(false)
        };
        let needs_video_vae_encoder = (resolved_first_frame.is_some() && resolved_latent_tail.is_none())
            || resolved_last_frame.is_some()
            || !resolved_ref_images.is_empty()
            || resolved_sink_frame.as_deref().map(|p| !is_st(p)).unwrap_or(false)
            || resolved_mid_anchors.iter().any(|p| !is_st(p));

        // Attempt execution via RTI MiniMax H3 Real Neural Inference Engine on CUDA
        let mut models_candidates = crate::model_store::ModelStore::resolve_model_dir_candidates("minimax-h3");
        models_candidates.push(output_dir.join("models").join("minimax-h3"));
        models_candidates.push(self.manifest.directory.join("models").join("minimax-h3"));
        models_candidates.push(self.manifest.directory.clone());
        let m_dir = resolve_weights_in_candidates(
            &models_candidates,
            &self.manifest.directory,
            use_pi_dwd,
            use_pi_4step_dwd,
            use_ref2va_turbo,
            needs_video_vae_encoder,
        )?;

        let dwd_adapter_path = if use_pi_dwd {
            let (preferred_filename, legacy_filename) = if use_pi_4step_dwd {
                (
                    "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
                    "pi_h3_4step_dwd_adapter_int8_convrot.safetensors",
                )
            } else {
                (
                    "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
                    "pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
                )
            };
            let preferred = m_dir.join(preferred_filename);
            let legacy = m_dir.join(legacy_filename);
            let candidate = if preferred.is_file() {
                preferred
            } else if legacy.is_file() {
                legacy
            } else {
                return Err(InferenceError::Config(format!(
                    "Requested pi-H3 {}-step DWD model, but adapter safetensors was not found at {:?} (or legacy {:?}). Download {} from Lakonik/pi-H3.",
                    if use_pi_4step_dwd { 4 } else { 2 },
                    preferred,
                    legacy,
                    preferred_filename
                )));
            };
            crate::model_store::ModelStore::validate_safetensors_extension(&candidate)?;
            Some(candidate)
        } else {
            None
        };

        let lora_adapter_path = if use_ref2va_turbo {
            let (preferred_filename, fallback_filename) = if use_ref2va_turbo_8step {
                (
                    "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                    "minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
                )
            } else {
                (
                    "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                    "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                )
            };
            let preferred = m_dir.join(preferred_filename);
            let fallback = m_dir.join(fallback_filename);
            let candidate = if preferred.is_file() {
                preferred
            } else if fallback.is_file() {
                fallback
            } else {
                return Err(InferenceError::Config(format!(
                    "Requested LightX2V Ref2VA Turbo {}-step model, but LoRA safetensors was not found at {:?} (or fallback {:?}). Download {} from lightx2v/Minimax-h3-Turbo.",
                    if use_ref2va_turbo_8step { 8 } else { 4 },
                    preferred,
                    fallback,
                    preferred_filename
                )));
            };
            crate::model_store::ModelStore::validate_safetensors_extension(&candidate)?;
            Some(candidate)
        } else {
            None
        };

        let known_lora_download_hint = |fname: &str| -> &'static str {
            let lower = fname.to_ascii_lowercase();
            if lower.contains("combat_v3") || lower.contains("combat-v3") {
                "https://huggingface.co/JOKER141/MiniMax-H3-Combat-Base-V2 (H3_COMBAT_V3.safetensors)"
            } else if lower.contains("combat_v2") || lower.contains("combat-v2") || lower.contains("combat") {
                "https://huggingface.co/JOKER141/MiniMax-H3-Combat-Base-V2 (H3_Combat_V2.safetensors)"
            } else if lower.contains("anime") {
                "https://huggingface.co/JOKER141/H3-ANIME-LORA (H3_ANIME动漫LORA.safetensors -> save as h3_anime_lora.safetensors)"
            } else if lower.contains("ref2v_turbo") || lower.contains("turbo") {
                "https://huggingface.co/lightx2v/Minimax-h3-Turbo"
            } else {
                "the RTI Runner UI (LoRAs / Action & Anime Pack)"
            }
        };

        let mut resolved_loras: Vec<crate::inference::minimax_dit::LoraSpec> = Vec::new();
        if !req.loras.is_empty() {
            for item in &req.loras {
                let raw_name = item.name.trim();
                if raw_name.is_empty()
                    || raw_name.contains('/')
                    || raw_name.contains('\\')
                    || raw_name.contains("..")
                {
                    return Err(InferenceError::Config(format!(
                        "Invalid LoRA filename '{}': filename-only .safetensors names are required (no path separators).",
                        raw_name
                    )));
                }
                crate::model_store::ModelStore::validate_safetensors_extension(std::path::Path::new(raw_name))?;
                let loras_dir = m_dir.join("loras");
                let mut candidates = vec![loras_dir.join(raw_name), m_dir.join(raw_name)];
                let lower = raw_name.to_ascii_lowercase();
                if lower == "h3_anime_lora.safetensors" {
                    candidates.push(loras_dir.join("H3_ANIME动漫LORA.safetensors"));
                    candidates.push(m_dir.join("H3_ANIME动漫LORA.safetensors"));
                } else if raw_name == "H3_ANIME动漫LORA.safetensors" {
                    candidates.push(loras_dir.join("h3_anime_lora.safetensors"));
                    candidates.push(m_dir.join("h3_anime_lora.safetensors"));
                }
                let found = candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
                    InferenceError::Config(format!(
                        "LORA_NOT_INSTALLED: Requested LoRA '{}' is not installed on this runner (expected in {:?}). Prompt the user to install '{}' from the RTI Runner UI (LoRAs / Action & Anime Pack) or download it from {}, or retry without this LoRA.",
                        raw_name,
                        loras_dir,
                        raw_name,
                        known_lora_download_hint(raw_name)
                    ))
                })?;
                crate::model_store::ModelStore::validate_safetensors_extension(&found)?;
                let strength = (item.strength as f64).clamp(-2.0, 2.0);
                if let (Some(s), Some(e)) = (item.start_step, item.end_step) {
                    if e <= s {
                        return Err(InferenceError::Config(format!(
                            "Invalid step range for LoRA '{}': end_step ({}) must be > start_step ({}).",
                            raw_name, e, s
                        )));
                    }
                }
                resolved_loras.push(crate::inference::minimax_dit::LoraSpec {
                    path: found,
                    strength,
                    start_step: item.start_step,
                    end_step: item.end_step,
                });
            }
        } else if let Some(ref lp) = lora_adapter_path {
            resolved_loras.push(crate::inference::minimax_dit::LoraSpec::full(lp.clone(), 1.0));
        }

        let explicit_sampler = match req.sampler.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("euler") => Some(crate::inference::minimax_pipeline::MiniMaxSampler::Euler),
            Some("res_multistep") | Some("resmultistep") => {
                Some(crate::inference::minimax_pipeline::MiniMaxSampler::ResMultistep)
            }
            Some("auto") | None | Some("") => Some(crate::inference::minimax_pipeline::MiniMaxSampler::Auto),
            Some(other) => {
                return Err(InferenceError::Config(format!(
                    "Unsupported sampler '{}'. Expected 'auto', 'euler', or 'res_multistep'.",
                    other
                )));
            }
        };

        let engine_steps = if use_pi_4step_dwd {
            req.steps.unwrap_or(4).clamp(1, 4)
        } else if use_pi_dwd {
            req.steps.unwrap_or(2).clamp(1, 4)
        } else if use_ref2va_turbo_8step {
            req.steps.unwrap_or(8).clamp(1, 16)
        } else if use_ref2va_turbo_4step {
            req.steps.unwrap_or(4).clamp(1, 16)
        } else {
            req.steps.unwrap_or(20).clamp(4, 50)
        };
        let target_duration = req.duration.unwrap_or(5.0);
        let enable_audio = req.audio.unwrap_or(true);
        let target_w = req.width.unwrap_or(960).clamp(192, 1920);
        let target_h = req.height.unwrap_or(544).clamp(192, 1920);
        let cb_ref = req.progress_callback.as_ref().map(|f| &**f as &dyn Fn(crate::inference::ProgressUpdate));

        let should_emit_tail = req.emit_latent_tail.unwrap_or(use_pi_dwd);
        let latent_tail_filename = if should_emit_tail {
            let stem = filename.trim_end_matches(".mp4");
            Some(format!("latent_tail_{}.safetensors", stem))
        } else {
            None
        };
        let latent_tail_out_path = latent_tail_filename
            .as_ref()
            .map(|name| output_dir.join(name));

        crate::inference::minimax_pipeline::generate_minimax_h3_video_with_options(
            &req.prompt,
            &m_dir,
            &output_path,
            target_w,
            target_h,
            engine_steps,
            target_duration,
            enable_audio,
            0,
            crate::inference::minimax_pipeline::MiniMaxChainedOptions {
                custom_sigmas: None,
                on_progress: cb_ref,
                reference_audio_path: resolved_ref_audio.as_deref(),
                reference_audio_paths: if resolved_ref_audios.is_empty() {
                    None
                } else {
                    Some(&resolved_ref_audios)
                },
                reference_audio_tail_path: resolved_ref_audio_tail.as_deref(),
                reference_image_paths: Some(&resolved_ref_images),
                first_frame_path: resolved_first_frame.as_deref(),
                last_frame_path: resolved_last_frame.as_deref(),
                dwd_adapter_path: dwd_adapter_path.as_deref(),
                lora_adapter_path: lora_adapter_path.as_deref(),
                loras: if resolved_loras.is_empty() {
                    None
                } else {
                    Some(&resolved_loras)
                },
                video_shift: req.video_shift,
                audio_shift: req.audio_shift,
                sampler: explicit_sampler,
                init_video_path: None,
                denoise_strength: None,
                seed: req.seed,
                continuation: req.continuation,
                enable_scene_cuts: req.enable_scene_cuts.unwrap_or(false),
                camera_movement: req.camera_movement.as_deref(),
                context_noise_sigma: req.context_noise_sigma,
                latent_tail_path: resolved_latent_tail.as_deref(),
                latent_tail_frames: req.latent_tail_frames,
                emit_latent_tail_path: latent_tail_out_path.as_deref(),
                sink_frame_path: resolved_sink_frame.as_deref(),
                mid_anchor_paths: if resolved_mid_anchors.is_empty() {
                    None
                } else {
                    Some(&resolved_mid_anchors)
                },
                hierakv_shallow_blocks: req.hierakv_shallow_blocks,
                window_prompts: if req.window_prompts.is_empty() {
                    None
                } else {
                    Some(&req.window_prompts)
                },
                window_overlap_sec: req.window_overlap_sec,
            },
        )
        .map_err(|e| {
            eprintln!("[MiniMaxH3Engine] Pure Rust pipeline generation error: {:?}", e);
            InferenceError::Candle(e)
        })?;

        if !output_path.exists() {
            return Err(InferenceError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("MiniMax H3 pipeline completed without creating {:?}", output_path),
            )));
        }

        let measured_duration = crate::inference::probe_media_duration_secs(&output_path)
            .unwrap_or(target_duration);
        let emitted_tail = latent_tail_out_path
            .as_ref()
            .filter(|p| p.is_file())
            .and(latent_tail_filename);
        Ok(GenerationResult {
            model_id: if use_pi_4step_dwd {
                "minimax-h3-pi-4step-dwd-int8.safetensors".to_string()
            } else if use_pi_dwd {
                "minimax-h3-pi-2step-dwd-int8.safetensors".to_string()
            } else if use_ref2va_turbo_8step {
                "minimax-h3-ref2va-turbo-8step-int8.safetensors".to_string()
            } else if use_ref2va_turbo_4step {
                "minimax-h3-ref2va-turbo-4step-int8.safetensors".to_string()
            } else {
                "minimax-h3".to_string()
            },
            asset_filename: filename,
            width: target_w,
            height: target_h,
            duration_seconds: measured_duration,
            format: "video/mp4".to_string(),
            prompt: req.prompt.clone(),
            latent_tail_filename: emitted_tail,
        })
    }
}

/// Validates SafeTensors tensor offsets (`start_off <= end_off`, `end <= file_len`, and exact byte size)
/// and ensures arithmetic never overflows.
pub fn validate_and_resolve_tensor_offsets(
    header_end: u64,
    file_len: u64,
    start_off: u64,
    end_off: u64,
    max_tensor_bytes: usize,
) -> Option<(u64, usize)> {
    if start_off > end_off {
        return None;
    }
    let byte_len_u64 = end_off.checked_sub(start_off)?;
    if byte_len_u64 == 0 || byte_len_u64 > (max_tensor_bytes as u64) {
        return None;
    }
    let abs_start = header_end.checked_add(start_off)?;
    let abs_end = header_end.checked_add(end_off)?;
    if abs_start > abs_end || abs_end > file_len {
        return None;
    }
    Some((abs_start, byte_len_u64 as usize))
}

fn resolve_weights_in_candidates(
    candidates: &[std::path::PathBuf],
    manifest_dir: &std::path::Path,
    use_pi_dwd: bool,
    use_pi_4step_dwd: bool,
    use_ref2va_turbo: bool,
    needs_video_vae_encoder: bool,
) -> Result<std::path::PathBuf, InferenceError> {
    candidates
        .iter()
        .find(|d| {
            let has_dit = if use_pi_dwd {
                d.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors").exists()
                    || d.join("minimax_h3_fl2va_pruned_bf16.safetensors").exists()
            } else if use_ref2va_turbo {
                d.join("minimax_h3_ref2va_pruned_int8_convrot.safetensors").exists()
                    || d.join("minimax_h3_ref2va_pruned_bf16.safetensors").exists()
            } else {
                d.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors").exists()
                    || d.join("minimax_h3_ref2va_pruned_int8_convrot.safetensors").exists()
            };
            let has_qwen = d.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors").exists();
            let has_vae = if use_pi_dwd && !needs_video_vae_encoder {
                true
            } else {
                d.join("minimax_h3_video_vae_int8_convrot.safetensors").exists()
            };
            has_dit && has_qwen && has_vae
        })
        .cloned()
        .ok_or_else(|| {
            InferenceError::Config(format!(
                "Required MiniMax-H3 / {} .safetensors model files (DiT + Qwen3-VL + required VAE/adapter) were not found in {:?}. Missing weights cannot fall back to synthetic video.",
                if use_pi_4step_dwd {
                    "pi-H3 4-step DWD"
                } else if use_pi_dwd {
                    "pi-H3 2-step DWD"
                } else if use_ref2va_turbo {
                    "LightX2V Ref2VA Turbo"
                } else {
                    "FL2VA/Ref2VA"
                },
                manifest_dir
            ))
        })
}

impl ModelEngine for MiniMaxH3Pipeline {
    fn model_id(&self) -> &str {
        "minimax-h3"
    }

    fn modality(&self) -> Modality {
        Modality::Video
    }

    fn is_locked(&self) -> bool {
        self.is_locked()
    }

    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError> {
        match input {
            InferenceInput::Video(req) => {
                let res = self.generate(req)?;
                Ok(InferenceOutput::Video(res))
            }
            _ => Err(InferenceError::InputMismatch {
                expected: Modality::Video,
                model_id: self.model_id().to_string(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_validation() {
        let valid_cfg = MiniMaxH3Config::default();
        assert!(valid_cfg.validate().is_ok());

        let mut invalid_cfg = valid_cfg.clone();
        invalid_cfg.num_attention_heads = 0;
        assert!(invalid_cfg.validate().is_err());

        let mut invalid_gqa = valid_cfg.clone();
        invalid_gqa.num_attention_heads = 24;
        invalid_gqa.num_key_value_heads = 7; // 24 % 7 != 0
        assert!(invalid_gqa.validate().is_err());
    }

    #[test]
    fn test_repeat_kv() {
        let dev = Device::Cpu;
        // Batch 1, 2 KV heads, seq_len 4, dim 8
        let t = Tensor::zeros((1, 2, 4, 8), DType::F32, &dev).unwrap();
        let expanded = repeat_kv(t, 3).unwrap();
        // Should become 2 * 3 = 6 heads
        assert_eq!(expanded.dims4().unwrap(), (1, 6, 4, 8));
    }

    #[test]
    fn test_execution_lock_enforced() {
        let manifest = ModelManifest {
            model_id: "minimax-h3".into(),
            directory: std::path::PathBuf::from("/tmp/minimax-h3"),
            safetensor_files: vec![std::path::PathBuf::from("/tmp/minimax-h3/model.safetensors")],
            total_bytes: 1024,
            available_quants: vec![],
            active_quant: None,
            is_valid: true,
        };

        let mut pipeline = MiniMaxH3Pipeline::new_with_lock(
            MiniMaxH3Config::default(),
            manifest,
            Device::Cpu,
            true,
        )
        .unwrap();

        assert!(pipeline.is_locked());

        let req = GenerationRequest {
            prompt: "Cinematic establishing shot of observatory at dusk".into(),
            negative_prompt: None,
            seed: Some(42),
            num_frames: Some(24),
            width: Some(1280),
            height: Some(720),
            steps: Some(25),
            guidance_scale: Some(7.5),
            ..Default::default()
        };

        // Must reject execution because execution_locked is true
        let result = pipeline.generate(&req);
        assert!(result.is_err());
        assert!(matches!(result.unwrap_err(), InferenceError::ExecutionLocked));

        // Test ModelEngine trait interface
        let engine: &dyn ModelEngine = &pipeline;
        let input = InferenceInput::Video(req.clone());
        let res = engine.execute(&input);
        assert!(res.is_err());
        assert!(matches!(res.unwrap_err(), InferenceError::ExecutionLocked));

        // Unlock and verify missing neural weights fail closed cleanly (no procedural fallback)
        pipeline.unlock();
        assert!(!pipeline.is_locked());

        let empty_dir = std::env::temp_dir().join(format!("minimax_h3_missing_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&empty_dir).unwrap();
        let unlocked_res = resolve_weights_in_candidates(&[empty_dir.clone()], &empty_dir, true, false, false, false);
        let _ = std::fs::remove_dir_all(&empty_dir);
        assert!(matches!(unlocked_res, Err(InferenceError::Config(_))));

        assert!(validate_and_resolve_tensor_offsets(100, 1000, 0, 200, 1024).is_some());
        assert!(validate_and_resolve_tensor_offsets(100, 1000, 200, 100, 1024).is_none());
        assert!(validate_and_resolve_tensor_offsets(100, 1000, 800, 950, 1024).is_none());
    }

    #[test]
    #[ignore = "requires RTX 5090 / DGX Spark and MiniMax H3 neural weights"]
    fn test_generate_to_file_locked_and_unlocked() {
        let models_dir = crate::model_store::ModelStore::default_dir().join("minimax-h3");
        let out_dir = crate::inference::ffmpeg::resolve_repo_relative_dir("sample_output")
            .unwrap_or_else(|| std::env::temp_dir().join("rti_sample_output"));
        std::fs::create_dir_all(&out_dir).expect("Create sample_output dir");

        let manifest = ModelManifest {
            model_id: "minimax-h3".into(),
            directory: models_dir.clone(),
            safetensor_files: vec![],
            total_bytes: 0,
            available_quants: vec![],
            active_quant: Some("int8".to_string()),
            is_valid: true,
        };

        let mut pipeline = MiniMaxH3Pipeline::new_with_lock(
            MiniMaxH3Config::default(),
            manifest,
            Device::Cpu,
            true,
        )
        .unwrap();

        let req = GenerationRequest {
            prompt: "Cartoon 90s anime style, Donald Trump in colourful anime aesthetic standing boldly on a Pokémon battle stadium pitch, winding up and throwing a Pokéball forward with determination shouting 'I choose you! Go!', the Pokéball bursts open in mid-air with a dramatic flash of electric lightning and energy sparks, an energetic anime Pikachu leaps out and lands dynamically on the stadium grass yelling 'Pikachu!', roaring stadium floodlights and cheering anime crowd, expressive anime cel animation, fluid motion".into(),
            negative_prompt: None,
            seed: None,
            num_frames: Some(192),
            width: Some(704),
            height: Some(480),
            steps: Some(4),
            duration: Some(8.0),
            guidance_scale: None,
            reference_frames: vec![out_dir.join("trump_cartoon_pokemon_ref.png").to_string_lossy().into_owned()],
            reference_audio: Some(out_dir.join("trump_pokemon_8s_audio.wav").to_string_lossy().into_owned()),
            audio: Some(true),
            lip_sync: Some(true),
            ..Default::default()
        };

        // 1. When locked, file generation is rejected
        assert!(pipeline.is_locked());
        let res_locked = pipeline.generate_to_file(&req, &out_dir);
        assert!(matches!(res_locked.unwrap_err(), InferenceError::ExecutionLocked));
        println!(">>> Verified: locked pipeline correctly rejects generation with ExecutionLocked");

        // 2. When unlocked, run full 8-second generation via chained options
        pipeline.unlock();
        assert!(!pipeline.is_locked());
        println!(">>> Pipeline unlocked. Executing 8-second Trump Pokemon generation on RTX 5090...");

        let output_mp4 = out_dir.join("trump_pokeball_extreme_8s_cartoon.mp4");
        let ref_img = out_dir.join("trump_cartoon_pokemon_ref.png");
        let ref_audio = out_dir.join("trump_pokemon_8s_audio.wav");

        let res = crate::inference::minimax_pipeline::generate_minimax_h3_video_chained_with_options(
            &req.prompt,
            &models_dir,
            &output_mp4,
            704,
            480,
            4,
            8.0,
            true,
            0,
            None,
            None,
            Some(&ref_audio),
            Some(&[ref_img]),
            None,
        ).expect("Generation failed");

        assert!(res.exists());
        let size = std::fs::metadata(&res).unwrap().len();
        assert!(size > 0, "Video file is empty");
        println!(">>> Test complete! Canonical output at {:?} ({} bytes)", res, size);
    }
}
