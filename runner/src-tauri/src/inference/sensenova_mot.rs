//! Pure-Rust Candle implementation of the SenseNova-U1.6 / U1.5 `NEO-unify` Mixture-of-Transformers (MoT)
//! unified multimodal image generation and editing architecture (`sensenova/SenseNova-U1.6-8B-MoT`).
//!
//! Architectural highlights (matching `OpenSenseNova/SenseNova-U1` `NEOChatModel`):
//! - **VAE-free & external-encoder-free:** Raw pixels enter via 2-stage patchify (`16x16` + `2x2` merge = `32x32` tokens)
//!   with 2D interleaved RoPE, and exit directly via a 2-conv PixelShuffle `ConvDecoder` (`fm_head`).
//! - **42-layer Qwen3-MoT backbone (`hidden=4096`, `32 Q / 8 KV` GQA, `head_dim=128`, `intermediate=12288`):**
//!   - Understanding branch (text prompts + single/multi-reference input images) runs ONCE into a 42-layer KV cache.
//!   - Generation branch (`_mot_gen` projections, QK-norms, layernorms, and SwiGLU MLP) attends bidirectionally to
//!     `[prefix_KV, target_gen_KV]` across the flow-matching denoising steps without mutating the prefix cache.
//! - **3D Split QK-RMSNorm & 3D RoPE:** `head_dim=128` splits into `[t:64, h:32, w:32]` with separate
//!   `q_norm`/`q_norm_hw` (`64` each), `rope_theta=5_000_000` (1D `t`), and `rope_theta_hw=10_000` (2D `h, w`).
//! - **Native `.safetensors`-only loader:** Supports sharded BF16 (`model.safetensors.index.json`), consolidated
//!   single-file BF16 (`SenseNova-U1.6-BF16.safetensors`), single-file `INT8 ConvRot` W8A8 (`group_size=256` Hadamard),
//!   and load-time `.safetensors` 4-step / 8-step LoRA adapters (`lora_down`, `lora_up`, `alpha`).
//!
//! Strictly `.safetensors`-only (zero Python, zero pickle).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, Result as CandleResult, Tensor, D};
use serde::Deserialize;

use crate::inference::hadamard::{build_hadamard_matrix, rotate_activation};
use crate::inference::safetensors_loader::SafeTensorsFile;

const ATTN_Q_CHUNK: usize = 1024;
const CONVROT_GROUP_SIZE: usize = 256;

/// Official SenseNova-U1.6 / U1.5 `NEOChatConfig` fields relevant to pure-Rust inference.
#[derive(Debug, Clone, Deserialize)]
pub struct SenseNovaConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_theta_hw")]
    pub rope_theta_hw: f64,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_downsample_ratio")]
    pub downsample_ratio: f64,
    #[serde(default = "default_vision_hidden")]
    pub vision_hidden_size: usize,
    #[serde(default = "default_rope_theta_hw")]
    pub rope_theta_vision: f64,
    #[serde(default = "default_noise_scale")]
    pub noise_scale: f64,
    #[serde(default = "default_noise_scale_base_len")]
    pub noise_scale_base_image_seq_len: usize,
    #[serde(default = "default_noise_scale_max")]
    pub noise_scale_max_value: f64,
    #[serde(default = "default_true")]
    pub add_noise_scale_embedding: bool,
    #[serde(default = "default_true")]
    pub use_pixel_head: bool,
    #[serde(default = "default_t_eps")]
    pub t_eps: f64,
    #[serde(default = "default_base_shift")]
    pub base_shift: f64,
    #[serde(default = "default_max_shift")]
    pub max_shift: f64,
    #[serde(default = "default_base_img_seq")]
    pub base_image_seq_len: usize,
    #[serde(default = "default_max_img_seq")]
    pub max_image_seq_len: usize,
}

fn default_hidden_size() -> usize { 4096 }
fn default_intermediate_size() -> usize { 12288 }
fn default_num_layers() -> usize { 42 }
fn default_num_heads() -> usize { 32 }
fn default_num_kv_heads() -> usize { 8 }
fn default_head_dim() -> usize { 128 }
fn default_vocab_size() -> usize { 151936 }
fn default_rms_eps() -> f64 { 1e-6 }
fn default_rope_theta() -> f64 { 5_000_000.0 }
fn default_rope_theta_hw() -> f64 { 10_000.0 }
fn default_patch_size() -> usize { 16 }
fn default_downsample_ratio() -> f64 { 0.5 }
fn default_vision_hidden() -> usize { 1024 }
fn default_noise_scale() -> f64 { 1.0 }
fn default_noise_scale_base_len() -> usize { 64 }
fn default_noise_scale_max() -> f64 { 16.0 }
fn default_true() -> bool { true }
fn default_t_eps() -> f64 { 0.02 }
fn default_base_shift() -> f64 { 0.5 }
fn default_max_shift() -> f64 { 1.15 }
fn default_base_img_seq() -> usize { 64 }
fn default_max_img_seq() -> usize { 4096 }

impl Default for SenseNovaConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_layers(),
            num_attention_heads: default_num_heads(),
            num_key_value_heads: default_num_kv_heads(),
            head_dim: default_head_dim(),
            vocab_size: default_vocab_size(),
            rms_norm_eps: default_rms_eps(),
            rope_theta: default_rope_theta(),
            rope_theta_hw: default_rope_theta_hw(),
            patch_size: default_patch_size(),
            downsample_ratio: default_downsample_ratio(),
            vision_hidden_size: default_vision_hidden(),
            rope_theta_vision: default_rope_theta_hw(),
            noise_scale: default_noise_scale(),
            noise_scale_base_image_seq_len: default_noise_scale_base_len(),
            noise_scale_max_value: default_noise_scale_max(),
            add_noise_scale_embedding: true,
            use_pixel_head: true,
            t_eps: default_t_eps(),
            base_shift: default_base_shift(),
            max_shift: default_max_shift(),
            base_image_seq_len: default_base_img_seq(),
            max_image_seq_len: default_max_img_seq(),
        }
    }
}

impl SenseNovaConfig {
    pub fn merge_size(&self) -> usize {
        ((1.0 / self.downsample_ratio).round() as usize).max(1)
    }

    pub fn cell_size(&self) -> usize {
        self.patch_size * self.merge_size()
    }

    /// Parses official HuggingFace `NEOChatModel` `config.json` (nested `llm_config` + `vision_config`).
    pub fn from_hf_json(raw: &str) -> CandleResult<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| candle_core::Error::Msg(format!("Invalid SenseNova config.json: {}", e)))?;
        let mut cfg = Self::default();
        if let Some(llm) = v.get("llm_config") {
            if let Some(x) = llm.get("hidden_size").and_then(|x| x.as_u64()) { cfg.hidden_size = x as usize; }
            if let Some(x) = llm.get("intermediate_size").and_then(|x| x.as_u64()) { cfg.intermediate_size = x as usize; }
            if let Some(x) = llm.get("num_hidden_layers").and_then(|x| x.as_u64()) { cfg.num_hidden_layers = x as usize; }
            if let Some(x) = llm.get("num_attention_heads").and_then(|x| x.as_u64()) { cfg.num_attention_heads = x as usize; }
            if let Some(x) = llm.get("num_key_value_heads").and_then(|x| x.as_u64()) { cfg.num_key_value_heads = x as usize; }
            if let Some(x) = llm.get("head_dim").and_then(|x| x.as_u64()) { cfg.head_dim = x as usize; }
            if let Some(x) = llm.get("vocab_size").and_then(|x| x.as_u64()) { cfg.vocab_size = x as usize; }
            if let Some(x) = llm.get("rms_norm_eps").and_then(|x| x.as_f64()) { cfg.rms_norm_eps = x; }
            if let Some(x) = llm.get("rope_theta").and_then(|x| x.as_f64()) { cfg.rope_theta = x; }
            if let Some(x) = llm.get("rope_theta_hw").and_then(|x| x.as_f64()) { cfg.rope_theta_hw = x; }
        }
        if let Some(vis) = v.get("vision_config") {
            if let Some(x) = vis.get("hidden_size").and_then(|x| x.as_u64()) { cfg.vision_hidden_size = x as usize; }
            if let Some(x) = vis.get("patch_size").and_then(|x| x.as_u64()) { cfg.patch_size = x as usize; }
            if let Some(x) = vis.get("rope_theta_vision").and_then(|x| x.as_f64()) { cfg.rope_theta_vision = x; }
        }
        if let Some(x) = v.get("downsample_ratio").and_then(|x| x.as_f64()) { cfg.downsample_ratio = x; }
        if let Some(x) = v.get("patch_size").and_then(|x| x.as_u64()) { cfg.patch_size = x as usize; }
        if let Some(x) = v.get("noise_scale").and_then(|x| x.as_f64()) { cfg.noise_scale = x; }
        if let Some(x) = v.get("noise_scale_base_image_seq_len").and_then(|x| x.as_u64()) { cfg.noise_scale_base_image_seq_len = x as usize; }
        if let Some(x) = v.get("noise_scale_max_value").and_then(|x| x.as_f64()) { cfg.noise_scale_max_value = x; }
        if let Some(x) = v.get("add_noise_scale_embedding").and_then(|x| x.as_bool()) { cfg.add_noise_scale_embedding = x; }
        if let Some(x) = v.get("use_pixel_head").and_then(|x| x.as_bool()) { cfg.use_pixel_head = x; }
        if let Some(x) = v.get("base_shift").and_then(|x| x.as_f64()) { cfg.base_shift = x; }
        if let Some(x) = v.get("max_shift").and_then(|x| x.as_f64()) { cfg.max_shift = x; }
        if let Some(x) = v.get("base_image_seq_len").and_then(|x| x.as_u64()) { cfg.base_image_seq_len = x as usize; }
        if let Some(x) = v.get("max_image_seq_len").and_then(|x| x.as_u64()) { cfg.max_image_seq_len = x as usize; }
        Ok(cfg)
    }

    pub fn load_from_dir(dir: &Path) -> CandleResult<Self> {
        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path)
                .map_err(|e| candle_core::Error::Msg(format!("Failed reading {:?}: {}", cfg_path, e)))?;
            Self::from_hf_json(&raw)
        } else {
            Ok(Self::default())
        }
    }
}

// ---------------------------------------------------------------------------
// Sharded / Single-File SafeTensors Store + LoRA Adapter Loader
// ---------------------------------------------------------------------------

/// Strictly `.safetensors`-only store supporting both single consolidated checkpoints
/// (`SenseNova-U1.6-BF16.safetensors` / `SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors`)
/// and sharded HuggingFace checkpoints (`model.safetensors.index.json` + `model-00001-of-00008.safetensors`).
pub struct ShardedSafeTensors {
    shards: Vec<SafeTensorsFile>,
    weight_map: HashMap<String, usize>,
}

impl ShardedSafeTensors {
    pub fn open<P: AsRef<Path>>(path: P) -> CandleResult<Self> {
        let p = path.as_ref();
        // Enforce .safetensors-only policy upfront even before disk stat, rejecting legacy pickle/pt paths immediately.
        if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let ext_lower = ext.to_ascii_lowercase();
            if ext_lower != "safetensors" && !p.is_dir() {
                return Err(candle_core::Error::Msg(format!(
                    "SenseNova weight policy violation: only .safetensors files are permitted (got {:?})",
                    p
                )));
            }
        }
        if p.is_file() {
            if p.extension().and_then(|e| e.to_str()) != Some("safetensors") {
                return Err(candle_core::Error::Msg(format!(
                    "SenseNova weight policy violation: only .safetensors files are permitted (got {:?})",
                    p
                )));
            }
            let st = SafeTensorsFile::open(p)?;
            let mut weight_map = HashMap::new();
            for name in st.tensor_names() {
                weight_map.insert(name, 0);
            }
            return Ok(Self {
                shards: vec![st],
                weight_map,
            });
        }

        if !p.is_dir() {
            return Err(candle_core::Error::Msg(format!(
                "SenseNova checkpoint path does not exist: {:?}",
                p
            )));
        }

        // Check for model.safetensors.index.json first (standard 8-shard HF release)
        let index_path = p.join("model.safetensors.index.json");
        if index_path.is_file() {
            let raw = std::fs::read_to_string(&index_path)
                .map_err(|e| candle_core::Error::Msg(format!("Failed reading {:?}: {}", index_path, e)))?;
            let json: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|e| candle_core::Error::Msg(format!("Invalid safetensors index JSON: {}", e)))?;
            let map_obj = json
                .get("weight_map")
                .and_then(|m| m.as_object())
                .ok_or_else(|| candle_core::Error::Msg("model.safetensors.index.json missing weight_map".into()))?;

            let mut file_to_idx: HashMap<String, usize> = HashMap::new();
            let mut shards: Vec<SafeTensorsFile> = Vec::new();
            let mut weight_map: HashMap<String, usize> = HashMap::new();

            for (tensor_name, shard_val) in map_obj {
                let shard_file = shard_val.as_str().ok_or_else(|| {
                    candle_core::Error::Msg(format!("Non-string shard entry for '{}'", tensor_name))
                })?;
                if !shard_file.ends_with(".safetensors") {
                    return Err(candle_core::Error::Msg(format!(
                        "SenseNova weight policy violation: shard '{}' is not .safetensors",
                        shard_file
                    )));
                }
                let shard_idx = if let Some(&idx) = file_to_idx.get(shard_file) {
                    idx
                } else {
                    let shard_path = p.join(shard_file);
                    let st = SafeTensorsFile::open(&shard_path)?;
                    let idx = shards.len();
                    shards.push(st);
                    file_to_idx.insert(shard_file.to_string(), idx);
                    idx
                };
                weight_map.insert(tensor_name.clone(), shard_idx);
            }
            return Ok(Self { shards, weight_map });
        }

        // Otherwise discover `.safetensors` files in directory (preferring Native INT8 ConvRot -> FP8 -> BF16 -> model.safetensors)
        for preferred in &[
            "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors",
            "SenseNova-U1.6-FP8-E4M3FN-W8A8.safetensors",
            "SenseNova-U1.6-BF16.safetensors",
            "model.safetensors",
        ] {
            let cand = p.join(preferred);
            if cand.is_file() {
                return Self::open(cand);
            }
        }

        let mut shard_paths: Vec<PathBuf> = std::fs::read_dir(p)
            .map_err(|e| candle_core::Error::Msg(format!("Failed scanning {:?}: {}", p, e)))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|fp| {
                fp.is_file()
                    && fp.extension().and_then(|e| e.to_str()) == Some("safetensors")
                    && !fp
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.to_lowercase().contains("lora"))
                        .unwrap_or(false)
            })
            .collect();
        shard_paths.sort();

        if shard_paths.is_empty() {
            return Err(candle_core::Error::Msg(format!(
                "No .safetensors weight files found in {:?}",
                p
            )));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut weight_map = HashMap::new();
        for (idx, sp) in shard_paths.iter().enumerate() {
            let st = SafeTensorsFile::open(sp)?;
            for name in st.tensor_names() {
                weight_map.insert(name, idx);
            }
            shards.push(st);
        }
        Ok(Self { shards, weight_map })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn tensor_dtype(&self, name: &str) -> CandleResult<safetensors::Dtype> {
        let &idx = self.weight_map.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("SenseNova tensor '{}' not found in safetensors", name))
        })?;
        self.shards[idx].tensor_dtype(name)
    }

    pub fn load_raw_u8(&self, name: &str, device: &Device) -> CandleResult<Tensor> {
        let &idx = self.weight_map.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("SenseNova tensor '{}' not found in safetensors", name))
        })?;
        self.shards[idx].load_raw_u8(name, device)
    }

    pub fn load_tensor(&self, name: &str, device: &Device, dtype: DType) -> CandleResult<Tensor> {
        let &idx = self.weight_map.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("SenseNova tensor '{}' not found in safetensors", name))
        })?;
        self.shards[idx].load_tensor(name, device, dtype)
    }
}

/// Optional `.safetensors` LoRA adapter (e.g. `SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors`).
pub struct SenseNovaLoraAdapter {
    file: SafeTensorsFile,
    is_comfy_prefixed: bool,
    strength: f64,
}

impl SenseNovaLoraAdapter {
    pub fn open<P: AsRef<Path>>(path: P, strength: f64) -> CandleResult<Self> {
        let p = path.as_ref();
        if p.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            return Err(candle_core::Error::Msg(format!(
                "SenseNova LoRA weight policy violation: only .safetensors adapters permitted (got {:?})",
                p
            )));
        }
        let file = SafeTensorsFile::open(p)?;
        let is_comfy_prefixed = file
            .tensor_names()
            .iter()
            .any(|k| k.starts_with("diffusion_model."));
        Ok(Self {
            file,
            is_comfy_prefixed,
            strength,
        })
    }

    fn key_names(&self, base_linear_prefix: &str) -> (String, String, String) {
        let pfx = if self.is_comfy_prefixed {
            format!("diffusion_model.{}", base_linear_prefix)
        } else {
            base_linear_prefix.to_string()
        };
        (
            format!("{}.lora_down.weight", pfx),
            format!("{}.lora_up.weight", pfx),
            format!("{}.alpha", pfx),
        )
    }

    /// Loads `(lora_down_f32 [rank, in], lora_up_f32 [out, rank], scale = strength * alpha / rank)`.
    pub fn load_pair(
        &self,
        base_linear_prefix: &str,
        device: &Device,
    ) -> CandleResult<Option<(Tensor, Tensor, f64)>> {
        let (down_k, up_k, alpha_k) = self.key_names(base_linear_prefix);
        if !self.file.contains(&down_k) {
            return Ok(None);
        }
        let down = self.file.load_tensor(&down_k, device, DType::F32)?;
        let up = self.file.load_tensor(&up_k, device, DType::F32)?;
        let rank = down.dim(0)? as f64;
        let alpha = if self.file.contains(&alpha_k) {
            let a = self.file.load_tensor(&alpha_k, &Device::Cpu, DType::F32)?;
            a.flatten_all()?.to_vec1::<f32>()?[0] as f64
        } else {
            rank
        };
        let scale = self.strength * alpha / rank.max(1.0);
        Ok(Some((down, up, scale)))
    }
}

// ---------------------------------------------------------------------------
// Core Primitives: RMSNorm, MotLinear (Dense BF16 + INT8 ConvRot + LoRA)
// ---------------------------------------------------------------------------

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn load(st: &ShardedSafeTensors, prefix: &str, eps: f64, device: &Device, dtype: DType) -> CandleResult<Self> {
        let weight = st.load_tensor(&format!("{}.weight", prefix), device, dtype)?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let var = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (var + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?.to_dtype(orig_dtype)?;
        normed.broadcast_mul(&self.weight)
    }
}

enum MotLinearKind {
    Dense {
        weight_t: Tensor, // [in, out] pre-transposed contiguous for zero-copy cuBLAS GEMM
        bias: Option<Tensor>,
    },
    CompactInt8ConvRot {
        weight_u8: Tensor,    // [out, in] raw two's-complement U8 (1 byte/param -> 18 GB VRAM!)
        weight_scale: Tensor, // [out, 1] F32
        bias: Option<Tensor>,
        h_matrix: Option<Arc<Tensor>>,
        group_size: usize,
        /// Optional unmerged low-rank LoRA residual `(lora_down_t [in, r], lora_up_t [r, out], scale)`
        /// applied directly in parallel so 24-32 GB GPUs keep full 18 GB INT8 VRAM savings with 4/8-step LoRAs!
        lora_residual: Option<(Tensor, Tensor, f64)>,
    },
}

struct MotLinear {
    kind: MotLinearKind,
}

impl MotLinear {
    /// Decodes a raw GPU `U8` two's-complement INT8 tensor to signed `F32` without CPU roundtrip.
    fn decode_u8_signed_f32(w_u8: &Tensor) -> CandleResult<Tensor> {
        let w_f32 = w_u8.to_dtype(DType::F32)?;
        let is_neg = w_u8.ge(128u8)?;
        is_neg.where_cond(&w_f32.affine(1.0, -256.0)?, &w_f32)
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &ShardedSafeTensors,
        prefix: &str,
        lora: Option<&SenseNovaLoraAdapter>,
        h_256_dtype: Option<&Arc<Tensor>>,
        h_256_f32: Option<&Tensor>,
        fuse_bf16_unrotated: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let w_key = format!("{}.weight", prefix);
        let s_key = format!("{}.weight_scale", prefix);
        let b_key = format!("{}.bias", prefix);

        let bias = if st.contains(&b_key) {
            Some(st.load_tensor(&b_key, device, dtype)?)
        } else {
            None
        };

        if st.contains(&s_key) {
            let native_dt = st.tensor_dtype(&w_key)?;
            let weight_scale = st.load_tensor(&s_key, device, DType::F32)?;
            let is_int8_convrot = native_dt == safetensors::Dtype::I8;

            if is_int8_convrot && !fuse_bf16_unrotated {
                // Compact 1-byte/param U8 storage for 24-32 GB GPUs (keeps full 18 GB INT8 footprint!)
                let weight_u8 = st.load_raw_u8(&w_key, device)?;
                let in_features = weight_u8.dim(1)?;
                let use_h = if in_features % CONVROT_GROUP_SIZE == 0 {
                    h_256_dtype.cloned()
                } else {
                    None
                };
                let lora_residual = if let Some(adapter) = lora {
                    if let Some((down, up, scale)) = adapter.load_pair(prefix, device)? {
                        let down_t = down.t()?.to_dtype(dtype)?.contiguous()?;
                        let up_t = up.t()?.to_dtype(dtype)?.contiguous()?;
                        Some((down_t, up_t, scale))
                    } else {
                        None
                    }
                } else {
                    None
                };
                return Ok(Self {
                    kind: MotLinearKind::CompactInt8ConvRot {
                        weight_u8,
                        weight_scale,
                        bias,
                        h_matrix: use_h,
                        group_size: CONVROT_GROUP_SIZE,
                        lora_residual,
                    },
                });
            }

            // High-VRAM fused path (or FP8 E4M3FN W8A8 which has group_size=0):
            // Algebraically fuse W_eff = ((W_q * scale) @ H_256) + (strength * alpha / r) * (B @ A)
            // in FP32 ONCE at load time, eliminating ALL per-step Hadamard rotations, FP32 casts,
            // transposes, and LoRA GEMMs!
            let mut w_f32 = if is_int8_convrot {
                let w_u8 = st.load_raw_u8(&w_key, device)?;
                let w_signed = Self::decode_u8_signed_f32(&w_u8)?;
                drop(w_u8);
                let w_scaled = w_signed.broadcast_mul(&weight_scale)?;
                drop(w_signed);
                let in_features = w_scaled.dim(1)?;
                if in_features % CONVROT_GROUP_SIZE == 0 {
                    if let Some(h_f32) = h_256_f32 {
                        rotate_activation(&w_scaled, h_f32, CONVROT_GROUP_SIZE)?
                    } else {
                        w_scaled
                    }
                } else {
                    w_scaled
                }
            } else {
                // FP8 E4M3FN W8A8 (group_size = 0, no Hadamard rotation)
                st.load_tensor(&w_key, device, DType::F32)?
                    .broadcast_mul(&weight_scale)?
            };

            if let Some(adapter) = lora {
                if let Some((down, up, scale)) = adapter.load_pair(prefix, device)? {
                    let delta = (up.matmul(&down)? * scale)?;
                    w_f32 = (w_f32 + delta)?;
                }
            }
            let weight_t = w_f32.to_dtype(dtype)?.t()?.contiguous()?;
            Ok(Self {
                kind: MotLinearKind::Dense { weight_t, bias },
            })
        } else {
            let mut w = st.load_tensor(&w_key, device, dtype)?;
            if let Some(adapter) = lora {
                if let Some((down, up, scale)) = adapter.load_pair(prefix, device)? {
                    // Exact FP32 merge: W += (strength * alpha / rank) * (lora_up @ lora_down)
                    let delta = (up.matmul(&down)? * scale)?;
                    w = (w.to_dtype(DType::F32)? + delta)?.to_dtype(dtype)?;
                }
            }
            let weight_t = w.t()?.contiguous()?;
            Ok(Self {
                kind: MotLinearKind::Dense { weight_t, bias },
            })
        }
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        match &self.kind {
            MotLinearKind::Dense { weight_t, bias } => {
                let dims = x.dims();
                let last = *dims.last().unwrap();
                let out_dim = weight_t.dim(1)?;
                let prefix_len: usize = dims[..dims.len() - 1].iter().product();
                let mut y = x.contiguous()?.reshape((prefix_len, last))?.matmul(weight_t)?;
                if let Some(b) = bias {
                    y = y.broadcast_add(b)?;
                }
                let mut out_shape = dims[..dims.len() - 1].to_vec();
                out_shape.push(out_dim);
                y.reshape(out_shape)
            }
            MotLinearKind::CompactInt8ConvRot {
                weight_u8,
                weight_scale,
                bias,
                h_matrix,
                group_size,
                lora_residual,
            } => {
                let target_dtype = x.dtype();
                let x_rot = if let Some(h) = h_matrix {
                    rotate_activation(x, h, *group_size)?
                } else {
                    x.contiguous()?
                };
                let w_dequant = Self::decode_u8_signed_f32(weight_u8)?
                    .broadcast_mul(weight_scale)?
                    .to_dtype(target_dtype)?;
                let w_t = w_dequant.t()?.contiguous()?;
                let dims = x_rot.dims();
                let last = dims[dims.len() - 1];
                let out_dim = w_t.dim(1)?;
                let prefix_len: usize = dims[..dims.len() - 1].iter().product();
                let mut y_flat = x_rot.contiguous()?.reshape((prefix_len, last))?.matmul(&w_t)?;
                if let Some(b) = bias {
                    y_flat = y_flat.broadcast_add(b)?;
                }
                if let Some((down_t, up_t, scale)) = lora_residual {
                    let x2d = x.contiguous()?.reshape((prefix_len, last))?;
                    let delta = (x2d.matmul(down_t)?.matmul(up_t)? * *scale)?;
                    y_flat = (y_flat + delta)?;
                }
                let mut out_shape = dims[..dims.len() - 1].to_vec();
                out_shape.push(out_dim);
                y_flat.reshape(out_shape)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rotary Position Embeddings (1D Interleaved for NEOVision, 3D Split-Half for Qwen3-MoT)
// ---------------------------------------------------------------------------

/// Interleaved 1D RoPE (`0::2`, `1::2`) matching `NEOVisionEmbeddings` (`modeling_neo_vit.py`).
fn apply_interleaved_rope_1d(x_f32: &Tensor, positions: &[usize], theta: f64) -> CandleResult<Tensor> {
    let (n, dim) = x_f32.dims2()?;
    let half = dim / 2;
    let dev = x_f32.device();

    let mut cos_v = Vec::with_capacity(n * half);
    let mut sin_v = Vec::with_capacity(n * half);
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / dim as f64))
        .collect();
    for &pos in positions {
        let p = pos as f64;
        for &f in &inv_freqs {
            let a = p * f;
            cos_v.push(a.cos() as f32);
            sin_v.push(a.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, (n, half), dev)?;
    let sin = Tensor::from_vec(sin_v, (n, half), dev)?;

    let pairs = x_f32.reshape((n, half, 2))?;
    let x1 = pairs.narrow(2, 0, 1)?.squeeze(2)?;
    let x2 = pairs.narrow(2, 1, 1)?.squeeze(2)?;
    let r1 = ((&x1 * &cos)? - (&x2 * &sin)?)?.unsqueeze(2)?;
    let r2 = ((&x1 * &sin)? + (&x2 * &cos)?)?.unsqueeze(2)?;
    Tensor::cat(&[r1, r2], 2)?.reshape((n, dim))
}

/// Split-half NeoX RoPE (`rotate_half(x) = cat(-x2, x1)`) matching `Qwen3Attention` (`modeling_qwen3.py`).
/// Input `x`: `[B, H, S, D]`, returns rotated `[B, H, S, D]`.
fn build_neox_cos_sin(
    positions: &[usize],
    dim: usize,
    theta: f64,
    device: &Device,
    dtype: DType,
) -> CandleResult<(Tensor, Tensor)> {
    let seq_len = positions.len();
    let half = dim / 2;
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / dim as f64))
        .collect();

    let mut cos_v = Vec::with_capacity(seq_len * dim);
    let mut sin_v = Vec::with_capacity(seq_len * dim);
    for &pos in positions {
        let p = pos as f64;
        for &f in &inv_freqs {
            let a = p * f;
            cos_v.push(a.cos() as f32);
            sin_v.push(a.sin() as f32);
        }
        // Duplicate freqs for `[freqs, freqs]` matching `emb = torch.cat((freqs, freqs), dim=-1)`
        for &f in &inv_freqs {
            let a = p * f;
            cos_v.push(a.cos() as f32);
            sin_v.push(a.sin() as f32);
        }
    }
    let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

fn rotate_half_neox(x: &Tensor) -> CandleResult<Tensor> {
    let d = x.dim(D::Minus1)?;
    let half = d / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[x2.neg()?, x1], D::Minus1)
}

fn apply_neox_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CandleResult<Tensor> {
    let rx = rotate_half_neox(x)?;
    x.broadcast_mul(cos)? + rx.broadcast_mul(sin)?
}

/// Precomputed 3D `(t, h, w)` RoPE tables shared across all 42 layers in a forward pass.
pub struct Precomputed3DRope {
    pub cos_t: Tensor,
    pub sin_t: Tensor,
    pub cos_h: Tensor,
    pub sin_h: Tensor,
    pub cos_w: Tensor,
    pub sin_w: Tensor,
}

impl Precomputed3DRope {
    pub fn build(
        t_pos: &[usize],
        h_pos: &[usize],
        w_pos: &[usize],
        cfg: &SenseNovaConfig,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let (cos_t, sin_t) = build_neox_cos_sin(t_pos, cfg.head_dim / 2, cfg.rope_theta, device, dtype)?;
        let (cos_h, sin_h) = build_neox_cos_sin(h_pos, cfg.head_dim / 4, cfg.rope_theta_hw, device, dtype)?;
        let (cos_w, sin_w) = build_neox_cos_sin(w_pos, cfg.head_dim / 4, cfg.rope_theta_hw, device, dtype)?;
        Ok(Self {
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
        })
    }
}

// ---------------------------------------------------------------------------
// NEOVisionEmbeddings (Patchify + 2D Interleaved RoPE + 2x2 Dense Merge)
// ---------------------------------------------------------------------------

struct NeoVisionEmbeddings {
    patch_w_t: Tensor, // [3*16*16, 1024]
    patch_b: Tensor,   // [1024]
    dense_w_t: Tensor, // [1024*2*2, 4096]
    dense_b: Tensor,   // [4096]
    embed_dim: usize,
    downsample_factor: usize,
    rope_theta_vision: f64,
}

impl NeoVisionEmbeddings {
    fn load(
        st: &ShardedSafeTensors,
        prefix: &str,
        cfg: &SenseNovaConfig,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let pw = st.load_tensor(&format!("{}.patch_embedding.weight", prefix), device, dtype)?;
        let pb = st.load_tensor(&format!("{}.patch_embedding.bias", prefix), device, dtype)?;
        let dw = st.load_tensor(&format!("{}.dense_embedding.weight", prefix), device, dtype)?;
        let db = st.load_tensor(&format!("{}.dense_embedding.bias", prefix), device, dtype)?;

        let (embed_dim, c_in, kh, kw) = pw.dims4()?;
        // Conv2d(3, 1024, k=16, s=16) on [N, 3, 16, 16] == flat matmul [N, 768] @ [768, 1024] + b!
        let patch_w_t = pw.reshape((embed_dim, c_in * kh * kw))?.t()?.contiguous()?;

        let (llm_dim, d_in, dkh, dkw) = dw.dims4()?;
        // Conv2d(1024, 4096, k=2, s=2) on [1, 1024, H, W] == flat matmul on [th*tw, 1024*2*2] @ [4096, 4096] + b!
        let dense_w_t = dw.reshape((llm_dim, d_in * dkh * dkw))?.t()?.contiguous()?;

        Ok(Self {
            patch_w_t,
            patch_b: pb,
            dense_w_t,
            dense_b: db,
            embed_dim,
            downsample_factor: cfg.merge_size(),
            rope_theta_vision: cfg.rope_theta_vision,
        })
    }

    /// `pixel_values`: `[N_total_patches, 3 * patch_size * patch_size]` (channel-first per patch).
    /// `grid_hw`: `&[(grid_h, grid_w)]` per image.
    /// Returns `[N_total_patches / downsample_factor^2, llm_dim]`.
    fn forward(&self, pixel_values: &Tensor, grid_hw: &[(usize, usize)]) -> CandleResult<Tensor> {
        let dtype = pixel_values.dtype();
        let patch_embeds = pixel_values
            .contiguous()?
            .matmul(&self.patch_w_t)?
            .broadcast_add(&self.patch_b)?
            .gelu_erf()?;

        // Compute per-patch `(abs_x, abs_y)` in row-major order across all images in `grid_hw`
        let total_patches: usize = grid_hw.iter().map(|&(h, w)| h * w).sum();
        let mut abs_x = Vec::with_capacity(total_patches);
        let mut abs_y = Vec::with_capacity(total_patches);
        for &(gh, gw) in grid_hw {
            for y in 0..gh {
                for x in 0..gw {
                    abs_x.push(x);
                    abs_y.push(y);
                }
            }
        }

        // Exact F32 2D interleaved RoPE: first half -> abs_x, second half -> abs_y
        let half = self.embed_dim / 2;
        let pe_f32 = patch_embeds.to_dtype(DType::F32)?;
        let part_x = apply_interleaved_rope_1d(&pe_f32.narrow(1, 0, half)?, &abs_x, self.rope_theta_vision)?;
        let part_y = apply_interleaved_rope_1d(&pe_f32.narrow(1, half, half)?, &abs_y, self.rope_theta_vision)?;
        let rotated = Tensor::cat(&[part_x, part_y], 1)?.to_dtype(dtype)?;

        // Dense 2x2 non-overlapping merge per image via direct GEMM
        let f = self.downsample_factor;
        let mut out_imgs = Vec::with_capacity(grid_hw.len());
        let mut cursor = 0usize;
        for &(gh, gw) in grid_hw {
            let n = gh * gw;
            let th = gh / f;
            let tw = gw / f;
            // [gh, gw, C] -> [th, f, tw, f, C] -> [th, tw, C, f, f] -> [th*tw, C*f*f]
            let img = rotated
                .narrow(0, cursor, n)?
                .reshape((th, f, tw, f, self.embed_dim))?
                .permute((0, 2, 4, 1, 3))?
                .contiguous()?
                .reshape((th * tw, self.embed_dim * f * f))?;
            let merged = img.matmul(&self.dense_w_t)?.broadcast_add(&self.dense_b)?;
            out_imgs.push(merged);
            cursor += n;
        }
        if out_imgs.len() == 1 {
            Ok(out_imgs.pop().unwrap())
        } else {
            Tensor::cat(&out_imgs, 0)
        }
    }
}

// ---------------------------------------------------------------------------
// TimestepEmbedder & ConvDecoder (`fm_modules.fm_head`)
// ---------------------------------------------------------------------------

struct TimestepEmbedder {
    fc1_w_t: Tensor,
    fc1_b: Tensor,
    fc2_w_t: Tensor,
    fc2_b: Tensor,
    freq_dim: usize,
}

impl TimestepEmbedder {
    fn load(st: &ShardedSafeTensors, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        let w0 = st.load_tensor(&format!("{}.mlp.0.weight", prefix), device, dtype)?;
        let b0 = st.load_tensor(&format!("{}.mlp.0.bias", prefix), device, dtype)?;
        let w2 = st.load_tensor(&format!("{}.mlp.2.weight", prefix), device, dtype)?;
        let b2 = st.load_tensor(&format!("{}.mlp.2.bias", prefix), device, dtype)?;
        let freq_dim = w0.dim(1)?;
        Ok(Self {
            fc1_w_t: w0.t()?.contiguous()?,
            fc1_b: b0,
            fc2_w_t: w2.t()?.contiguous()?,
            fc2_b: b2,
            freq_dim,
        })
    }

    /// Embeds scalar `t_val` (returns `[1, hidden_size]` ready for broadcast add across all image tokens).
    fn forward_scalar(&self, t_val: f64, device: &Device, dtype: DType) -> CandleResult<Tensor> {
        let half = self.freq_dim / 2;
        let max_period = 10_000.0f64;
        let mut emb = vec![0.0f32; self.freq_dim];
        for i in 0..half {
            let freq = (-max_period.ln() * (i as f64) / (half as f64)).exp();
            let arg = t_val * freq;
            emb[i] = arg.cos() as f32;
            emb[half + i] = arg.sin() as f32;
        }
        let t_freq = Tensor::from_vec(emb, (1, self.freq_dim), device)?.to_dtype(dtype)?;
        let h = candle_nn::ops::silu(&t_freq.matmul(&self.fc1_w_t)?.broadcast_add(&self.fc1_b)?)?;
        h.matmul(&self.fc2_w_t)?.broadcast_add(&self.fc2_b)
    }
}

/// Official `ConvDecoder` (`fm_modules.fm_head` when `use_pixel_head = true`):
/// `PixelShuffle(2) -> Conv2d(1024->1024, 3x3, pad=1) + GELU -> PixelShuffle(2) -> Conv2d(256->192, 3x3, pad=1) -> PixelShuffle(8)`
struct PixelConvDecoder {
    conv1_w: Tensor,
    conv1_b: Tensor,
    conv2_w: Tensor,
    conv2_b: Tensor,
}

impl PixelConvDecoder {
    fn load(st: &ShardedSafeTensors, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        let conv1_w = st.load_tensor(&format!("{}.conv1.weight", prefix), device, dtype)?;
        let conv1_b = st.load_tensor(&format!("{}.conv1.bias", prefix), device, dtype)?.reshape((1, 1024, 1, 1))?;
        let conv2_w = st.load_tensor(&format!("{}.conv2.weight", prefix), device, dtype)?;
        let conv2_b = st.load_tensor(&format!("{}.conv2.bias", prefix), device, dtype)?.reshape((1, 192, 1, 1))?;
        Ok(Self {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
        })
    }

    fn pixel_shuffle(x: &Tensor, r: usize) -> CandleResult<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let out_c = c / (r * r);
        x.reshape((b, out_c, r, r, h, w))?
            .permute((0, 1, 4, 2, 5, 3))?
            .contiguous()?
            .reshape((b, out_c, h * r, w * r))
    }

    /// Input: `[B, 4096, token_h, token_w]`, Output: `[B, 3, token_h * 32, token_w * 32]`.
    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = Self::pixel_shuffle(x, 2)?;
        let h = h.conv2d(&self.conv1_w, 1, 1, 1, 1)?.broadcast_add(&self.conv1_b)?.gelu_erf()?;
        let h = Self::pixel_shuffle(&h, 2)?;
        let h = h.conv2d(&self.conv2_w, 1, 1, 1, 1)?.broadcast_add(&self.conv2_b)?;
        Self::pixel_shuffle(&h, 8)
    }
}

// ---------------------------------------------------------------------------
// 42-Layer Qwen3-MoT Backbone + Prefix KV Cache
// ---------------------------------------------------------------------------

/// Per-layer cached `(K, V)` from the understanding prefix pass (`[B, num_kv_heads, S_prefix, head_dim]`).
#[derive(Clone)]
pub struct PrefixKvCache {
    pub layers: Vec<(Tensor, Tensor)>,
}

impl PrefixKvCache {
    pub fn seq_len(&self) -> usize {
        self.layers
            .first()
            .and_then(|(k, _)| k.dim(2).ok())
            .unwrap_or(0)
    }
}

struct Qwen3MlpBranch {
    gate_proj: MotLinear,
    up_proj: MotLinear,
    down_proj: MotLinear,
}

impl Qwen3MlpBranch {
    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &ShardedSafeTensors,
        prefix: &str,
        lora: Option<&SenseNovaLoraAdapter>,
        h_256_dtype: Option<&Arc<Tensor>>,
        h_256_f32: Option<&Tensor>,
        fuse_bf16_unrotated: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        Ok(Self {
            gate_proj: MotLinear::load(
                st,
                &format!("{}.gate_proj", prefix),
                lora,
                h_256_dtype,
                h_256_f32,
                fuse_bf16_unrotated,
                device,
                dtype,
            )?,
            up_proj: MotLinear::load(
                st,
                &format!("{}.up_proj", prefix),
                lora,
                h_256_dtype,
                h_256_f32,
                fuse_bf16_unrotated,
                device,
                dtype,
            )?,
            down_proj: MotLinear::load(
                st,
                &format!("{}.down_proj", prefix),
                lora,
                h_256_dtype,
                h_256_f32,
                fuse_bf16_unrotated,
                device,
                dtype,
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let g = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&(g * u)?)
    }
}

struct Qwen3MoTBlock {
    // Understanding branch
    input_ln: RmsNorm,
    q_proj: MotLinear,
    k_proj: MotLinear,
    v_proj: MotLinear,
    o_proj: MotLinear,
    q_norm: RmsNorm,
    q_norm_hw: RmsNorm,
    k_norm: RmsNorm,
    k_norm_hw: RmsNorm,
    post_attn_ln: RmsNorm,
    mlp: Qwen3MlpBranch,

    // Generation (_mot_gen) branch
    input_ln_gen: RmsNorm,
    q_proj_gen: MotLinear,
    k_proj_gen: MotLinear,
    v_proj_gen: MotLinear,
    o_proj_gen: MotLinear,
    q_norm_gen: RmsNorm,
    q_norm_hw_gen: RmsNorm,
    k_norm_gen: RmsNorm,
    k_norm_hw_gen: RmsNorm,
    post_attn_ln_gen: RmsNorm,
    mlp_gen: Qwen3MlpBranch,

    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scaling: f64,
}

impl Qwen3MoTBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        st: &ShardedSafeTensors,
        layer_idx: usize,
        cfg: &SenseNovaConfig,
        lora: Option<&SenseNovaLoraAdapter>,
        h_256_dtype: Option<&Arc<Tensor>>,
        h_256_f32: Option<&Tensor>,
        fuse_bf16_unrotated: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let p = format!("language_model.model.layers.{}", layer_idx);
        let a = format!("{}.self_attn", p);
        let eps = cfg.rms_norm_eps;

        Ok(Self {
            input_ln: RmsNorm::load(st, &format!("{}.input_layernorm", p), eps, device, dtype)?,
            q_proj: MotLinear::load(st, &format!("{}.q_proj", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            k_proj: MotLinear::load(st, &format!("{}.k_proj", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            v_proj: MotLinear::load(st, &format!("{}.v_proj", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            o_proj: MotLinear::load(st, &format!("{}.o_proj", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            q_norm: RmsNorm::load(st, &format!("{}.q_norm", a), eps, device, dtype)?,
            q_norm_hw: RmsNorm::load(st, &format!("{}.q_norm_hw", a), eps, device, dtype)?,
            k_norm: RmsNorm::load(st, &format!("{}.k_norm", a), eps, device, dtype)?,
            k_norm_hw: RmsNorm::load(st, &format!("{}.k_norm_hw", a), eps, device, dtype)?,
            post_attn_ln: RmsNorm::load(st, &format!("{}.post_attention_layernorm", p), eps, device, dtype)?,
            mlp: Qwen3MlpBranch::load(st, &format!("{}.mlp", p), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,

            input_ln_gen: RmsNorm::load(st, &format!("{}.input_layernorm_mot_gen", p), eps, device, dtype)?,
            q_proj_gen: MotLinear::load(st, &format!("{}.q_proj_mot_gen", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            k_proj_gen: MotLinear::load(st, &format!("{}.k_proj_mot_gen", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            v_proj_gen: MotLinear::load(st, &format!("{}.v_proj_mot_gen", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            o_proj_gen: MotLinear::load(st, &format!("{}.o_proj_mot_gen", a), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,
            q_norm_gen: RmsNorm::load(st, &format!("{}.q_norm_mot_gen", a), eps, device, dtype)?,
            q_norm_hw_gen: RmsNorm::load(st, &format!("{}.q_norm_hw_mot_gen", a), eps, device, dtype)?,
            k_norm_gen: RmsNorm::load(st, &format!("{}.k_norm_mot_gen", a), eps, device, dtype)?,
            k_norm_hw_gen: RmsNorm::load(st, &format!("{}.k_norm_hw_mot_gen", a), eps, device, dtype)?,
            post_attn_ln_gen: RmsNorm::load(st, &format!("{}.post_attention_layernorm_mot_gen", p), eps, device, dtype)?,
            mlp_gen: Qwen3MlpBranch::load(st, &format!("{}.mlp_mot_gen", p), lora, h_256_dtype, h_256_f32, fuse_bf16_unrotated, device, dtype)?,

            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            scaling: (cfg.head_dim as f64).sqrt().recip(),
        })
    }

    fn repeat_kv(x: &Tensor, n_rep: usize) -> CandleResult<Tensor> {
        if n_rep == 1 {
            return Ok(x.clone());
        }
        let (b, kv_h, s, d) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, kv_h, n_rep, s, d))?
            .contiguous()?
            .reshape((b, kv_h * n_rep, s, d))
    }

    /// Chunked-Q GQA SDPA (`[B, H, S_q, D]` × `[B, H_kv, S_kv, D]`) with F32 softmax for numerical stability
    /// even at native 4K (`4096`-token or `16384`-token) resolutions.
    fn gqa_sdpa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> CandleResult<Tensor> {
        let orig_dtype = q.dtype();
        let n_rep = self.num_heads / self.num_kv_heads;
        let k_exp = Self::repeat_kv(k, n_rep)?;
        let v_exp = Self::repeat_kv(v, n_rep)?;
        let kt = k_exp.transpose(2, 3)?.contiguous()?;
        let s_q = q.dim(2)?;

        if s_q <= ATTN_Q_CHUNK {
            let mut scores = (q.matmul(&kt)?.to_dtype(DType::F32)? * self.scaling)?;
            if let Some(m) = attn_mask {
                scores = scores.broadcast_add(m)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
            return probs.matmul(&v_exp);
        }

        let mut chunks = Vec::with_capacity((s_q + ATTN_Q_CHUNK - 1) / ATTN_Q_CHUNK);
        let mut q_start = 0;
        while q_start < s_q {
            let q_len = (s_q - q_start).min(ATTN_Q_CHUNK);
            let q_c = q.narrow(2, q_start, q_len)?.contiguous()?;
            let mut scores = (q_c.matmul(&kt)?.to_dtype(DType::F32)? * self.scaling)?;
            if let Some(m) = attn_mask {
                let m_c = m.narrow(2, q_start, q_len)?.contiguous()?;
                scores = scores.broadcast_add(&m_c)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(orig_dtype)?;
            chunks.push(probs.matmul(&v_exp)?);
            q_start += q_len;
        }
        Tensor::cat(&chunks, 2)?.contiguous()
    }

    #[allow(clippy::too_many_arguments)]
    fn project_qkv_3d_rope(
        &self,
        h: &Tensor,
        q_proj: &MotLinear,
        k_proj: &MotLinear,
        v_proj: &MotLinear,
        q_norm: &RmsNorm,
        q_norm_hw: &RmsNorm,
        k_norm: &RmsNorm,
        k_norm_hw: &RmsNorm,
        rope: &Precomputed3DRope,
    ) -> CandleResult<(Tensor, Tensor, Tensor)> {
        let (b, s, _) = h.dims3()?;
        let half = self.head_dim / 2;
        let quarter = self.head_dim / 4;

        let q = q_proj.forward(h)?.reshape((b, s, self.num_heads, self.head_dim))?;
        let q_t = q_norm.forward(&q.narrow(3, 0, half)?)?.transpose(1, 2)?;
        let q_hw = q_norm_hw.forward(&q.narrow(3, half, half)?)?.transpose(1, 2)?;
        let q_h = q_hw.narrow(3, 0, quarter)?;
        let q_w = q_hw.narrow(3, quarter, quarter)?;

        let k = k_proj.forward(h)?.reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let k_t = k_norm.forward(&k.narrow(3, 0, half)?)?.transpose(1, 2)?;
        let k_hw = k_norm_hw.forward(&k.narrow(3, half, half)?)?.transpose(1, 2)?;
        let k_h = k_hw.narrow(3, 0, quarter)?;
        let k_w = k_hw.narrow(3, quarter, quarter)?;

        let v = v_proj
            .forward(h)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q_t = apply_neox_rope(&q_t, &rope.cos_t, &rope.sin_t)?;
        let k_t = apply_neox_rope(&k_t, &rope.cos_t, &rope.sin_t)?;
        let q_h = apply_neox_rope(&q_h, &rope.cos_h, &rope.sin_h)?;
        let k_h = apply_neox_rope(&k_h, &rope.cos_h, &rope.sin_h)?;
        let q_w = apply_neox_rope(&q_w, &rope.cos_w, &rope.sin_w)?;
        let k_w = apply_neox_rope(&k_w, &rope.cos_w, &rope.sin_w)?;

        let q_rot = Tensor::cat(&[q_t, q_h, q_w], 3)?.contiguous()?;
        let k_rot = Tensor::cat(&[k_t, k_h, k_w], 3)?.contiguous()?;
        Ok((q_rot, k_rot, v))
    }

    /// Understanding prefix prefill pass: returns `(hidden_out, (k_cache, v_cache))`.
    fn forward_und(
        &self,
        x: &Tensor,
        rope: &Precomputed3DRope,
        attn_mask: Option<&Tensor>,
    ) -> CandleResult<(Tensor, (Tensor, Tensor))> {
        let (b, s, _) = x.dims3()?;
        let h = self.input_ln.forward(x)?;
        let (q, k, v) = self.project_qkv_3d_rope(
            &h,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.q_norm,
            &self.q_norm_hw,
            &self.k_norm,
            &self.k_norm_hw,
            rope,
        )?;
        let attn = self
            .gqa_sdpa(&q, &k, &v, attn_mask)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let x = (x + self.o_proj.forward(&attn)?)?;
        let h2 = self.post_attn_ln.forward(&x)?;
        let out = (x + self.mlp.forward(&h2)?)?;
        Ok((out, (k, v)))
    }

    /// Generation (`_mot_gen`) denoising pass: reads immutable `(past_k, past_v)` prefix cache,
    /// attends bidirectionally across `[past_kv, cur_gen_kv]` (`attn_mask = None`).
    fn forward_gen(
        &self,
        x: &Tensor,
        rope: &Precomputed3DRope,
        past_kv: Option<&(Tensor, Tensor)>,
    ) -> CandleResult<Tensor> {
        let (b, s, _) = x.dims3()?;
        let h = self.input_ln_gen.forward(x)?;
        let (q, k_cur, v_cur) = self.project_qkv_3d_rope(
            &h,
            &self.q_proj_gen,
            &self.k_proj_gen,
            &self.v_proj_gen,
            &self.q_norm_gen,
            &self.q_norm_hw_gen,
            &self.k_norm_gen,
            &self.k_norm_hw_gen,
            rope,
        )?;
        let (k_full, v_full) = if let Some((pk, pv)) = past_kv {
            (Tensor::cat(&[pk, &k_cur], 2)?, Tensor::cat(&[pv, &v_cur], 2)?)
        } else {
            (k_cur, v_cur)
        };
        let attn = self
            .gqa_sdpa(&q, &k_full, &v_full, None)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let x = (x + self.o_proj_gen.forward(&attn)?)?;
        let h2 = self.post_attn_ln_gen.forward(&x)?;
        x + self.mlp_gen.forward(&h2)?
    }
}

// ---------------------------------------------------------------------------
// Complete SenseNova-U1.6 / U1.5 `NEOChatModel`
// ---------------------------------------------------------------------------

pub struct SenseNovaMotModel {
    pub config: SenseNovaConfig,
    embed_tokens: Tensor, // [vocab_size, hidden_size]
    vision_und: NeoVisionEmbeddings,
    vision_gen: NeoVisionEmbeddings,
    timestep_embedder: TimestepEmbedder,
    noise_scale_embedder: Option<TimestepEmbedder>,
    fm_head: PixelConvDecoder,
    layers: Vec<Qwen3MoTBlock>,
    norm_und: RmsNorm,
    norm_gen: RmsNorm,
    pub device: Device,
    pub dtype: DType,
}

impl SenseNovaMotModel {
    pub fn load<P: AsRef<Path>>(
        checkpoint_path: P,
        lora_path: Option<&Path>,
        lora_strength: f64,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let p = checkpoint_path.as_ref();
        let cfg_dir = if p.is_file() {
            p.parent().unwrap_or_else(|| Path::new("."))
        } else {
            p
        };
        let config = SenseNovaConfig::load_from_dir(cfg_dir)?;
        let st = ShardedSafeTensors::open(p)?;
        let lora = match lora_path {
            Some(lp) => Some(SenseNovaLoraAdapter::open(lp, lora_strength)?),
            None => None,
        };

        // Detect Native quantized checkpoint (`sensenova-w8a8-v2` INT8 ConvRot or FP8 E4M3FN)
        let q0_scale_key = "language_model.model.layers.0.self_attn.q_proj.weight_scale";
        let q0_weight_key = "language_model.model.layers.0.self_attn.q_proj.weight";
        let is_quantized = st.contains(q0_scale_key);
        let is_convrot = is_quantized
            && st
                .tensor_dtype(q0_weight_key)
                .map(|dt| dt == safetensors::Dtype::I8)
                .unwrap_or(false);

        // On >= 48 GB VRAM / unified-memory GPUs (e.g. 128 GB DGX Spark GB10), algebraically fuse
        // ((W_i8 * scale) @ H_256 + lora_scale * B @ A)^T once at load time into contiguous BF16,
        // eliminating ALL runtime Hadamard rotations, FP32 dequants, transposes, and LoRA GEMMs.
        // On 24-32 GB GPUs (RTX 4090 / 5090), default to compact 1-byte U8 storage (18 GB VRAM)
        // with parallel low-rank LoRA residual. Override via `RTI_SENSENOVA_FUSE_BF16=1|0`.
        let fuse_bf16_unrotated = match std::env::var("RTI_SENSENOVA_FUSE_BF16")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1") | Some("true") | Some("yes") => true,
            Some("0") | Some("false") | Some("no") => false,
            _ => {
                if is_convrot {
                    let specs = crate::hardware::detect_hardware(&std::env::temp_dir());
                    specs.gpu_vram_gb >= 48.0
                } else {
                    true
                }
            }
        };

        let h_256_f32 = if is_convrot && fuse_bf16_unrotated {
            Some(build_hadamard_matrix(CONVROT_GROUP_SIZE, device, DType::F32)?)
        } else {
            None
        };
        let h_256_dtype = if is_convrot && !fuse_bf16_unrotated {
            Some(Arc::new(build_hadamard_matrix(CONVROT_GROUP_SIZE, device, dtype)?))
        } else {
            None
        };

        eprintln!(
            "[SenseNova-U1.6 MoT] Loading {} layers (hidden={}, heads={}/{}, convrot={}, fp8={}, fuse_bf16={}, lora={})",
            config.num_hidden_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            is_convrot,
            is_quantized && !is_convrot,
            fuse_bf16_unrotated,
            lora_path.is_some()
        );

        let embed_tokens = st.load_tensor("language_model.model.embed_tokens.weight", device, dtype)?;
        let vision_und = NeoVisionEmbeddings::load(&st, "vision_model.embeddings", &config, device, dtype)?;
        let vision_gen = NeoVisionEmbeddings::load(
            &st,
            "fm_modules.vision_model_mot_gen.embeddings",
            &config,
            device,
            dtype,
        )?;
        let timestep_embedder = TimestepEmbedder::load(&st, "fm_modules.timestep_embedder", device, dtype)?;
        let noise_scale_embedder = if config.add_noise_scale_embedding
            && st.contains("fm_modules.noise_scale_embedder.mlp.0.weight")
        {
            Some(TimestepEmbedder::load(
                &st,
                "fm_modules.noise_scale_embedder",
                device,
                dtype,
            )?)
        } else {
            None
        };
        let fm_head = PixelConvDecoder::load(&st, "fm_modules.fm_head", device, dtype)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(Qwen3MoTBlock::load(
                &st,
                i,
                &config,
                lora.as_ref(),
                h_256_dtype.as_ref(),
                h_256_f32.as_ref(),
                fuse_bf16_unrotated,
                device,
                dtype,
            )?);
        }
        let norm_und = RmsNorm::load(&st, "language_model.model.norm", config.rms_norm_eps, device, dtype)?;
        let norm_gen = RmsNorm::load(&st, "language_model.model.norm_mot_gen", config.rms_norm_eps, device, dtype)?;

        Ok(Self {
            config,
            embed_tokens,
            vision_und,
            vision_gen,
            timestep_embedder,
            noise_scale_embedder,
            fm_head,
            layers,
            norm_und,
            norm_gen,
            device: device.clone(),
            dtype,
        })
    }

    /// Looks up token embeddings `[1, S, hidden_size]` for `token_ids`.
    pub fn embed_token_ids(&self, token_ids: &[u32]) -> CandleResult<Tensor> {
        let ids = Tensor::from_slice(token_ids, (token_ids.len(),), &self.device)?;
        self.embed_tokens.index_select(&ids, 0)?.unsqueeze(0)
    }

    /// Encodes understanding (reference/input) images via `vision_model.embeddings`.
    pub fn encode_reference_images(
        &self,
        pixel_values: &Tensor,
        grid_hw: &[(usize, usize)],
    ) -> CandleResult<Tensor> {
        self.vision_und.forward(pixel_values, grid_hw)
    }

    /// Builds exact block-causal attention mask `[1, 1, L, L]` (F32, `0.0` allowed / `-inf` masked)
    /// matching `create_block_causal_mask(indexes[0])`: `(idx_j == idx_i) | (j <= i)`.
    pub fn create_block_causal_mask(t_indexes: &[usize], device: &Device) -> CandleResult<Tensor> {
        let l = t_indexes.len();
        let mut mask = vec![f32::NEG_INFINITY; l * l];
        for i in 0..l {
            let ti = t_indexes[i];
            let row = i * l;
            for j in 0..l {
                if j <= i || t_indexes[j] == ti {
                    mask[row + j] = 0.0;
                }
            }
        }
        Tensor::from_vec(mask, (1, 1, l, l), device)
    }

    /// Exact `get_thw_indexes(input_ids, grid_hw)` from `modeling_neo_chat.py` (lines 2006–2021).
    pub fn build_prefix_thw_indexes(
        input_ids: &[u32],
        img_start_id: u32,
        img_context_id: u32,
        grid_hw: Option<&[(usize, usize)]>,
        merge_size: usize,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let n = input_ids.len();
        let mut t_idx = vec![0usize; n];
        let mut h_idx = vec![0usize; n];
        let mut w_idx = vec![0usize; n];

        let mut acc: usize = 0;
        for i in 0..n {
            let img_start_shift = if i > 0 && input_ids[i - 1] == img_start_id { 1 } else { 0 };
            let not_img_token = if input_ids[i] != img_context_id { 1 } else { 0 };
            acc += img_start_shift + not_img_token;
            t_idx[i] = acc.saturating_sub(1);
        }

        if let Some(grids) = grid_hw {
            let mut abs_x = Vec::new();
            let mut abs_y = Vec::new();
            for &(gh, gw) in grids {
                let th = gh / merge_size;
                let tw = gw / merge_size;
                for y in 0..th {
                    for x in 0..tw {
                        abs_x.push(x);
                        abs_y.push(y);
                    }
                }
            }
            let mut img_cursor = 0usize;
            for i in 0..n {
                if input_ids[i] == img_context_id && img_cursor < abs_x.len() {
                    h_idx[i] = abs_y[img_cursor];
                    w_idx[i] = abs_x[img_cursor];
                    img_cursor += 1;
                }
            }
        }

        (t_idx, h_idx, w_idx)
    }

    /// Builds `(t, h, w)` RoPE indexes for the target generated image tokens (`token_h * token_w`).
    pub fn build_gen_image_indexes(
        token_h: usize,
        token_w: usize,
        t_offset: usize,
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let n = token_h * token_w;
        let t_idx = vec![t_offset; n];
        let mut h_idx = Vec::with_capacity(n);
        let mut w_idx = Vec::with_capacity(n);
        for y in 0..token_h {
            for x in 0..token_w {
                h_idx.push(y);
                w_idx.push(x);
            }
        }
        (t_idx, h_idx, w_idx)
    }

    /// Runs the understanding prefix (text + optional reference images) ONCE across all 42 layers
    /// to populate the immutable `PrefixKvCache` and return `(cache, max_t_index)`.
    pub fn prefill_prefix(
        &self,
        input_ids: &[u32],
        img_start_id: u32,
        img_context_id: u32,
        ref_pixel_values: Option<&Tensor>,
        ref_grid_hw: Option<&[(usize, usize)]>,
    ) -> CandleResult<(PrefixKvCache, usize)> {
        let (t_idx, h_idx, w_idx) = Self::build_prefix_thw_indexes(
            input_ids,
            img_start_id,
            img_context_id,
            ref_grid_hw,
            self.config.merge_size(),
        );
        let max_t = t_idx.iter().copied().max().unwrap_or(0);
        let mask = Self::create_block_causal_mask(&t_idx, &self.device)?;
        let rope = Precomputed3DRope::build(&t_idx, &h_idx, &w_idx, &self.config, &self.device, self.dtype)?;

        let mut embeds = self.embed_token_ids(input_ids)?; // [1, N, C]
        if let (Some(pv), Some(grids)) = (ref_pixel_values, ref_grid_hw) {
            let vit_embeds = self.encode_reference_images(pv, grids)?; // [N_img, C]
            // Splice `vit_embeds` cleanly into contiguous `<IMG_CONTEXT>` spans
            let n_seq = input_ids.len();
            let mut segments: Vec<Tensor> = Vec::new();
            let mut seq_cursor = 0usize;
            let mut img_cursor = 0usize;
            while seq_cursor < n_seq {
                if input_ids[seq_cursor] == img_context_id {
                    let start = seq_cursor;
                    while seq_cursor < n_seq && input_ids[seq_cursor] == img_context_id {
                        seq_cursor += 1;
                    }
                    let span = seq_cursor - start;
                    segments.push(vit_embeds.narrow(0, img_cursor, span)?.unsqueeze(0)?);
                    img_cursor += span;
                } else {
                    let start = seq_cursor;
                    while seq_cursor < n_seq && input_ids[seq_cursor] != img_context_id {
                        seq_cursor += 1;
                    }
                    segments.push(embeds.narrow(1, start, seq_cursor - start)?);
                }
            }
            embeds = Tensor::cat(&segments, 1)?;
        }

        let mut h = embeds;
        let mut kv_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (next_h, kv) = layer.forward_und(&h, &rope, Some(&mask))?;
            h = next_h;
            kv_layers.push(kv);
        }
        let _ = self.norm_und.forward(&h)?;
        Ok((PrefixKvCache { layers: kv_layers }, max_t))
    }

    /// Patchifies `[B, 3, H, W]` into `[B, (H/p)*(W/p), p*p*3]`.
    /// When `channel_first = true`: `[B, L, 3, p, p]` flattened (for `NEOVisionEmbeddings`).
    /// When `channel_first = false`: `[B, L, p, p, 3]` flattened (for `z` Euler state).
    pub fn patchify(images: &Tensor, patch_size: usize, channel_first: bool) -> CandleResult<Tensor> {
        let (b, c, h, w) = images.dims4()?;
        let ph = h / patch_size;
        let pw = w / patch_size;
        let x = images.reshape((b, c, ph, patch_size, pw, patch_size))?;
        let x = if channel_first {
            x.permute((0, 2, 4, 1, 3, 5))?
        } else {
            x.permute((0, 2, 4, 3, 5, 1))?
        };
        x.contiguous()?.reshape((b, ph * pw, c * patch_size * patch_size))
    }

    /// Unpatchifies `[B, (H/p)*(W/p), p*p*3]` (`channel_first = false`) back to `[B, 3, H, W]`.
    pub fn unpatchify(x: &Tensor, patch_size: usize, h: usize, w: usize) -> CandleResult<Tensor> {
        let b = x.dim(0)?;
        let ph = h / patch_size;
        let pw = w / patch_size;
        x.reshape((b, ph, pw, patch_size, patch_size, 3))?
            .permute((0, 5, 1, 3, 2, 4))?
            .contiguous()?
            .reshape((b, 3, h, w))
    }

    /// Computes timestep + noise-scale conditioned visual input embeddings for one denoising step:
    /// `image_embeds = vision_gen(patchify(img, 16, cf=true)) + timestep_embed(t) + noise_scale_embed(ns / max_ns)`.
    pub fn build_gen_step_embeds(
        &self,
        image_prediction: &Tensor,
        t_val: f64,
        noise_scale: f64,
    ) -> CandleResult<Tensor> {
        let (b, _, h, w) = image_prediction.dims4()?;
        let ps = self.config.patch_size;
        let ms = self.config.merge_size();
        let grid_h = h / ps;
        let grid_w = w / ps;
        let token_h = grid_h / ms;
        let token_w = grid_w / ms;

        let image_input = Self::patchify(image_prediction, ps, true)?; // [B, gh*gw, 768]
        let flat_in = image_input.reshape((b * grid_h * grid_w, 3 * ps * ps))?;
        let grids = vec![(grid_h, grid_w); b];
        let vis_embeds = self
            .vision_gen
            .forward(&flat_in, &grids)?
            .reshape((b, token_h * token_w, self.config.hidden_size))?;

        let mut cond = self.timestep_embedder.forward_scalar(t_val, &self.device, self.dtype)?;
        if let Some(ns_emb) = &self.noise_scale_embedder {
            let ns_norm = noise_scale / self.config.noise_scale_max_value;
            cond = (cond + ns_emb.forward_scalar(ns_norm, &self.device, self.dtype)?)?;
        }
        vis_embeds.broadcast_add(&cond.unsqueeze(0)?)
    }

    /// Runs all 42 `_mot_gen` transformer layers + `PixelConvDecoder` (`fm_head`) and returns
    /// velocity prediction `v_pred = (x_pred - z) / max(1 - t, t_eps)` of shape `[B, L, 3*32*32]`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_v(
        &self,
        gen_embeds: &Tensor,
        gen_rope: &Precomputed3DRope,
        prefix_cache: &PrefixKvCache,
        t_val: f64,
        z: &Tensor,
        width: usize,
        height: usize,
        t_eps: f64,
    ) -> CandleResult<Tensor> {
        let (b, _l, _) = z.dims3()?;
        let cell = self.config.cell_size();
        let token_h = height / cell;
        let token_w = width / cell;

        let mut h = gen_embeds.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let past_kv = prefix_cache.layers.get(i);
            h = layer.forward_gen(&h, gen_rope, past_kv)?;
        }
        h = self.norm_gen.forward(&h)?;

        // [B, token_h*token_w, 4096] -> [B, 4096, token_h, token_w] -> PixelConvDecoder -> [B, 3, H, W]
        let img_2d = h
            .reshape((b, token_h, token_w, self.config.hidden_size))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let x_img = self.fm_head.forward(&img_2d)?;
        let x_pred = Self::patchify(&x_img, cell, false)?;

        let denom = (1.0 - t_val).max(t_eps);
        let diff = (x_pred.to_dtype(DType::F32)? - z.to_dtype(DType::F32)?)?;
        (diff * (1.0 / denom))?.to_dtype(self.dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sensenova_rejects_non_safetensors() {
        let err = ShardedSafeTensors::open("SenseNova-U1.6.pt").err();
        assert!(err.is_some());
        assert!(err.unwrap().to_string().contains("safetensors"));

        let lora_err = SenseNovaLoraAdapter::open("adapter.bin", 1.0).err();
        assert!(lora_err.is_some());
        assert!(lora_err.unwrap().to_string().contains("safetensors"));
    }

    #[test]
    fn test_patchify_unpatchify_roundtrip_exact() -> CandleResult<()> {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..(1 * 3 * 64 * 96)).map(|i| (i % 97) as f32 / 97.0).collect();
        let img = Tensor::from_vec(data.clone(), (1, 3, 64, 96), &dev)?;
        let z = SenseNovaMotModel::patchify(&img, 32, false)?;
        assert_eq!(z.dims3()?, (1, 6, 32 * 32 * 3));
        let recon = SenseNovaMotModel::unpatchify(&z, 32, 64, 96)?;
        let recon_vec = recon.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(recon_vec.len(), data.len());
        for (a, b) in data.iter().zip(recon_vec.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn test_thw_indexes_and_block_causal_mask_exact() -> CandleResult<()> {
        // Sequence: [t0, t1, <img>, <IMG_CONTEXT> x 4 (2x2), </img>, t2]
        let img_start = 151_670u32;
        let img_ctx = 151_669u32;
        let img_end = 151_671u32;
        let ids = vec![10, 11, img_start, img_ctx, img_ctx, img_ctx, img_ctx, img_end, 12];
        // grid_hw = (4, 4), merge_size = 2 -> token grid (2, 2) = 4 tokens!
        let (t, h, w) = SenseNovaMotModel::build_prefix_thw_indexes(
            &ids,
            img_start,
            img_ctx,
            Some(&[(4, 4)]),
            2,
        );
        // Official `get_thw_indexes`: all 4 <IMG_CONTEXT> tokens share the SAME t_index (=3)!
        assert_eq!(t, vec![0, 1, 2, 3, 3, 3, 3, 4, 5]);
        assert_eq!(h, vec![0, 0, 0, 0, 0, 1, 1, 0, 0]);
        assert_eq!(w, vec![0, 0, 0, 0, 1, 0, 1, 0, 0]);

        let mask = SenseNovaMotModel::create_block_causal_mask(&t, &Device::Cpu)?;
        let m = mask.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        // Image token 3 (idx 3) CAN attend to image token 6 (idx 6) because t[3] == t[6] == 3!
        assert_eq!(m[3][6], 0.0);
        // Image token 3 CANNOT attend to future </img> token 7!
        assert!(m[3][7].is_infinite() && m[3][7].is_sign_negative());
        // Text token 1 CANNOT attend to future text token 2!
        assert!(m[1][2].is_infinite() && m[1][2].is_sign_negative());
        Ok(())
    }

    #[test]
    fn test_pixel_shuffle_exact_shapes() -> CandleResult<()> {
        let dev = Device::Cpu;
        let x = Tensor::zeros((1, 4096, 2, 3), DType::F32, &dev)?;
        let h1 = PixelConvDecoder::pixel_shuffle(&x, 2)?;
        assert_eq!(h1.dims4()?, (1, 1024, 4, 6));
        let h2 = PixelConvDecoder::pixel_shuffle(&h1, 2)?;
        assert_eq!(h2.dims4()?, (1, 256, 8, 12));
        let h3 = PixelConvDecoder::pixel_shuffle(&Tensor::zeros((1, 192, 8, 12), DType::F32, &dev)?, 8)?;
        assert_eq!(h3.dims4()?, (1, 3, 64, 96));
        Ok(())
    }

    #[test]
    fn test_convrot_fused_unrotation_matches_compact_u8_with_lora() -> CandleResult<()> {
        let dev = Device::Cpu;
        let in_f = 256usize;
        let out_f = 32usize;
        let rank = 4usize;

        // Deterministic two's-complement U8 INT8 weights in [-127..127]
        let w_bytes: Vec<u8> = (0..(out_f * in_f))
            .map(|i| (((i * 37 + 11) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let w_u8 = Tensor::from_vec(w_bytes, (out_f, in_f), &dev)?;
        let scale_v: Vec<f32> = (0..out_f).map(|i| 0.01 + (i as f32) * 0.002).collect();
        let w_scale = Tensor::from_vec(scale_v, (out_f, 1), &dev)?;

        let down_v: Vec<f32> = (0..(rank * in_f))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.015)
            .collect();
        let up_v: Vec<f32> = (0..(out_f * rank))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let lora_down = Tensor::from_vec(down_v, (rank, in_f), &dev)?;
        let lora_up = Tensor::from_vec(up_v, (out_f, rank), &dev)?;
        let lora_scale = 0.25f64;

        let h_256 = Arc::new(build_hadamard_matrix(256, &dev, DType::F32)?);

        // Path A: Compact U8 runtime online Hadamard rotation + parallel low-rank LoRA residual
        let compact = MotLinear {
            kind: MotLinearKind::CompactInt8ConvRot {
                weight_u8: w_u8.clone(),
                weight_scale: w_scale.clone(),
                bias: None,
                h_matrix: Some(h_256.clone()),
                group_size: 256,
                lora_residual: Some((
                    lora_down.t()?.contiguous()?,
                    lora_up.t()?.contiguous()?,
                    lora_scale,
                )),
            },
        };

        // Path B: Load-time algebraically fused W_eff = ((W_i8 * s) @ H_256) + scale * (B @ A)
        let w_signed = MotLinear::decode_u8_signed_f32(&w_u8)?;
        let w_scaled = w_signed.broadcast_mul(&w_scale)?;
        let w_unrot = rotate_activation(&w_scaled, &h_256, 256)?;
        let delta = (lora_up.matmul(&lora_down)? * lora_scale)?;
        let fused = MotLinear {
            kind: MotLinearKind::Dense {
                weight_t: (w_unrot + delta)?.t()?.contiguous()?,
                bias: None,
            },
        };

        let x_v: Vec<f32> = (0..(2 * 3 * in_f))
            .map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.05)
            .collect();
        let x = Tensor::from_vec(x_v, (2, 3, in_f), &dev)?;

        let y_compact = compact.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        let y_fused = fused.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y_compact.len(), y_fused.len());
        let max_diff = y_compact
            .iter()
            .zip(y_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Fused ConvRot+LoRA vs Compact U8 ConvRot+LoRA diverged: max_diff={}",
            max_diff
        );
        Ok(())
    }
}
