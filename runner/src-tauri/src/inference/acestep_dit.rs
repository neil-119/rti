//! Pure-Rust Candle implementation of ACE-Step 1.5 `AceStepConditionGenerationModel`
//! (`acestep-v15-turbo/model.safetensors`):
//! - `AceStepConditionEncoder` (`text_projector` + 8-layer `lyric_encoder` + 4-layer `timbre_encoder`)
//! - `AceStepDiTModel` (24-layer AdaLN Diffusion Transformer with alternating sliding-window/full self-attention
//!   and K/V-cached cross-attention)
//! - 8-step Turbo Flow-Matching ODE / SDE scheduler (`shift = 1.0 | 2.0 | 3.0`)
//!
//! Zero Python dependencies. Strictly loads weights from `.safetensors` files.

use std::path::Path;

use candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{linear, linear_no_bias, rms_norm, Linear, RmsNorm, VarBuilder};
use serde::{Deserialize, Serialize};

use crate::inference::acestep_qwen::{repeat_kv, Qwen3RopeCache};
use crate::inference::minimax_audio_vae::{conv1d_bias, conv_transpose1d_bias};
use crate::inference::ming_tts::DeterministicRng;

/// Pre-defined 8-step turbo timestep schedules from upstream `modeling_acestep_v15_turbo.py`.
pub const TURBO_SCHEDULE_SHIFT_1: [f64; 8] = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125];
pub const TURBO_SCHEDULE_SHIFT_2: [f64; 8] = [
    1.0,
    0.9333333333333333,
    0.8571428571428571,
    0.7692307692307693,
    0.6666666666666666,
    0.5454545454545454,
    0.4,
    0.2222222222222222,
];
pub const TURBO_SCHEDULE_SHIFT_3: [f64; 8] = [
    1.0,
    0.9545454545454546,
    0.9,
    0.8333333333333334,
    0.75,
    0.6428571428571429,
    0.5,
    0.3,
];

/// Resolves the nearest valid discrete turbo shift (`1.0`, `2.0`, or `3.0`) and returns its 8-step schedule.
pub fn resolve_turbo_schedule(shift: f64) -> (f64, Vec<f64>) {
    let candidates = [
        (1.0f64, &TURBO_SCHEDULE_SHIFT_1),
        (2.0f64, &TURBO_SCHEDULE_SHIFT_2),
        (3.0f64, &TURBO_SCHEDULE_SHIFT_3),
    ];
    let mut best = candidates[2];
    let mut best_dist = (shift - 3.0).abs();
    for cand in candidates {
        let d = (shift - cand.0).abs();
        if d < best_dist {
            best = cand;
            best_dist = d;
        }
    }
    (best.0, best.1.to_vec())
}

/// Configuration for `AceStepConditionGenerationModel` (parsed from `acestep-v15-turbo/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AceStepDitConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_audio_acoustic_hidden_dim")]
    pub audio_acoustic_hidden_dim: usize,
    #[serde(default = "default_text_hidden_dim")]
    pub text_hidden_dim: usize,
    #[serde(default = "default_timbre_hidden_dim")]
    pub timbre_hidden_dim: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_use_sliding_window")]
    pub use_sliding_window: bool,
    #[serde(default = "default_num_lyric_layers")]
    pub num_lyric_encoder_hidden_layers: usize,
    #[serde(default = "default_num_timbre_layers")]
    pub num_timbre_encoder_hidden_layers: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_layer_types")]
    pub layer_types: Vec<String>,
}

fn default_hidden_size() -> usize { 2048 }
fn default_intermediate_size() -> usize { 6144 }
fn default_num_hidden_layers() -> usize { 24 }
fn default_num_attention_heads() -> usize { 16 }
fn default_num_key_value_heads() -> usize { 8 }
fn default_head_dim() -> usize { 128 }
fn default_in_channels() -> usize { 192 }
fn default_audio_acoustic_hidden_dim() -> usize { 64 }
fn default_text_hidden_dim() -> usize { 1024 }
fn default_timbre_hidden_dim() -> usize { 64 }
fn default_patch_size() -> usize { 2 }
fn default_sliding_window() -> usize { 128 }
fn default_use_sliding_window() -> bool { true }
fn default_num_lyric_layers() -> usize { 8 }
fn default_num_timbre_layers() -> usize { 4 }
fn default_rms_norm_eps() -> f64 { 1e-6 }
fn default_rope_theta() -> f64 { 1_000_000.0 }
fn default_layer_types() -> Vec<String> {
    (0..24)
        .map(|i| {
            if i % 2 == 0 {
                "sliding_attention".to_string()
            } else {
                "full_attention".to_string()
            }
        })
        .collect()
}

impl Default for AceStepDitConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            in_channels: default_in_channels(),
            audio_acoustic_hidden_dim: default_audio_acoustic_hidden_dim(),
            text_hidden_dim: default_text_hidden_dim(),
            timbre_hidden_dim: default_timbre_hidden_dim(),
            patch_size: default_patch_size(),
            sliding_window: default_sliding_window(),
            use_sliding_window: default_use_sliding_window(),
            num_lyric_encoder_hidden_layers: default_num_lyric_layers(),
            num_timbre_encoder_hidden_layers: default_num_timbre_layers(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            layer_types: default_layer_types(),
        }
    }
}

impl AceStepDitConfig {
    fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        if !self.use_sliding_window {
            return None;
        }
        match self.layer_types.get(layer_idx).map(String::as_str) {
            Some("sliding_attention") => Some(self.sliding_window),
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn test_config() -> Self {
        Self {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            in_channels: 12, // 4 (src) + 4 (mask) + 4 (xt)
            audio_acoustic_hidden_dim: 4,
            text_hidden_dim: 16,
            timbre_hidden_dim: 4,
            patch_size: 2,
            sliding_window: 4,
            use_sliding_window: true,
            num_lyric_encoder_hidden_layers: 2,
            num_timbre_encoder_hidden_layers: 2,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            layer_types: vec!["sliding_attention".to_string(), "full_attention".to_string()],
        }
    }
}

/// Diffusion timestep embedding (`sinusoidal(t * 1000) -> Linear -> SiLU -> Linear -> SiLU -> time_proj`).
pub struct TimestepEmbedding {
    linear_1: Linear,
    linear_2: Linear,
    time_proj: Linear,
    in_channels: usize,
    hidden_size: usize,
    scale: f64,
}

impl TimestepEmbedding {
    pub fn load(in_channels: usize, hidden_size: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            linear_1: linear(in_channels, hidden_size, vb.pp("linear_1"))?,
            linear_2: linear(hidden_size, hidden_size, vb.pp("linear_2"))?,
            time_proj: linear(hidden_size, hidden_size * 6, vb.pp("time_proj"))?,
            in_channels,
            hidden_size,
            scale: 1000.0,
        })
    }

    /// Computes `(temb [1, H], timestep_proj [1, 6, H])` for scalar timestep `t`.
    /// Note: when `t == 0.0`, `cos(0) == 1.0` and linear biases are non-zero, so this MUST still be evaluated.
    pub fn forward(&self, t: f64, dtype: DType, device: &Device) -> CandleResult<(Tensor, Tensor)> {
        let t_scaled = t * self.scale;
        let half = self.in_channels / 2;
        let max_period = 10_000.0f64;
        let mut emb = Vec::with_capacity(self.in_channels);
        let mut sin_part = Vec::with_capacity(half);
        for k in 0..half {
            let freq = (-max_period.ln() * (k as f64) / (half as f64)).exp();
            let arg = t_scaled * freq;
            emb.push(arg.cos() as f32);
            sin_part.push(arg.sin() as f32);
        }
        emb.extend_from_slice(&sin_part);
        if self.in_channels % 2 == 1 {
            emb.push(0.0f32);
        }
        let t_freq = Tensor::from_vec(emb, (1, self.in_channels), device)?.to_dtype(dtype)?;
        let temb = self.linear_1.forward(&t_freq)?;
        let temb = candle_nn::ops::silu(&temb)?;
        let temb = self.linear_2.forward(&temb)?;
        let proj = self
            .time_proj
            .forward(&candle_nn::ops::silu(&temb)?)?
            .reshape((1, 6, self.hidden_size))?;
        Ok((temb, proj))
    }
}

/// SwiGLU MLP shared across encoder and DiT layers (`Qwen3MLP`).
struct AceStepMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl AceStepMlp {
    fn load(hidden: usize, inter: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let gate = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Multi-head GQA attention with `q_norm`/`k_norm`, optional Qwen3 RoPE, optional bidirectional
/// sliding window, FlashAttention-2 acceleration on CUDA, and memory-bounded blocked fallback.
struct AceStepAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
}

impl AceStepAttention {
    fn load(
        cfg: &AceStepDitConfig,
        layer_idx: usize,
        is_cross_attention: bool,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let sliding_window = if is_cross_attention {
            None
        } else {
            cfg.layer_sliding_window(layer_idx)
        };
        Ok(Self {
            q_proj: linear_no_bias(cfg.hidden_size, q_out, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_out, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_out, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_out, cfg.hidden_size, vb.pp("o_proj"))?,
            q_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            sliding_window,
        })
    }

    /// Precomputes and returns cross-attention `(K, V)` shaped `[B, H_kv, S_enc, head_dim]`
    /// so they can be reused across all 8 ODE denoising steps.
    fn compute_cross_kv(&self, encoder_hidden_states: &Tensor) -> CandleResult<(Tensor, Tensor)> {
        let (b, s_enc, _) = encoder_hidden_states.dims3()?;
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(encoder_hidden_states)?
                    .reshape((b, s_enc, self.num_kv_heads, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(encoder_hidden_states)?
            .reshape((b, s_enc, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((k, v))
    }

    /// Bidirectional self-attention with Qwen3 RoPE and optional sliding window.
    fn forward_self(
        &self,
        x: &Tensor,
        rope: &Qwen3RopeCache,
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, s, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, s, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = rope.apply(&q)?;
        let k = rope.apply(&k)?;
        let out = scaled_dot_product_attention(
            &q,
            &k,
            &v,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.sliding_window,
            use_flash_attn,
        )?;
        self.o_proj.forward(&out)
    }

    /// Cross-attention using precomputed `(K, V)` (no RoPE, no sliding window).
    fn forward_cross(
        &self,
        x: &Tensor,
        k_cached: &Tensor,
        v_cached: &Tensor,
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(&self.q_proj.forward(x)?.reshape((b, s, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let out = scaled_dot_product_attention(
            &q,
            k_cached,
            v_cached,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            None,
            use_flash_attn,
        )?;
        self.o_proj.forward(&out)
    }
}

/// Core attention kernel dispatching to FlashAttention-2 (full or bidirectional sliding window)
/// on CUDA BF16/F16, or a memory-bounded query-blocked exact F32 implementation otherwise.
#[allow(clippy::too_many_arguments)]
fn scaled_dot_product_attention(
    q: &Tensor, // [B, H_q, S_q, D]
    k: &Tensor, // [B, H_kv, S_k, D]
    v: &Tensor, // [B, H_kv, S_k, D]
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    use_flash_attn: bool,
) -> CandleResult<Tensor> {
    let (b, _hq, s_q, _d) = q.dims4()?;
    let s_k = k.dim(2)?;
    let scale = 1.0 / (head_dim as f64).sqrt();

    #[cfg(feature = "flash-attn")]
    if use_flash_attn
        && q.device().is_cuda()
        && matches!(q.dtype(), DType::BF16 | DType::F16)
        && head_dim <= 256
        && head_dim % 8 == 0
    {
        let q_fa = q.transpose(1, 2)?.contiguous()?; // [B, S_q, H_q, D]
        let k_fa = k.transpose(1, 2)?.contiguous()?; // [B, S_k, H_kv, D]
        let v_fa = v.transpose(1, 2)?.contiguous()?;
        let out_fa = match sliding_window {
            Some(w) if w < s_k => {
                candle_flash_attn::flash_attn_windowed(&q_fa, &k_fa, &v_fa, scale as f32, Some(w), Some(w))?
            }
            _ => candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, scale as f32, false)?,
        };
        return out_fa.reshape((b, s_q, num_heads * head_dim));
    }
    let _ = use_flash_attn;

    let n_rep = num_heads / num_kv_heads;
    let k_rep = repeat_kv(k, n_rep)?;
    let v_rep = repeat_kv(v, n_rep)?;

    let in_dtype = q.dtype();
    let q_f32 = q.to_dtype(DType::F32)?;
    let k_f32 = k_rep.to_dtype(DType::F32)?;
    let v_f32 = v_rep.to_dtype(DType::F32)?;

    const QUERY_BLOCK: usize = 256;
    if s_q <= QUERY_BLOCK && sliding_window.is_none() {
        let scores = (q_f32.matmul(&k_f32.transpose(2, 3)?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = probs
            .matmul(&v_f32)?
            .to_dtype(in_dtype)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s_q, num_heads * head_dim))?;
        return Ok(out);
    }

    let mut chunks = Vec::with_capacity(s_q.div_ceil(QUERY_BLOCK));
    let mut q_start = 0usize;
    while q_start < s_q {
        let q_end = (q_start + QUERY_BLOCK).min(s_q);
        let q_len = q_end - q_start;
        let q_blk = q_f32.narrow(2, q_start, q_len)?;

        let (k_start, k_end) = match sliding_window {
            Some(w) => (q_start.saturating_sub(w), (q_end + w).min(s_k)),
            None => (0, s_k),
        };
        let k_len = k_end - k_start;
        let k_blk = k_f32.narrow(2, k_start, k_len)?;
        let v_blk = v_f32.narrow(2, k_start, k_len)?;

        let mut scores = (q_blk.matmul(&k_blk.transpose(2, 3)?)? * scale)?;
        if let Some(w) = sliding_window {
            let mut mask = vec![0.0f32; q_len * k_len];
            let mut has_masked = false;
            for qi in 0..q_len {
                let global_i = q_start + qi;
                for ki in 0..k_len {
                    let global_j = k_start + ki;
                    if global_i.abs_diff(global_j) > w {
                        mask[qi * k_len + ki] = f32::NEG_INFINITY;
                        has_masked = true;
                    }
                }
            }
            if has_masked {
                let mask_t = Tensor::from_vec(mask, (1, 1, q_len, k_len), q.device())?;
                scores = scores.broadcast_add(&mask_t)?;
            }
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out_blk = probs.matmul(&v_blk)?; // [B, H_q, q_len, D]
        chunks.push(out_blk);
        q_start = q_end;
    }

    let refs: Vec<&Tensor> = chunks.iter().collect();
    let out_full = Tensor::cat(&refs, 2)?;
    out_full
        .to_dtype(in_dtype)?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, s_q, num_heads * head_dim))
}

/// Bidirectional encoder layer used inside `AceStepLyricEncoder` and `AceStepTimbreEncoder`.
struct AceStepEncoderLayer {
    input_layernorm: RmsNorm,
    self_attn: AceStepAttention,
    post_attention_layernorm: RmsNorm,
    mlp: AceStepMlp,
}

impl AceStepEncoderLayer {
    fn load(cfg: &AceStepDitConfig, layer_idx: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            self_attn: AceStepAttention::load(cfg, layer_idx, false, vb.pp("self_attn"))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: AceStepMlp::load(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Qwen3RopeCache, use_flash_attn: bool) -> CandleResult<Tensor> {
        let h = self.input_layernorm.forward(x)?;
        let x = (x + self.self_attn.forward_self(&h, rope, use_flash_attn)?)?;
        let h2 = self.post_attention_layernorm.forward(&x)?;
        x + self.mlp.forward(&h2)?
    }
}

/// Encodes raw Qwen3 lyric token embeddings `[1, L_lyric, 1024]` -> `[1, L_lyric, 2048]`.
struct AceStepLyricEncoder {
    embed_tokens: Linear,
    layers: Vec<AceStepEncoderLayer>,
    norm: RmsNorm,
    head_dim: usize,
    rope_theta: f64,
}

impl AceStepLyricEncoder {
    fn load(cfg: &AceStepDitConfig, vb: VarBuilder) -> CandleResult<Self> {
        let embed_tokens = linear(cfg.text_hidden_dim, cfg.hidden_size, vb.pp("embed_tokens"))?;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_lyric_encoder_hidden_layers);
        for i in 0..cfg.num_lyric_encoder_hidden_layers {
            layers.push(AceStepEncoderLayer::load(cfg, i, layers_vb.pp(i))?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(&self, lyric_embeds: &Tensor, use_flash_attn: bool) -> CandleResult<Tensor> {
        let mut h = self.embed_tokens.forward(lyric_embeds)?;
        let seq_len = h.dim(1)?;
        let rope = Qwen3RopeCache::build(seq_len, self.head_dim, self.rope_theta, h.dtype(), h.device())?;
        for layer in &self.layers {
            h = layer.forward(&h, &rope, use_flash_attn)?;
        }
        self.norm.forward(&h)
    }
}

/// Encodes reference/silence acoustic latents `[1, T_ref, 64]` -> single timbre token `[1, 1, 2048]`.
/// Matches upstream `modeling_acestep_v15_turbo.py`: `special_token` is NOT prepended;
/// position 0 (`hidden_states[:, 0:1, :]`) is extracted after the 4 encoder layers + norm.
struct AceStepTimbreEncoder {
    embed_tokens: Linear,
    layers: Vec<AceStepEncoderLayer>,
    norm: RmsNorm,
    head_dim: usize,
    rope_theta: f64,
}

impl AceStepTimbreEncoder {
    fn load(cfg: &AceStepDitConfig, vb: VarBuilder) -> CandleResult<Self> {
        let embed_tokens = linear(cfg.timbre_hidden_dim, cfg.hidden_size, vb.pp("embed_tokens"))?;
        let layers_vb = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_timbre_encoder_hidden_layers);
        for i in 0..cfg.num_timbre_encoder_hidden_layers {
            layers.push(AceStepEncoderLayer::load(cfg, i, layers_vb.pp(i))?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
        })
    }

    fn forward(&self, refer_latents_btc: &Tensor, use_flash_attn: bool) -> CandleResult<Tensor> {
        let mut h = self.embed_tokens.forward(refer_latents_btc)?;
        let seq_len = h.dim(1)?;
        let rope = Qwen3RopeCache::build(seq_len, self.head_dim, self.rope_theta, h.dtype(), h.device())?;
        for layer in &self.layers {
            h = layer.forward(&h, &rope, use_flash_attn)?;
        }
        let h = self.norm.forward(&h)?;
        h.narrow(1, 0, 1)?.contiguous() // [1, 1, hidden_size]
    }
}

/// Condition encoder combining projected text, encoded lyrics, and timbre embedding
/// in exact upstream packing order: `[lyric_hidden, timbre_emb, text_hidden]`.
pub struct AceStepConditionEncoder {
    text_projector: Linear,
    lyric_encoder: AceStepLyricEncoder,
    timbre_encoder: AceStepTimbreEncoder,
}

impl AceStepConditionEncoder {
    pub fn load(cfg: &AceStepDitConfig, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            text_projector: linear_no_bias(cfg.text_hidden_dim, cfg.hidden_size, vb.pp("text_projector"))?,
            lyric_encoder: AceStepLyricEncoder::load(cfg, vb.pp("lyric_encoder"))?,
            timbre_encoder: AceStepTimbreEncoder::load(cfg, vb.pp("timbre_encoder"))?,
        })
    }

    pub fn forward(
        &self,
        text_hidden_states: &Tensor,
        lyric_embeddings: &Tensor,
        refer_latents_btc: &Tensor,
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let text_proj = self.text_projector.forward(text_hidden_states)?;
        let lyric_hidden = self.lyric_encoder.forward(lyric_embeddings, use_flash_attn)?;
        let timbre_emb = self.timbre_encoder.forward(refer_latents_btc, use_flash_attn)?;
        // For B=1 unpadded conditioning sequences, pack_sequences(pack_sequences(lyric, timbre), text)
        // is exact concatenation along dim 1: [lyric_hidden, timbre_emb, text_proj].
        Tensor::cat(&[&lyric_hidden, &timbre_emb, &text_proj], 1)
    }
}

/// Single DiT block with AdaLN modulation, bidirectional self-attn, cross-attn, and SwiGLU MLP.
struct AceStepDiTLayer {
    self_attn_norm: RmsNorm,
    self_attn: AceStepAttention,
    cross_attn_norm: RmsNorm,
    cross_attn: AceStepAttention,
    mlp_norm: RmsNorm,
    mlp: AceStepMlp,
    scale_shift_table: Tensor, // [1, 6, H]
}

impl AceStepDiTLayer {
    fn load(cfg: &AceStepDitConfig, layer_idx: usize, vb: VarBuilder) -> CandleResult<Self> {
        Ok(Self {
            self_attn_norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("self_attn_norm"))?,
            self_attn: AceStepAttention::load(cfg, layer_idx, false, vb.pp("self_attn"))?,
            cross_attn_norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("cross_attn_norm"))?,
            cross_attn: AceStepAttention::load(cfg, layer_idx, true, vb.pp("cross_attn"))?,
            mlp_norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("mlp_norm"))?,
            mlp: AceStepMlp::load(cfg.hidden_size, cfg.intermediate_size, vb.pp("mlp"))?,
            scale_shift_table: vb.get((1, 6, cfg.hidden_size), "scale_shift_table")?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: &Qwen3RopeCache,
        timestep_proj: &Tensor, // [1, 6, H]
        cross_kv: &(Tensor, Tensor),
        use_flash_attn: bool,
    ) -> CandleResult<Tensor> {
        let mod_params = self.scale_shift_table.broadcast_add(timestep_proj)?;
        let shift_msa = mod_params.narrow(1, 0, 1)?;
        let scale_msa = mod_params.narrow(1, 1, 1)?;
        let gate_msa = mod_params.narrow(1, 2, 1)?;
        let c_shift = mod_params.narrow(1, 3, 1)?;
        let c_scale = mod_params.narrow(1, 4, 1)?;
        let c_gate = mod_params.narrow(1, 5, 1)?;

        // 1. AdaLN Self-Attention
        let one_plus_scale = (scale_msa + 1.0f64)?;
        let norm_x = self
            .self_attn_norm
            .forward(x)?
            .broadcast_mul(&one_plus_scale)?
            .broadcast_add(&shift_msa)?;
        let sa_out = self.self_attn.forward_self(&norm_x, rope, use_flash_attn)?;
        let x = (x + sa_out.broadcast_mul(&gate_msa)?)?;

        // 2. Cross-Attention (standard residual without AdaLN gate)
        let norm_ca = self.cross_attn_norm.forward(&x)?;
        let ca_out = self
            .cross_attn
            .forward_cross(&norm_ca, &cross_kv.0, &cross_kv.1, use_flash_attn)?;
        let x = (x + ca_out)?;

        // 3. AdaLN SwiGLU MLP
        let one_plus_c_scale = (c_scale + 1.0f64)?;
        let norm_mlp = self
            .mlp_norm
            .forward(&x)?
            .broadcast_mul(&one_plus_c_scale)?
            .broadcast_add(&c_shift)?;
        let mlp_out = self.mlp.forward(&norm_mlp)?;
        x + mlp_out.broadcast_mul(&c_gate)?
    }
}

/// Complete Pure-Rust ACE-Step 1.5 Turbo Diffusion Transformer (`encoder` + `decoder`).
pub struct AceStepTurboModel {
    pub config: AceStepDitConfig,
    pub encoder: AceStepConditionEncoder,
    proj_in_w: Tensor,
    proj_in_b: Tensor,
    condition_embedder: Linear,
    time_embed: TimestepEmbedding,
    time_embed_r: TimestepEmbedding,
    layers: Vec<AceStepDiTLayer>,
    norm_out: RmsNorm,
    scale_shift_table: Tensor, // [1, 2, H]
    proj_out_w: Tensor,
    proj_out_b: Tensor,
    pub device: Device,
    pub dtype: DType,
    pub use_flash_attn: bool,
}

impl AceStepTurboModel {
    pub fn load(config: AceStepDitConfig, vb: VarBuilder, use_flash_attn: bool) -> CandleResult<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let encoder = AceStepConditionEncoder::load(&config, vb.pp("encoder"))?;

        let dec_vb = vb.pp("decoder");
        let proj_in_w = dec_vb.get(
            (config.hidden_size, config.in_channels, config.patch_size),
            "proj_in.1.weight",
        )?;
        let proj_in_b = dec_vb.get(config.hidden_size, "proj_in.1.bias")?;
        let condition_embedder = linear(
            config.hidden_size,
            config.hidden_size,
            dec_vb.pp("condition_embedder"),
        )?;
        let time_embed = TimestepEmbedding::load(256, config.hidden_size, dec_vb.pp("time_embed"))?;
        let time_embed_r = TimestepEmbedding::load(256, config.hidden_size, dec_vb.pp("time_embed_r"))?;

        let layers_vb = dec_vb.pp("layers");
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(AceStepDiTLayer::load(&config, i, layers_vb.pp(i))?);
        }

        let norm_out = rms_norm(config.hidden_size, config.rms_norm_eps, dec_vb.pp("norm_out"))?;
        let scale_shift_table = dec_vb.get((1, 2, config.hidden_size), "scale_shift_table")?;
        let proj_out_w = dec_vb.get(
            (config.hidden_size, config.audio_acoustic_hidden_dim, config.patch_size),
            "proj_out.1.weight",
        )?;
        let proj_out_b = dec_vb.get(config.audio_acoustic_hidden_dim, "proj_out.1.bias")?;

        Ok(Self {
            config,
            encoder,
            proj_in_w,
            proj_in_b,
            condition_embedder,
            time_embed,
            time_embed_r,
            layers,
            norm_out,
            scale_shift_table,
            proj_out_w,
            proj_out_b,
            device,
            dtype,
            use_flash_attn,
        })
    }

    pub fn from_safetensors(
        path: &Path,
        config: AceStepDitConfig,
        device: &Device,
        dtype: DType,
        use_flash_attn: bool,
    ) -> CandleResult<Self> {
        crate::model_store::ModelStore::validate_safetensors_extension(path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        // SAFETY: Validated read-only `.safetensors` file mmap'd for immutable tensor reads.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        Self::load(config, vb, use_flash_attn)
    }

    /// Precomputes projected encoder conditioning and per-layer cross-attention `(K, V)` cache.
    pub fn build_cross_kv_cache(&self, encoder_hidden_states: &Tensor) -> CandleResult<Vec<(Tensor, Tensor)>> {
        let cond_emb = self.condition_embedder.forward(encoder_hidden_states)?;
        let mut kv_cache = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            kv_cache.push(layer.cross_attn.compute_cross_kv(&cond_emb)?);
        }
        Ok(kv_cache)
    }

    /// Single DiT velocity prediction step `v_t = decoder(x_t, t, t_r, context_latents, cross_kv)`.
    pub fn forward_decoder_step(
        &self,
        xt: &Tensor,              // [1, T, 64]
        context_latents: &Tensor, // [1, T, 128]
        t: f64,
        t_r: f64,
        rope: &Qwen3RopeCache,
        cross_kv_cache: &[(Tensor, Tensor)],
    ) -> CandleResult<Tensor> {
        let (temb_t, proj_t) = self.time_embed.forward(t, self.dtype, &self.device)?;
        let (temb_r, proj_r) = self.time_embed_r.forward(t - t_r, self.dtype, &self.device)?;
        let temb = (temb_t + temb_r)?;
        let timestep_proj = (proj_t + proj_r)?;

        // Concatenate context_latents (128) + xt (64) -> [1, T, 192]
        let mut x = Tensor::cat(&[context_latents, xt], 2)?;
        let original_seq_len = x.dim(1)?;
        let patch_size = self.config.patch_size;
        if original_seq_len % patch_size != 0 {
            let pad_len = patch_size - (original_seq_len % patch_size);
            let pad = Tensor::zeros((1, pad_len, x.dim(2)?), x.dtype(), x.device())?;
            x = Tensor::cat(&[&x, &pad], 1)?;
        }

        // Patchify via Conv1d(in_channels -> hidden_size, k=patch_size, s=patch_size)
        let x_bct = x.transpose(1, 2)?.contiguous()?;
        let mut h = conv1d_bias(&x_bct, &self.proj_in_w, Some(&self.proj_in_b), 0, patch_size, 1)?
            .transpose(1, 2)?
            .contiguous()?;

        for (idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, rope, &timestep_proj, &cross_kv_cache[idx], self.use_flash_attn)?;
        }

        // Output AdaLN modulation
        let out_mod = self.scale_shift_table.broadcast_add(&temb.unsqueeze(1)?)?;
        let shift = out_mod.narrow(1, 0, 1)?;
        let scale = out_mod.narrow(1, 1, 1)?;
        let one_plus_scale = (scale + 1.0f64)?;
        h = self
            .norm_out
            .forward(&h)?
            .broadcast_mul(&one_plus_scale)?
            .broadcast_add(&shift)?;

        // De-patchify via ConvTranspose1d(hidden_size -> 64, k=patch_size, s=patch_size)
        let h_bct = h.transpose(1, 2)?.contiguous()?;
        let out_bct = conv_transpose1d_bias(
            &h_bct,
            &self.proj_out_w,
            Some(&self.proj_out_b),
            0,
            patch_size,
        )?;
        let out_btc = out_bct.transpose(1, 2)?.contiguous()?;
        out_btc.narrow(1, 0, original_seq_len)?.contiguous()
    }

    /// Runs the complete 8-step turbo flow-matching ODE (or SDE) loop to generate `[1, T, 64]` audio latents.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_latents<F>(
        &self,
        text_hidden_states: &Tensor,
        lyric_embeddings: &Tensor,
        refer_latents_btc: &Tensor,
        silence_latent_btc: &Tensor, // [1, T, 64]
        seed: u64,
        shift: f64,
        infer_method: &str,
        mut on_step: F,
    ) -> CandleResult<Tensor>
    where
        F: FnMut(usize, usize),
    {
        let (_b, seq_len, lat_dim) = silence_latent_btc.dims3()?;
        let text_hs = text_hidden_states.to_dtype(self.dtype)?;
        let lyric_emb = lyric_embeddings.to_dtype(self.dtype)?;
        let refer_lat = refer_latents_btc.to_dtype(self.dtype)?;
        let src_latents = silence_latent_btc.to_dtype(self.dtype)?;

        // 1. Encode conditioning once and build cached cross-attention K/V
        let encoder_hidden_states =
            self.encoder
                .forward(&text_hs, &lyric_emb, &refer_lat, self.use_flash_attn)?;
        let cross_kv_cache = self.build_cross_kv_cache(&encoder_hidden_states)?;

        // 2. Build context_latents = [src_latents, ones_mask] ([1, T, 128])
        let chunk_masks = Tensor::ones((1, seq_len, lat_dim), self.dtype, &self.device)?;
        let context_latents = Tensor::cat(&[&src_latents, &chunk_masks], 2)?;

        // 3. Precompute DiT patch-level RoPE once across all 8 ODE steps
        let padded_len = seq_len.div_ceil(self.config.patch_size) * self.config.patch_size;
        let patch_seq_len = padded_len / self.config.patch_size;
        let rope = Qwen3RopeCache::build(
            patch_seq_len,
            self.config.head_dim,
            self.config.rope_theta,
            self.dtype,
            &self.device,
        )?;

        // 4. Deterministic Gaussian initial noise xt ~ N(0, I)
        let mut rng = DeterministicRng::new(seed);
        let mut xt = rng
            .randn_tensor((1, seq_len, lat_dim), &self.device)?
            .to_dtype(self.dtype)?;

        // 5. Execute 8-step turbo schedule
        let (_resolved_shift, schedule) = resolve_turbo_schedule(shift);
        let num_steps = schedule.len();
        let use_sde = infer_method.eq_ignore_ascii_case("sde");

        for step_idx in 0..num_steps {
            on_step(step_idx + 1, num_steps);
            let t_curr = schedule[step_idx];
            let vt = self.forward_decoder_step(
                &xt,
                &context_latents,
                t_curr,
                t_curr,
                &rope,
                &cross_kv_cache,
            )?;

            // Perform Euler integration in F32 for numerical cleanliness
            let xt_f32 = xt.to_dtype(DType::F32)?;
            let vt_f32 = vt.to_dtype(DType::F32)?;

            if step_idx + 1 == num_steps {
                let x0 = (xt_f32 - (vt_f32 * t_curr)?)?;
                xt = x0.to_dtype(self.dtype)?;
                break;
            }

            let t_next = schedule[step_idx + 1];
            if use_sde {
                let pred_clean = (xt_f32 - (vt_f32 * t_curr)?)?;
                let eps = rng.randn_tensor((1, seq_len, lat_dim), &self.device)?;
                let renoised = ((eps * t_next)? + (pred_clean * (1.0 - t_next))?)?;
                xt = renoised.to_dtype(self.dtype)?;
            } else {
                let dt = t_curr - t_next;
                let next_xt = (xt_f32 - (vt_f32 * dt)?)?;
                xt = next_xt.to_dtype(self.dtype)?;
            }
        }

        Ok(xt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn add_linear(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        with_bias: bool,
        scale: f64,
        dev: &Device,
    ) {
        map.insert(
            format!("{}.weight", prefix),
            (Tensor::ones((out_f, in_f), DType::F32, dev).unwrap() * scale).unwrap(),
        );
        if with_bias {
            map.insert(
                format!("{}.bias", prefix),
                (Tensor::ones(out_f, DType::F32, dev).unwrap() * (scale * 0.5)).unwrap(),
            );
        }
    }

    fn add_attn(map: &mut HashMap<String, Tensor>, prefix: &str, cfg: &AceStepDitConfig, dev: &Device) {
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        add_linear(map, &format!("{}.q_proj", prefix), q_out, cfg.hidden_size, false, 0.02, dev);
        add_linear(map, &format!("{}.k_proj", prefix), kv_out, cfg.hidden_size, false, 0.02, dev);
        add_linear(map, &format!("{}.v_proj", prefix), kv_out, cfg.hidden_size, false, 0.02, dev);
        add_linear(map, &format!("{}.o_proj", prefix), cfg.hidden_size, q_out, false, 0.02, dev);
        map.insert(format!("{}.q_norm.weight", prefix), Tensor::ones(cfg.head_dim, DType::F32, dev).unwrap());
        map.insert(format!("{}.k_norm.weight", prefix), Tensor::ones(cfg.head_dim, DType::F32, dev).unwrap());
    }

    fn add_mlp(map: &mut HashMap<String, Tensor>, prefix: &str, cfg: &AceStepDitConfig, dev: &Device) {
        add_linear(map, &format!("{}.gate_proj", prefix), cfg.intermediate_size, cfg.hidden_size, false, 0.02, dev);
        add_linear(map, &format!("{}.up_proj", prefix), cfg.intermediate_size, cfg.hidden_size, false, 0.02, dev);
        add_linear(map, &format!("{}.down_proj", prefix), cfg.hidden_size, cfg.intermediate_size, false, 0.02, dev);
    }

    fn add_enc_layer(map: &mut HashMap<String, Tensor>, prefix: &str, cfg: &AceStepDitConfig, dev: &Device) {
        map.insert(format!("{}.input_layernorm.weight", prefix), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
        add_attn(map, &format!("{}.self_attn", prefix), cfg, dev);
        map.insert(format!("{}.post_attention_layernorm.weight", prefix), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
        add_mlp(map, &format!("{}.mlp", prefix), cfg, dev);
    }

    fn build_tiny_turbo(dev: &Device) -> AceStepTurboModel {
        let cfg = AceStepDitConfig::test_config();
        let mut map = HashMap::new();

        // Encoder
        add_linear(&mut map, "encoder.text_projector", cfg.hidden_size, cfg.text_hidden_dim, false, 0.02, dev);
        add_linear(&mut map, "encoder.lyric_encoder.embed_tokens", cfg.hidden_size, cfg.text_hidden_dim, true, 0.02, dev);
        for i in 0..cfg.num_lyric_encoder_hidden_layers {
            add_enc_layer(&mut map, &format!("encoder.lyric_encoder.layers.{}", i), &cfg, dev);
        }
        map.insert("encoder.lyric_encoder.norm.weight".to_string(), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());

        add_linear(&mut map, "encoder.timbre_encoder.embed_tokens", cfg.hidden_size, cfg.timbre_hidden_dim, true, 0.02, dev);
        for i in 0..cfg.num_timbre_encoder_hidden_layers {
            add_enc_layer(&mut map, &format!("encoder.timbre_encoder.layers.{}", i), &cfg, dev);
        }
        map.insert("encoder.timbre_encoder.norm.weight".to_string(), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());

        // Decoder
        map.insert(
            "decoder.proj_in.1.weight".to_string(),
            (Tensor::ones((cfg.hidden_size, cfg.in_channels, cfg.patch_size), DType::F32, dev).unwrap() * 0.02).unwrap(),
        );
        map.insert("decoder.proj_in.1.bias".to_string(), Tensor::zeros(cfg.hidden_size, DType::F32, dev).unwrap());
        add_linear(&mut map, "decoder.condition_embedder", cfg.hidden_size, cfg.hidden_size, true, 0.02, dev);

        for te in ["decoder.time_embed", "decoder.time_embed_r"] {
            add_linear(&mut map, &format!("{}.linear_1", te), cfg.hidden_size, 256, true, 0.01, dev);
            add_linear(&mut map, &format!("{}.linear_2", te), cfg.hidden_size, cfg.hidden_size, true, 0.01, dev);
            add_linear(&mut map, &format!("{}.time_proj", te), cfg.hidden_size * 6, cfg.hidden_size, true, 0.01, dev);
        }

        for i in 0..cfg.num_hidden_layers {
            let p = format!("decoder.layers.{}", i);
            map.insert(format!("{}.self_attn_norm.weight", p), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
            add_attn(&mut map, &format!("{}.self_attn", p), &cfg, dev);
            map.insert(format!("{}.cross_attn_norm.weight", p), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
            add_attn(&mut map, &format!("{}.cross_attn", p), &cfg, dev);
            map.insert(format!("{}.mlp_norm.weight", p), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
            add_mlp(&mut map, &format!("{}.mlp", p), &cfg, dev);
            map.insert(format!("{}.scale_shift_table", p), Tensor::zeros((1, 6, cfg.hidden_size), DType::F32, dev).unwrap());
        }

        map.insert("decoder.norm_out.weight".to_string(), Tensor::ones(cfg.hidden_size, DType::F32, dev).unwrap());
        map.insert("decoder.scale_shift_table".to_string(), Tensor::zeros((1, 2, cfg.hidden_size), DType::F32, dev).unwrap());
        map.insert(
            "decoder.proj_out.1.weight".to_string(),
            (Tensor::ones((cfg.hidden_size, cfg.audio_acoustic_hidden_dim, cfg.patch_size), DType::F32, dev).unwrap() * 0.02).unwrap(),
        );
        map.insert("decoder.proj_out.1.bias".to_string(), Tensor::zeros(cfg.audio_acoustic_hidden_dim, DType::F32, dev).unwrap());

        let vb = VarBuilder::from_tensors(map, DType::F32, dev);
        AceStepTurboModel::load(cfg, vb, false).unwrap()
    }

    #[test]
    fn test_turbo_schedule_mapping() {
        let (s1, sch1) = resolve_turbo_schedule(1.2);
        assert_eq!(s1, 1.0);
        assert_eq!(sch1.len(), 8);
        assert_eq!(sch1[0], 1.0);
        assert!((sch1[7] - 0.125).abs() < 1e-12);

        let (s3, sch3) = resolve_turbo_schedule(3.0);
        assert_eq!(s3, 3.0);
        assert_eq!(sch3.len(), 8);
        assert!((sch3[1] - 0.9545454545454546).abs() < 1e-12);
        assert!((sch3[7] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn test_timestep_embedding_nonzero_at_zero() {
        let dev = Device::Cpu;
        let mut map = HashMap::new();
        add_linear(&mut map, "linear_1", 32, 256, true, 0.05, &dev);
        add_linear(&mut map, "linear_2", 32, 32, true, 0.05, &dev);
        add_linear(&mut map, "time_proj", 192, 32, true, 0.05, &dev);
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let te = TimestepEmbedding::load(256, 32, vb).unwrap();
        let (temb, proj) = te.forward(0.0, DType::F32, &dev).unwrap();
        assert_eq!(temb.dims2().unwrap(), (1, 32));
        assert_eq!(proj.dims3().unwrap(), (1, 6, 32));
        let mag = temb.abs().unwrap().mean_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(mag > 1e-3, "time_embed_r(0.0) must produce non-zero embedding");
    }

    #[test]
    fn test_tiny_turbo_end_to_end_odd_length_and_determinism() {
        let dev = Device::Cpu;
        let model = build_tiny_turbo(&dev);
        // Deliberately use ODD frame length (17) to test patch_size=2 padding + exact unpad crop
        let text_hs = Tensor::ones((1, 6, 16), DType::F32, &dev).unwrap();
        let lyric_emb = Tensor::ones((1, 5, 16), DType::F32, &dev).unwrap();
        let refer_lat = Tensor::zeros((1, 10, 4), DType::F32, &dev).unwrap();
        let silence_lat = Tensor::zeros((1, 17, 4), DType::F32, &dev).unwrap();

        let mut steps_seen = 0usize;
        let out1 = model
            .generate_latents(&text_hs, &lyric_emb, &refer_lat, &silence_lat, 42, 3.0, "ode", |_, _| {
                steps_seen += 1;
            })
            .unwrap();
        assert_eq!(steps_seen, 8);
        assert_eq!(out1.dims3().unwrap(), (1, 17, 4));
        assert!(out1.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().all(|v| v.is_finite()));

        // Same seed must reproduce bit-identical latents
        let out2 = model
            .generate_latents(&text_hs, &lyric_emb, &refer_lat, &silence_lat, 42, 3.0, "ode", |_, _| {})
            .unwrap();
        let diff = (out1 - out2).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-6, "expected deterministic output for same seed, diff={}", diff);
    }
}
