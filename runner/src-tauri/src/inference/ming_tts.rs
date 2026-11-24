//! Pure Rust implementation of `inclusionAI/Ming-3.0-tts-0.5B` (`BailingMMNativeForConditionalGeneration`)
//! using Hugging Face Candle. Zero Python dependencies. Strictly loads weights from `.safetensors` files.
//!
//! Architecture (aligned with `inclusionAI/Ming-3.0-tts-0.5B`):
//! 1. Prompt Contract & Inline Paralinguistic Tokenizer (`prompt_contract.py` / `tts_tasks.py`)
//! 2. Qwen2.5-0.5B Dense Autoregressive Conditioning Backbone (`model.model.*`) with KV Cache
//! 3. Stop Head (`stop_head.*`) & Speaker Embedding Projection (`spk_head.*`)
//! 4. Continuous Acoustic Flow-Matching DiT Patch Head (`flowloss.cfm.model.*`) with EPSS + Sway Sampling
//! 5. Acoustic Patch Aggregator (`linear_proj_audio.*`) projecting sampled latents back to LLM space
//! 6. 44.1 kHz AudioVAE Decoder (`audio.decoder.*`) with 4x StreamingLinearUpsample, Sliding-Window Qwen2,
//!    and `ISTFTHead` (`n_fft=3528`, `hop_length=882`, Hann window overlap-add)
//! 7. Pure Rust 44.1 kHz 16-bit PCM WAV writer
//!
//! Licensed under the Apache License, Version 2.0.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{embedding, linear, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use safetensors::tensor::{serialize, Dtype as SafeDtype, TensorView};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use super::{
    AudioGenerationRequest, AudioGenerationResult, InferenceError, InferenceInput, InferenceOutput,
    Modality, ModelCapabilities, ModelEngine, ProgressUpdate,
};
use crate::model_store::ModelManifest;

/// Pinned special token IDs from `prompt_contract.py` (`DENSE_TOKEN_IDS`)
pub const TOKEN_ENDOFTEXT: u32 = 151643;
pub const TOKEN_IM_START: u32 = 151644;
pub const TOKEN_IM_END: u32 = 151645;
pub const TOKEN_VISION_START: u32 = 151652;
pub const TOKEN_VISION_END: u32 = 151653;
pub const TOKEN_VISION_PAD: u32 = 151654;
pub const TOKEN_AUDIO_PATCH: u32 = 151705;
pub const TOKEN_AUDIO_START: u32 = 151706;

/// ISTFT parameters from `audio_tokenizer/vae_modules.py` (`output_dim = 882`, `n_fft = hop_length * 4`)
pub const AUDIO_HOP_LENGTH: usize = 882;
pub const AUDIO_N_FFT: usize = AUDIO_HOP_LENGTH * 4; // 3528
pub const AUDIO_FREQ_BINS: usize = AUDIO_N_FFT / 2 + 1; // 1765
pub const AUDIO_HEAD_OUT_DIM: usize = AUDIO_N_FFT + 2; // 3530
pub const AUDIO_UPSAMPLE_FACTOR: usize = 4;

/// Hugging Face Space URL hosting the converted `.safetensors` speaker embedding model (`campplus.safetensors`)
pub const CAMPPLUS_SAFETENSORS_HF_URL: &str =
    "https://huggingface.co/spaces/neilrao42/rti-models/resolve/main/ming-3.0-tts-0.5b/campplus.safetensors";

/// Configuration for `Ming-3.0-tts-0.5B`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ming3TtsConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub dit_hidden_size: usize,
    pub dit_num_layers: usize,
    pub dit_num_heads: usize,
    pub aggregator_hidden_size: usize,
    pub aggregator_num_layers: usize,
    pub aggregator_num_heads: usize,
    pub acoustic_latent_dim: usize,
    pub vae_upsample_factor: usize,
    pub vae_sliding_window: usize,
    pub sample_rate: u32,
    pub default_steps: usize,
}

impl Default for Ming3TtsConfig {
    fn default() -> Self {
        Self {
            hidden_size: 896,
            intermediate_size: 4864,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            num_hidden_layers: 24,
            vocab_size: 151936,
            rms_norm_eps: 1e-6,
            rope_theta: 1000000.0,
            dit_hidden_size: 1024,
            dit_num_layers: 8,
            dit_num_heads: 16,
            aggregator_hidden_size: 1024,
            aggregator_num_layers: 8,
            aggregator_num_heads: 16,
            acoustic_latent_dim: 64,
            vae_upsample_factor: 4,
            vae_sliding_window: 64,
            sample_rate: 44100,
            default_steps: 10,
        }
    }
}

impl Ming3TtsConfig {
    /// Lightweight configuration for fast synthetic unit tests
    pub fn test_config() -> Self {
        Self {
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            num_hidden_layers: 1,
            vocab_size: 1000,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            dit_hidden_size: 64,
            dit_num_layers: 1,
            dit_num_heads: 4,
            aggregator_hidden_size: 64,
            aggregator_num_layers: 1,
            aggregator_num_heads: 4,
            acoustic_latent_dim: 64,
            vae_upsample_factor: 4,
            vae_sliding_window: 64,
            sample_rate: 44100,
            default_steps: 5,
        }
    }

    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.hidden_size == 0 || self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(InferenceError::Config(
                "hidden_size, num_attention_heads, and num_key_value_heads must be > 0".into(),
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
        if self.sample_rate != 44100 && self.sample_rate != 24000 && self.sample_rate != 32000 {
            return Err(InferenceError::Config(format!(
                "Unsupported TTS sample rate: {}. Ming-3.0-tts-0.5B targets 44100 Hz",
                self.sample_rate
            )));
        }
        if self.default_steps == 0 {
            return Err(InferenceError::Config("default_steps must be > 0".into()));
        }
        Ok(())
    }
}

/// Deterministic PRNG (xorshift64* + Box-Muller) for reproducible flow-matching Gaussian noise
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        (u as f32 + 0.5) / (1u32 << 24) as f32
    }

    pub fn randn_vec(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_f32_uniform().max(1e-7);
            let u2 = self.next_f32_uniform();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(r * theta.cos());
            if out.len() < len {
                out.push(r * theta.sin());
            }
        }
        out
    }

    pub fn randn_tensor(&mut self, shape: (usize, usize, usize), device: &Device) -> CandleResult<Tensor> {
        let count = shape.0 * shape.1 * shape.2;
        let data = self.randn_vec(count);
        Tensor::from_vec(data, shape, device)
    }
}

/// Helper for building standard 44.1 kHz 16-bit PCM WAV headers with arithmetic overflow & NaN guards
pub fn write_wav_file(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    let num_samples = u32::try_from(samples.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let bits_per_sample = 16u16;
    let byte_rate = sample_rate
        .checked_mul(channels as u32)
        .and_then(|v| v.checked_mul(bits_per_sample as u32 / 8))
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "Sample rate byte_rate overflow")
        })?;
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = num_samples
        .checked_mul(bits_per_sample as u32 / 8)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Data bytes overflow"))?;
    let file_len = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "File len overflow"))?;

    // RIFF Chunk
    file.write_all(b"RIFF")?;
    file.write_all(&file_len.to_le_bytes())?;
    file.write_all(b"WAVE")?;

    // Format Chunk
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&bits_per_sample.to_le_bytes())?;

    // Data Chunk
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;

    // Write 16-bit PCM samples with saturation clipping and NaN guard
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * 32767.0) as i16;
        file.write_all(&pcm.to_le_bytes())?;
    }

    file.flush()?;
    Ok(())
}

/// Paralinguistic tag processor for Ming-3.0 TTS
pub struct ParalinguisticProcessor;

impl ParalinguisticProcessor {
    pub const SUPPORTED_TAGS: &'static [&'static str] = &[
        "[laughter]",
        "[laugh]",
        "[Laughter]",
        "[sigh]",
        "[Sigh]",
        "[breath]",
        "[breathing]",
        "[Breathing]",
        "[cough]",
        "[Cough]",
        "[hesitation]",
        "[uhm]",
        "[Uhm]",
        "[whisper]",
        "[gasp]",
        "[Surprise-ah]",
        "[Surprise-oh]",
        "[Dissatisfaction-hnn]",
        "[Confirmation-en]",
        "[Question-ei]",
        "[Question-ah]",
        "[Question-en]",
        "[Question-oh]",
        "[Question-huh]",
        "[snicker]",
        "[throat-clearing]",
        "[applause]",
        "[cheering]",
        "[pause]",
        "[emphasis]",
        "[singing]",
    ];

    /// Single-pass left-to-right parser producing monotonic byte indices and stripped text
    pub fn parse_controls(text: &str) -> (String, Vec<(usize, &'static str)>) {
        let mut clean_text = String::with_capacity(text.len());
        let mut found_tags = Vec::new();
        let mut idx = 0;
        while idx < text.len() {
            let rem = &text[idx..];
            if let Some(&tag) = Self::SUPPORTED_TAGS.iter().find(|&&t| rem.starts_with(t)) {
                found_tags.push((clean_text.len(), tag));
                clean_text.push(' ');
                idx += tag.len();
            } else if let Some(ch) = rem.chars().next() {
                clean_text.push(ch);
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        (clean_text, found_tags)
    }

    /// Maps user-friendly paralinguistic tags (e.g. `[laugh]`, `[laughter]`, `[sigh]`) to the exact
    /// canonical inline strings trained into `Ming-3.0-tts-0.5B` (`frontend/toolkit.py:PARALINGUISTIC_TAGS`).
    pub fn normalize_for_model(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 16);
        let mut idx = 0;
        while idx < text.len() {
            let rem = &text[idx..];
            if let Some(&tag) = Self::SUPPORTED_TAGS.iter().find(|&&t| rem.starts_with(t)) {
                let canonical = match tag {
                    "[laughter]" | "[laugh]" | "[Laughter]" | "[snicker]" => "[Laughter]",
                    "[sigh]" | "[Sigh]" => "[Sigh]",
                    "[breath]" | "[breathing]" | "[Breathing]" => "[Breathing]",
                    "[cough]" | "[Cough]" | "[throat-clearing]" => "[Cough]",
                    "[hesitation]" | "[uhm]" | "[Uhm]" | "[pause]" => "[Uhm]",
                    "[gasp]" | "[Surprise-ah]" => "[Surprise-ah]",
                    "[Surprise-oh]" => "[Surprise-oh]",
                    "[Dissatisfaction-hnn]" => "[Dissatisfaction-hnn]",
                    "[Confirmation-en]" => "[Confirmation-en]",
                    "[Question-ei]" => "[Question-ei]",
                    "[Question-ah]" => "[Question-ah]",
                    "[Question-en]" => "[Question-en]",
                    "[Question-oh]" => "[Question-oh]",
                    "[Question-huh]" => "[Question-huh]",
                    _ => "",
                };
                out.push_str(canonical);
                idx += tag.len();
            } else if let Some(ch) = rem.chars().next() {
                out.push(ch);
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        out
    }
}

/// Applies HuggingFace Qwen2 half-split Rotary Position Embeddings (RoPE) with position offset
fn apply_qwen_rotary_emb(x: &Tensor, theta: f64, pos_offset: usize) -> CandleResult<Tensor> {
    let (_b_sz, _num_heads, seq_len, head_dim) = x.dims4()?;
    let half_dim = head_dim / 2;
    let mut cos_vec = Vec::with_capacity(seq_len * half_dim);
    let mut sin_vec = Vec::with_capacity(seq_len * half_dim);

    for s in 0..seq_len {
        let pos = (pos_offset + s) as f64;
        for i in 0..half_dim {
            let inv_freq = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = (pos * inv_freq) as f32;
            cos_vec.push(angle.cos());
            sin_vec.push(angle.sin());
        }
    }

    let dev = x.device();
    let cos = Tensor::from_vec(cos_vec, (1, 1, seq_len, half_dim), dev)?;
    let sin = Tensor::from_vec(sin_vec, (1, 1, seq_len, half_dim), dev)?;

    let x1 = x.narrow(3, 0, half_dim)?;
    let x2 = x.narrow(3, half_dim, half_dim)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[&r1, &r2], 3)
}

/// Applies `x_transformers` interleaved Rotary Position Embeddings (RoPE) used in `DiT` and `Aggregator`
fn apply_xtransformers_rotary_emb(x: &Tensor, inv_freq: &[f32]) -> CandleResult<Tensor> {
    let (b_sz, num_heads, seq_len, head_dim) = x.dims4()?;
    let half_dim = head_dim / 2;
    let mut cos_vec = Vec::with_capacity(seq_len * half_dim);
    let mut sin_vec = Vec::with_capacity(seq_len * half_dim);

    for s in 0..seq_len {
        let pos = s as f32;
        for i in 0..half_dim {
            let freq = inv_freq.get(i).copied().unwrap_or_else(|| {
                1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32)
            });
            let angle = pos * freq;
            cos_vec.push(angle.cos());
            sin_vec.push(angle.sin());
        }
    }

    let dev = x.device();
    let cos = Tensor::from_vec(cos_vec, (1, 1, seq_len, half_dim, 1), dev)?;
    let sin = Tensor::from_vec(sin_vec, (1, 1, seq_len, half_dim, 1), dev)?;

    let x_pairs = x.reshape((b_sz, num_heads, seq_len, half_dim, 2))?;
    let x0 = x_pairs.narrow(4, 0, 1)?;
    let x1 = x_pairs.narrow(4, 1, 1)?;
    let out0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let out1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    Tensor::cat(&[&out0, &out1], 4)?.reshape((b_sz, num_heads, seq_len, head_dim))
}

/// Computes causal attention mask with optional sliding window (`sliding_window = Some(64)` in AudioVAE)
fn causal_mask(
    q_len: usize,
    kv_len: usize,
    pos_offset: usize,
    sliding_window: Option<usize>,
    device: &Device,
) -> CandleResult<Tensor> {
    let mut mask = vec![0.0f32; q_len * kv_len];
    for i in 0..q_len {
        let q_pos = pos_offset + i;
        for j in 0..kv_len {
            let future = j > q_pos;
            let outside_window = sliding_window.map_or(false, |w| q_pos >= j && (q_pos - j) >= w);
            if future || outside_window {
                mask[i * kv_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(mask, (1, 1, q_len, kv_len), device)
}

/// Pure-Rust Qwen2.5 Attention Block with GQA, RoPE, KV Cache, and Optional Sliding Window
pub struct QwenAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub sliding_window: Option<usize>,
}

impl QwenAttention {
    pub fn load(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        rope_theta: f64,
        sliding_window: Option<usize>,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let head_dim = hidden_size / num_heads;
        let q_proj = linear(hidden_size, num_heads * head_dim, vb.pp("q_proj"))?;
        let k_proj = linear(hidden_size, num_kv_heads * head_dim, vb.pp("k_proj"))?;
        let v_proj = linear(hidden_size, num_kv_heads * head_dim, vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(num_heads * head_dim, hidden_size, vb.pp("o_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            sliding_window,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pos_offset: usize,
        kv_cache: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> CandleResult<Tensor> {
        let (b_sz, seq_len, _hidden_size) = x.dims3()?;
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let q = q
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_qwen_rotary_emb(&q, self.rope_theta, pos_offset)?;
        let k = apply_qwen_rotary_emb(&k, self.rope_theta, pos_offset)?;

        let (k, v) = if let Some(cache_slot) = kv_cache {
            if let Some((prev_k, prev_v)) = cache_slot.take() {
                let full_k = Tensor::cat(&[&prev_k, &k], 2)?;
                let full_v = Tensor::cat(&[&prev_v, &v], 2)?;
                *cache_slot = Some((full_k.clone(), full_v.clone()));
                (full_k, full_v)
            } else {
                *cache_slot = Some((k.clone(), v.clone()));
                (k, v)
            }
        } else {
            (k, v)
        };

        let kv_len = k.dim(2)?;

        // Repeat KV heads in GQA order (each KV head repeated `n_rep` times consecutively)
        let k = if self.num_heads != self.num_kv_heads {
            let n_rep = self.num_heads / self.num_kv_heads;
            k.unsqueeze(2)?
                .expand((b_sz, self.num_kv_heads, n_rep, kv_len, self.head_dim))?
                .reshape((b_sz, self.num_heads, kv_len, self.head_dim))?
        } else {
            k
        };
        let v = if self.num_heads != self.num_kv_heads {
            let n_rep = self.num_heads / self.num_kv_heads;
            v.unsqueeze(2)?
                .expand((b_sz, self.num_kv_heads, n_rep, kv_len, self.head_dim))?
                .reshape((b_sz, self.num_heads, kv_len, self.head_dim))?
        } else {
            v
        };

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        if seq_len > 1 || self.sliding_window.is_some() {
            let mask = causal_mask(seq_len, kv_len, pos_offset, self.sliding_window, att.device())?;
            att = att.broadcast_add(&mask)?;
        }
        let att = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let out = att.matmul(&v)?;
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

/// Qwen2.5 SwiGLU MLP Block
pub struct QwenMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

impl QwenMlp {
    pub fn load(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> CandleResult<Self> {
        let gate_proj = linear_no_bias(hidden_size, intermediate_size, vb.pp("gate_proj"))?;
        let up_proj = linear_no_bias(hidden_size, intermediate_size, vb.pp("up_proj"))?;
        let down_proj = linear_no_bias(intermediate_size, hidden_size, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let gate = self.gate_proj.forward(x)?;
        let up = self.up_proj.forward(x)?;
        let silu_gate = candle_nn::ops::silu(&gate)?;
        let act = (silu_gate * up)?;
        self.down_proj.forward(&act)
    }
}

/// Single Qwen2.5 Transformer Layer
pub struct QwenBlock {
    pub input_norm: RmsNorm,
    pub attn: QwenAttention,
    pub post_attn_norm: RmsNorm,
    pub mlp: QwenMlp,
}

impl QwenBlock {
    pub fn load(
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        eps: f64,
        rope_theta: f64,
        sliding_window: Option<usize>,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let input_norm = rms_norm(hidden_size, eps, vb.pp("input_layernorm"))?;
        let attn = QwenAttention::load(
            hidden_size,
            num_heads,
            num_kv_heads,
            rope_theta,
            sliding_window,
            vb.pp("self_attn"),
        )?;
        let post_attn_norm = rms_norm(hidden_size, eps, vb.pp("post_attention_layernorm"))?;
        let mlp = QwenMlp::load(hidden_size, intermediate_size, vb.pp("mlp"))?;
        Ok(Self {
            input_norm,
            attn,
            post_attn_norm,
            mlp,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pos_offset: usize,
        kv_cache: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> CandleResult<Tensor> {
        let norm_x = self.input_norm.forward(x)?;
        let attn_out = self.attn.forward(&norm_x, pos_offset, kv_cache)?;
        let h = (x + attn_out)?;
        let post_norm = self.post_attn_norm.forward(&h)?;
        let mlp_out = self.mlp.forward(&post_norm)?;
        h + mlp_out
    }
}

/// Complete Pure-Rust Qwen2.5 Conditioning Backbone (`model.model.*`)
pub struct MingQwenBackbone {
    pub embed: Embedding,
    pub blocks: Vec<QwenBlock>,
    pub final_norm: RmsNorm,
    pub hidden_size: usize,
}

impl MingQwenBackbone {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let embed = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            blocks.push(QwenBlock::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                None,
                layers_vb.pp(i),
            )?);
        }
        let final_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        Ok(Self {
            embed,
            blocks,
            final_norm,
            hidden_size: cfg.hidden_size,
        })
    }

    pub fn embed_tokens(&self, token_ids: &Tensor) -> CandleResult<Tensor> {
        self.embed.forward(token_ids)
    }

    pub fn forward_embeds(
        &self,
        inputs_embeds: &Tensor,
        pos_offset: usize,
        mut kv_cache: Option<&mut [Option<(Tensor, Tensor)>]>,
    ) -> CandleResult<Tensor> {
        let mut h = inputs_embeds.clone();
        for (i, block) in self.blocks.iter().enumerate() {
            let slot = kv_cache.as_mut().map(|c| &mut c[i]);
            h = block.forward(&h, pos_offset, slot)?;
        }
        self.final_norm.forward(&h)
    }
}

/// DiT / Aggregator Transformer Block (`fm/modules.py:DiTBlock`)
pub struct DiTBlock {
    pub norm1: RmsNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub norm2: RmsNorm,
    pub mlp_in: Linear,
    pub mlp_out: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl DiTBlock {
    pub fn load(dit_dim: usize, num_heads: usize, eps: f64, vb: VarBuilder) -> CandleResult<Self> {
        let head_dim = dit_dim / num_heads;
        let norm1 = rms_norm(dit_dim, eps, vb.pp("norm1"))?;
        let to_q = linear(dit_dim, dit_dim, vb.pp("attn.to_q"))?;
        let to_k = linear(dit_dim, dit_dim, vb.pp("attn.to_k"))?;
        let to_v = linear(dit_dim, dit_dim, vb.pp("attn.to_v"))?;
        let to_out = linear(dit_dim, dit_dim, vb.pp("attn.to_out.0"))?;
        let norm2 = rms_norm(dit_dim, eps, vb.pp("norm2"))?;
        let mlp_in = linear(dit_dim, dit_dim * 4, vb.pp("mlp.ff.0.0"))?;
        let mlp_out = linear(dit_dim * 4, dit_dim, vb.pp("mlp.ff.2"))?;

        Ok(Self {
            norm1,
            to_q,
            to_k,
            to_v,
            to_out,
            norm2,
            mlp_in,
            mlp_out,
            num_heads,
            head_dim,
        })
    }

    pub fn forward(&self, x: &Tensor, inv_freq: &[f32]) -> CandleResult<Tensor> {
        let (b_sz, seq_len, dit_dim) = x.dims3()?;
        let x_norm = self.norm1.forward(x)?;

        let q = self
            .to_q
            .forward(&x_norm)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .to_k
            .forward(&x_norm)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .to_v
            .forward(&x_norm)?
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_xtransformers_rotary_emb(&q, inv_freq)?;
        let k = apply_xtransformers_rotary_emb(&k, inv_freq)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let att = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let out = att.matmul(&v)?;
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b_sz, seq_len, dit_dim))?;
        let att_out = self.to_out.forward(&out)?;
        let h = (x + att_out)?;

        let h_norm = self.norm2.forward(&h)?;
        // FeedForward uses `nn.GELU(approximate="tanh")`, which is `.gelu()` in Candle
        let mlp_h = self.mlp_in.forward(&h_norm)?.gelu()?;
        let mlp_res = self.mlp_out.forward(&mlp_h)?;
        h + mlp_res
    }
}

/// Acoustic Patch Aggregator (`linear_proj_audio.*` in `fm/dit.py:Aggregator`)
/// Projects a sampled `[B, 1, 64]` latent patch into the Qwen2 LLM `[B, 1, 896]` embedding space.
pub struct MingAggregator {
    pub cls_token: Tensor,
    pub x_embedder: Linear,
    pub inv_freq: Vec<f32>,
    pub blocks: Vec<DiTBlock>,
    pub norm_final: RmsNorm,
    pub final_linear: Linear,
}

impl MingAggregator {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let agg_dim = cfg.aggregator_hidden_size;
        let head_dim = agg_dim / cfg.aggregator_num_heads;
        let cls_token = vb.get((1, agg_dim), "word_embedder.weight")?.unsqueeze(0)?;
        let x_embedder = linear(cfg.acoustic_latent_dim, agg_dim, vb.pp("x_embedder"))?;
        let inv_freq = if let Ok(t) = vb.get(head_dim / 2, "rotary_embed.inv_freq") {
            t.to_vec1::<f32>()?
        } else {
            (0..(head_dim / 2))
                .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
                .collect()
        };

        let mut blocks = Vec::with_capacity(cfg.aggregator_num_layers);
        let blocks_vb = vb.pp("blocks");
        for i in 0..cfg.aggregator_num_layers {
            blocks.push(DiTBlock::load(
                agg_dim,
                cfg.aggregator_num_heads,
                cfg.rms_norm_eps,
                blocks_vb.pp(i),
            )?);
        }
        let norm_final = rms_norm(agg_dim, cfg.rms_norm_eps, vb.pp("final_layer.norm_final"))?;
        let final_linear = linear(agg_dim, cfg.hidden_size, vb.pp("final_layer.linear"))?;

        Ok(Self {
            cls_token,
            x_embedder,
            inv_freq,
            blocks,
            norm_final,
            final_linear,
        })
    }

    pub fn forward(&self, latent_patch: &Tensor) -> CandleResult<Tensor> {
        let b_sz = latent_patch.dim(0)?;
        let x = self.x_embedder.forward(latent_patch)?;
        let cls = self.cls_token.broadcast_as((b_sz, 1, x.dim(2)?))?;
        let mut h = Tensor::cat(&[&cls, &x], 1)?;
        for block in &self.blocks {
            h = block.forward(&h, &self.inv_freq)?;
        }
        let h = self.norm_final.forward(&h)?;
        let h = self.final_linear.forward(&h)?;
        h.narrow(1, 0, 1)
    }
}

/// Flow-Matching DiT Head (`flowloss.cfm.model.*` in `fm/dit.py:DiT` + `fm/CFM.py:CFM`)
pub struct MingFlowMatchingDiT {
    pub time_mlp_0: Linear,
    pub time_mlp_2: Linear,
    pub x_embedder: Linear,
    pub cond_embedder: Linear,
    pub inv_freq: Vec<f32>,
    pub blocks: Vec<DiTBlock>,
    pub norm_final: RmsNorm,
    pub final_linear: Linear,
    pub dit_dim: usize,
    pub acoustic_latent_dim: usize,
}

impl MingFlowMatchingDiT {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let dit_dim = cfg.dit_hidden_size;
        let head_dim = dit_dim / cfg.dit_num_heads;
        let time_mlp_0 = linear(256, dit_dim, vb.pp("t_embedder.time_mlp.0"))?;
        let time_mlp_2 = linear(dit_dim, dit_dim, vb.pp("t_embedder.time_mlp.2"))?;
        let x_embedder = linear(cfg.acoustic_latent_dim, dit_dim, vb.pp("x_embedder"))?;
        let cond_embedder = linear(cfg.hidden_size, dit_dim, vb.pp("c_embedder.cond_embedder"))?;

        let inv_freq = if let Ok(t) = vb.get(head_dim / 2, "rotary_embed.inv_freq") {
            t.to_vec1::<f32>()?
        } else {
            (0..(head_dim / 2))
                .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
                .collect()
        };

        let mut blocks = Vec::with_capacity(cfg.dit_num_layers);
        let blocks_vb = vb.pp("blocks");
        for i in 0..cfg.dit_num_layers {
            blocks.push(DiTBlock::load(
                dit_dim,
                cfg.dit_num_heads,
                cfg.rms_norm_eps,
                blocks_vb.pp(i),
            )?);
        }
        let norm_final = rms_norm(dit_dim, cfg.rms_norm_eps, vb.pp("final_layer.norm_final"))?;
        let final_linear = linear(dit_dim, cfg.acoustic_latent_dim, vb.pp("final_layer.linear"))?;

        Ok(Self {
            time_mlp_0,
            time_mlp_2,
            x_embedder,
            cond_embedder,
            inv_freq,
            blocks,
            norm_final,
            final_linear,
            dit_dim,
            acoustic_latent_dim: cfg.acoustic_latent_dim,
        })
    }

    /// `SinusPositionEmbedding(256)` + `time_mlp` (`fm/dit.py:656-680`)
    fn embed_timestep(&self, t: f32, b_sz: usize, device: &Device) -> CandleResult<Tensor> {
        let half_dim = 128usize;
        let step = (10000.0f64).ln() / ((half_dim - 1) as f64);
        let mut emb = Vec::with_capacity(256);
        let mut cos_part = Vec::with_capacity(half_dim);
        for i in 0..half_dim {
            let freq = (-(i as f64) * step).exp() as f32;
            let angle = 1000.0f32 * t * freq;
            emb.push(angle.sin());
            cos_part.push(angle.cos());
        }
        emb.extend_from_slice(&cos_part);
        let t_sin = Tensor::from_vec(emb, (1, 1, 256), device)?.broadcast_as((b_sz, 1, 256))?;
        let h = self.time_mlp_0.forward(&t_sin)?;
        let h = candle_nn::ops::silu(&h)?;
        self.time_mlp_2.forward(&h)
    }

    /// `DiT.forward(x, t, c, latent_history)` (`fm/dit.py:735-751`)
    pub fn forward_step(
        &self,
        x: &Tensor,
        t: f32,
        c: &Tensor,
        latent_history: &Tensor,
    ) -> CandleResult<Tensor> {
        let b_sz = x.dim(0)?;
        let t_emb = self.embed_timestep(t, b_sz, x.device())?;
        let x_now = self.x_embedder.forward(x)?;
        let x_history = self.x_embedder.forward(latent_history)?;
        let x_cat = Tensor::cat(&[&x_history, &x_now], 1)?;
        let c_emb = self.cond_embedder.forward(c)?;
        let y = (t_emb + c_emb)?;
        let mut seq = Tensor::cat(&[&y, &x_cat], 1)?;
        for block in &self.blocks {
            seq = block.forward(&seq, &self.inv_freq)?;
        }
        let out = self.norm_final.forward(&seq)?;
        let out = self.final_linear.forward(&out)?;
        let seq_len = out.dim(1)?;
        out.narrow(1, seq_len - 1, 1)
    }

    /// EPSS + Sway Sampling schedule (`fm/CFM.py:547-647`)
    fn epss_sway_timesteps(steps: usize) -> Vec<f32> {
        let dt = 1.0f32 / 32.0f32;
        let raw: Vec<f32> = match steps {
            5 => vec![0.0, 2.0, 4.0, 8.0, 16.0, 32.0].into_iter().map(|v| v * dt).collect(),
            6 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 16.0, 32.0].into_iter().map(|v| v * dt).collect(),
            7 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 16.0, 24.0, 32.0].into_iter().map(|v| v * dt).collect(),
            10 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
                .into_iter()
                .map(|v| v * dt)
                .collect(),
            12 => vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0]
                .into_iter()
                .map(|v| v * dt)
                .collect(),
            _ => (0..=steps).map(|i| i as f32 / steps as f32).collect(),
        };
        // sway_sampling_coef = -1.0 => t + (-1.0) * (cos(pi/2 * t) - 1 + t) = 1.0 - cos(pi/2 * t)
        raw.into_iter()
            .map(|u| 1.0f32 - (std::f32::consts::FRAC_PI_2 * u).cos())
            .collect()
    }

    /// Samples a single patch latent `[1, 1, 64]` using Classifier-Free Guidance (`cfg_scale = 2.0`)
    pub fn sample_patch(
        &self,
        z_diff: &Tensor,
        latent_history: &Tensor,
        cfg_scale: f64,
        steps: usize,
        rng: &mut DeterministicRng,
        device: &Device,
    ) -> CandleResult<Tensor> {
        let steps = steps.max(4);
        let t_sched = Self::epss_sway_timesteps(steps);
        let mut y = rng.randn_tensor((1, 1, self.acoustic_latent_dim), device)?;
        let zero_cond = Tensor::zeros_like(z_diff)?;
        let c_batched = Tensor::cat(&[z_diff, &zero_cond], 0)?;
        let hist_batched = Tensor::cat(&[latent_history, latent_history], 0)?;

        for step in 0..steps {
            let t_curr = t_sched[step];
            let dt = (t_sched[step + 1] - t_curr) as f64;
            let y_batched = Tensor::cat(&[&y, &y], 0)?;
            let pred_cfg = self.forward_step(&y_batched, t_curr, &c_batched, &hist_batched)?;
            let pred = pred_cfg.narrow(0, 0, 1)?;
            let null_pred = pred_cfg.narrow(0, 1, 1)?;
            // Matches `fm/CFM.py:633`: `pred + (pred - null_pred) * cfg_scale`
            let v = (&pred + ((&pred - &null_pred)? * cfg_scale)?)?;
            y = (y + (v * dt)?)?;
        }

        y.clamp(-10.0f32, 10.0f32)
    }
}

/// 44.1 kHz Audio VAE Decoder (`audio.decoder.*` in `audio_tokenizer/vae_modules.py` + `istft.py`)
pub struct MingAudioVaeDecoder {
    pub fc1: Linear,
    pub decoder_layers: Vec<QwenBlock>,
    pub decoder_norm: RmsNorm,
    pub head_out: Linear,
    pub window: Vec<f32>,
    pub irfft_cos_win: Tensor,
    pub irfft_sin_win: Tensor,
    pub upsample_factor: usize,
    pub sample_rate: u32,
}

impl MingAudioVaeDecoder {
    pub fn load(cfg: &Ming3TtsConfig, device: &Device, vb: VarBuilder) -> CandleResult<Self> {
        let fc1 = linear(cfg.acoustic_latent_dim, cfg.hidden_size, vb.pp("fc1"))?;
        let mut decoder_layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = vb.pp("decoder.layers");
        for i in 0..cfg.num_hidden_layers {
            decoder_layers.push(QwenBlock::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                Some(cfg.vae_sliding_window),
                layers_vb.pp(i),
            )?);
        }
        let decoder_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("decoder.norm"))?;
        let head_out = linear(cfg.hidden_size, AUDIO_HEAD_OUT_DIM, vb.pp("head.out"))?;

        let window: Vec<f32> = if let Ok(w) = vb.get(AUDIO_N_FFT, "head.istft.window") {
            w.to_vec1::<f32>()?
        } else {
            // Periodic Hann window `torch.hann_window(3528)`
            (0..AUDIO_N_FFT)
                .map(|n| {
                    0.5 * (1.0 - (2.0 * std::f32::consts::PI * (n as f32) / (AUDIO_N_FFT as f32)).cos())
                })
                .collect()
        };

        // Precompute exact windowed iRFFT basis matrices `[1765, 3528]` for GPU/CPU matmul
        let mut cos_basis = vec![0.0f32; AUDIO_FREQ_BINS * AUDIO_N_FFT];
        let mut sin_basis = vec![0.0f32; AUDIO_FREQ_BINS * AUDIO_N_FFT];
        let n_f64 = AUDIO_N_FFT as f64;
        for k in 0..AUDIO_FREQ_BINS {
            let weight = if k == 0 || k == AUDIO_N_FFT / 2 {
                1.0 / n_f64
            } else {
                2.0 / n_f64
            };
            for n in 0..AUDIO_N_FFT {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / n_f64;
                let win = window[n] as f64;
                cos_basis[k * AUDIO_N_FFT + n] = (weight * angle.cos() * win) as f32;
                sin_basis[k * AUDIO_N_FFT + n] = (weight * angle.sin() * win) as f32;
            }
        }
        let irfft_cos_win = Tensor::from_vec(cos_basis, (AUDIO_FREQ_BINS, AUDIO_N_FFT), device)?;
        let irfft_sin_win = Tensor::from_vec(sin_basis, (AUDIO_FREQ_BINS, AUDIO_N_FFT), device)?;

        Ok(Self {
            fc1,
            decoder_layers,
            decoder_norm,
            head_out,
            window,
            irfft_cos_win,
            irfft_sin_win,
            upsample_factor: cfg.vae_upsample_factor,
            sample_rate: cfg.sample_rate,
        })
    }

    /// PyTorch `nn.Upsample(scale_factor=4, mode='linear', align_corners=False)` on `[1, T, H]`
    fn upsample_linear_1d(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (_b, t_in, h_dim) = x.dims3()?;
        if self.upsample_factor <= 1 || t_in == 0 {
            return Ok(x.clone());
        }
        let scale = self.upsample_factor;
        let t_out = t_in * scale;
        let mut cols = Vec::with_capacity(t_out);
        for i in 0..t_out {
            let src = ((i as f32 + 0.5) / (scale as f32) - 0.5).clamp(0.0, (t_in - 1) as f32);
            let i0 = src.floor() as usize;
            let i1 = (i0 + 1).min(t_in - 1);
            let lambda = (src - i0 as f32) as f64;
            if i0 == i1 || lambda.abs() < 1e-7 {
                cols.push(x.narrow(1, i0, 1)?);
            } else {
                let x0 = x.narrow(1, i0, 1)?;
                let x1 = x.narrow(1, i1, 1)?;
                let interp = ((x0 * (1.0 - lambda))? + (x1 * lambda)?)?;
                cols.push(interp);
            }
        }
        let refs: Vec<&Tensor> = cols.iter().collect();
        Tensor::cat(&refs, 1)?.reshape((1, t_out, h_dim))
    }

    /// Decodes continuous acoustic latents `[1, T_lat, 64]` into a 44.1 kHz waveform via `ISTFTHead`
    pub fn decode(&self, latents: &Tensor) -> CandleResult<Vec<f32>> {
        let x = self.fc1.forward(latents)?;
        let mut h = self.upsample_linear_1d(&x)?;

        for layer in &self.decoder_layers {
            h = layer.forward(&h, 0, None)?;
        }
        let h = self.decoder_norm.forward(&h)?;
        let x_pred = self.head_out.forward(&h)?.squeeze(0)?; // [T_frames, 3530]
        let t_frames = x_pred.dim(0)?;

        let mag_log = x_pred.narrow(1, 0, AUDIO_FREQ_BINS)?;
        let phase = x_pred.narrow(1, AUDIO_FREQ_BINS, AUDIO_FREQ_BINS)?;

        let mag = mag_log.exp()?.clamp(0.0f32, 100.0f32)?;
        let re = (&mag * phase.cos()?)?;
        let im = (&mag * phase.sin()?)?;

        // Windowed inverse real FFT across all frames simultaneously: [T_frames, 3528]
        let ifft_win = (re.matmul(&self.irfft_cos_win)? - im.matmul(&self.irfft_sin_win)?)?;
        let frames_cpu = ifft_win
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec2::<f32>()?;

        // Overlap-add (`padding = "same"`, `pad = (3528 - 882) / 2 = 1323`)
        let output_size = (t_frames.saturating_sub(1)) * AUDIO_HOP_LENGTH + AUDIO_N_FFT;
        let pad = (AUDIO_N_FFT - AUDIO_HOP_LENGTH) / 2;
        let mut y = vec![0.0f32; output_size];
        let mut win_env = vec![0.0f32; output_size];

        for (t, frame) in frames_cpu.iter().enumerate() {
            let base = t * AUDIO_HOP_LENGTH;
            for n in 0..AUDIO_N_FFT {
                let w = self.window[n];
                y[base + n] += frame[n];
                win_env[base + n] += w * w;
            }
        }

        let start = pad.min(output_size);
        let end = output_size.saturating_sub(pad).max(start);
        let mut samples = Vec::with_capacity(end - start);
        for idx in start..end {
            let denom = win_env[idx].max(1e-11);
            let s = y[idx] / denom;
            samples.push(if s.is_finite() { s.clamp(-0.99, 0.99) } else { 0.0 });
        }

        Ok(samples)
    }
}

/// Trims leading and trailing silence/wind artifacts and applies a smooth Hann envelope to eliminate discontinuities.
pub fn clean_utterance_boundaries(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }

    let win_size = ((sample_rate as usize) / 50).max(1); // 20ms frames
    let num_frames = samples.len() / win_size;
    if num_frames < 3 {
        return samples.to_vec();
    }

    // Voice activity energy thresholds (in normalized [-1, 1] range)
    let vad_lead_threshold: f32 = 0.012;
    let vad_trail_threshold: f32 = 0.005; // Lower threshold at tail to protect soft sibilants ('s', 'z', 'th') and breath releases
    let preroll = (sample_rate as usize * 35) / 1000; // 35ms preroll to protect initial consonants
    let postroll = (sample_rate as usize * 150) / 1000; // 150ms postroll to preserve complete phoneme decay

    // 1. Detect first active speech frame
    let mut first_active = None;
    for f in 0..num_frames {
        let slice = &samples[f * win_size..(f + 1) * win_size];
        let mean_abs: f32 = slice.iter().map(|v| v.abs()).sum::<f32>() / (win_size as f32);
        if mean_abs > vad_lead_threshold {
            first_active = Some(f);
            break;
        }
    }

    // 2. Detect last active speech frame
    let mut last_active = None;
    for f in (0..num_frames).rev() {
        let slice = &samples[f * win_size..(f + 1) * win_size];
        let mean_abs: f32 = slice.iter().map(|v| v.abs()).sum::<f32>() / (win_size as f32);
        if mean_abs > vad_trail_threshold {
            last_active = Some(f);
            break;
        }
    }

    let (start_idx, end_idx) = match (first_active, last_active) {
        (Some(first), Some(last)) if first <= last => {
            let s = (first * win_size).saturating_sub(preroll);
            let e = ((last + 1) * win_size + postroll).min(samples.len());
            (s, e)
        }
        _ => (0, samples.len()),
    };

    if start_idx >= end_idx {
        return Vec::new();
    }

    let mut trimmed = samples[start_idx..end_idx].to_vec();

    // 3. Apply smooth Hann fade-in (25ms) and gentle fade-out (50ms) to eliminate clicks and avoid abrupt cutoff
    let fade_in_len = ((sample_rate as usize * 25) / 1000).min(trimmed.len() / 4);
    let fade_out_len = ((sample_rate as usize * 50) / 1000).min(trimmed.len() / 4);
    use std::f32::consts::PI;
    if fade_in_len > 0 {
        for i in 0..fade_in_len {
            let factor = 0.5 * (1.0 - (PI * (i as f32) / (fade_in_len as f32)).cos());
            trimmed[i] *= factor;
        }
    }
    if fade_out_len > 0 {
        for i in 0..fade_out_len {
            let factor = 0.5 * (1.0 - (PI * (i as f32) / (fade_out_len as f32)).cos());
            let end_i = trimmed.len() - 1 - i;
            trimmed[end_i] *= factor;
        }
    }

    trimmed
}

/// Backwards-compatible alias for cleaning speech boundaries
pub fn trim_trailing_silence(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    clean_utterance_boundaries(samples, sample_rate)
}

/// Pure-Rust RIFF/WAVE reader returning mono normalized `f32` samples in `[-1.0, 1.0]` and sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), InferenceError> {
    let bytes = std::fs::read(path).map_err(InferenceError::Io)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(InferenceError::Config(format!(
            "Invalid WAV header in reference audio: {}",
            path.display()
        )));
    }

    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 44100u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let chunk_end = (pos + chunk_size).min(bytes.len());
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
            // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) generated by FFmpeg
            if audio_format == 0xFFFE && chunk_size >= 40 && pos + 26 <= bytes.len() {
                audio_format = u16::from_le_bytes([bytes[pos + 24], bytes[pos + 25]]);
            }
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..chunk_end]);
            break;
        }
        // Chunks are word-aligned in RIFF
        pos = chunk_end + (chunk_size & 1);
    }

    let raw = data_slice.ok_or_else(|| {
        InferenceError::Config(format!(
            "WAV file missing data chunk: {}",
            path.display()
        ))
    })?;

    let ch = channels as usize;
    let bytes_per_sample = ((bits_per_sample as usize) / 8).max(1);
    let frame_stride = ch * bytes_per_sample;
    if frame_stride == 0 {
        return Err(InferenceError::Config("Invalid WAV frame stride".into()));
    }
    let num_frames = raw.len() / frame_stride;
    let mut mono = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let idx = f * frame_stride + c * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([raw[idx], raw[idx + 1]]);
                    (v as f32) / 32768.0f32
                }
                (1, 24) => {
                    let b0 = raw[idx] as i32;
                    let b1 = (raw[idx + 1] as i32) << 8;
                    let b2 = ((raw[idx + 2] as i8) as i32) << 16;
                    ((b0 | b1 | b2) as f32) / 8_388_608.0f32
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]);
                    (v as f32) / 2_147_483_648.0f32
                }
                (3, 32) => f32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]),
                (1, 8) => ((raw[idx] as f32) - 128.0f32) / 128.0f32,
                _ => {
                    return Err(InferenceError::Config(format!(
                        "Unsupported WAV encoding (format={}, bits={})",
                        audio_format, bits_per_sample
                    )));
                }
            };
            acc += if sample.is_finite() { sample } else { 0.0 };
        }
        mono.push((acc / (ch as f32)).clamp(-1.0, 1.0));
    }

    Ok((mono, sample_rate))
}

/// Resamples a mono waveform from `src_sr` to `dst_sr` using linear interpolation.
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return samples.to_vec();
    }
    let out_len = (((samples.len() as u64) * (dst_sr as u64)) / (src_sr as u64)).max(1) as usize;
    let ratio = (src_sr as f64) / (dst_sr as f64);
    let max_idx = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let i0 = (src_pos.floor() as usize).min(max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let frac = (src_pos - (i0 as f64)) as f32;
        out.push(samples[i0] * (1.0 - frac) + samples[i1] * frac);
    }
    out
}

/// Pure-Rust Kaldi 80-bin log-Mel filterbank extractor (`torchaudio.compliance.kaldi.fbank`)
/// with cepstral mean subtraction (`feat = feat - feat.mean(dim=0, keepdim=True)`),
/// matching `inclusionAI/Ming-3.0-tts-0.5B/ming_tts/spkemb_extractor.py`.
pub fn extract_kaldi_fbank_80(samples_16k: &[f32], device: &Device) -> CandleResult<Tensor> {
    const SAMPLE_RATE: f32 = 16000.0;
    const FRAME_LEN: usize = 400; // 25ms @ 16kHz
    const FRAME_SHIFT: usize = 160; // 10ms @ 16kHz
    const N_FFT: usize = 512;
    const NUM_BINS: usize = N_FFT / 2 + 1; // 257
    const NUM_MELS: usize = 80;
    const PREEMPH: f32 = 0.97;

    // Ensure at least 8 frames (1600 samples = 0.1s) so CAM++ 2x subsampling has T_sub >= 4
    let mut padded_buf = Vec::new();
    let wav: &[f32] = if samples_16k.len() < 1600 {
        padded_buf.resize(1600, 0.0f32);
        padded_buf[..samples_16k.len()].copy_from_slice(samples_16k);
        &padded_buf
    } else {
        samples_16k
    };

    let num_frames = 1 + (wav.len() - FRAME_LEN) / FRAME_SHIFT;

    // Povey window: `(0.5 - 0.5 * cos(2*pi*n / (FRAME_LEN - 1))).powf(0.85)`
    let povey: Vec<f32> = (0..FRAME_LEN)
        .map(|n| {
            let a = 2.0 * std::f32::consts::PI * (n as f32) / ((FRAME_LEN - 1) as f32);
            (0.5 - 0.5 * a.cos()).max(0.0).powf(0.85)
        })
        .collect();

    // Kaldi Mel scale: `mel(f) = 1127.0 * ln(1.0 + f / 700.0)`
    let hz_to_mel = |f: f32| -> f32 { 1127.0 * (1.0 + f / 700.0).ln() };
    let low_mel = hz_to_mel(20.0);
    let high_mel = hz_to_mel(SAMPLE_RATE * 0.5); // 8000 Hz
    let mel_step = (high_mel - low_mel) / ((NUM_MELS + 1) as f32);
    let fft_bin_width = SAMPLE_RATE / (N_FFT as f32);

    let bin_mels: Vec<f32> = (0..NUM_BINS)
        .map(|k| hz_to_mel((k as f32) * fft_bin_width))
        .collect();

    let mut mel_banks = vec![vec![0.0f32; NUM_BINS]; NUM_MELS];
    for m in 0..NUM_MELS {
        let left_mel = low_mel + (m as f32) * mel_step;
        let center_mel = low_mel + ((m + 1) as f32) * mel_step;
        let right_mel = low_mel + ((m + 2) as f32) * mel_step;
        for k in 0..NUM_BINS {
            let mel = bin_mels[k];
            if mel > left_mel && mel <= center_mel {
                mel_banks[m][k] = (mel - left_mel) / (center_mel - left_mel);
            } else if mel > center_mel && mel < right_mel {
                mel_banks[m][k] = (right_mel - mel) / (right_mel - center_mel);
            }
        }
    }

    // Precompute radix-2 Cooley-Tukey 512-point FFT twiddle factors
    let mut cos_table = [0.0f32; N_FFT / 2];
    let mut sin_table = [0.0f32; N_FFT / 2];
    for k in 0..(N_FFT / 2) {
        let angle = -2.0 * std::f32::consts::PI * (k as f32) / (N_FFT as f32);
        cos_table[k] = angle.cos();
        sin_table[k] = angle.sin();
    }

    let mut feats = vec![0.0f32; num_frames * NUM_MELS];
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];

    for t in 0..num_frames {
        let start = t * FRAME_SHIFT;
        let frame_slice = &wav[start..start + FRAME_LEN];

        // 1. Remove DC offset
        let dc: f32 = frame_slice.iter().copied().sum::<f32>() / (FRAME_LEN as f32);
        re.fill(0.0);
        im.fill(0.0);

        // 2. Preemphasis (0.97) + Povey window
        let mut prev = frame_slice[0] - dc;
        re[0] = prev * (1.0 - PREEMPH) * povey[0];
        for n in 1..FRAME_LEN {
            let cur = frame_slice[n] - dc;
            re[n] = (cur - PREEMPH * prev) * povey[n];
            prev = cur;
        }

        // 3. Bit-reversal permutation for N_FFT = 512 (9 bits)
        for i in 0..N_FFT {
            let j = i.reverse_bits() >> (usize::BITS - 9);
            if i < j {
                re.swap(i, j);
            }
        }

        // 4. In-place radix-2 FFT
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len / 2;
            let step = N_FFT / len;
            let mut base = 0usize;
            while base < N_FFT {
                for k in 0..half {
                    let tw = k * step;
                    let wr = cos_table[tw];
                    let wi = sin_table[tw];
                    let u_idx = base + k;
                    let v_idx = u_idx + half;
                    let tr = wr * re[v_idx] - wi * im[v_idx];
                    let ti = wr * im[v_idx] + wi * re[v_idx];
                    re[v_idx] = re[u_idx] - tr;
                    im[v_idx] = im[u_idx] - ti;
                    re[u_idx] += tr;
                    im[u_idx] += ti;
                }
                base += len;
            }
            len <<= 1;
        }

        // 5. Power spectrum & 80 Mel bins
        let mut power = [0.0f32; NUM_BINS];
        for k in 0..NUM_BINS {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..NUM_MELS {
            let mut energy = 0.0f32;
            let bank = &mel_banks[m];
            for k in 0..NUM_BINS {
                energy += bank[k] * power[k];
            }
            feats[t * NUM_MELS + m] = energy.max(1.1920929e-7).ln();
        }
    }

    // 6. Cepstral Mean Subtraction (`feat = feat - feat.mean(dim=0, keepdim=True)`)
    for m in 0..NUM_MELS {
        let mut sum = 0.0f32;
        for t in 0..num_frames {
            sum += feats[t * NUM_MELS + m];
        }
        let mean = sum / (num_frames as f32);
        for t in 0..num_frames {
            feats[t * NUM_MELS + m] -= mean;
        }
    }

    Tensor::from_vec(feats, (1, num_frames, NUM_MELS), device)
}

/// Pure-Rust converter that translates upstream `campplus.onnx` (`CAM++` speaker embedding model)
/// into a validated `.safetensors` file (`campplus.safetensors`) with clean PyTorch module paths
/// and zero Python or ONNX Runtime dependencies.
pub fn convert_campplus_onnx_to_safetensors(
    onnx_path: &Path,
    safetensors_path: &Path,
) -> Result<usize, InferenceError> {
    crate::model_store::ModelStore::validate_safetensors_extension(safetensors_path)?;
    let bytes = std::fs::read(onnx_path).map_err(InferenceError::Io)?;

    fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, InferenceError> {
        let mut result = 0u64;
        let mut shift = 0u32;
        while *pos < buf.len() {
            let b = buf[*pos];
            *pos += 1;
            result |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(InferenceError::Config("Malformed varint in ONNX protobuf".into()));
            }
        }
        Err(InferenceError::Config("Unexpected EOF reading ONNX protobuf".into()))
    }

    fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<(), InferenceError> {
        match wire_type {
            0 => {
                let _ = read_varint(buf, pos)?;
                Ok(())
            }
            1 => {
                *pos = (*pos + 8).min(buf.len());
                Ok(())
            }
            2 => {
                let len = read_varint(buf, pos)? as usize;
                *pos = (*pos + len).min(buf.len());
                Ok(())
            }
            5 => {
                *pos = (*pos + 4).min(buf.len());
                Ok(())
            }
            _ => Err(InferenceError::Config(format!(
                "Unsupported protobuf wire type {}",
                wire_type
            ))),
        }
    }

    // Locate GraphProto (field 7 of ModelProto)
    let mut pos = 0usize;
    let mut graph_slice: Option<&[u8]> = None;
    while pos < bytes.len() {
        let tag = read_varint(&bytes, &mut pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 7 && wire_type == 2 {
            let len = read_varint(&bytes, &mut pos)? as usize;
            if pos + len <= bytes.len() {
                graph_slice = Some(&bytes[pos..pos + len]);
            }
            break;
        } else {
            skip_field(&bytes, &mut pos, wire_type)?;
        }
    }

    let gbuf = graph_slice.ok_or_else(|| {
        InferenceError::Config("ONNX ModelProto missing GraphProto (field 7)".into())
    })?;

    let mut rename_map: HashMap<String, String> = HashMap::new();
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    let mut gpos = 0usize;
    while gpos < gbuf.len() {
        let tag = read_varint(gbuf, &mut gpos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 1 && wire_type == 2 {
            // NodeProto: extract folded Conv initializer names -> PyTorch path from node.name
            let nlen = read_varint(gbuf, &mut gpos)? as usize;
            let nbuf = &gbuf[gpos..gpos + nlen];
            gpos += nlen;
            let mut npos = 0usize;
            let mut inputs = Vec::new();
            let mut name = String::new();
            let mut op_type = String::new();
            while npos < nbuf.len() {
                let ntag = read_varint(nbuf, &mut npos)?;
                let nf = ntag >> 3;
                let nw = ntag & 7;
                if nf == 1 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    inputs.push(String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned());
                    npos += slen;
                } else if nf == 3 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    name = String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned();
                    npos += slen;
                } else if nf == 4 && nw == 2 {
                    let slen = read_varint(nbuf, &mut npos)? as usize;
                    op_type = String::from_utf8_lossy(&nbuf[npos..npos + slen]).into_owned();
                    npos += slen;
                } else {
                    skip_field(nbuf, &mut npos, nw)?;
                }
            }
            if op_type == "Conv" && name.starts_with('/') && name.ends_with("/Conv") {
                let prefix = name
                    .trim_start_matches('/')
                    .trim_end_matches("/Conv")
                    .replace('/', ".");
                if let Some(w_in) = inputs.get(1) {
                    if w_in.starts_with("onnx::Conv_") {
                        rename_map.insert(w_in.clone(), format!("{}.weight", prefix));
                    }
                }
                if let Some(b_in) = inputs.get(2) {
                    if b_in.starts_with("onnx::Conv_") {
                        rename_map.insert(b_in.clone(), format!("{}.bias", prefix));
                    }
                }
            }
        } else if field_num == 5 && wire_type == 2 {
            // TensorProto initializer
            let tlen = read_varint(gbuf, &mut gpos)? as usize;
            let tbuf = &gbuf[gpos..gpos + tlen];
            gpos += tlen;
            let mut tpos = 0usize;
            let mut dims: Vec<usize> = Vec::new();
            let mut data_type = 0i32;
            let mut name = String::new();
            let mut raw_data: Option<Vec<u8>> = None;
            let mut float_data: Vec<f32> = Vec::new();

            while tpos < tbuf.len() {
                let ttag = read_varint(tbuf, &mut tpos)?;
                let tf = ttag >> 3;
                let tw = ttag & 7;
                match (tf, tw) {
                    (1, 0) => dims.push(read_varint(tbuf, &mut tpos)? as usize),
                    (1, 2) => {
                        let plen = read_varint(tbuf, &mut tpos)? as usize;
                        let pend = tpos + plen;
                        while tpos < pend {
                            dims.push(read_varint(tbuf, &mut tpos)? as usize);
                        }
                    }
                    (2, 0) => data_type = read_varint(tbuf, &mut tpos)? as i32,
                    (4, 5) => {
                        if tpos + 4 <= tbuf.len() {
                            float_data.push(f32::from_le_bytes([
                                tbuf[tpos],
                                tbuf[tpos + 1],
                                tbuf[tpos + 2],
                                tbuf[tpos + 3],
                            ]));
                            tpos += 4;
                        }
                    }
                    (4, 2) => {
                        let plen = read_varint(tbuf, &mut tpos)? as usize;
                        for chunk in tbuf[tpos..tpos + plen].chunks_exact(4) {
                            float_data.push(f32::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ]));
                        }
                        tpos += plen;
                    }
                    (8, 2) => {
                        let slen = read_varint(tbuf, &mut tpos)? as usize;
                        name = String::from_utf8_lossy(&tbuf[tpos..tpos + slen]).into_owned();
                        tpos += slen;
                    }
                    (9, 2) => {
                        let rlen = read_varint(tbuf, &mut tpos)? as usize;
                        raw_data = Some(tbuf[tpos..tpos + rlen].to_vec());
                        tpos += rlen;
                    }
                    _ => skip_field(tbuf, &mut tpos, tw)?,
                }
            }

            if data_type != 1 {
                return Err(InferenceError::Config(format!(
                    "Unsupported ONNX tensor dtype {} for {}",
                    data_type, name
                )));
            }
            let data_bytes = if let Some(raw) = raw_data {
                raw
            } else {
                float_data.iter().flat_map(|f| f.to_le_bytes()).collect()
            };
            raw_tensors.push((name, dims, data_bytes));
        } else {
            skip_field(gbuf, &mut gpos, wire_type)?;
        }
    }

    if raw_tensors.is_empty() {
        return Err(InferenceError::Config(
            "No initializers found in ONNX graph".into(),
        ));
    }

    // Apply clean PyTorch names to folded Conv weights
    let mut renamed: Vec<(String, Vec<usize>, Vec<u8>)> = raw_tensors
        .into_iter()
        .map(|(orig_name, shape, data)| {
            let clean_name = rename_map.get(&orig_name).cloned().unwrap_or(orig_name);
            (clean_name, shape, data)
        })
        .collect();

    // Ensure `xvector.dense.nonlinear.batchnorm.{weight,bias}` (affine=False defaults: 1.0 and 0.0) are included
    let has_dense_bn_mean = renamed
        .iter()
        .any(|(n, _, _)| n == "xvector.dense.nonlinear.batchnorm.running_mean");
    let has_dense_bn_weight = renamed
        .iter()
        .any(|(n, _, _)| n == "xvector.dense.nonlinear.batchnorm.weight");
    if has_dense_bn_mean && !has_dense_bn_weight {
        let ones_bytes: Vec<u8> = vec![1.0f32; 192]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let zeros_bytes: Vec<u8> = vec![0.0f32; 192]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        renamed.push((
            "xvector.dense.nonlinear.batchnorm.weight".to_string(),
            vec![192],
            ones_bytes,
        ));
        renamed.push((
            "xvector.dense.nonlinear.batchnorm.bias".to_string(),
            vec![192],
            zeros_bytes,
        ));
    }

    let count = renamed.len();
    let mut views: HashMap<String, TensorView<'_>> = HashMap::with_capacity(count);
    for (name, shape, bytes) in &renamed {
        let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes.as_slice()).map_err(|e| {
            InferenceError::Config(format!("SafeTensors view error on {}: {}", name, e))
        })?;
        views.insert(name.clone(), view);
    }

    if let Some(parent) = safetensors_path.parent() {
        std::fs::create_dir_all(parent).map_err(InferenceError::Io)?;
    }
    let serialized = serialize(&views, None)
        .map_err(|e| InferenceError::Config(format!("SafeTensors serialize error: {}", e)))?;
    std::fs::write(safetensors_path, serialized).map_err(InferenceError::Io)?;
    crate::model_store::ModelStore::validate_safetensors_binary_header(safetensors_path)?;

    Ok(count)
}

/// 1D BatchNorm in evaluation mode (`(x - mean) / sqrt(var + 1e-5) * weight + bias`)
pub struct BatchNorm1dEval {
    pub scale: Tensor,
    pub shift: Tensor,
}

impl BatchNorm1dEval {
    pub fn load(channels: usize, vb: VarBuilder) -> CandleResult<Self> {
        let mean = vb.get(channels, "running_mean")?;
        let var = vb.get(channels, "running_var")?;
        let weight = vb
            .get(channels, "weight")
            .unwrap_or_else(|_| Tensor::ones(channels, DType::F32, mean.device()).unwrap());
        let bias = vb
            .get(channels, "bias")
            .unwrap_or_else(|_| Tensor::zeros(channels, DType::F32, mean.device()).unwrap());
        let inv_std = (var + 1e-5)?.sqrt()?.recip()?;
        let scale = (&weight * &inv_std)?;
        let shift = (&bias - (&mean * &scale)?)?;
        Ok(Self { scale, shift })
    }

    /// Forward on `[B, C, T]`
    pub fn forward_3d(&self, x: &Tensor) -> CandleResult<Tensor> {
        let c = self.scale.dim(0)?;
        let scale = self.scale.reshape((1, c, 1))?;
        let shift = self.shift.reshape((1, c, 1))?;
        x.broadcast_mul(&scale)?.broadcast_add(&shift)
    }

    /// Forward on `[B, C]`
    pub fn forward_2d(&self, x: &Tensor) -> CandleResult<Tensor> {
        let c = self.scale.dim(0)?;
        let scale = self.scale.reshape((1, c))?;
        let shift = self.shift.reshape((1, c))?;
        x.broadcast_mul(&scale)?.broadcast_add(&shift)
    }
}

/// 2D Convolution with optional height stride 2 (`stride = (stride_f, 1)`) for `CAM++` FCM Stem
pub struct CamConv2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub padding: usize,
    pub stride_f: usize,
}

impl CamConv2d {
    pub fn load(
        out_c: usize,
        in_c: usize,
        k: usize,
        padding: usize,
        stride_f: usize,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let weight = vb.get((out_c, in_c, k, k), "weight")?;
        let bias = vb.get(out_c, "bias")?;
        Ok(Self {
            weight,
            bias,
            padding,
            stride_f,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let x_in = if self.stride_f == 2 && self.padding == 0 {
            // For 1x1 shortcut with stride (2, 1) and padding 0, subsample height before conv2d
            let (b, c, h, w) = x.dims4()?;
            x.reshape((b, c, h / 2, 2, w))?
                .narrow(3, 0, 1)?
                .squeeze(3)?
                .contiguous()?
        } else {
            x.contiguous()?
        };
        let mut y = x_in.conv2d(&self.weight, self.padding, 1, 1, 1)?;
        if self.stride_f == 2 && self.padding > 0 {
            let (b, c, h, w) = y.dims4()?;
            y = y
                .reshape((b, c, h / 2, 2, w))?
                .narrow(3, 0, 1)?
                .squeeze(3)?
                .contiguous()?;
        }
        let out_c = self.bias.dim(0)?;
        y.broadcast_add(&self.bias.reshape((1, out_c, 1, 1))?)
    }
}

/// 2D Residual Block in `CAM++` `head.layer{1,2}.layer{1,2}.{0,1}`
pub struct CamFcmBasicBlock {
    pub conv1: CamConv2d,
    pub conv2: CamConv2d,
    pub shortcut: Option<CamConv2d>,
}

impl CamFcmBasicBlock {
    pub fn load(stride_f: usize, vb: VarBuilder) -> CandleResult<Self> {
        let conv1 = CamConv2d::load(32, 32, 3, 1, stride_f, vb.pp("conv1"))?;
        let conv2 = CamConv2d::load(32, 32, 3, 1, 1, vb.pp("conv2"))?;
        let shortcut = if stride_f > 1 {
            Some(CamConv2d::load(
                32,
                32,
                1,
                0,
                stride_f,
                vb.pp("shortcut.shortcut.0"),
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            shortcut,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.conv1.forward(x)?.relu()?;
        let h = self.conv2.forward(&h)?;
        let res = match &self.shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        (h + res)?.relu()
    }
}

/// 1D Convolution for `CAM++` TDNN / DenseTDNN layers
pub struct CamConv1d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
}

impl CamConv1d {
    pub fn load(
        out_c: usize,
        in_c: usize,
        k: usize,
        padding: usize,
        stride: usize,
        dilation: usize,
        has_bias: bool,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let weight = vb.get((out_c, in_c, k), "weight")?;
        let bias = if has_bias {
            Some(vb.get(out_c, "bias")?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            padding,
            stride,
            dilation,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let y = x
            .contiguous()?
            .conv1d(&self.weight, self.padding, self.stride, self.dilation, 1)?;
        if let Some(ref b) = self.bias {
            let out_c = b.dim(0)?;
            y.broadcast_add(&b.reshape((1, out_c, 1))?)
        } else {
            Ok(y)
        }
    }
}

/// Context-Aware Masking (CAM) Dense TDNN Layer (`xvector.block{1,2,3}.tdnnd{k}`)
pub struct CamDenseTdnnLayer {
    pub bn1: BatchNorm1dEval,
    pub linear1: CamConv1d,
    pub cam_linear_local: CamConv1d,
    pub cam_linear1: CamConv1d,
    pub cam_linear2: CamConv1d,
}

impl CamDenseTdnnLayer {
    pub fn load(in_c: usize, dilation: usize, vb: VarBuilder) -> CandleResult<Self> {
        let bn1 = BatchNorm1dEval::load(in_c, vb.pp("nonlinear1.batchnorm"))?;
        let linear1 = CamConv1d::load(128, in_c, 1, 0, 1, 1, true, vb.pp("linear1"))?;
        let cam_linear_local = CamConv1d::load(
            32,
            128,
            3,
            dilation,
            1,
            dilation,
            false,
            vb.pp("cam_layer.linear_local"),
        )?;
        let cam_linear1 = CamConv1d::load(64, 128, 1, 0, 1, 1, true, vb.pp("cam_layer.linear1"))?;
        let cam_linear2 = CamConv1d::load(32, 64, 1, 0, 1, 1, true, vb.pp("cam_layer.linear2"))?;
        Ok(Self {
            bn1,
            linear1,
            cam_linear_local,
            cam_linear1,
            cam_linear2,
        })
    }

    /// Multi-granularity pooling: global average + 100-frame segment average (`cam_layer` in `CAM++`)
    fn seg_pool_context(h: &Tensor) -> CandleResult<Tensor> {
        let (b, c, t) = h.dims3()?;
        let global_mean = h.mean_keepdim(2)?;
        const SEG_LEN: usize = 100;
        let num_segs = (t + SEG_LEN - 1) / SEG_LEN;
        let mut seg_parts = Vec::with_capacity(num_segs);
        for s in 0..num_segs {
            let start = s * SEG_LEN;
            let len = (t - start).min(SEG_LEN);
            let seg_mean = h.narrow(2, start, len)?.mean_keepdim(2)?;
            seg_parts.push(seg_mean.broadcast_as((b, c, len))?);
        }
        let refs: Vec<&Tensor> = seg_parts.iter().collect();
        let seg_pooled = Tensor::cat(&refs, 2)?;
        seg_pooled.broadcast_add(&global_mean)
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.bn1.forward_3d(x)?.relu()?;
        let h = self.linear1.forward(&h)?.relu()?;
        let local = self.cam_linear_local.forward(&h)?;
        let ctx = Self::seg_pool_context(&h)?;
        let att = self.cam_linear1.forward(&ctx)?.relu()?;
        let att = candle_nn::ops::sigmoid(&self.cam_linear2.forward(&att)?)?;
        let out = (local * att)?;
        Tensor::cat(&[x, &out], 1)
    }
}

/// Transition Layer between DenseTDNN blocks (`xvector.transit{1,2,3}`)
pub struct CamTransitLayer {
    pub bn: BatchNorm1dEval,
    pub linear: CamConv1d,
    pub post_relu: bool,
}

impl CamTransitLayer {
    pub fn load(
        in_c: usize,
        out_c: usize,
        has_bias: bool,
        post_relu: bool,
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let bn = BatchNorm1dEval::load(in_c, vb.pp("nonlinear.batchnorm"))?;
        let linear = CamConv1d::load(out_c, in_c, 1, 0, 1, 1, has_bias, vb.pp("linear"))?;
        Ok(Self {
            bn,
            linear,
            post_relu,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.bn.forward_3d(x)?.relu()?;
        let h = self.linear.forward(&h)?;
        if self.post_relu {
            h.relu()
        } else {
            Ok(h)
        }
    }
}

/// Complete Pure-Rust `CAM++` Speaker Embedding Extractor (`campplus.safetensors` -> `[1, 192]`)
pub struct CamPlusPlusExtractor {
    pub head_conv1: CamConv2d,
    pub head_layer1_0: CamFcmBasicBlock,
    pub head_layer1_1: CamFcmBasicBlock,
    pub head_layer2_0: CamFcmBasicBlock,
    pub head_layer2_1: CamFcmBasicBlock,
    pub head_conv2: CamConv2d,
    pub tdnn: CamConv1d,
    pub block1: Vec<CamDenseTdnnLayer>,
    pub transit1: CamTransitLayer,
    pub block2: Vec<CamDenseTdnnLayer>,
    pub transit2: CamTransitLayer,
    pub block3: Vec<CamDenseTdnnLayer>,
    pub transit3: CamTransitLayer,
    pub dense_linear: CamConv1d,
    pub dense_bn: BatchNorm1dEval,
}

impl CamPlusPlusExtractor {
    pub fn load(vb: VarBuilder) -> CandleResult<Self> {
        let head_conv1 = CamConv2d::load(32, 1, 3, 1, 1, vb.pp("head.conv1"))?;
        let head_layer1_0 = CamFcmBasicBlock::load(2, vb.pp("head.layer1.layer1.0"))?;
        let head_layer1_1 = CamFcmBasicBlock::load(1, vb.pp("head.layer1.layer1.1"))?;
        let head_layer2_0 = CamFcmBasicBlock::load(2, vb.pp("head.layer2.layer2.0"))?;
        let head_layer2_1 = CamFcmBasicBlock::load(1, vb.pp("head.layer2.layer2.1"))?;
        let head_conv2 = CamConv2d::load(32, 32, 3, 1, 2, vb.pp("head.conv2"))?;
        let tdnn = CamConv1d::load(128, 320, 5, 2, 2, 1, true, vb.pp("xvector.tdnn.linear"))?;

        let mut block1 = Vec::with_capacity(12);
        for i in 0..12 {
            block1.push(CamDenseTdnnLayer::load(
                128 + i * 32,
                1,
                vb.pp(format!("xvector.block1.tdnnd{}", i + 1)),
            )?);
        }
        let transit1 = CamTransitLayer::load(512, 256, false, false, vb.pp("xvector.transit1"))?;

        let mut block2 = Vec::with_capacity(24);
        for i in 0..24 {
            block2.push(CamDenseTdnnLayer::load(
                256 + i * 32,
                2,
                vb.pp(format!("xvector.block2.tdnnd{}", i + 1)),
            )?);
        }
        let transit2 = CamTransitLayer::load(1024, 512, false, false, vb.pp("xvector.transit2"))?;

        let mut block3 = Vec::with_capacity(16);
        for i in 0..16 {
            block3.push(CamDenseTdnnLayer::load(
                512 + i * 32,
                2,
                vb.pp(format!("xvector.block3.tdnnd{}", i + 1)),
            )?);
        }
        let transit3 = CamTransitLayer::load(1024, 512, true, true, vb.pp("xvector.transit3"))?;

        let dense_linear = CamConv1d::load(192, 1024, 1, 0, 1, 1, false, vb.pp("xvector.dense.linear"))?;
        let dense_bn = BatchNorm1dEval::load(192, vb.pp("xvector.dense.nonlinear.batchnorm"))?;

        Ok(Self {
            head_conv1,
            head_layer1_0,
            head_layer1_1,
            head_layer2_0,
            head_layer2_1,
            head_conv2,
            tdnn,
            block1,
            transit1,
            block2,
            transit2,
            block3,
            transit3,
            dense_linear,
            dense_bn,
        })
    }

    /// Forward pass from 80-bin Kaldi Fbank tensor `[B, T, 80]` -> `[B, 192]` speaker embedding
    pub fn forward(&self, feat: &Tensor) -> CandleResult<Tensor> {
        let (b, t, _f) = feat.dims3()?;
        // [B, T, 80] -> [B, 80, T] -> [B, 1, 80, T]
        let x = feat.transpose(1, 2)?.unsqueeze(1)?.contiguous()?;
        let x = self.head_conv1.forward(&x)?.relu()?; // [B, 32, 80, T]
        let x = self.head_layer1_0.forward(&x)?; // [B, 32, 40, T]
        let x = self.head_layer1_1.forward(&x)?; // [B, 32, 40, T]
        let x = self.head_layer2_0.forward(&x)?; // [B, 32, 20, T]
        let x = self.head_layer2_1.forward(&x)?; // [B, 32, 20, T]
        let x = self.head_conv2.forward(&x)?.relu()?; // [B, 32, 10, T]
        let mut x = x.reshape((b, 320, t))?; // [B, 320, T]

        x = self.tdnn.forward(&x)?.relu()?; // [B, 128, T_sub]
        for layer in &self.block1 {
            x = layer.forward(&x)?;
        }
        x = self.transit1.forward(&x)?; // [B, 256, T_sub]
        for layer in &self.block2 {
            x = layer.forward(&x)?;
        }
        x = self.transit2.forward(&x)?; // [B, 512, T_sub]
        for layer in &self.block3 {
            x = layer.forward(&x)?;
        }
        x = self.transit3.forward(&x)?; // [B, 512, T_sub]

        // Stats pooling (`xvector.stats`): mean + unbiased sample std over time axis 2
        let t_sub = x.dim(2)?;
        let mean = x.mean(2)?; // [B, 512]
        let centered = x.broadcast_sub(&mean.unsqueeze(2)?)?;
        let denom = ((t_sub.saturating_sub(1)).max(1)) as f64;
        let var = (centered.sqr()?.sum(2)? / denom)?;
        let std = (var + 1e-12)?.sqrt()?; // [B, 512]
        let stats = Tensor::cat(&[&mean, &std], 1)?.unsqueeze(2)?; // [B, 1024, 1]

        let dense = self.dense_linear.forward(&stats)?.squeeze(2)?; // [B, 192]
        self.dense_bn.forward_2d(&dense)
    }

    /// Extracts the 192-d speaker embedding directly from a 16 kHz mono waveform
    pub fn extract_from_wav_16k(&self, samples_16k: &[f32], device: &Device) -> CandleResult<Tensor> {
        let fbank = extract_kaldi_fbank_80(samples_16k, device)?;
        self.forward(&fbank)
    }
}

/// 44.1 kHz Audio VAE Encoder (`audio.encoder.*` in `audio_tokenizer/vae_modules.py:Encoder`)
/// Encodes a reference audio waveform at 44.1 kHz into continuous acoustic patch latents `[1, N_patches, 64]`
/// to seed `latent_history` at `step == 0` during zero-shot voice cloning.
pub struct MingAudioVaeEncoder {
    pub fc1: Linear,
    pub fc2: Linear,
    pub encoder_layers: Vec<QwenBlock>,
    pub encoder_norm: RmsNorm,
    pub cls_embed: Tensor,
    pub aggregator_layers: Vec<QwenBlock>,
    pub aggregator_norm: RmsNorm,
    pub fc3: Linear,
    pub patch_size: usize,
    pub acoustic_latent_dim: usize,
    pub hidden_size: usize,
}

impl MingAudioVaeEncoder {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let fc1 = linear_no_bias(AUDIO_HOP_LENGTH, cfg.hidden_size, vb.pp("fc1"))?;
        let fc2 = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("fc2"))?;

        let mut encoder_layers = Vec::with_capacity(cfg.num_hidden_layers);
        let enc_vb = vb.pp("encoder.layers");
        for i in 0..cfg.num_hidden_layers {
            encoder_layers.push(QwenBlock::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                Some(cfg.vae_sliding_window),
                enc_vb.pp(i),
            )?);
        }
        let encoder_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("encoder.norm"))?;
        let cls_embed = vb
            .get((1, 1, cfg.hidden_size), "cls_embed")
            .or_else(|_| vb.get((1, 1, cfg.hidden_size), "cls_embed.weight"))?;

        let vae_agg_num_layers = 4.min(cfg.num_hidden_layers);
        let mut aggregator_layers = Vec::with_capacity(vae_agg_num_layers);
        let agg_vb = vb.pp("aggregator.layers");
        for i in 0..vae_agg_num_layers {
            aggregator_layers.push(QwenBlock::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rms_norm_eps,
                cfg.rope_theta,
                Some(cfg.vae_sliding_window),
                agg_vb.pp(i),
            )?);
        }
        let aggregator_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("aggregator.norm"))?;
        let fc3 = linear(cfg.hidden_size, cfg.acoustic_latent_dim * 2, vb.pp("fc3"))?;

        Ok(Self {
            fc1,
            fc2,
            encoder_layers,
            encoder_norm,
            cls_embed,
            aggregator_layers,
            aggregator_norm,
            fc3,
            patch_size: cfg.vae_upsample_factor,
            acoustic_latent_dim: cfg.acoustic_latent_dim,
            hidden_size: cfg.hidden_size,
        })
    }

    /// Encodes 44.1 kHz mono samples into posterior mean latents `[1, N_patches, 64]`
    pub fn encode_latent(&self, samples_44k: &[f32], device: &Device) -> CandleResult<Tensor> {
        // Support reference prompt encoding up to 20 seconds (882,000 samples) for full alignment
        let max_samples = 44100 * 20;
        let slice_44k = if samples_44k.len() > max_samples {
            &samples_44k[..max_samples]
        } else {
            samples_44k
        };

        let patch_samples = AUDIO_HOP_LENGTH * self.patch_size; // 882 * 4 = 3528
        let rem = slice_44k.len() % patch_samples;
        let pad_left = if slice_44k.is_empty() {
            patch_samples
        } else if rem != 0 {
            patch_samples - rem
        } else {
            0
        };
        let mut padded = vec![0.0f32; pad_left + slice_44k.len()];
        padded[pad_left..].copy_from_slice(slice_44k);

        let n_frames = padded.len() / AUDIO_HOP_LENGTH;
        let n_patches = n_frames / self.patch_size;

        let frames = Tensor::from_vec(padded, (1, n_frames, AUDIO_HOP_LENGTH), device)?;
        let mut h = self.fc2.forward(&self.fc1.forward(&frames)?)?;
        for layer in &self.encoder_layers {
            h = layer.forward(&h, 0, None)?;
        }
        let h = self.encoder_norm.forward(&h)?;

        // Group into patches of `patch_size` frames and append `cls_embed` at the end of each patch
        let h_patches = h.reshape((n_patches, self.patch_size, self.hidden_size))?;
        let cls = self
            .cls_embed
            .broadcast_as((n_patches, 1, self.hidden_size))?;
        let h_cat = Tensor::cat(&[&h_patches, &cls], 1)?.reshape((
            1,
            n_patches * (self.patch_size + 1),
            self.hidden_size,
        ))?;

        let mut agg = h_cat;
        for layer in &self.aggregator_layers {
            agg = layer.forward(&agg, 0, None)?;
        }
        let agg = self.aggregator_norm.forward(&agg)?;
        let agg_cls = agg
            .reshape((n_patches, self.patch_size + 1, self.hidden_size))?
            .narrow(1, self.patch_size, 1)?
            .reshape((1, n_patches, self.hidden_size))?;

        let moments = self.fc3.forward(&agg_cls)?; // [1, n_patches, 128]
        moments.narrow(2, 0, self.acoustic_latent_dim)
    }
}

/// Helper to serialize a safe, valid test SafeTensors file with all `Ming-3.0-tts-0.5B` keys
/// and smooth harmonic weights so synthetic tests produce continuous, click-free waveforms.
pub fn create_test_safetensors(
    path: &Path,
    cfg: &Ming3TtsConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    fn add_raw(
        raw_buffers: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        val: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = vec![val; count].iter().flat_map(|f| f.to_le_bytes()).collect();
        raw_buffers.push((name.to_string(), shape, bytes));
    }

    fn add_fn(
        raw_buffers: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        f: &dyn Fn(usize) -> f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..count).map(f).flat_map(|v| v.to_le_bytes()).collect();
        raw_buffers.push((name.to_string(), shape, bytes));
    }

    // 1. LLM Backbone (model.model.*)
    add_fn(
        &mut raw_buffers,
        "model.model.embed_tokens.weight",
        vec![cfg.vocab_size, cfg.hidden_size],
        &|idx| ((idx as f32 * 0.13).sin()) * 0.02,
    );
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("model.model.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "model.model.norm.weight", vec![cfg.hidden_size], 1.0);

    // 2. Stop & Speaker Heads
    add_raw(&mut raw_buffers, "stop_head.weight", vec![2, cfg.hidden_size], 0.0);
    add_fn(&mut raw_buffers, "stop_head.bias", vec![2], &|idx| if idx == 0 { 2.0 } else { -2.0 });
    add_raw(&mut raw_buffers, "spk_head.weight", vec![cfg.hidden_size, 192], 0.01);
    add_raw(&mut raw_buffers, "spk_head.bias", vec![cfg.hidden_size], 0.0);

    // 3. Aggregator (linear_proj_audio.*)
    let agg_dim = cfg.aggregator_hidden_size;
    add_raw(&mut raw_buffers, "linear_proj_audio.word_embedder.weight", vec![1, agg_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.x_embedder.weight", vec![agg_dim, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.x_embedder.bias", vec![agg_dim], 0.0);
    for i in 0..cfg.aggregator_num_layers {
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.norm1.weight", i), vec![agg_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_q.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_q.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_k.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_k.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_v.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_v.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_out.0.weight", i), vec![agg_dim, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.attn.to_out.0.bias", i), vec![agg_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.norm2.weight", i), vec![agg_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.weight", i), vec![agg_dim * 4, agg_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.bias", i), vec![agg_dim * 4], 0.0);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.2.weight", i), vec![agg_dim, agg_dim * 4], 0.01);
        add_raw(&mut raw_buffers, &format!("linear_proj_audio.blocks.{}.mlp.ff.2.bias", i), vec![agg_dim], 0.0);
    }
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.norm_final.weight", vec![agg_dim], 1.0);
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.linear.weight", vec![cfg.hidden_size, agg_dim], 0.01);
    add_raw(&mut raw_buffers, "linear_proj_audio.final_layer.linear.bias", vec![cfg.hidden_size], 0.0);

    // 4. Flow-Matching DiT (flowloss.cfm.model.*)
    let dit_dim = cfg.dit_hidden_size;
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.0.weight", vec![dit_dim, 256], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.0.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.2.weight", vec![dit_dim, dit_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.t_embedder.time_mlp.2.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.x_embedder.weight", vec![dit_dim, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.x_embedder.bias", vec![dit_dim], 0.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.c_embedder.cond_embedder.weight", vec![dit_dim, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.c_embedder.cond_embedder.bias", vec![dit_dim], 0.0);
    for i in 0..cfg.dit_num_layers {
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.norm1.weight", i), vec![dit_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_q.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_q.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_k.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_k.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_v.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_v.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_out.0.weight", i), vec![dit_dim, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.attn.to_out.0.bias", i), vec![dit_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.norm2.weight", i), vec![dit_dim], 1.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.0.0.weight", i), vec![dit_dim * 4, dit_dim], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.0.0.bias", i), vec![dit_dim * 4], 0.0);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.2.weight", i), vec![dit_dim, dit_dim * 4], 0.01);
        add_raw(&mut raw_buffers, &format!("flowloss.cfm.model.blocks.{}.mlp.ff.2.bias", i), vec![dit_dim], 0.0);
    }
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.norm_final.weight", vec![dit_dim], 1.0);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.linear.weight", vec![cfg.acoustic_latent_dim, dit_dim], 0.01);
    add_raw(&mut raw_buffers, "flowloss.cfm.model.final_layer.linear.bias", vec![cfg.acoustic_latent_dim], 0.0);

    // 5. Audio VAE Encoder (audio.encoder.*)
    add_raw(&mut raw_buffers, "audio.encoder.fc1.weight", vec![cfg.hidden_size, AUDIO_HOP_LENGTH], 0.001);
    add_raw(&mut raw_buffers, "audio.encoder.fc2.weight", vec![cfg.hidden_size, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "audio.encoder.fc2.bias", vec![cfg.hidden_size], 0.0);
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.encoder.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.encoder.encoder.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.encoder.cls_embed", vec![1, 1, cfg.hidden_size], 0.01);
    for i in 0..4.min(cfg.num_hidden_layers) {
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.encoder.aggregator.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.encoder.aggregator.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.encoder.fc3.weight", vec![cfg.acoustic_latent_dim * 2, cfg.hidden_size], 0.01);
    add_raw(&mut raw_buffers, "audio.encoder.fc3.bias", vec![cfg.acoustic_latent_dim * 2], 0.0);

    // 6. Audio VAE Decoder (audio.decoder.*) with ISTFTHead (3530 output channels)
    add_raw(&mut raw_buffers, "audio.decoder.fc1.weight", vec![cfg.hidden_size, cfg.acoustic_latent_dim], 0.01);
    add_raw(&mut raw_buffers, "audio.decoder.fc1.bias", vec![cfg.hidden_size], 0.0);
    add_raw(&mut raw_buffers, "audio.decoder.decoder.embed_tokens.weight", vec![1, cfg.hidden_size], 0.01);
    for i in 0..cfg.num_hidden_layers {
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&mut raw_buffers, &format!("audio.decoder.decoder.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw(&mut raw_buffers, "audio.decoder.decoder.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw(&mut raw_buffers, "audio.decoder.head.out.weight", vec![AUDIO_HEAD_OUT_DIM, cfg.hidden_size], 0.001);
    // Initialize log-magnitude bias so fundamental vocal harmonics (~175 Hz, 350 Hz, 525 Hz) dominate smoothly in synthetic tests
    add_fn(&mut raw_buffers, "audio.decoder.head.out.bias", vec![AUDIO_HEAD_OUT_DIM], &|idx| {
        if idx < AUDIO_FREQ_BINS {
            if idx == 14 || idx == 28 || idx == 42 {
                3.5
            } else {
                -6.0
            }
        } else {
            0.0
        }
    });
    add_fn(&mut raw_buffers, "audio.decoder.head.istft.window", vec![AUDIO_N_FFT], &|n| {
        0.5 * (1.0 - (2.0 * std::f32::consts::PI * (n as f32) / (AUDIO_N_FFT as f32)).cos())
    });

    let mut map: HashMap<String, TensorView<'_>> = HashMap::new();
    for (name, shape, bytes) in &raw_buffers {
        let view = TensorView::new(SafeDtype::F32, shape.clone(), bytes.as_slice())?;
        map.insert(name.clone(), view);
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let data = serialize(&map, None)?;
    std::fs::write(path, data)?;
    Ok(())
}

/// Complete `Ming-3.0-tts-0.5B` Pipeline in Candle
pub struct Ming3TtsPipeline {
    config: Ming3TtsConfig,
    manifest: ModelManifest,
    device: Device,
    execution_locked: bool,
    backbone: MingQwenBackbone,
    stop_head: Linear,
    spk_head: Linear,
    aggregator: MingAggregator,
    dit: MingFlowMatchingDiT,
    vae_encoder: Option<MingAudioVaeEncoder>,
    vae: MingAudioVaeDecoder,
    campplus: Option<CamPlusPlusExtractor>,
    tokenizer: Option<Tokenizer>,
}

impl Ming3TtsPipeline {
    pub fn new(
        config: Ming3TtsConfig,
        manifest: ModelManifest,
        device: Device,
    ) -> Result<Self, InferenceError> {
        Self::new_with_lock(config, manifest, device, true)
    }

    pub fn new_with_lock(
        config: Ming3TtsConfig,
        manifest: ModelManifest,
        device: Device,
        execution_locked: bool,
    ) -> Result<Self, InferenceError> {
        config.validate()?;

        if manifest.safetensor_files.is_empty() {
            return Err(InferenceError::Config(
                "No safetensor files specified in manifest for ming-3.0-tts-0.5b".into(),
            ));
        }

        for file in &manifest.safetensor_files {
            crate::model_store::ModelStore::validate_safetensors_extension(file)?;
            if file.exists() {
                crate::model_store::ModelStore::validate_safetensors_binary_header(file)?;
            } else {
                return Err(InferenceError::Config(format!(
                    "Required SafeTensors weight file does not exist: {}",
                    file.display()
                )));
            }
        }

        // Load only the primary model safetensor files (excluding companion campplus.safetensors if listed)
        let mut main_files: Vec<std::path::PathBuf> = manifest
            .safetensor_files
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| !n.eq_ignore_ascii_case("campplus.safetensors"))
                    .unwrap_or(true)
            })
            .cloned()
            .collect();
        if main_files.is_empty() {
            main_files = manifest.safetensor_files.clone();
        }

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&main_files, DType::F32, &device)
                .map_err(|e| InferenceError::Config(format!("Failed to mmap SafeTensors: {}", e)))?
        };

        let backbone = MingQwenBackbone::load(&config, vb.pp("model.model"))
            .map_err(|e| InferenceError::Config(format!("Failed to load Qwen backbone: {}", e)))?;
        let stop_head = linear(config.hidden_size, 2, vb.pp("stop_head"))
            .map_err(|e| InferenceError::Config(format!("Failed to load stop_head: {}", e)))?;
        let spk_head = linear(192, config.hidden_size, vb.pp("spk_head"))
            .map_err(|e| InferenceError::Config(format!("Failed to load spk_head: {}", e)))?;
        let aggregator = MingAggregator::load(&config, vb.pp("linear_proj_audio"))
            .map_err(|e| InferenceError::Config(format!("Failed to load Aggregator: {}", e)))?;
        let dit = MingFlowMatchingDiT::load(&config, vb.pp("flowloss.cfm.model"))
            .map_err(|e| InferenceError::Config(format!("Failed to load FlowLoss DiT: {}", e)))?;
        let vae_encoder = MingAudioVaeEncoder::load(&config, vb.pp("audio.encoder")).ok();
        let vae = MingAudioVaeDecoder::load(&config, &device, vb.pp("audio.decoder"))
            .map_err(|e| InferenceError::Config(format!("Failed to load Audio VAE: {}", e)))?;

        // Load optional companion `campplus.safetensors` speaker embedding extractor if present
        let mut campplus_path = manifest.directory.join("campplus.safetensors");
        if !campplus_path.exists() && config.num_hidden_layers >= 24 {
            let env_fallback = crate::model_store::ModelStore::default_dir()
                .join("ming-3.0-tts-0.5b")
                .join("campplus.safetensors");
            let repo_fallback =
                std::path::PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b\campplus.safetensors");
            if env_fallback.exists() {
                campplus_path = env_fallback;
            } else if repo_fallback.exists() {
                campplus_path = repo_fallback;
            } else if let Ok(enclave_dir) = crate::enclave::get_enclave_dir() {
                let enclave_fallback =
                    crate::hardware::get_models_directory(&enclave_dir).join("campplus.safetensors");
                if enclave_fallback.exists() {
                    campplus_path = enclave_fallback;
                }
            }
        }
        let campplus = if campplus_path.exists() {
            crate::model_store::ModelStore::validate_safetensors_extension(&campplus_path)?;
            crate::model_store::ModelStore::validate_safetensors_binary_header(&campplus_path)?;
            let camp_vb = unsafe {
                VarBuilder::from_mmaped_safetensors(&[campplus_path], DType::F32, &device)
                    .map_err(|e| {
                        InferenceError::Config(format!("Failed to mmap campplus.safetensors: {}", e))
                    })?
            };
            Some(CamPlusPlusExtractor::load(camp_vb).map_err(|e| {
                InferenceError::Config(format!("Failed to load CAM++ speaker extractor: {}", e))
            })?)
        } else {
            None
        };

        let tok_path = manifest.directory.join("tokenizer.json");
        let tokenizer = if tok_path.exists() {
            Tokenizer::from_file(&tok_path).ok()
        } else {
            None
        };

        Ok(Self {
            config,
            manifest,
            device,
            execution_locked,
            backbone,
            stop_head,
            spk_head,
            aggregator,
            dit,
            vae_encoder,
            vae,
            campplus,
            tokenizer,
        })
    }

    pub fn has_speaker_extractor(&self) -> bool {
        self.campplus.is_some()
    }

    pub fn has_vae_encoder(&self) -> bool {
        self.vae_encoder.is_some()
    }

    pub fn unlock_execution(&mut self) {
        self.execution_locked = false;
    }

    pub fn is_locked(&self) -> bool {
        self.execution_locked
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            model_id: "ming-3.0-tts-0.5b".to_string(),
            display_name: "Ming 3.0 TTS 0.5B (44.1 kHz)".to_string(),
            supports_first_frame: false,
            supports_references: true,
            default_quant: "bf16".to_string(),
            available_quants: vec!["bf16".into(), "fp16".into()],
            default_resolution: "44.1kHz".to_string(),
        }
    }

    /// Builds the exact token sequence and speaker-pad/latent slot indices defined by `prompt_contract.py:build_input_ids`
    fn build_prompt_contract_ids(
        &self,
        req: &AudioGenerationRequest,
        model_text: &str,
        has_reference_audio: bool,
        prompt_text: Option<&str>,
        prompt_latent_steps: usize,
    ) -> Result<(Vec<u32>, Option<usize>, Option<usize>), InferenceError> {
        let Some(ref tok) = self.tokenizer else {
            let ids: Vec<u32> = model_text
                .chars()
                .map(|c| (c as u32) % (self.config.vocab_size as u32))
                .collect();
            return Ok((if ids.is_empty() { vec![0] } else { ids }, None, None));
        };

        let encode_str = |s: &str| -> Result<Vec<u32>, InferenceError> {
            let enc = tok
                .encode(s, false)
                .map_err(|e| InferenceError::Config(format!("Tokenizer encode error: {}", e)))?;
            Ok(enc.get_ids().to_vec())
        };

        // Determine assistant instruction caption (`tts_tasks.py`)
        let instruction = build_ming_instruction_caption(req, has_reference_audio);

        let mut input_ids = Vec::with_capacity(256);
        // DENSE_SYSTEM_PREFIX: "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        input_ids.push(TOKEN_IM_START);
        input_ids.extend(encode_str("system\nYou are a helpful assistant.")?);
        input_ids.push(TOKEN_IM_END);
        input_ids.extend(encode_str("\n")?);

        // DENSE_USER_PREFIX + DEFAULT_TTS_PROMPT
        input_ids.push(TOKEN_IM_START);
        input_ids.extend(encode_str(
            "user\nPlease generate speech based on the following description.\n",
        )?);

        // Speaker slot (`num_speakers = 1`)
        input_ids.extend(encode_str("  speaker_1:")?);
        input_ids.push(TOKEN_VISION_START);
        let speaker_pad_pos = input_ids.len();
        input_ids.push(TOKEN_VISION_PAD);
        input_ids.push(TOKEN_VISION_END);
        input_ids.extend(encode_str("\n")?);

        // TEXT_INPUT_PREFIX + prompt_text + text
        input_ids.extend(encode_str(" Text input:\n")?);
        if let Some(ref_txt) = prompt_text {
            let clean_ref = ref_txt.trim();
            if !clean_ref.is_empty() && prompt_latent_steps > 0 {
                input_ids.extend(encode_str(clean_ref)?);
                input_ids.extend(encode_str(" ")?);
            }
        }
        input_ids.extend(encode_str(model_text)?);

        // DENSE_USER_SUFFIX + DENSE_ASSISTANT_PREFIX
        input_ids.push(TOKEN_IM_END);
        input_ids.extend(encode_str("\n")?);
        input_ids.push(TOKEN_IM_START);
        input_ids.extend(encode_str("assistant\n")?);

        // instruction + DENSE_INSTRUCTION_EOS + AUDIO_START
        input_ids.extend(encode_str(&instruction)?);
        input_ids.push(TOKEN_IM_END);
        input_ids.push(TOKEN_AUDIO_START);

        let latent_position = if prompt_latent_steps > 0 && prompt_text.is_some() {
            let start = input_ids.len();
            for _ in 0..prompt_latent_steps {
                input_ids.push(TOKEN_AUDIO_PATCH);
            }
            Some(start)
        } else {
            None
        };

        Ok((input_ids, Some(speaker_pad_pos), latent_position))
    }
}

/// An utterance with paragraph termination metadata for cadenced speech synthesis
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpokenUtterance {
    pub text: String,
    pub is_paragraph_end: bool,
}

/// Extracts normalized lowercase alphanumeric word tokens from text, skipping inline `[Tag]` tokens.
fn normalized_content_words(text: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(text.len());
    let mut in_tag = false;
    for ch in text.chars() {
        if ch == '[' {
            in_tag = true;
            cleaned.push(' ');
        } else if ch == ']' {
            in_tag = false;
            cleaned.push(' ');
        } else if !in_tag {
            if ch.is_alphanumeric() || ch == '\'' {
                for lc in ch.to_lowercase() {
                    cleaned.push(lc);
                }
            } else {
                cleaned.push(' ');
            }
        }
    }
    cleaned
        .split_whitespace()
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Detects adjacent repeated phrases across a sentence boundary (e.g. `"very great."` followed by
/// `"[Breathing] VERY great."`). Separating such rhetorical repetitions into consecutive utterances
/// prevents Qwen2.5 autoregressive attention from collapsing and skipping the repeated phrase.
fn sentences_share_boundary_repeat(prev: &str, next: &str) -> bool {
    let prev_words = normalized_content_words(prev);
    let next_words = normalized_content_words(next);
    if prev_words.len() < 2 || next_words.len() < 2 {
        return false;
    }
    // Check 2-word exact boundary echo (e.g. `... very great` | `[Breathing] very great ...`)
    if prev_words[prev_words.len() - 2..] == next_words[..2] {
        return true;
    }
    // Check if the next sentence starts with a 2-word bigram that appeared in the last 4 words of prev
    let tail_start = prev_words.len().saturating_sub(4);
    let prev_tail = &prev_words[tail_start..];
    prev_tail.windows(2).any(|w| w == &next_words[..2])
}

/// Extracts a quiet natural room-tone snippet (`~40ms`) from synthesized audio chunks so multi-chunk
/// pauses maintain continuous ambient room tone instead of dropping to dead digital zero (`0.0`).
fn extract_room_tone_snippet(chunks: &[(Vec<f32>, bool)], sample_rate: u32) -> Vec<f32> {
    let win_len = ((sample_rate as usize * 40) / 1000).max(256);
    let step = (win_len / 2).max(128);
    let mut best_rms = f32::INFINITY;
    let mut best_slice: Option<&[f32]> = None;

    for (samples, _) in chunks {
        if samples.len() < win_len {
            continue;
        }
        // Skip the very first/last 60ms where Hann boundary fades taper to 0.0
        let margin = ((sample_rate as usize * 60) / 1000).min(samples.len() / 4);
        let search_end = samples.len().saturating_sub(margin + win_len);
        let mut pos = margin;
        while pos <= search_end {
            let slice = &samples[pos..pos + win_len];
            let rms = (slice.iter().map(|v| v * v).sum::<f32>() / win_len as f32).sqrt();
            // Quiet room tone window: above near-zero digital silence, below active speech (-42 dBFS)
            if rms > 1.5e-4 && rms < 0.008 && rms < best_rms {
                best_rms = rms;
                best_slice = Some(slice);
            }
            pos += step;
        }
    }

    if let Some(slice) = best_slice {
        slice.to_vec()
    } else {
        // Ultra-quiet natural floor fallback (-68 dBFS deterministic white micro-dither) so
        // there is never a harsh digital zero gate drop even on completely sterile studio voices.
        let mut out = Vec::with_capacity(win_len);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..win_len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            out.push(u * 0.0004);
        }
        out
    }
}

/// Stitches multi-utterance chunks with a seamless ping-pong room-tone bed crossfaded under each
/// chunk's boundary ramps, eliminating audible dead-zero noise-gate dropouts between sentences.
pub fn stitch_utterance_chunks(chunks: &[(Vec<f32>, bool)], sample_rate: u32) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    if chunks.len() == 1 {
        return chunks[0].0.clone();
    }

    let room_tone = extract_room_tone_snippet(chunks, sample_rate);
    let rt_len = room_tone.len().max(1);
    let fade_out_len = (sample_rate as usize * 50) / 1000;
    let fade_in_len = (sample_rate as usize * 25) / 1000;

    // Helper: ping-pong index into `room_tone` for click-free arbitrary-length ambient bed
    let rt_sample = |idx: usize| -> f32 {
        if rt_len <= 1 {
            return room_tone.first().copied().unwrap_or(0.0);
        }
        let period = (rt_len - 1) * 2;
        let p = idx % period;
        if p < rt_len {
            room_tone[p]
        } else {
            room_tone[period - p]
        }
    };

    let mut out = Vec::new();
    let mut rt_cursor = 0usize;

    for (idx, (samples, is_para_end)) in chunks.iter().enumerate() {
        let chunk_start = out.len();
        out.extend_from_slice(samples);

        // Blend room-tone underneath the incoming 25ms Hann fade-in of chunks after the first
        if idx > 0 {
            let blend_in = fade_in_len.min(samples.len() / 4);
            for i in 0..blend_in {
                let ramp = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32) / (blend_in as f32)).cos());
                out[chunk_start + i] += rt_sample(rt_cursor) * (1.0 - ramp);
                rt_cursor += 1;
            }
        }

        if idx + 1 < chunks.len() {
            // Blend room-tone underneath the outgoing 50ms Hann fade-out of the current chunk
            let blend_out = fade_out_len.min(samples.len() / 4);
            let out_len = out.len();
            for i in 0..blend_out {
                let ramp = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32) / (blend_out as f32)).cos());
                let pos = out_len - blend_out + i;
                out[pos] += rt_sample(rt_cursor) * ramp;
                rt_cursor += 1;
            }

            // Fill brief natural pause with continuous room tone (75ms sentence / 360ms paragraph)
            let pause_duration = if *is_para_end { 0.36 } else { 0.075 };
            let pause_samples = (sample_rate as f32 * pause_duration) as usize;
            out.reserve(pause_samples);
            for _ in 0..pause_samples {
                out.push(rt_sample(rt_cursor));
                rt_cursor += 1;
            }
        }
    }

    out
}

/// Intelligently partitions a long text or script into spoken utterances for continuous long-form synthesis.
/// Keeps consecutive sentences within the same paragraph together up to `MAX_UTTERANCE_WORDS` (30 words)
/// so short and medium clips generate in a single continuous pass with unbroken room tone and natural
/// sentence pacing, splitting only at paragraph breaks or sentence/clause boundaries when longer.
pub fn split_into_utterances(text: &str) -> Vec<SpokenUtterance> {
    const MAX_UTTERANCE_WORDS: usize = 30;
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }

    // Step 1: Extract paragraphs (separated by blank lines) and split each paragraph into sentences
    let mut sentences: Vec<(String, bool)> = Vec::new();
    let mut current = String::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            if !current.trim().is_empty() {
                sentences.push((current.trim().to_string(), true));
                current.clear();
            } else if let Some(last) = sentences.last_mut() {
                last.1 = true;
            }
            continue;
        }

        let chars: Vec<char> = line.chars().collect();
        let mut idx = 0;
        let mut in_tag = false;

        while idx < chars.len() {
            let ch = chars[idx];
            if ch == '[' {
                in_tag = true;
            } else if ch == ']' {
                in_tag = false;
            }

            current.push(ch);

            // Check if sentence boundary: terminal punctuation followed by space/quote/end-of-line
            if !in_tag && (ch == '.' || ch == '!' || ch == '?' || ch == ';') {
                let next_is_boundary = idx + 1 >= chars.len()
                    || chars[idx + 1].is_whitespace()
                    || chars[idx + 1] == '"'
                    || chars[idx + 1] == '\''
                    || chars[idx + 1] == ')'
                    || chars[idx + 1] == '”';
                if next_is_boundary {
                    let mut lookahead = idx + 1;
                    while lookahead < chars.len()
                        && (chars[lookahead] == '"'
                            || chars[lookahead] == '\''
                            || chars[lookahead] == '”'
                            || chars[lookahead] == ')')
                    {
                        current.push(chars[lookahead]);
                        idx = lookahead;
                        lookahead += 1;
                    }

                    if !current.trim().is_empty() {
                        sentences.push((current.trim().to_string(), false));
                        current.clear();
                    }
                }
            }
            idx += 1;
        }

        if !current.trim().is_empty() {
            current.push(' ');
        }
    }

    if !current.trim().is_empty() {
        sentences.push((current.trim().to_string(), true));
    } else if let Some(last) = sentences.last_mut() {
        last.1 = true;
    }

    // Step 2: Pack consecutive sentences within the same paragraph up to MAX_UTTERANCE_WORDS
    // so short/medium clips synthesize in one continuous pass without artificial splice gaps.
    let mut raw_utterances: Vec<(String, bool)> = Vec::new();
    let mut buf = String::new();
    let mut buf_words = 0usize;

    for (sent, is_para_end) in sentences {
        let sent_words = sent.split_whitespace().count();
        if buf_words > 0
            && (buf_words + sent_words > MAX_UTTERANCE_WORDS
                || sentences_share_boundary_repeat(&buf, &sent))
        {
            raw_utterances.push((buf.trim().to_string(), false));
            buf.clear();
            buf_words = 0;
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(&sent);
        buf_words += sent_words;

        if is_para_end {
            raw_utterances.push((buf.trim().to_string(), true));
            buf.clear();
            buf_words = 0;
        }
    }
    if !buf.trim().is_empty() {
        raw_utterances.push((buf.trim().to_string(), true));
    }

    // Step 3: If any single sentence is excessively long (> 35 words), split on clause boundaries
    // to strictly prevent decoding steps exceeding model limits.
    let mut final_utterances = Vec::with_capacity(raw_utterances.len());
    for (u, is_para_end) in raw_utterances {
        let words: Vec<&str> = u.split_whitespace().collect();
        if words.len() > 35 {
            let mut sub = Vec::new();
            let mut cur_sub = String::new();
            for word in &words {
                cur_sub.push_str(word);
                cur_sub.push(' ');
                let is_clause_boundary = word.ends_with(',')
                    || word.ends_with(':')
                    || word.ends_with("--")
                    || word.ends_with('—');
                if is_clause_boundary && cur_sub.split_whitespace().count() >= 10 {
                    sub.push(cur_sub.trim().to_string());
                    cur_sub.clear();
                }
            }
            if !cur_sub.trim().is_empty() {
                sub.push(cur_sub.trim().to_string());
            }
            if sub.len() > 1 {
                let sub_count = sub.len();
                for (s_idx, s_text) in sub.into_iter().enumerate() {
                    let end_of_para = (s_idx == sub_count - 1) && is_para_end;
                    final_utterances.push(SpokenUtterance {
                        text: s_text,
                        is_paragraph_end: end_of_para,
                    });
                }
            } else {
                final_utterances.push(SpokenUtterance {
                    text: u,
                    is_paragraph_end: is_para_end,
                });
            }
        } else {
            final_utterances.push(SpokenUtterance {
                text: u,
                is_paragraph_end: is_para_end,
            });
        }
    }

    if final_utterances.is_empty() && !text.is_empty() {
        final_utterances.push(SpokenUtterance {
            text: text.to_string(),
            is_paragraph_end: true,
        });
    }

    final_utterances
}

impl Ming3TtsPipeline {

    /// Primary audio generation method producing a standardized 44.1 kHz WAV file
    pub fn generate_to_file(
        &self,
        req: &AudioGenerationRequest,
        output_dir: &Path,
    ) -> Result<AudioGenerationResult, InferenceError> {
        if self.execution_locked {
            return Err(InferenceError::ExecutionLocked);
        }

        if req.prompt.trim().is_empty() {
            return Err(InferenceError::Config("TTS prompt cannot be empty".into()));
        }

        if !output_dir.exists() {
            std::fs::create_dir_all(output_dir)?;
        }

        // Validate and resolve reference audio if provided (strictly prevent directory traversal / out-of-enclave access)
        let mut resolved_ref_audio: Option<std::path::PathBuf> = None;
        if let Some(ref ref_path_str) = req.reference_audio {
            let safe_ref = crate::inference::resolve_authorized_media_path(ref_path_str, output_dir)
                .map_err(|_| {
                    InferenceError::Config("Disallowed or outside-enclave reference_audio path".into())
                })?;
            let file_name = safe_ref.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !safe_ref.is_file() || !crate::enclave::is_allowed_media_file(file_name) {
                return Err(InferenceError::Config(
                    "Reference audio must be an existing enclave media file (.wav, .mp3, .ogg, .flac)".into(),
                ));
            }
            resolved_ref_audio = Some(safe_ref);
        }

        let flow_steps = self.config.default_steps;

        // Extract reference voice speaker embedding (`[1, 1, hidden_size]`) and acoustic prompt latents
        let mut ref_spk_embed_proj: Option<Tensor> = None;
        let mut ref_prompt_latents: Option<Tensor> = None;
        let mut ref_projected_latents: Option<Vec<Tensor>> = None;

        if let Some(ref ref_wav_path) = resolved_ref_audio {
            let (wav_mono, wav_sr) = read_wav_mono(ref_wav_path)?;
            if let Some(ref campplus) = self.campplus {
                let wav_16k = resample_linear(&wav_mono, wav_sr, 16000);
                let spk_emb_192 = campplus.extract_from_wav_16k(&wav_16k, &self.device)?; // [1, 192]
                let projected = self.spk_head.forward(&spk_emb_192.unsqueeze(1)?)?; // [1, 1, hidden_size]
                ref_spk_embed_proj = Some(projected);
            }
            if let Some(ref vae_enc) = self.vae_encoder {
                let wav_44k = resample_linear(&wav_mono, wav_sr, self.config.sample_rate);
                let prompt_lat = vae_enc.encode_latent(&wav_44k, &self.device)?; // [1, N_patches, 64]
                let n_patches = prompt_lat.dim(1)?;
                if n_patches > 0 && req.reference_text.is_some() {
                    let mut proj_vec = Vec::with_capacity(n_patches);
                    for p in 0..n_patches {
                        let patch = prompt_lat.narrow(1, p, 1)?;
                        let proj = self.aggregator.forward(&patch)?; // [1, 1, hidden_size]
                        proj_vec.push(proj);
                    }
                    ref_projected_latents = Some(proj_vec);
                }
                ref_prompt_latents = Some(prompt_lat);
            }
        }

        let utterances = split_into_utterances(&req.prompt);
        let total_chunks = utterances.len().max(1);
        let mut rng = DeterministicRng::new(req.seed.unwrap_or(1895));
        let mut rendered_chunks: Vec<(Vec<f32>, bool)> = Vec::with_capacity(total_chunks);

        for (idx, utterance) in utterances.iter().enumerate() {
            let chunk_num = (idx + 1) as u32;
            let preview: String = utterance.text.chars().take(35).collect();
            if let Some(ref cb) = req.progress_callback {
                let pct = (((idx as f32) / (total_chunks as f32)) * 90.0) as u8;
                cb(ProgressUpdate {
                    progress: pct.clamp(5, 95),
                    step: Some(chunk_num),
                    total_steps: Some(total_chunks as u32),
                    chunk: Some(chunk_num),
                    total_chunks: Some(total_chunks as u32),
                    stage: Some(format!(
                        "Synthesizing utterance {}/{}: \"{}...\"",
                        chunk_num,
                        total_chunks,
                        preview
                    )),
                });
            }

            let utterance_samples = self.synthesize_single_utterance(
                &utterance.text,
                req,
                resolved_ref_audio.is_some(),
                ref_spk_embed_proj.as_ref(),
                ref_prompt_latents.as_ref(),
                ref_projected_latents.as_deref(),
                &mut rng,
                flow_steps,
            )?;

            rendered_chunks.push((utterance_samples, utterance.is_paragraph_end));
        }

        let all_pcm_samples = stitch_utterance_chunks(&rendered_chunks, self.config.sample_rate);

        let filename = format!("ming_tts_{}.wav", uuid::Uuid::new_v4());
        let output_path = output_dir.join(&filename);
        write_wav_file(&output_path, &all_pcm_samples, self.config.sample_rate, 1)
            .map_err(InferenceError::Io)?;

        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 100,
                step: Some(total_chunks as u32),
                total_steps: Some(total_chunks as u32),
                chunk: Some(total_chunks as u32),
                total_chunks: Some(total_chunks as u32),
                stage: Some("Complete".into()),
            });
        }

        let mut actual_duration = all_pcm_samples.len() as f64 / self.config.sample_rate as f64;

        // Method 1: Pitch-preserving digital time stretch via FFmpeg atempo if custom speed requested
        if let Some(speed) = req.speed {
            if let Some(filter_str) = build_atempo_filter_string(speed) {
                let tempo_filename = format!("ming_tts_tempo_{}.wav", uuid::Uuid::new_v4());
                let tempo_path = output_dir.join(&tempo_filename);
                let ffmpeg_bin = if std::path::Path::new(r"C:\bin\ffmpeg.exe").exists() {
                    r"C:\bin\ffmpeg.exe"
                } else {
                    "ffmpeg"
                };

                let tempo_cmd = std::process::Command::new(ffmpeg_bin)
                    .args([
                        "-nostdin",
                        "-y",
                        "-i",
                        output_path.to_str().unwrap_or(""),
                        "-filter:a",
                        &filter_str,
                        "-c:a",
                        "pcm_s16le",
                        tempo_path.to_str().unwrap_or(""),
                    ])
                    .output();

                match tempo_cmd {
                    Ok(out) if out.status.success() && tempo_path.exists() => {
                        let new_duration = if let Ok((samples, sr)) = read_wav_mono(&tempo_path) {
                            samples.len() as f64 / sr as f64
                        } else {
                            actual_duration / (speed as f64)
                        };
                        // Safely overwrite output_path; preserves original un-stretched audio if copy fails
                        if std::fs::copy(&tempo_path, &output_path).is_ok() {
                            let _ = std::fs::remove_file(&tempo_path);
                            actual_duration = new_duration;
                            println!(
                                "[Ming3TTS] Applied Method 1 pitch-preserving time-stretch (speed: {:.2}x, duration: {:.2}s)",
                                speed, actual_duration
                            );
                        } else {
                            let _ = std::fs::remove_file(&tempo_path);
                            eprintln!("[Ming3TTS] Failed to copy time-stretched audio over original output; preserving un-stretched audio");
                        }
                    }
                    Ok(out) => {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        eprintln!(
                            "[Ming3TTS] Time-stretch atempo failed (code {:?}): {}",
                            out.status.code(),
                            stderr
                        );
                        let _ = std::fs::remove_file(&tempo_path);
                    }
                    Err(e) => {
                        eprintln!("[Ming3TTS] Failed to execute FFmpeg for atempo time-stretch: {}", e);
                    }
                }
            }
        }

        Ok(AudioGenerationResult {
            model_id: "ming-3.0-tts-0.5b".to_string(),
            asset_filename: filename,
            duration_seconds: actual_duration,
            sample_rate: self.config.sample_rate,
            format: "audio/wav".to_string(),
        })
    }

    /// Internal synthesis of a single utterance into float PCM samples (at self.config.sample_rate, 44.1 kHz mono)
    fn synthesize_single_utterance(
        &self,
        utterance_text: &str,
        req: &AudioGenerationRequest,
        has_ref_audio: bool,
        ref_spk_embed_proj: Option<&Tensor>,
        ref_prompt_latents: Option<&Tensor>,
        ref_projected_latents: Option<&[Tensor]>,
        rng: &mut DeterministicRng,
        flow_steps: usize,
    ) -> Result<Vec<f32>, InferenceError> {
        let (_clean_text, _tags) = ParalinguisticProcessor::parse_controls(utterance_text);
        let model_text = ParalinguisticProcessor::normalize_for_model(utterance_text);
        let prompt_latent_steps = ref_projected_latents.map(|v| v.len()).unwrap_or(0);
        let prompt_text = req.reference_text.as_deref();
        let (token_ids, speaker_pad_pos, latent_pos) = self.build_prompt_contract_ids(
            req,
            &model_text,
            has_ref_audio,
            prompt_text,
            prompt_latent_steps,
        )?;

        let prompt_len = token_ids.len().max(1);
        let ids_tensor = Tensor::from_vec(token_ids, (1, prompt_len), &self.device)?;
        let mut inputs_embeds = self.backbone.embed_tokens(&ids_tensor)?;

        if let Some(spk_pos) = speaker_pad_pos {
            if spk_pos < prompt_len {
                let mut parts = Vec::with_capacity(3);
                if spk_pos > 0 {
                    parts.push(inputs_embeds.narrow(1, 0, spk_pos)?);
                }
                let spk_slot = match ref_spk_embed_proj {
                    Some(emb) => emb.clone(),
                    None => Tensor::zeros(
                        (1, 1, self.config.hidden_size),
                        DType::F32,
                        &self.device,
                    )?,
                };
                parts.push(spk_slot);
                if spk_pos + 1 < prompt_len {
                    parts.push(inputs_embeds.narrow(1, spk_pos + 1, prompt_len - spk_pos - 1)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                inputs_embeds = Tensor::cat(&refs, 1)?;
            }
        }

        if let (Some(lat_pos), Some(proj_list)) = (latent_pos, ref_projected_latents) {
            let total_len = inputs_embeds.dim(1)?;
            let proj_count = proj_list.len();
            if lat_pos + proj_count <= total_len {
                let mut parts = Vec::with_capacity(proj_count + 2);
                if lat_pos > 0 {
                    parts.push(inputs_embeds.narrow(1, 0, lat_pos)?);
                }
                for patch_proj in proj_list {
                    parts.push(patch_proj.clone());
                }
                let rem_start = lat_pos + proj_count;
                if rem_start < total_len {
                    parts.push(inputs_embeds.narrow(1, rem_start, total_len - rem_start)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                inputs_embeds = Tensor::cat(&refs, 1)?;
            }
        }

        let is_real_model = self.tokenizer.is_some() && self.config.num_hidden_layers >= 24;
        let max_decode_steps = if is_real_model {
            let word_count = model_text.split_whitespace().count().max(4);
            (word_count * 8 + 40).clamp(35, 240)
        } else {
            6
        };
        let min_decode_steps = if is_real_model {
            let word_count = model_text.split_whitespace().count().max(2);
            (word_count * 2).clamp(12, 40)
        } else {
            4
        };

        let mut kv_cache: Vec<Option<(Tensor, Tensor)>> = vec![None; self.config.num_hidden_layers];
        let mut latent_history = match ref_prompt_latents {
            Some(prompt_lat) => {
                let n_patches = prompt_lat.dim(1)?;
                if n_patches > 0 {
                    prompt_lat.narrow(1, n_patches - 1, 1)?
                } else {
                    Tensor::zeros((1, 1, self.config.acoustic_latent_dim), DType::F32, &self.device)?
                }
            }
            None => Tensor::zeros(
                (1, 1, self.config.acoustic_latent_dim),
                DType::F32,
                &self.device,
            )?,
        };
        let mut sampled_latents: Vec<Tensor> = Vec::with_capacity(max_decode_steps);
        let mut pos_offset = 0usize;

        for step in 0..max_decode_steps {
            let cur_len = inputs_embeds.dim(1)?;
            let hidden_states = self
                .backbone
                .forward_embeds(&inputs_embeds, pos_offset, Some(&mut kv_cache))?;
            pos_offset += cur_len;
            let z_diff = hidden_states.narrow(1, cur_len - 1, 1)?;

            let sampled_patch = self.dit.sample_patch(
                &z_diff,
                &latent_history,
                2.0,
                flow_steps,
                rng,
                &self.device,
            )?;
            sampled_latents.push(sampled_patch.clone());

            let stop_logits = self.stop_head.forward(&z_diff)?;
            let stop_probs = candle_nn::ops::softmax(&stop_logits, candle_core::D::Minus1)?;
            let stop_vec = stop_probs
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?;
            let stop_prob = stop_vec.get(1).copied().unwrap_or(0.0);
            if stop_prob > 0.5 && step >= min_decode_steps {
                break;
            }

            inputs_embeds = self.aggregator.forward(&sampled_patch)?;
            latent_history = sampled_patch;
        }

        let latent_refs: Vec<&Tensor> = sampled_latents.iter().collect();
        let all_latents = Tensor::cat(&latent_refs, 1)?;
        let raw_samples = self.vae.decode(&all_latents)?;
        let pcm_samples = if is_real_model {
            trim_trailing_silence(&raw_samples, self.config.sample_rate)
        } else {
            raw_samples
        };

        Ok(pcm_samples)
    }
}

impl ModelEngine for Ming3TtsPipeline {
    fn model_id(&self) -> &str {
        "ming-3.0-tts-0.5b"
    }

    fn modality(&self) -> Modality {
        Modality::Audio
    }

    fn is_locked(&self) -> bool {
        self.is_locked()
    }

    fn execute(&self, input: &InferenceInput) -> Result<InferenceOutput, InferenceError> {
        match input {
            InferenceInput::Audio(req) => {
                let enclave_root =
                    crate::enclave::get_enclave_dir().unwrap_or_else(|_| std::env::temp_dir());
                let temp_dir = enclave_root.join(format!("ming_tts_exec_{}", uuid::Uuid::new_v4()));
                let res = self.generate_to_file(req, &temp_dir)?;
                Ok(InferenceOutput::Audio(res))
            }
            _ => Err(InferenceError::InputMismatch {
                expected: Modality::Audio,
                model_id: self.model_id().to_string(),
            }),
        }
    }
}

/// Builds an FFmpeg atempo filter string for Method 1 pitch-preserving time stretching.
/// Each atempo filter in FFmpeg strictly accepts factors in [0.5, 2.0].
/// Speeds in [0.25, 0.5) are split into two stages: `atempo=0.5,atempo={speed/0.5}`.
/// Normalizes a speech speed control (`speech_speed` string or `BASIC_ATTRIBUTE_VALUES`)
/// to the exact `Ming-3.0-tts-0.5B` `"语速"` token (`"慢速"`, `"中速"`, `"快速"`).
pub fn normalize_ming_speed(raw: Option<&str>) -> Option<&'static str> {
    let val = raw?.trim().to_ascii_lowercase();
    if val.is_empty() {
        return None;
    }
    match val.as_str() {
        "slow" | "very_slow" | "slower" | "慢" | "慢速" | "较慢" => Some("慢速"),
        "medium" | "normal" | "default" | "中" | "中速" => Some("中速"),
        "fast" | "very_fast" | "faster" | "快" | "快速" | "较快" => Some("快速"),
        _ => None,
    }
}

/// Normalizes a pitch control (`speech_pitch` string or numeric `pitch`)
/// to the exact `Ming-3.0-tts-0.5B` `"基频"` token (`"低"`, `"中"`, `"高"`).
pub fn normalize_ming_pitch(raw: Option<&str>, numeric: Option<f32>) -> Option<&'static str> {
    if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
        return match s.to_ascii_lowercase().as_str() {
            "low" | "deep" | "低" => Some("低"),
            "medium" | "normal" | "mid" | "中" => Some("中"),
            "high" | "高" => Some("高"),
            _ => None,
        };
    }
    let p = numeric?;
    if !p.is_finite() {
        return None;
    }
    if p < 0.92 {
        Some("低")
    } else if p > 1.08 {
        Some("高")
    } else {
        Some("中")
    }
}

/// Normalizes a volume control to the exact `Ming-3.0-tts-0.5B` `"音量"` token (`"低"`, `"中"`, `"高"`).
pub fn normalize_ming_volume(raw: Option<&str>) -> Option<&'static str> {
    let val = raw?.trim().to_ascii_lowercase();
    if val.is_empty() {
        return None;
    }
    match val.as_str() {
        "low" | "quiet" | "soft" | "低" => Some("低"),
        "medium" | "normal" | "mid" | "中" => Some("中"),
        "high" | "loud" | "高" => Some("高"),
        _ => None,
    }
}

/// Normalizes common English emotion names to `Ming-3.0-tts-0.5B` labels while preserving custom strings.
pub fn normalize_ming_emotion(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mapped = match trimmed.to_ascii_lowercase().as_str() {
        "happy" | "joy" | "joyful" | "cheerful" | "excited" => "开心",
        "sad" | "sorrow" | "melancholy" => "悲伤",
        "angry" | "anger" | "furious" => "生气",
        "surprised" | "surprise" | "shocked" => "惊讶",
        "fear" | "fearful" | "scared" | "afraid" => "害怕",
        "disgust" | "disgusted" => "厌恶",
        "neutral" | "calm" | "flat" => "平静",
        _ => trimmed,
    };
    Some(mapped.to_string())
}

fn json_opt_str(val: Option<&str>) -> String {
    match val {
        Some(s) if !s.trim().is_empty() => {
            serde_json::to_string(s.trim()).unwrap_or_else(|_| "null".to_string())
        }
        _ => "null".to_string(),
    }
}

/// Builds the exact `Ming-3.0-tts-0.5B` assistant instruction caption (`prompt_contract.py` / `tts_tasks.py`)
/// with pinned key ordering and JSON-safe escaping. Supports structured prosody controls (`"语速"`,
/// `"基频"`, `"音量"`, `"情感"`, `"风格"`) both with zero-shot reference audio (`"IP": null`) and with
/// built-in IP voices (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`, `US_Stella`).
pub fn build_ming_instruction_caption(
    req: &AudioGenerationRequest,
    has_reference_audio: bool,
) -> String {
    let built_in_ips = ["US_Emma", "US_James", "UK_George", "UK_Charlotte", "US_Stella"];

    let speed_tag = normalize_ming_speed(req.speech_speed.as_deref());
    let pitch_tag = normalize_ming_pitch(req.speech_pitch.as_deref(), req.pitch);
    let volume_tag = normalize_ming_volume(req.volume.as_deref());
    let emotion_tag = normalize_ming_emotion(req.emotion.as_deref());
    let explicit_style = req
        .style
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let desc_trimmed = req
        .voice_description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Raw pre-formatted Ming JSON override if caller explicitly supplies a valid `{"audio_sequence": ...}` JSON string
    if let Some(desc) = desc_trimmed {
        if desc.starts_with('{') && desc.contains("\"audio_sequence\"") {
            if serde_json::from_str::<serde_json::Value>(desc).is_ok() {
                return desc.to_string();
            }
        }
    }

    let has_structured_prosody = speed_tag.is_some()
        || pitch_tag.is_some()
        || volume_tag.is_some()
        || emotion_tag.is_some()
        || explicit_style.is_some();

    let matched_ip: Option<&str> = if has_reference_audio {
        None
    } else if let Some(ref vid) = req.voice_id {
        built_in_ips
            .iter()
            .copied()
            .find(|&ip| ip.eq_ignore_ascii_case(vid.trim()))
    } else {
        None
    };

    // Director Mode (free-form natural-language voice design) when no reference audio,
    // no built-in IP voice, and no structured prosody fields are requested.
    if !has_reference_audio && matched_ip.is_none() && !has_structured_prosody {
        if let Some(desc) = desc_trimmed {
            return desc.to_string();
        }
    }

    // When reference audio or structured prosody is active, fold any free-form `voice_description`
    // into `"风格"` if no explicit `style` was provided, while keeping `"IP": null` for cloning.
    let style_val = explicit_style.or(desc_trimmed);
    let ip_val = if has_reference_audio {
        None
    } else {
        Some(matched_ip.unwrap_or("US_James"))
    };

    format!(
        "{{\"audio_sequence\": [{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": {}, \"语速\": {}, \"基频\": {}, \"音量\": {}, \"情感\": {}, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"IP\": {}}}]}}",
        json_opt_str(style_val),
        json_opt_str(speed_tag),
        json_opt_str(pitch_tag),
        json_opt_str(volume_tag),
        json_opt_str(emotion_tag.as_deref()),
        json_opt_str(ip_val),
    )
}

/// Speeds in (2.0, 4.0] are split into two stages: `atempo=2.0,atempo={speed/2.0}`.
/// Speeds outside [0.25, 4.0] or non-finite values return None.
pub fn build_atempo_filter_string(speed: f32) -> Option<String> {
    if !speed.is_finite() || (speed - 1.0).abs() <= 0.01 || speed < 0.25 || speed > 4.0 {
        return None;
    }
    if (0.5..=2.0).contains(&speed) {
        Some(format!("atempo={:.3}", speed))
    } else if speed < 0.5 {
        Some(format!("atempo=0.5,atempo={:.3}", speed / 0.5))
    } else {
        Some(format!("atempo=2.0,atempo={:.3}", speed / 2.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_ming_tts_config_validation() {
        let valid_cfg = Ming3TtsConfig::default();
        assert!(valid_cfg.validate().is_ok());

        let mut invalid_cfg = valid_cfg.clone();
        invalid_cfg.num_attention_heads = 0;
        assert!(invalid_cfg.validate().is_err());

        let mut invalid_gqa = valid_cfg.clone();
        invalid_gqa.num_attention_heads = 14;
        invalid_gqa.num_key_value_heads = 3;
        assert!(invalid_gqa.validate().is_err());

        let mut invalid_sr = valid_cfg.clone();
        invalid_sr.sample_rate = 16000;
        assert!(invalid_sr.validate().is_err());
    }

    #[test]
    fn test_ming_tts_paralinguistic_parser() {
        let input = "Hello! [laughter] That was so funny [sigh] let's continue.";
        let (clean, tags) = ParalinguisticProcessor::parse_controls(input);
        assert!(!clean.contains("[laughter]"));
        assert!(!clean.contains("[sigh]"));
        assert_eq!(tags.len(), 2);
        assert_eq!(tags[0].1, "[laughter]");
        assert_eq!(tags[1].1, "[sigh]");

        // Verify out-of-order tags: [sigh] appears before [laughter]
        let input2 = "[sigh][laughter]";
        let (clean2, tags2) = ParalinguisticProcessor::parse_controls(input2);
        assert_eq!(tags2.len(), 2);
        assert_eq!(tags2[0].0, 0);
        assert_eq!(tags2[0].1, "[sigh]");
        assert_eq!(tags2[1].0, 1);
        assert_eq!(tags2[1].1, "[laughter]");
        assert_eq!(clean2, "  ");

        // Verify [laugh] alias and canonical normalization for Ming-3.0-tts tokenizer
        let input3 =
            "hello world! The weather is mighty cloudy today! [laugh] But hey, at least there's no rain!";
        let (clean3, tags3) = ParalinguisticProcessor::parse_controls(input3);
        assert!(!clean3.contains("[laugh]"));
        assert_eq!(tags3.len(), 1);
        assert_eq!(tags3[0].1, "[laugh]");
        let model_norm = ParalinguisticProcessor::normalize_for_model(input3);
        assert!(model_norm.contains("[Laughter]"));
    }

    #[test]
    fn test_ming_tts_rejects_non_safetensors_and_onnx() {
        let manifest = ModelManifest {
            model_id: "ming-3.0-tts-0.5b".into(),
            directory: PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
            safetensor_files: vec![PathBuf::from(
                r"C:\repos\rti\models\ming-3.0-tts-0.5b\campplus.onnx",
            )],
            total_bytes: 100,
            available_quants: vec![],
            active_quant: None,
            is_valid: true,
        };

        let result = Ming3TtsPipeline::new_with_lock(
            Ming3TtsConfig::default(),
            manifest,
            Device::Cpu,
            true,
        );

        assert!(
            result.is_err(),
            "Must reject .onnx files under RTI SafeTensors policy"
        );
    }

    #[test]
    fn test_ming_tts_fails_closed_when_weights_missing() {
        let manifest = ModelManifest {
            model_id: "ming-3.0-tts-0.5b".into(),
            directory: PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
            safetensor_files: vec![PathBuf::from(
                r"C:\repos\rti\models\ming-3.0-tts-0.5b\nonexistent.safetensors",
            )],
            total_bytes: 100,
            available_quants: vec![],
            active_quant: None,
            is_valid: true,
        };

        let result = Ming3TtsPipeline::new_with_lock(
            Ming3TtsConfig::default(),
            manifest,
            Device::Cpu,
            true,
        );

        assert!(
            result.is_err(),
            "Must fail closed when required weights file is absent"
        );
    }

    #[test]
    fn test_wav_file_header_format() {
        let temp_wav = std::env::temp_dir().join(format!("test_wav_{}.wav", uuid::Uuid::new_v4()));
        let dummy_samples = vec![0.0f32, 0.5f32, -0.5f32, 0.0f32];
        write_wav_file(&temp_wav, &dummy_samples, 44100, 1).unwrap();

        assert!(temp_wav.exists());
        let bytes = std::fs::read(&temp_wav).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");

        let sr = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        assert_eq!(sr, 44100);

        let _ = std::fs::remove_file(&temp_wav);
    }

    #[test]
    fn test_ming_tts_catalog_and_campplus_hf_url() {
        let temp_enclave =
            std::env::temp_dir().join(format!("ming_cat_test_{}", uuid::Uuid::new_v4()));
        let specs = crate::hardware::SystemSpecs {
            gpu_name: "Test GPU".into(),
            gpu_vram_gb: 16.0,
            gpu_vram_formatted: "16.0 GB".into(),
            ram_total_gb: 32.0,
            ram_formatted: "32.0 GB".into(),
            disk_total_gb: 500.0,
            disk_free_gb: 100.0,
            disk_formatted: "100.0 GB / 500.0 GB".into(),
            cpu_name: "Test CPU".into(),
            cpu_cores: 8,
        };
        let plan =
            crate::hardware::get_auto_download_plan("ming-3.0-tts-0.5b", &specs, &temp_enclave)
                .expect("Ming 3.0 TTS auto download plan");
        assert_eq!(plan.family, "ming-3.0-tts-0.5b");
        assert_eq!(
            plan.fast_prototyping_quant.download_url,
            "https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B/resolve/main/model.safetensors"
        );
        assert_eq!(plan.companion_files.len(), 1);
        assert_eq!(plan.companion_files[0].filename, "campplus.safetensors");
        assert_eq!(
            plan.companion_files[0].huggingface_repo,
            "spaces/neilrao42/rti-models"
        );
        assert_eq!(
            plan.companion_files[0].download_url,
            CAMPPLUS_SAFETENSORS_HF_URL
        );
        let _ = std::fs::remove_dir_all(&temp_enclave);
    }

    #[test]
    fn test_ming_tts_split_into_utterances() {
        // Short multi-sentence single paragraph packs into 1 continuous utterance (no artificial splice gaps)
        let single = "Hello world! This is a simple sentence. Another short sentence.";
        let res_single = split_into_utterances(single);
        assert_eq!(res_single.len(), 1);
        assert_eq!(res_single[0].text, single);
        assert!(res_single[0].is_paragraph_end);

        // Long single paragraph (> 30 words) splits cleanly at sentence boundaries
        let long_para = "First sentence has several words in it here. Second sentence follows right behind with more words. Third sentence continues the monologue cleanly with extra phrasing. Fourth sentence pushes past the thirty word continuous packing budget easily.";
        let res_multi = split_into_utterances(long_para);
        assert!(res_multi.len() >= 2, "Long monologue should split cleanly at sentence boundaries");
        assert!(res_multi.last().unwrap().is_paragraph_end);

        // Explicit blank-line paragraphs always split and preserve paragraph-end metadata
        let paragraphs = "Paragraph one starts here. It has two sentences.\n\nParagraph two follows here. It also concludes.";
        let res_paras = split_into_utterances(paragraphs);
        assert_eq!(res_paras.len(), 2);
        assert!(res_paras[0].is_paragraph_end, "Paragraph 1 must be marked is_paragraph_end");
        assert!(res_paras[1].is_paragraph_end, "Paragraph 2 must be marked is_paragraph_end");

        // Inline paralinguistic tags stay intact inside continuous utterances
        let with_tags = "Hello there! [laugh] The weather is cloudy today! [sigh] But hey, at least there's no rain.";
        let res_tags = split_into_utterances(with_tags);
        assert_eq!(res_tags.len(), 1);
        assert!(res_tags[0].text.contains("[laugh]"));
        assert!(res_tags[0].text.contains("[sigh]"));

        // Rhetorical back-to-back repetition across sentence boundary splits cleanly so Qwen attention never skips it
        let repeat_clip = "Hello Ankit, I think you're going to be very great. [Breathing] VERY great. The likes of which anyone has ever seen. You and Neil will make a wonderful company.";
        let res_repeat = split_into_utterances(repeat_clip);
        assert_eq!(res_repeat.len(), 2);
        assert_eq!(res_repeat[0].text, "Hello Ankit, I think you're going to be very great.");
        assert!(res_repeat[1].text.starts_with("[Breathing] VERY great."));

        let empty = "   \n\t  ";
        let res_empty = split_into_utterances(empty);
        assert!(res_empty.is_empty());
    }

    #[test]
    fn test_stitch_utterance_chunks_preserves_room_tone() {
        let sr = 44100u32;
        let len = (sr as usize) / 2; // 0.5s
        // Build two synthetic chunks with gentle 0.002 room-tone noise floor + boundary fades
        let make_chunk = || {
            let mut v = vec![0.0f32; len];
            for (i, s) in v.iter_mut().enumerate() {
                *s = 0.002 * ((i as f32 * 0.17).sin());
            }
            // Add active tone in the middle so room-tone extractor picks the quiet margins
            for i in (len / 4)..(3 * len / 4) {
                v[i] += 0.25 * ((i as f32 * 0.05).sin());
            }
            v
        };
        let c1 = make_chunk();
        let c2 = make_chunk();
        let stitched = stitch_utterance_chunks(&[(c1, false), (c2, true)], sr);
        assert!(stitched.len() > len * 2);
        // Verify the inter-chunk gap has continuous non-zero room tone (no dead 0.0 silence run)
        let gap_slice = &stitched[len..len + ((sr as usize * 75) / 1000)];
        let gap_rms = (gap_slice.iter().map(|x| x * x).sum::<f32>() / gap_slice.len() as f32).sqrt();
        assert!(gap_rms > 1e-4 && gap_rms < 0.01, "Expected subtle natural room tone, got rms={}", gap_rms);
    }

    #[test]
    fn test_clean_utterance_boundaries() {
        let sr = 44100u32;
        // 200ms of leading noise (0.005), 1s of active speech (0.2), 200ms of trailing noise (0.005)
        let mut samples = vec![0.005f32; (sr as usize * 2) / 10];
        samples.extend(vec![0.2f32; sr as usize]);
        samples.extend(vec![0.005f32; (sr as usize * 2) / 10]);

        let cleaned = clean_utterance_boundaries(&samples, sr);
        assert!(cleaned.len() < samples.len(), "Must trim leading and trailing noise");
        // Verify edge Hann fade-in and fade-out to 0.0
        assert_eq!(cleaned[0], 0.0f32);
        assert_eq!(cleaned[cleaned.len() - 1], 0.0f32);
    }

    #[test]
    fn test_atempo_filter_string_bounds() {
        // Normal 1.0x returns None (no stretching needed)
        assert_eq!(build_atempo_filter_string(1.0), None);
        assert_eq!(build_atempo_filter_string(1.005), None);

        // Standard single-filter range [0.5, 2.0]
        assert_eq!(build_atempo_filter_string(0.8).unwrap(), "atempo=0.800");
        assert_eq!(build_atempo_filter_string(0.9).unwrap(), "atempo=0.900");
        assert_eq!(build_atempo_filter_string(1.15).unwrap(), "atempo=1.150");
        assert_eq!(build_atempo_filter_string(1.25).unwrap(), "atempo=1.250");
        assert_eq!(build_atempo_filter_string(1.5).unwrap(), "atempo=1.500");
        assert_eq!(build_atempo_filter_string(2.0).unwrap(), "atempo=2.000");

        // Two-stage chained filter for low speed in [0.25, 0.5)
        let s03 = build_atempo_filter_string(0.3).unwrap();
        assert_eq!(s03, "atempo=0.5,atempo=0.600");

        // Two-stage chained filter for high speed in (2.0, 4.0]
        let s30 = build_atempo_filter_string(3.0).unwrap();
        assert_eq!(s30, "atempo=2.0,atempo=1.500");

        // Out of bounds / invalid
        assert_eq!(build_atempo_filter_string(0.1), None);
        assert_eq!(build_atempo_filter_string(0.24), None);
        assert_eq!(build_atempo_filter_string(5.0), None);
        assert_eq!(build_atempo_filter_string(-1.0), None);
        assert_eq!(build_atempo_filter_string(f32::NAN), None);
        assert_eq!(build_atempo_filter_string(f32::INFINITY), None);
    }

    #[test]
    fn test_build_ming_instruction_caption_prosody_and_cloning() {
        // 1. Zero-shot reference audio with slow speed, low pitch, emotion, and style keeps IP=null
        let req = AudioGenerationRequest {
            prompt: "Hello".into(),
            speech_speed: Some("slow".into()),
            speech_pitch: Some("low".into()),
            volume: Some("high".into()),
            emotion: Some("happy".into()),
            style: Some("deliberate \"campaign\" cadence".into()),
            ..Default::default()
        };
        let caption = build_ming_instruction_caption(&req, true);
        let parsed: serde_json::Value = serde_json::from_str(&caption).expect("valid JSON");
        let seq = &parsed["audio_sequence"][0];
        assert_eq!(seq["语速"], "慢速");
        assert_eq!(seq["基频"], "低");
        assert_eq!(seq["音量"], "高");
        assert_eq!(seq["情感"], "开心");
        assert_eq!(seq["风格"], "deliberate \"campaign\" cadence");
        assert!(seq["IP"].is_null());

        // 2. Default cloning without prosody preserves exact default null fields
        let default_req = AudioGenerationRequest::default();
        let default_cap = build_ming_instruction_caption(&default_req, true);
        let parsed_def: serde_json::Value = serde_json::from_str(&default_cap).unwrap();
        assert!(parsed_def["audio_sequence"][0]["语速"].is_null());
        assert!(parsed_def["audio_sequence"][0]["IP"].is_null());

        // 3. Built-in IP voice + fast speed
        let ip_req = AudioGenerationRequest {
            voice_id: Some("UK_George".into()),
            speech_speed: Some("fast".into()),
            ..Default::default()
        };
        let ip_cap = build_ming_instruction_caption(&ip_req, false);
        let parsed_ip: serde_json::Value = serde_json::from_str(&ip_cap).unwrap();
        assert_eq!(parsed_ip["audio_sequence"][0]["IP"], "UK_George");
        assert_eq!(parsed_ip["audio_sequence"][0]["语速"], "快速");

        // 4. Free-form Director Mode when no reference audio and no structured prosody
        let dir_req = AudioGenerationRequest {
            voice_description: Some("Warm deep radio host".into()),
            ..Default::default()
        };
        assert_eq!(
            build_ming_instruction_caption(&dir_req, false),
            "Warm deep radio host"
        );
    }
}
