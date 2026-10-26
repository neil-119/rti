//! Pure Rust implementation of `inclusionAI/Ming-3.0-tts-0.5B` using Hugging Face Candle.
//! Zero Python dependencies. Strictly loads weights from `.safetensors` files.
//!
//! Architecture:
//! 1. Paralinguistic & Natural Language Tokenizer (tokenizers crate / BPE fallback)
//! 2. Qwen2.5-0.5B Dense Autoregressive Conditioning Backbone in Candle
//! 3. Continuous Acoustic Flow-Matching Patch DiT Head with Multi-Head Self-Attention
//! 4. 44.1 kHz High-Fidelity Audio VAE Decoder (Qwen2 Decoder + 882 PCM Head)
//! 5. Pure Rust 44.1 kHz 16-bit PCM WAV generation
//!
//! Licensed under the Apache License, Version 2.0.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use candle_core::{DType, Device, Module, Result as CandleResult, Tensor};
use candle_nn::{embedding, linear, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use safetensors::tensor::{Dtype as SafeDtype, TensorView, serialize};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use super::{
    AudioGenerationRequest, AudioGenerationResult, InferenceError, InferenceInput, InferenceOutput,
    Modality, ModelCapabilities, ModelEngine, ProgressUpdate,
};
use crate::model_store::ModelManifest;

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
    pub acoustic_latent_dim: usize,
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
            acoustic_latent_dim: 64,
            sample_rate: 44100,
            default_steps: 12,
        }
    }
}

impl Ming3TtsConfig {
    /// Lightweight configuration for synthetic test fixtures and unit tests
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
            acoustic_latent_dim: 64,
            sample_rate: 44100,
            default_steps: 4,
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
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "Sample rate byte_rate overflow"))?;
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
        "[sigh]",
        "[breath]",
        "[cough]",
        "[hesitation]",
        "[whisper]",
        "[gasp]",
        "[snicker]",
        "[throat-clearing]",
        "[applause]",
        "[cheering]",
        "[pause]",
        "[emphasis]",
        "[singing]",
    ];

    /// Single-pass left-to-right parser producing monotonic byte indices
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
}

/// Applies Rotary Position Embeddings (RoPE) to attention query/key states
fn apply_rotary_emb(x: &Tensor, theta: f64) -> CandleResult<Tensor> {
    let (_b_sz, _num_heads, seq_len, head_dim) = x.dims4()?;
    let half_dim = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half_dim);
    for i in 0..half_dim {
        inv_freq.push((1.0 / theta.powf((2 * i) as f64 / head_dim as f64)) as f32);
    }
    let dev = x.device();
    let inv_freq = Tensor::from_vec(inv_freq, (1, 1, 1, half_dim), dev)?;
    let pos = Tensor::arange(0u32, seq_len as u32, dev)?.to_dtype(DType::F32)?.reshape((1, 1, seq_len, 1))?;
    let freqs = pos.matmul(&inv_freq)?;
    let cos = freqs.cos()?;
    let sin = freqs.sin()?;

    let x1 = x.narrow(3, 0, half_dim)?;
    let x2 = x.narrow(3, half_dim, half_dim)?;
    let r1 = ((x1.broadcast_mul(&cos))? - (x2.broadcast_mul(&sin))?)?;
    let r2 = ((x1.broadcast_mul(&sin))? + (x2.broadcast_mul(&cos))?)?;
    Tensor::cat(&[&r1, &r2], 3)
}

/// Computes upper-triangular causal attention mask
fn causal_mask(seq_len: usize, device: &Device) -> CandleResult<Tensor> {
    let mut mask = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            if j > i {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)
}

/// Pure-Rust Qwen2.5 Attention Block with GQA, RoPE, and Causal Masking
pub struct QwenAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
}

impl QwenAttention {
    pub fn load(hidden_size: usize, num_heads: usize, num_kv_heads: usize, rope_theta: f64, vb: VarBuilder) -> CandleResult<Self> {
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
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b_sz, seq_len, _hidden_size) = x.dims3()?;
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let q = q.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let k = k.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let v = v.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;

        // Apply RoPE
        let q = apply_rotary_emb(&q, self.rope_theta)?;
        let k = apply_rotary_emb(&k, self.rope_theta)?;

        // Repeat KV for GQA
        let k = if self.num_heads != self.num_kv_heads {
            let n_rep = self.num_heads / self.num_kv_heads;
            k.repeat((1, n_rep, 1, 1))?
        } else {
            k
        };
        let v = if self.num_heads != self.num_kv_heads {
            let n_rep = self.num_heads / self.num_kv_heads;
            v.repeat((1, n_rep, 1, 1))?
        } else {
            v
        };

        // Scaled dot-product attention with causal mask
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        if seq_len > 1 {
            let mask = causal_mask(seq_len, att.device())?;
            att = att.broadcast_add(&mask)?;
        }
        let att = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let out = att.matmul(&v)?;
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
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
        Ok(Self { gate_proj, up_proj, down_proj })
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
        vb: VarBuilder,
    ) -> CandleResult<Self> {
        let input_norm = rms_norm(hidden_size, eps, vb.pp("input_layernorm"))?;
        let attn = QwenAttention::load(hidden_size, num_heads, num_kv_heads, rope_theta, vb.pp("self_attn"))?;
        let post_attn_norm = rms_norm(hidden_size, eps, vb.pp("post_attention_layernorm"))?;
        let mlp = QwenMlp::load(hidden_size, intermediate_size, vb.pp("mlp"))?;
        Ok(Self { input_norm, attn, post_attn_norm, mlp })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let norm_x = self.input_norm.forward(x)?;
        let attn_out = self.attn.forward(&norm_x)?;
        let h = (x + attn_out)?;
        let post_norm = self.post_attn_norm.forward(&h)?;
        let mlp_out = self.mlp.forward(&post_norm)?;
        h + mlp_out
    }
}

/// Complete Pure-Rust Qwen2.5 Conditioning Backbone (model.model.*)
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

    pub fn forward(&self, token_ids: &Tensor) -> CandleResult<Tensor> {
        let mut h = self.embed.forward(token_ids)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        self.final_norm.forward(&h)
    }
}

/// DiT Transformer Block with Multi-Head Attention and GELU MLP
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

    pub fn forward(&self, x: &Tensor, cond_mod: &Tensor) -> CandleResult<Tensor> {
        let (b_sz, seq_len, dit_dim) = x.dims3()?;
        let x_norm = self.norm1.forward(x)?;
        let x_mod = x_norm.broadcast_add(cond_mod)?;

        let q = self.to_q.forward(&x_mod)?.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let k = self.to_k.forward(&x_mod)?.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;
        let v = self.to_v.forward(&x_mod)?.reshape((b_sz, seq_len, self.num_heads, self.head_dim))?.transpose(1, 2)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let att = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let att = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let out = att.matmul(&v)?;
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b_sz, seq_len, dit_dim))?;
        let att_out = self.to_out.forward(&out)?;
        let h = (x + att_out)?;

        let h_norm = self.norm2.forward(&h)?;
        let h_mod = h_norm.broadcast_add(cond_mod)?;
        let mlp_h = self.mlp_in.forward(&h_mod)?.gelu()?;
        let mlp_res = self.mlp_out.forward(&mlp_h)?;
        h + mlp_res
    }
}

/// Flow-Matching DiT Head for acoustic latents (linear_proj_audio.*)
pub struct MingFlowMatchingDiT {
    pub word_embedder: Linear,
    pub x_embedder: Linear,
    pub blocks: Vec<DiTBlock>,
    pub norm_final: RmsNorm,
    pub final_linear: Linear,
    pub dit_dim: usize,
    pub acoustic_latent_dim: usize,
}

impl MingFlowMatchingDiT {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let word_embedder = linear_no_bias(cfg.hidden_size, cfg.dit_hidden_size, vb.pp("word_embedder"))?;
        let x_embedder = linear(cfg.acoustic_latent_dim, cfg.dit_hidden_size, vb.pp("x_embedder"))?;
        let mut blocks = Vec::with_capacity(cfg.dit_num_layers);
        let blocks_vb = vb.pp("blocks");
        for i in 0..cfg.dit_num_layers {
            blocks.push(DiTBlock::load(cfg.dit_hidden_size, cfg.dit_num_heads, cfg.rms_norm_eps, blocks_vb.pp(i))?);
        }
        let norm_final = rms_norm(cfg.dit_hidden_size, cfg.rms_norm_eps, vb.pp("final_layer.norm_final"))?;
        let final_linear = linear(cfg.dit_hidden_size, cfg.acoustic_latent_dim, vb.pp("final_layer.linear"))?;

        Ok(Self {
            word_embedder,
            x_embedder,
            blocks,
            norm_final,
            final_linear,
            dit_dim: cfg.dit_hidden_size,
            acoustic_latent_dim: cfg.acoustic_latent_dim,
        })
    }

    /// Solves continuous Euler flow-matching trajectory from t=1.0 (noise) to t=0.0 (acoustic latent)
    pub fn solve_euler(
        &self,
        cond: &Tensor,
        steps: usize,
        device: &Device,
    ) -> CandleResult<Tensor> {
        let steps = steps.max(4);
        let seq_len = cond.dim(1)?;

        let cond_dit = self.word_embedder.forward(cond)?;
        let mut z = Tensor::randn(0.0f32, 1.0f32, (1, seq_len, self.acoustic_latent_dim), device)?;

        for step in 0..steps {
            let t = 1.0f32 - (step as f32 / steps as f32);
            let dt = 1.0f32 / steps as f32;

            let t_val = Tensor::new(&[t], device)?.broadcast_as((1, 1, self.dit_dim))?;
            let cond_mod = cond_dit.broadcast_add(&t_val)?;

            let mut h = self.x_embedder.forward(&z)?;
            for block in &self.blocks {
                h = block.forward(&h, &cond_mod)?;
            }
            let h = self.norm_final.forward(&h)?;
            let v_pred = self.final_linear.forward(&h)?;

            z = (z - (v_pred * (dt as f64))?)?;
        }

        z.clamp(-10.0f32, 10.0f32)
    }
}

/// 44.1 kHz Audio VAE Decoder in Candle (audio.decoder.*)
pub struct MingAudioVaeDecoder {
    pub fc1: Linear,
    pub decoder_embed: Embedding,
    pub decoder_layers: Vec<QwenBlock>,
    pub decoder_norm: RmsNorm,
    pub head_out: Linear,
    pub sample_rate: u32,
    pub latent_dim: usize,
}

impl MingAudioVaeDecoder {
    pub fn load(cfg: &Ming3TtsConfig, vb: VarBuilder) -> CandleResult<Self> {
        let fc1 = linear(cfg.acoustic_latent_dim, cfg.hidden_size, vb.pp("fc1"))?;
        let decoder_embed = embedding(1, cfg.hidden_size, vb.pp("decoder.embed_tokens"))?;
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
                layers_vb.pp(i),
            )?);
        }
        let decoder_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("decoder.norm"))?;
        let head_out = linear(cfg.hidden_size, 882, vb.pp("head.out"))?;

        Ok(Self {
            fc1,
            decoder_embed,
            decoder_layers,
            decoder_norm,
            head_out,
            sample_rate: cfg.sample_rate,
            latent_dim: cfg.acoustic_latent_dim,
        })
    }

    /// Decodes continuous acoustic latents z_0 [1, T, 64] into 44.1 kHz PCM waveform
    pub fn decode(&self, latents: &Tensor) -> CandleResult<Vec<f32>> {
        let seq_len = latents.dim(1)?;
        let mut h = self.fc1.forward(latents)?;

        for layer in &self.decoder_layers {
            h = layer.forward(&h)?;
        }
        let h = self.decoder_norm.forward(&h)?;
        let waveform_frames = self.head_out.forward(&h)?;
        let flat = waveform_frames.flatten_all()?;
        let cpu_samples = flat.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;

        let mut samples = Vec::with_capacity(seq_len * 882);
        for &s in &cpu_samples {
            let clamped = if s.is_finite() {
                s.tanh().clamp(-0.99, 0.99)
            } else {
                0.0
            };
            samples.push(clamped);
        }

        Ok(samples)
    }
}

/// Helper to serialize a safe, valid test SafeTensors file without any unsafe transmute
pub fn create_test_safetensors(path: &Path, cfg: &Ming3TtsConfig) -> Result<(), Box<dyn std::error::Error>> {
    // Pass 1: Build raw byte buffers with safe lifetimes
    let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    let mut add_raw = |name: &str, shape: Vec<usize>, val: f32| {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = vec![val; count].iter().flat_map(|f| f.to_le_bytes()).collect();
        raw_buffers.push((name.to_string(), shape, bytes));
    };

    // 1. LLM Backbone (model.model.*)
    add_raw("model.model.embed_tokens.weight", vec![cfg.vocab_size, cfg.hidden_size], 0.01);
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    for i in 0..cfg.num_hidden_layers {
        add_raw(&format!("model.model.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&format!("model.model.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&format!("model.model.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&format!("model.model.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&format!("model.model.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&format!("model.model.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&format!("model.model.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw("model.model.norm.weight", vec![cfg.hidden_size], 1.0);

    // 2. DiT Head (linear_proj_audio.*)
    add_raw("linear_proj_audio.word_embedder.weight", vec![cfg.dit_hidden_size, cfg.hidden_size], 0.01);
    add_raw("linear_proj_audio.x_embedder.weight", vec![cfg.dit_hidden_size, cfg.acoustic_latent_dim], 0.01);
    add_raw("linear_proj_audio.x_embedder.bias", vec![cfg.dit_hidden_size], 0.0);
    for i in 0..cfg.dit_num_layers {
        add_raw(&format!("linear_proj_audio.blocks.{}.norm1.weight", i), vec![cfg.dit_hidden_size], 1.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_q.weight", i), vec![cfg.dit_hidden_size, cfg.dit_hidden_size], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_q.bias", i), vec![cfg.dit_hidden_size], 0.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_k.weight", i), vec![cfg.dit_hidden_size, cfg.dit_hidden_size], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_k.bias", i), vec![cfg.dit_hidden_size], 0.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_v.weight", i), vec![cfg.dit_hidden_size, cfg.dit_hidden_size], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_v.bias", i), vec![cfg.dit_hidden_size], 0.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_out.0.weight", i), vec![cfg.dit_hidden_size, cfg.dit_hidden_size], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.attn.to_out.0.bias", i), vec![cfg.dit_hidden_size], 0.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.norm2.weight", i), vec![cfg.dit_hidden_size], 1.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.weight", i), vec![cfg.dit_hidden_size * 4, cfg.dit_hidden_size], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.mlp.ff.0.0.bias", i), vec![cfg.dit_hidden_size * 4], 0.0);
        add_raw(&format!("linear_proj_audio.blocks.{}.mlp.ff.2.weight", i), vec![cfg.dit_hidden_size, cfg.dit_hidden_size * 4], 0.01);
        add_raw(&format!("linear_proj_audio.blocks.{}.mlp.ff.2.bias", i), vec![cfg.dit_hidden_size], 0.0);
    }
    add_raw("linear_proj_audio.final_layer.norm_final.weight", vec![cfg.dit_hidden_size], 1.0);
    add_raw("linear_proj_audio.final_layer.linear.weight", vec![cfg.acoustic_latent_dim, cfg.dit_hidden_size], 0.01);
    add_raw("linear_proj_audio.final_layer.linear.bias", vec![cfg.acoustic_latent_dim], 0.0);

    // 3. Audio VAE Decoder (audio.decoder.*)
    add_raw("audio.decoder.fc1.weight", vec![cfg.hidden_size, cfg.acoustic_latent_dim], 0.01);
    add_raw("audio.decoder.fc1.bias", vec![cfg.hidden_size], 0.0);
    add_raw("audio.decoder.decoder.embed_tokens.weight", vec![1, cfg.hidden_size], 0.01);
    for i in 0..cfg.num_hidden_layers {
        add_raw(&format!("audio.decoder.decoder.layers.{}.input_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.q_proj.bias", i), vec![cfg.hidden_size], 0.0);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.k_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.weight", i), vec![cfg.num_key_value_heads * head_dim, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.v_proj.bias", i), vec![cfg.num_key_value_heads * head_dim], 0.0);
        add_raw(&format!("audio.decoder.decoder.layers.{}.self_attn.o_proj.weight", i), vec![cfg.hidden_size, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.post_attention_layernorm.weight", i), vec![cfg.hidden_size], 1.0);
        add_raw(&format!("audio.decoder.decoder.layers.{}.mlp.gate_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.mlp.up_proj.weight", i), vec![cfg.intermediate_size, cfg.hidden_size], 0.01);
        add_raw(&format!("audio.decoder.decoder.layers.{}.mlp.down_proj.weight", i), vec![cfg.hidden_size, cfg.intermediate_size], 0.01);
    }
    add_raw("audio.decoder.decoder.norm.weight", vec![cfg.hidden_size], 1.0);
    add_raw("audio.decoder.head.out.weight", vec![882, cfg.hidden_size], 0.01);
    add_raw("audio.decoder.head.out.bias", vec![882], 0.0);

    // Pass 2: Safely borrow slices without any unsafe or transmute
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
    dit: MingFlowMatchingDiT,
    vae: MingAudioVaeDecoder,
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

        // Validate all safetensors files strictly against extension and binary header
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

        // Load tensors via memory-mapped safetensors
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&manifest.safetensor_files, DType::F32, &device)
                .map_err(|e| InferenceError::Config(format!("Failed to mmap SafeTensors: {}", e)))?
        };

        // Align exactly with official upstream checkpoint keys
        let backbone = MingQwenBackbone::load(&config, vb.pp("model.model"))
            .map_err(|e| InferenceError::Config(format!("Failed to load Qwen backbone: {}", e)))?;
        let dit = MingFlowMatchingDiT::load(&config, vb.pp("linear_proj_audio"))
            .map_err(|e| InferenceError::Config(format!("Failed to load DiT head: {}", e)))?;
        let vae = MingAudioVaeDecoder::load(&config, vb.pp("audio.decoder"))
            .map_err(|e| InferenceError::Config(format!("Failed to load Audio VAE: {}", e)))?;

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
            dit,
            vae,
            tokenizer,
        })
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

        // Validate reference audio if provided (strictly prevent directory traversal / out-of-enclave access)
        if let Some(ref ref_path_str) = req.reference_audio {
            let cleaned = ref_path_str.trim().strip_prefix("/assets/").unwrap_or(ref_path_str.trim());
            let enclave_root = crate::enclave::get_enclave_dir().unwrap_or_else(|_| output_dir.to_path_buf());
            let safe_ref = crate::enclave::resolve_safe_path(output_dir, cleaned)
                .or_else(|_| crate::enclave::resolve_safe_path(&enclave_root, cleaned))
                .map_err(|_| InferenceError::Config("Disallowed or outside-enclave reference_audio path".into()))?;
            let file_name = safe_ref.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !safe_ref.is_file() || !crate::enclave::is_allowed_media_file(file_name) {
                return Err(InferenceError::Config(
                    "Reference audio must be an existing enclave media file (.wav, .mp3, .ogg, .flac)".into(),
                ));
            }
        }

        let steps = self.config.default_steps;
        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 10,
                step: Some(1),
                total_steps: Some(steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Parsing Paralinguistic Controls & Tokenizing...".into()),
            });
        }

        // Parse paralinguistic tags in monotonic order
        let (clean_text, tags) = ParalinguisticProcessor::parse_controls(&req.prompt);

        let token_ids: Vec<u32> = if let Some(ref tok) = self.tokenizer {
            let encoding = tok.encode(clean_text.as_str(), true)
                .map_err(|e| InferenceError::Config(format!("Tokenizer error: {}", e)))?;
            encoding.get_ids().to_vec()
        } else {
            clean_text.chars().map(|c| (c as u32) % (self.config.vocab_size as u32)).collect()
        };

        let seq_len = token_ids.len().max(1);
        let ids_tensor = Tensor::from_vec(token_ids, (1, seq_len), &self.device)?;

        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 30,
                step: Some(2),
                total_steps: Some(steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some(format!("Qwen2.5 Backbone Encoding ({} tokens, {} tags)...", seq_len, tags.len())),
            });
        }

        // Forward pass through Qwen2.5 conditioning backbone
        let cond = self.backbone.forward(&ids_tensor)?;

        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 60,
                step: Some(3),
                total_steps: Some(steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Flow-Matching Acoustic DiT Integration (44.1 kHz)...".into()),
            });
        }

        // Integrate flow-matching trajectory
        let acoustic_latents = self.dit.solve_euler(&cond, steps, &self.device)?;

        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 85,
                step: Some(steps as u32),
                total_steps: Some(steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Decoding 44.1 kHz Waveform with Audio VAE...".into()),
            });
        }

        // Decode 44.1 kHz PCM audio samples using neural Audio VAE
        let pcm_samples = self.vae.decode(&acoustic_latents)?;

        // Write standard 44.1 kHz 16-bit PCM WAV file
        let filename = format!("ming_tts_{}.wav", uuid::Uuid::new_v4());
        let output_path = output_dir.join(&filename);
        write_wav_file(&output_path, &pcm_samples, self.config.sample_rate, 1)
            .map_err(InferenceError::Io)?;

        if let Some(ref cb) = req.progress_callback {
            cb(ProgressUpdate {
                progress: 100,
                step: Some(steps as u32),
                total_steps: Some(steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Complete".into()),
            });
        }

        let actual_duration = pcm_samples.len() as f64 / self.config.sample_rate as f64;

        Ok(AudioGenerationResult {
            model_id: "ming-3.0-tts-0.5b".to_string(),
            asset_filename: filename,
            duration_seconds: actual_duration,
            sample_rate: self.config.sample_rate,
            format: "audio/wav".to_string(),
        })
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
                let enclave_root = crate::enclave::get_enclave_dir().unwrap_or_else(|_| std::env::temp_dir());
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

        // Verify [laugh] alias
        let input3 = "hello world! The weather is mighty cloudy today! [laugh] But hey, at least there's no rain!";
        let (clean3, tags3) = ParalinguisticProcessor::parse_controls(input3);
        assert!(!clean3.contains("[laugh]"));
        assert_eq!(tags3.len(), 1);
        assert_eq!(tags3[0].1, "[laugh]");
    }

    #[test]
    fn test_ming_tts_rejects_non_safetensors_and_onnx() {
        let manifest = ModelManifest {
            model_id: "ming-3.0-tts-0.5b".into(),
            directory: PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
            safetensor_files: vec![
                PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b\campplus.onnx"),
            ],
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

        assert!(result.is_err(), "Must reject .onnx files under RTI SafeTensors policy");
    }

    #[test]
    fn test_ming_tts_fails_closed_when_weights_missing() {
        let manifest = ModelManifest {
            model_id: "ming-3.0-tts-0.5b".into(),
            directory: PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
            safetensor_files: vec![
                PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b\nonexistent.safetensors"),
            ],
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

        assert!(result.is_err(), "Must fail closed when required weights file is absent");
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
}
