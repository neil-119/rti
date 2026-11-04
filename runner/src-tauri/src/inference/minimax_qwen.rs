//! Pure Rust implementation of Causal Qwen3-VL 32B Prompt Encoder for MiniMax H3.
//! Loads INT8 ConvRot SafeTensors weights and evaluates causal self-attention
//! on NVIDIA RTX 5090 using Hugging Face Candle on CUDA.
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use tokenizers::Tokenizer;

use crate::inference::hadamard::{build_hadamard_matrix, int8_convrot_linear};
use crate::inference::safetensors_loader::SafeTensorsFile;

/// Causal RoPE: half-rotation helper
fn rotate_half(x: &Tensor) -> CandleResult<Tensor> {
    let last_dim = x.dim(candle_core::D::Minus1)?;
    let half = last_dim / 2;
    let first = x.narrow(candle_core::D::Minus1, 0, half)?;
    let second = x.narrow(candle_core::D::Minus1, half, half)?;
    let neg_second = second.neg()?;
    Tensor::cat(&[&neg_second, &first], candle_core::D::Minus1)
}

/// Applies standard causal Rotary Position Embeddings (RoPE) in FP32 before casting back
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let rotated = rotate_half(&x_f32)?;
    let term1 = x_f32.broadcast_mul(cos)?;
    let term2 = rotated.broadcast_mul(sin)?;
    term1.add(&term2)?.to_dtype(orig_dtype)
}

/// RMSNorm with FP32 intermediate accumulation for numerical precision
fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let variance = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (variance + eps)?.sqrt()?.recip()?;
    let normed = x_f32.broadcast_mul(&norm)?.to_dtype(orig_dtype)?;
    normed.broadcast_mul(&weight.to_dtype(orig_dtype)?)
}

/// SiLU activation function in FP32
fn silu(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sig = candle_nn::ops::sigmoid(&x_f32)?;
    let out = x_f32.mul(&sig)?.to_dtype(orig_dtype)?;
    Ok(out)
}

/// Evaluates the 50-layer causal Qwen3-VL 32B model on a batch of prompts in a single weight-streaming pass,
/// returning one `[1, S_i, 5120]` embedding per prompt so multi-phase storyboard prompts do not reload 32 GB
/// of INT8 weights per phase.
pub fn encode_prompts_qwen3vl_batch(
    prompts: &[String],
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
) -> CandleResult<Vec<Tensor>> {
    if prompts.is_empty() {
        return Err(candle_core::Error::Msg("encode_prompts_qwen3vl_batch requires at least 1 prompt".into()));
    }
    let t0 = Instant::now();
    println!(
        "[RTI Pure Rust Qwen3-VL] Encoding {} prompt phase(s) in a single 50-layer pass on {:?}...",
        prompts.len(),
        device
    );

    let tok_file = if tokenizer_path.is_file() {
        tokenizer_path.to_path_buf()
    } else {
        tokenizer_path.join("tokenizer.json")
    };
    let tokenizer = Tokenizer::from_file(&tok_file)
        .map_err(|e| candle_core::Error::Msg(format!("Failed to load tokenizer from {:?}: {}", tok_file, e)))?;

    let head_dim = 128;
    let half_dim = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half_dim);
    for i in 0..half_dim {
        let exponent = (2 * i) as f64 / head_dim as f64;
        inv_freq.push((1.0 / 1_000_000.0f64.powf(exponent)) as f32);
    }
    let inv_freq_t = Tensor::from_slice(&inv_freq, (1, half_dim), device)?;

    let h_256 = build_hadamard_matrix(256, device, dtype)?;
    let sf = SafeTensorsFile::open(safetensor_path)?;
    let embed_w = sf.load_tensor("model.embed_tokens.weight", device, dtype)?;

    struct PromptState {
        seq_len: usize,
        cos: Tensor,
        sin: Tensor,
        causal_mask: Tensor,
        x: Tensor,
    }

    let mut states = Vec::with_capacity(prompts.len());
    for (idx, p_str) in prompts.iter().enumerate() {
        let encoding = tokenizer
            .encode(p_str.as_str(), true)
            .map_err(|e| candle_core::Error::Msg(format!("Tokenization failed: {}", e)))?;
        let token_ids: Vec<u32> = encoding.get_ids().to_vec();
        let seq_len = token_ids.len();
        println!(
            "[RTI Pure Rust Qwen3-VL] Phase {}/{} tokenized to {} tokens",
            idx + 1,
            prompts.len(),
            seq_len
        );
        let tokens = Tensor::from_vec(token_ids, (1, seq_len), device)?;
        let flat_tokens = tokens.flatten_all()?;
        let x = embed_w.index_select(&flat_tokens, 0)?.reshape((1, seq_len, 5120))?;

        let t = Tensor::arange(0f32, seq_len as f32, device)?.reshape((seq_len, 1))?;
        let freqs = t.matmul(&inv_freq_t)?;
        let emb = Tensor::cat(&[&freqs, &freqs], 1)?;
        let cos = emb.cos()?.reshape((1, 1, seq_len, head_dim))?;
        let sin = emb.sin()?.reshape((1, 1, seq_len, head_dim))?;

        let mut mask_vec = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask_vec[i * seq_len + j] = -1e9_f32;
            }
        }
        let causal_mask = Tensor::from_slice(&mask_vec, (1, 1, seq_len, seq_len), device)?;
        states.push(PromptState {
            seq_len,
            cos,
            sin,
            causal_mask,
            x,
        });
    }
    drop(embed_w);

    for layer_idx in 0..50 {
        let p = format!("model.layers.{}.", layer_idx);

        let ln1_w = sf.load_tensor(&format!("{}input_layernorm.weight", p), device, dtype)?;
        let q_w = sf.load_tensor(&format!("{}self_attn.q_proj.weight", p), device, DType::F32)?;
        let q_s = sf.load_tensor(&format!("{}self_attn.q_proj.weight_scale", p), device, DType::F32)?;
        let k_w = sf.load_tensor(&format!("{}self_attn.k_proj.weight", p), device, DType::F32)?;
        let k_s = sf.load_tensor(&format!("{}self_attn.k_proj.weight_scale", p), device, DType::F32)?;
        let v_w = sf.load_tensor(&format!("{}self_attn.v_proj.weight", p), device, DType::F32)?;
        let v_s = sf.load_tensor(&format!("{}self_attn.v_proj.weight_scale", p), device, DType::F32)?;
        let q_norm_w = sf.load_tensor(&format!("{}self_attn.q_norm.weight", p), device, dtype)?;
        let k_norm_w = sf.load_tensor(&format!("{}self_attn.k_norm.weight", p), device, dtype)?;
        let o_w = sf.load_tensor(&format!("{}self_attn.o_proj.weight", p), device, DType::F32)?;
        let o_s = sf.load_tensor(&format!("{}self_attn.o_proj.weight_scale", p), device, DType::F32)?;

        for st in states.iter_mut() {
            let seq_len = st.seq_len;
            let h = rms_norm(&st.x, &ln1_w, 1e-6)?;
            let q_proj = int8_convrot_linear(&h, &q_w, &q_s, None, Some(&h_256), 256)?;
            let k_proj = int8_convrot_linear(&h, &k_w, &k_s, None, Some(&h_256), 256)?;
            let v_proj = int8_convrot_linear(&h, &v_w, &v_s, None, Some(&h_256), 256)?;

            let mut q = q_proj.reshape((1, seq_len, 64, 128))?;
            let mut k = k_proj.reshape((1, seq_len, 8, 128))?;
            let v = v_proj.reshape((1, seq_len, 8, 128))?;

            q = rms_norm(&q, &q_norm_w, 1e-6)?;
            k = rms_norm(&k, &k_norm_w, 1e-6)?;

            let mut q_t = q.transpose(1, 2)?.contiguous()?;
            let mut k_t = k.transpose(1, 2)?.contiguous()?;
            let v_t = v.transpose(1, 2)?.contiguous()?;

            q_t = apply_rope(&q_t, &st.cos, &st.sin)?;
            k_t = apply_rope(&k_t, &st.cos, &st.sin)?;

            let k_exp = k_t
                .unsqueeze(2)?
                .broadcast_as((1, 8, 8, seq_len, 128))?
                .contiguous()?
                .reshape((1, 64, seq_len, 128))?;
            let v_exp = v_t
                .unsqueeze(2)?
                .broadcast_as((1, 8, 8, seq_len, 128))?
                .contiguous()?
                .reshape((1, 64, seq_len, 128))?;

            let scale = 1.0 / (head_dim as f64).sqrt();
            let q_scaled = (q_t * scale)?.contiguous()?;
            let k_trans = k_exp.transpose(2, 3)?.contiguous()?;
            let scores = q_scaled.matmul(&k_trans)?.to_dtype(DType::F32)?;
            let scores = scores.broadcast_add(&st.causal_mask)?;
            let attn_weights = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
            let attn_out = attn_weights.matmul(&v_exp)?;
            let attn_out = attn_out
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, seq_len, 8192))?;

            let o_proj = int8_convrot_linear(&attn_out, &o_w, &o_s, None, Some(&h_256), 256)?;
            st.x = (&st.x + &o_proj)?;
        }
        drop(ln1_w);
        drop(q_w);
        drop(q_s);
        drop(k_w);
        drop(k_s);
        drop(v_w);
        drop(v_s);
        drop(q_norm_w);
        drop(k_norm_w);
        drop(o_w);
        drop(o_s);

        let ln2_w = sf.load_tensor(&format!("{}post_attention_layernorm.weight", p), device, dtype)?;
        let gate_w = sf.load_tensor(&format!("{}mlp.gate_proj.weight", p), device, DType::F32)?;
        let gate_s = sf.load_tensor(&format!("{}mlp.gate_proj.weight_scale", p), device, DType::F32)?;
        let up_w = sf.load_tensor(&format!("{}mlp.up_proj.weight", p), device, DType::F32)?;
        let up_s = sf.load_tensor(&format!("{}mlp.up_proj.weight_scale", p), device, DType::F32)?;
        let down_w = sf.load_tensor(&format!("{}mlp.down_proj.weight", p), device, DType::F32)?;
        let down_s = sf.load_tensor(&format!("{}mlp.down_proj.weight_scale", p), device, DType::F32)?;

        for st in states.iter_mut() {
            let h2 = rms_norm(&st.x, &ln2_w, 1e-6)?;
            let gate = int8_convrot_linear(&h2, &gate_w, &gate_s, None, Some(&h_256), 256)?;
            let up = int8_convrot_linear(&h2, &up_w, &up_s, None, Some(&h_256), 256)?;
            let mlp_act = (silu(&gate)? * up)?;
            let mlp_out = int8_convrot_linear(&mlp_act, &down_w, &down_s, None, Some(&h_256), 256)?;
            st.x = (&st.x + &mlp_out)?;
        }
        drop(ln2_w);
        drop(gate_w);
        drop(gate_s);
        drop(up_w);
        drop(up_s);
        drop(down_w);
        drop(down_s);

        if (layer_idx + 1) % 10 == 0 || layer_idx == 49 {
            println!(
                "[RTI Pure Rust Qwen3-VL] Layer {}/50 completed ({:.2?})",
                layer_idx + 1,
                t0.elapsed()
            );
        }
    }

    println!(
        "[RTI Pure Rust Qwen3-VL] {} prompt phase(s) encoded in {:.2?}!",
        states.len(),
        t0.elapsed()
    );
    Ok(states.into_iter().map(|s| s.x).collect())
}

/// Evaluates the 50-layer causal Qwen3-VL 32B model to produce a `[1, S, 5120]` prompt embedding.
/// Loads each layer's INT8 ConvRot weights sequentially from the memory-mapped SafeTensors file
/// directly into GPU VRAM to maintain a minimal peak memory footprint on the RTX 5090.
pub fn encode_prompt_qwen3vl(
    prompt: &str,
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let mut out = encode_prompts_qwen3vl_batch(&[prompt.to_string()], safetensor_path, tokenizer_path, device, dtype)?;
    Ok(out.remove(0))
}
