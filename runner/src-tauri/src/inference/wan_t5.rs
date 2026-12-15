//! Pure Rust Candle implementation of UMT5 XXL Encoder for Wan 2.1.
//! Supports scaled FP8 (E4M3FN) weights loaded directly from SafeTensors.

use std::path::Path;
use candle_core::{DType, Device, Result as CandleResult, Tensor};
use super::safetensors_loader::SafeTensorsFile;

pub struct WanT5Config {
    pub d_model: usize,         // 4096
    pub d_ff: usize,            // 10240
    pub d_kv: usize,            // 128
    pub num_heads: usize,       // 32
    pub num_layers: usize,      // 24
    pub num_buckets: usize,     // 64
    pub max_distance: usize,    // 128
}

impl Default for WanT5Config {
    fn default() -> Self {
        Self {
            d_model: 4096,
            d_ff: 10240,
            d_kv: 128,
            num_heads: 32,
            num_layers: 24,
            num_buckets: 64,
            max_distance: 128,
        }
    }
}

pub fn gelu_tanh(x: &Tensor) -> CandleResult<Tensor> {
    let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
    let x3 = (x.sqr()?.broadcast_mul(x)? * 0.044715)?;
    let inner = ((x + x3)? * sqrt_2_over_pi)?;
    let tanh = inner.tanh()?;
    let factor = ((tanh + 1.0)? * 0.5)?;
    x.broadcast_mul(&factor)
}

/// T5 RMS Layer Norm: x / sqrt(mean(x^2) + eps) * weight
pub fn t5_layer_norm(x: &Tensor, weight: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let variance = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let x_norm = x.broadcast_div(&(variance + eps)?.sqrt()?)?;
    x_norm.broadcast_mul(weight)
}

/// Computes T5 relative position bucket indices
pub fn relative_position_bucket(
    relative_position: i64,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let mut ret = 0i64;
    let mut n = -relative_position;
    let num_buckets = num_buckets as i64;
    let max_distance = max_distance as f64;

    let num_buckets_half = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };

    if bidirectional {
        if n < 0 {
            ret += num_buckets_half;
            n = -n;
        }
    } else {
        n = n.max(0);
    }

    let max_exact = num_buckets_half / 2;
    let is_small = n < max_exact;

    if is_small {
        ret += n;
    } else {
        let n_f = n as f64;
        let max_exact_f = max_exact as f64;
        let scale = (num_buckets_half - max_exact) as f64 / (max_distance / max_exact_f).ln();
        let val = max_exact_f + (n_f / max_exact_f).ln() * scale;
        ret += (val as i64).min(num_buckets_half - 1);
    }

    ret.clamp(0, num_buckets - 1) as usize
}

/// Builds relative attention bias matrix [1, num_heads, q_len, k_len]
pub fn build_relative_attention_bias(
    bias_table: &Tensor, // [32, 64] -> (heads, buckets)
    q_len: usize,
    k_len: usize,
    device: &Device,
) -> CandleResult<Tensor> {
    let mut bucket_indices = Vec::with_capacity(q_len * k_len);
    for q in 0..q_len {
        for k in 0..k_len {
            let rel_pos = (k as i64) - (q as i64);
            let b = relative_position_bucket(rel_pos, true, 64, 128);
            bucket_indices.push(b as u32);
        }
    }
    let idx_tensor = Tensor::from_vec(bucket_indices, (q_len, k_len), device)?;
    // bias_table is [num_heads, num_buckets] -> [32, 64]
    // Transpose to [num_buckets, num_heads] -> [64, 32]
    let table_t = bias_table.t()?.contiguous()?;
    let flat_idx = idx_tensor.flatten_all()?.contiguous()?;
    let selected = table_t.index_select(&flat_idx, 0)?; // [q_len * k_len, 32]
    let reshaped = selected.reshape((q_len, k_len, 32))?.permute((2, 0, 1))?.contiguous()?.unsqueeze(0)?; // [1, 32, q_len, k_len]
    Ok(reshaped)
}

pub struct WanT5Encoder {
    config: WanT5Config,
    weights: SafeTensorsFile,
    device: Device,
    dtype: DType,
}

impl WanT5Encoder {
    pub fn new<P: AsRef<Path>>(path: P, device: &Device, dtype: DType) -> CandleResult<Self> {
        let weights = SafeTensorsFile::open(path)?;
        Ok(Self {
            config: WanT5Config::default(),
            weights,
            device: device.clone(),
            dtype,
        })
    }

    /// Encodes a sequence of token IDs into text conditioning vectors [1, seq_len, 4096]
    pub fn encode(&self, token_ids: &[u32]) -> CandleResult<Tensor> {
        let seq_len = token_ids.len();
        let sf = &self.weights;

        // 1. Embedding lookup: shared.weight [256384, 4096]
        let embed_tokens = Tensor::from_vec(token_ids.to_vec(), (seq_len,), &self.device)?.contiguous()?;
        let embed_w = sf.load_scaled_tensor("shared.weight", &self.device, self.dtype)?.contiguous()?;
        let mut x = embed_w.index_select(&embed_tokens, 0)?.unsqueeze(0)?; // [1, seq_len, 4096]

        // 2. Relative position bias from block 0
        let rel_bias_table = sf.load_tensor(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
            &self.device,
            self.dtype,
        )?;
        let rel_bias = build_relative_attention_bias(&rel_bias_table, seq_len, seq_len, &self.device)?;

        let num_heads = self.config.num_heads; // 32
        let d_kv = self.config.d_kv; // 128
        let d_model = self.config.d_model; // 4096
        let scale = 1.0 / (d_kv as f64).sqrt();

        // 3. Forward through 24 Transformer Blocks
        for layer_idx in 0..self.config.num_layers {
            let prefix = format!("encoder.block.{}", layer_idx);

            // Self-Attention
            let norm0_w = sf.load_tensor(&format!("{}.layer.0.layer_norm.weight", prefix), &self.device, self.dtype)?;
            let q_w = sf.load_scaled_tensor(&format!("{}.layer.0.SelfAttention.q.weight", prefix), &self.device, self.dtype)?;
            let k_w = sf.load_scaled_tensor(&format!("{}.layer.0.SelfAttention.k.weight", prefix), &self.device, self.dtype)?;
            let v_w = sf.load_scaled_tensor(&format!("{}.layer.0.SelfAttention.v.weight", prefix), &self.device, self.dtype)?;
            let o_w = sf.load_scaled_tensor(&format!("{}.layer.0.SelfAttention.o.weight", prefix), &self.device, self.dtype)?;

            let x_norm = t5_layer_norm(&x, &norm0_w, 1e-6)?;

            // Q, K, V projections
            // Note: PyTorch linear is x @ W.T
            let q = x_norm.broadcast_matmul(&q_w.t()?)?;
            let k = x_norm.broadcast_matmul(&k_w.t()?)?;
            let v = x_norm.broadcast_matmul(&v_w.t()?)?;

            let q_h = q.reshape((1, seq_len, num_heads, d_kv))?.permute((0, 2, 1, 3))?.contiguous()?; // [1, 32, seq_len, 128]
            let k_h = k.reshape((1, seq_len, num_heads, d_kv))?.permute((0, 2, 3, 1))?.contiguous()?; // [1, 32, 128, seq_len]
            let v_h = v.reshape((1, seq_len, num_heads, d_kv))?.permute((0, 2, 1, 3))?.contiguous()?; // [1, 32, seq_len, 128]

            let mut attn_scores = (q_h.matmul(&k_h)? * scale)?;
            attn_scores = attn_scores.broadcast_add(&rel_bias)?;

            let attn_weights = candle_nn::ops::softmax(&attn_scores, candle_core::D::Minus1)?;
            let attn_out = attn_weights.matmul(&v_h)?; // [1, 32, seq_len, 128]
            let attn_out = attn_out.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, seq_len, d_model))?;
            let attn_proj = attn_out.broadcast_matmul(&o_w.t()?)?;

            x = (x + attn_proj)?;

            // DenseReluDense FFN
            let norm1_w = sf.load_tensor(&format!("{}.layer.1.layer_norm.weight", prefix), &self.device, self.dtype)?;
            let wi0_w = sf.load_scaled_tensor(&format!("{}.layer.1.DenseReluDense.wi_0.weight", prefix), &self.device, self.dtype)?;
            let wi1_w = sf.load_scaled_tensor(&format!("{}.layer.1.DenseReluDense.wi_1.weight", prefix), &self.device, self.dtype)?;
            let wo_w = sf.load_scaled_tensor(&format!("{}.layer.1.DenseReluDense.wo.weight", prefix), &self.device, self.dtype)?;

            let ffn_norm = t5_layer_norm(&x, &norm1_w, 1e-6)?;
            let gate = ffn_norm.broadcast_matmul(&wi0_w.t()?)?;
            let gate_gelu = gelu_tanh(&gate)?; // Gated GELU (approximate tanh)
            let linear = ffn_norm.broadcast_matmul(&wi1_w.t()?)?;
            let ffn_hidden = (gate_gelu * linear)?;
            let ffn_out = ffn_hidden.broadcast_matmul(&wo_w.t()?)?;

            x = (x + ffn_out)?;
        }

        // 4. Final Layer Norm
        let final_norm_w = sf.load_tensor("encoder.final_layer_norm.weight", &self.device, self.dtype)?;
        let final_x = t5_layer_norm(&x, &final_norm_w, 1e-6)?;

        Ok(final_x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wan_t5_rejects_non_safetensors_and_computes_rel_bucket() {
        assert!(WanT5Encoder::new("umt5.bin", &Device::Cpu, DType::F32).is_err());
        let b0 = relative_position_bucket(0, true, 32, 128);
        let b1 = relative_position_bucket(4, true, 32, 128);
        assert_ne!(b0, b1);
    }
}
