//! Pure-Rust Candle implementation of the Qwen3.5 Hybrid Gated DeltaNet + Full Attention
//! building blocks shared across ACE Music V1 Flash's three towers:
//! 1. Looped Qwen3.5-2B LM (`hidden=2048, mlp=6144`, causal + KV/GDN cache)
//! 2. Dual Qwen3.5-0.6B Text/Lyric Encoders (`hidden=1024, mlp=3584`, causal)
//! 3. Bidirectional FlowText2Music DiT (`hidden=2048, mlp=6144`, odd GDN reversed + layers 18..23 Refiner)
//!
//! Strictly `.safetensors`-only, zero Python.

use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{ops, Linear};

use super::safetensors_loader::SafeTensorsFile;

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub full_attention_interval: usize,
}

impl Qwen35Config {
    pub fn lm_2b() -> Self {
        Self {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 24,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            linear_num_key_heads: 16,
            linear_num_value_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            full_attention_interval: 4,
        }
    }

    pub fn text_0_6b() -> Self {
        Self {
            hidden_size: 1024,
            intermediate_size: 3584,
            num_hidden_layers: 24,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            linear_num_key_heads: 16,
            linear_num_value_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            full_attention_interval: 4,
        }
    }

    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        (layer_idx + 1) % self.full_attention_interval == 0
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize
    }
}

pub fn load_linear_no_bias(
    st: &SafeTensorsFile,
    key: &str,
    device: &Device,
    dtype: DType,
) -> Result<Linear> {
    let w = st.load_tensor(key, device, dtype)?;
    Ok(Linear::new(w, None))
}

/// Qwen3.5 RMSNorm: `rms(x) * (1.0 + weight)` in FP32, cast back to input dtype.
#[derive(Debug, Clone)]
pub struct Qwen35RmsNorm {
    weight_plus_one: Tensor,
    eps: f64,
}

impl Qwen35RmsNorm {
    pub fn load(st: &SafeTensorsFile, key: &str, eps: f64, device: &Device) -> Result<Self> {
        let w = st.load_tensor(key, device, DType::F32)?;
        let weight_plus_one = (w + 1.0)?;
        Ok(Self {
            weight_plus_one,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let var = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32
            .broadcast_mul(&inv_std)?
            .broadcast_mul(&self.weight_plus_one)?;
        normed.to_dtype(orig_dtype)
    }
}

/// Qwen3.5 Gated RMSNorm (used in Gated DeltaNet): `weight * rms(y) * silu(z)` in FP32.
/// Note: unlike backbone Qwen35RmsNorm, GDN's norm weight is initialized to 1.0 (no `+ 1`).
#[derive(Debug, Clone)]
pub struct Qwen35RmsNormGated {
    weight: Tensor,
    eps: f64,
}

impl Qwen35RmsNormGated {
    pub fn load(st: &SafeTensorsFile, key: &str, eps: f64, device: &Device) -> Result<Self> {
        let weight = st.load_tensor(key, device, DType::F32)?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, y: &Tensor, z: &Tensor) -> Result<Tensor> {
        let orig_dtype = y.dtype();
        let y_f32 = y.to_dtype(DType::F32)?;
        let z_f32 = z.to_dtype(DType::F32)?;
        let var = y_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.sqrt()?.recip()?;
        let normed = y_f32
            .broadcast_mul(&inv_std)?
            .broadcast_mul(&self.weight)?;
        let gated = (normed * ops::silu(&z_f32)?)?;
        gated.to_dtype(orig_dtype)
    }
}

/// Partial-RoPE helper (`partial_rotary_factor = 0.25` -> rotates first 64 dims of 256-dim head).
pub fn build_partial_rope_cos_sin(
    seq_len: usize,
    offset: usize,
    rotary_dim: usize,
    rope_theta: f64,
    device: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let half = rotary_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0f32 / (rope_theta as f32).powf((2 * i) as f32 / rotary_dim as f32));
    }
    let mut cos_vals = Vec::with_capacity(seq_len * rotary_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * rotary_dim);
    for pos in offset..(offset + seq_len) {
        let p = pos as f32;
        // Standard HuggingFace Qwen half-split layout: [cos(t), cos(t)]
        for &f in &inv_freq {
            cos_vals.push((p * f).cos());
        }
        for &f in &inv_freq {
            cos_vals.push((p * f).cos());
        }
        for &f in &inv_freq {
            sin_vals.push((p * f).sin());
        }
        for &f in &inv_freq {
            sin_vals.push((p * f).sin());
        }
    }
    let cos = Tensor::from_vec(cos_vals, (1, 1, seq_len, rotary_dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_vals, (1, 1, seq_len, rotary_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last = x.dim(D::Minus1)?;
    let half = last / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

/// Apply partial RoPE to `[B, H, T, head_dim]` where `cos/sin` are `[1, 1, T, rotary_dim]`.
pub fn apply_partial_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let head_dim = x.dim(D::Minus1)?;
    let rotary_dim = cos.dim(D::Minus1)?;
    let x_rot = x.narrow(D::Minus1, 0, rotary_dim)?;
    let x_pass = x.narrow(D::Minus1, rotary_dim, head_dim - rotary_dim)?;
    let rotated = (x_rot.broadcast_mul(cos)? + rotate_half(&x_rot)?.broadcast_mul(sin)?)?;
    Tensor::cat(&[&rotated, &x_pass], D::Minus1)
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, h, t, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, h, n_rep, t, d))?
        .reshape((b, h * n_rep, t, d))
}

/// Stable softplus matching PyTorch `F.softplus(x, beta=1, threshold=20)`.
pub fn softplus_f32(x: &Tensor) -> Result<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let clamped = x_f32.clamp(-40.0f32, 20.0f32)?;
    let sp = (clamped.exp()? + 1.0)?.log()?;
    let mask = x_f32.gt(20.0f32)?;
    mask.where_cond(&x_f32, &sp)
}

/// SwiGLU MLP shared across all Qwen3.5 layers.
#[derive(Debug, Clone)]
pub struct Qwen35Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen35Mlp {
    pub fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        Ok(Self {
            gate_proj: load_linear_no_bias(st, &format!("{prefix}.gate_proj.weight"), device, dtype)?,
            up_proj: load_linear_no_bias(st, &format!("{prefix}.up_proj.weight"), device, dtype)?,
            down_proj: load_linear_no_bias(st, &format!("{prefix}.down_proj.weight"), device, dtype)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = ops::silu(&self.gate_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

/// Per-layer KV or GDN state cache for autoregressive LM decoding.
#[derive(Debug, Clone)]
pub enum Qwen35LayerCache {
    Full {
        k: Tensor,
        v: Tensor,
    },
    Linear {
        /// `[B, conv_dim, kernel_size - 1]` in model dtype
        conv_state: Tensor,
        /// `[B, num_heads, key_dim, value_dim]` strictly in F32
        ssm_state: Tensor,
    },
}

/// Qwen3.5 Full GQA Attention with Q/K RMSNorm, partial RoPE (0.25), and output gating.
#[derive(Debug, Clone)]
pub struct Qwen35FullAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Qwen35RmsNorm,
    k_norm: Qwen35RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    is_causal: bool,
}

impl Qwen35FullAttention {
    pub fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        cfg: &Qwen35Config,
        is_causal: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: load_linear_no_bias(st, &format!("{prefix}.q_proj.weight"), device, dtype)?,
            k_proj: load_linear_no_bias(st, &format!("{prefix}.k_proj.weight"), device, dtype)?,
            v_proj: load_linear_no_bias(st, &format!("{prefix}.v_proj.weight"), device, dtype)?,
            o_proj: load_linear_no_bias(st, &format!("{prefix}.o_proj.weight"), device, dtype)?,
            q_norm: Qwen35RmsNorm::load(st, &format!("{prefix}.q_norm.weight"), cfg.rms_norm_eps, device)?,
            k_norm: Qwen35RmsNorm::load(st, &format!("{prefix}.k_norm.weight"), cfg.rms_norm_eps, device)?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            is_causal,
        })
    }

    /// Forward returning `(output [B, T, H], rotated_query [B, T, num_heads, head_dim])`.
    /// The rotated query is used by DiT layers 18..23 for refiner attention.
    pub fn forward_with_query(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: Option<&mut Option<Qwen35LayerCache>>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let qg = self
            .q_proj
            .forward(x)?
            .reshape((b, t, self.num_heads, 2 * self.head_dim))?;
        let q_raw = qg.narrow(3, 0, self.head_dim)?;
        let gate = qg
            .narrow(3, self.head_dim, self.head_dim)?
            .reshape((b, t, self.num_heads * self.head_dim))?;

        let q = self.q_norm.forward(&q_raw)?.transpose(1, 2)?.contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, t, self.num_kv_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_partial_rope(&q, cos, sin)?;
        let k = apply_partial_rope(&k, cos, sin)?;

        let (k_all, v_all) = if let Some(slot) = cache {
            if let Some(Qwen35LayerCache::Full { k: prev_k, v: prev_v }) = slot {
                let nk = Tensor::cat(&[prev_k as &Tensor, &k], 2)?;
                let nv = Tensor::cat(&[prev_v as &Tensor, &v], 2)?;
                *prev_k = nk.clone();
                *prev_v = nv.clone();
                (nk, nv)
            } else {
                *slot = Some(Qwen35LayerCache::Full {
                    k: k.clone(),
                    v: v.clone(),
                });
                (k, v)
            }
        } else {
            (k, v)
        };

        let n_rep = self.num_heads / self.num_kv_heads;
        let k_rep = repeat_kv(&k_all, n_rep)?;
        let v_rep = repeat_kv(&v_all, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q_f32 = q.to_dtype(DType::F32)?;
        let k_f32 = k_rep.to_dtype(DType::F32)?;
        let v_f32 = v_rep.to_dtype(DType::F32)?;

        let mut scores = (q_f32.matmul(&k_f32.transpose(2, 3)?)? * scale)?;
        let total_kv = k_rep.dim(2)?;
        if self.is_causal && t > 1 {
            let past_len = total_kv - t;
            let mut mask_vals = vec![0.0f32; t * total_kv];
            for i in 0..t {
                for j in (past_len + i + 1)..total_kv {
                    mask_vals[i * total_kv + j] = f32::NEG_INFINITY;
                }
            }
            let mask = Tensor::from_vec(mask_vals, (1, 1, t, total_kv), x.device())?;
            scores = scores.broadcast_add(&mask)?;
        }

        let probs = ops::softmax_last_dim(&scores)?;
        let attn = probs
            .matmul(&v_f32)?
            .to_dtype(x.dtype())?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.num_heads * self.head_dim))?;

        let gated = (attn * ops::sigmoid(&gate)?)?;
        let out = self.o_proj.forward(&gated)?;
        let q_out = q.transpose(1, 2)?.contiguous()?;
        Ok((out, q_out))
    }
}

/// Qwen3.5 Gated DeltaNet (`linear_attention`) with strict FP32 recurrence.
#[derive(Debug, Clone)]
pub struct Qwen35GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_a: Linear,
    in_proj_b: Linear,
    out_proj: Linear,
    /// `[conv_dim, 1, kernel_size]`
    conv_weight: Tensor,
    /// `[num_heads]` F32
    a_log: Tensor,
    /// `[num_heads]` F32
    dt_bias: Tensor,
    norm: Qwen35RmsNormGated,
    num_heads: usize,
    head_dim: usize,
    kernel_size: usize,
}

impl Qwen35GatedDeltaNet {
    pub fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        cfg: &Qwen35Config,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let conv_weight = st.load_tensor(&format!("{prefix}.conv1d.weight"), device, dtype)?;
        let a_log = st.load_tensor(&format!("{prefix}.A_log"), device, DType::F32)?;
        let dt_bias = st.load_tensor(&format!("{prefix}.dt_bias"), device, DType::F32)?;
        Ok(Self {
            in_proj_qkv: load_linear_no_bias(st, &format!("{prefix}.in_proj_qkv.weight"), device, dtype)?,
            in_proj_z: load_linear_no_bias(st, &format!("{prefix}.in_proj_z.weight"), device, dtype)?,
            in_proj_a: load_linear_no_bias(st, &format!("{prefix}.in_proj_a.weight"), device, dtype)?,
            in_proj_b: load_linear_no_bias(st, &format!("{prefix}.in_proj_b.weight"), device, dtype)?,
            out_proj: load_linear_no_bias(st, &format!("{prefix}.out_proj.weight"), device, dtype)?,
            conv_weight,
            a_log,
            dt_bias,
            norm: Qwen35RmsNormGated::load(st, &format!("{prefix}.norm.weight"), cfg.rms_norm_eps, device)?,
            num_heads: cfg.linear_num_key_heads,
            head_dim: cfg.linear_key_head_dim,
            kernel_size: cfg.linear_conv_kernel_dim,
        })
    }

    /// Depthwise causal Conv1d (`k=4`) with optional streaming conv state `[B, C, k-1]`.
    fn causal_depthwise_conv1d(
        &self,
        qkv: &Tensor,
        prev_conv_state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        // qkv: [B, T, C] -> [B, C, T]
        let (b, t, c) = qkv.dims3()?;
        let x = qkv.transpose(1, 2)?.contiguous()?;
        let pad_len = self.kernel_size - 1;
        let padded = if let Some(st) = prev_conv_state {
            Tensor::cat(&[st, &x], 2)?
        } else {
            let zeros = Tensor::zeros((b, c, pad_len), x.dtype(), x.device())?;
            Tensor::cat(&[&zeros, &x], 2)?
        };
        let total_t = padded.dim(2)?;
        let new_state = padded.narrow(2, total_t - pad_len, pad_len)?.contiguous()?;

        // Depthwise conv1d via explicit shifted sum over kernel_size=4 (fast & zero groups bugs)
        let w = self.conv_weight.squeeze(1)?; // [C, K]
        let mut acc = Tensor::zeros((b, c, t), DType::F32, x.device())?;
        for k in 0..self.kernel_size {
            let slice = padded.narrow(2, k, t)?.to_dtype(DType::F32)?;
            let wk = w.narrow(1, k, 1)?.to_dtype(DType::F32)?.unsqueeze(0)?; // [1, C, 1]
            acc = (acc + slice.broadcast_mul(&wk)?)?;
        }
        let y = ops::silu(&acc)?.to_dtype(qkv.dtype())?.transpose(1, 2)?.contiguous()?;
        Ok((y, new_state))
    }

    /// Forward returning `(output [B, T, H], post_conv_query [B, T, num_heads, head_dim])`.
    pub fn forward_with_query(
        &self,
        x: &Tensor,
        cache: Option<&mut Option<Qwen35LayerCache>>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        let orig_dtype = x.dtype();
        let nh = self.num_heads;
        let hd = self.head_dim;
        let key_dim = nh * hd; // 2048

        let qkv_proj = self.in_proj_qkv.forward(x)?; // [B, T, 6144]
        let z = self.in_proj_z.forward(x)?.reshape((b, t, nh, hd))?;
        let a = self.in_proj_a.forward(x)?.to_dtype(DType::F32)?; // [B, T, 16]
        let b_proj = self.in_proj_b.forward(x)?.to_dtype(DType::F32)?; // [B, T, 16]

        let (prev_conv, prev_ssm) = match &cache {
            Some(Some(Qwen35LayerCache::Linear { conv_state, ssm_state })) => {
                (Some(conv_state.clone()), Some(ssm_state.clone()))
            }
            _ => (None, None),
        };

        let (conv_out, new_conv_state) = self.causal_depthwise_conv1d(&qkv_proj, prev_conv.as_ref())?;
        let q_raw = conv_out.narrow(2, 0, key_dim)?.reshape((b, t, nh, hd))?;
        let k_raw = conv_out.narrow(2, key_dim, key_dim)?.reshape((b, t, nh, hd))?;
        let v_raw = conv_out.narrow(2, 2 * key_dim, key_dim)?.reshape((b, t, nh, hd))?;

        // L2-normalize Q and K in FP32 with eps=1e-6, scale Q by 1/sqrt(head_dim)
        let q_f32 = q_raw.to_dtype(DType::F32)?;
        let k_f32 = k_raw.to_dtype(DType::F32)?;
        let v_f32 = v_raw.to_dtype(DType::F32)?;

        let q_norm = (q_f32.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
        let k_norm = (k_f32.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
        let scale = 1.0f64 / (hd as f64).sqrt();
        let q_unit = (q_f32.broadcast_div(&q_norm)? * scale)?;
        let k_unit = k_f32.broadcast_div(&k_norm)?;

        // Decay g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
        let neg_exp_a = self.a_log.exp()?.neg()?.reshape((1, 1, nh))?;
        let dt_b = self.dt_bias.reshape((1, 1, nh))?;
        let g = neg_exp_a.broadcast_mul(&softplus_f32(&a.broadcast_add(&dt_b)?)?)?; // [B, T, nh]
        let decay = g.exp()?; // [B, T, nh]
        let beta = ops::sigmoid(&b_proj)?; // [B, T, nh]

        let mut state = match prev_ssm {
            Some(s) => s,
            None => Tensor::zeros((b, nh, hd, hd), DType::F32, x.device())?,
        };

        // Strict FP32 recurrent scan over time steps (matches upstream bit-for-bit)
        let mut outputs: Vec<Tensor> = Vec::with_capacity(t);
        for step in 0..t {
            let d_t = decay.i((.., step, ..))?.reshape((b, nh, 1, 1))?;
            let b_t = beta.i((.., step, ..))?.reshape((b, nh, 1))?;
            let q_t = q_unit.i((.., step, .., ..))?; // [B, nh, hd]
            let k_t = k_unit.i((.., step, .., ..))?; // [B, nh, hd]
            let v_t = v_f32.i((.., step, .., ..))?; // [B, nh, hd]

            state = state.broadcast_mul(&d_t)?;
            // kv_mem = sum_k(S * k) = (S^T @ k) -> S is [B, nh, k_dim, v_dim]
            let kv_mem = state.broadcast_mul(&k_t.unsqueeze(3)?)?.sum(2)?; // [B, nh, v_dim]
            let delta = (v_t - kv_mem)?.broadcast_mul(&b_t)?; // [B, nh, v_dim]
            // S += outer(k_t, delta)
            state = (state + k_t.unsqueeze(3)?.broadcast_mul(&delta.unsqueeze(2)?)?)?;
            // y_t = sum_k(S * q_t)
            let y_t = state.broadcast_mul(&q_t.unsqueeze(3)?)?.sum(2)?; // [B, nh, v_dim]
            outputs.push(y_t.unsqueeze(1)?);
        }

        if let Some(slot) = cache {
            *slot = Some(Qwen35LayerCache::Linear {
                conv_state: new_conv_state,
                ssm_state: state,
            });
        }

        let y_seq = if outputs.len() == 1 {
            outputs.pop().unwrap()
        } else {
            Tensor::cat(&outputs, 1)?
        }; // [B, T, nh, hd] F32

        let normed = self
            .norm
            .forward(&y_seq.to_dtype(orig_dtype)?, &z)?
            .reshape((b, t, nh * hd))?;
        let out = self.out_proj.forward(&normed)?;
        Ok((out, q_raw))
    }
}

/// Optional Refiner attention buffers attached to DiT layers 18..23.
#[derive(Debug, Clone)]
pub struct RefinerBuffers {
    /// `[16, 2048]` BF16
    pub key: Tensor,
    /// `[16, 2048]` BF16
    pub value: Tensor,
    /// scalar F32
    pub scale: f32,
}

#[derive(Debug, Clone)]
pub enum Qwen35Mixer {
    Linear(Qwen35GatedDeltaNet),
    Full(Qwen35FullAttention),
}

#[derive(Debug, Clone)]
pub struct Qwen35Layer {
    pub input_layernorm: Qwen35RmsNorm,
    pub mixer: Qwen35Mixer,
    pub post_attention_layernorm: Qwen35RmsNorm,
    pub mlp: Qwen35Mlp,
    pub refiner: Option<RefinerBuffers>,
}

impl Qwen35Layer {
    pub fn load(
        st: &SafeTensorsFile,
        layer_prefix: &str,
        layer_idx: usize,
        cfg: &Qwen35Config,
        bidirectional: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let input_layernorm = Qwen35RmsNorm::load(
            st,
            &format!("{layer_prefix}.input_layernorm.weight"),
            cfg.rms_norm_eps,
            device,
        )?;
        let post_attention_layernorm = Qwen35RmsNorm::load(
            st,
            &format!("{layer_prefix}.post_attention_layernorm.weight"),
            cfg.rms_norm_eps,
            device,
        )?;
        let mlp = Qwen35Mlp::load(st, &format!("{layer_prefix}.mlp"), device, dtype)?;
        let mixer = if cfg.is_full_attention(layer_idx) {
            Qwen35Mixer::Full(Qwen35FullAttention::load(
                st,
                &format!("{layer_prefix}.self_attn"),
                cfg,
                !bidirectional,
                device,
                dtype,
            )?)
        } else {
            Qwen35Mixer::Linear(Qwen35GatedDeltaNet::load(
                st,
                &format!("{layer_prefix}.linear_attn"),
                cfg,
                device,
                dtype,
            )?)
        };

        let refiner = if bidirectional && (18..24).contains(&layer_idx) {
            let rk_key = format!("{layer_prefix}.refiner_key");
            if st.contains(&rk_key) {
                let key = st.load_tensor(&rk_key, device, dtype)?;
                let value = st.load_tensor(&format!("{layer_prefix}.refiner_value"), device, dtype)?;
                let scale = st
                    .load_tensor(&format!("{layer_prefix}.refiner_scale"), &Device::Cpu, DType::F32)?
                    .to_scalar::<f32>()?;
                Some(RefinerBuffers { key, value, scale })
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            input_layernorm,
            mixer,
            post_attention_layernorm,
            mlp,
            refiner,
        })
    }

    pub fn is_linear(&self) -> bool {
        matches!(self.mixer, Qwen35Mixer::Linear(_))
    }

    /// Standard causal forward (used by LM and text encoders).
    pub fn forward_causal(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache: Option<&mut Option<Qwen35LayerCache>>,
    ) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(hidden)?;
        let (mixed, _) = match &self.mixer {
            Qwen35Mixer::Full(attn) => attn.forward_with_query(&normed, cos, sin, cache)?,
            Qwen35Mixer::Linear(gdn) => gdn.forward_with_query(&normed, cache)?,
        };
        let residual = (hidden + mixed)?;
        let mlp_out = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&residual)?)?;
        residual + mlp_out
    }

    /// Bidirectional forward for DiT (with optional sequence reversal on odd GDN layers
    /// and layers 18..23 Refiner attention on audio tokens starting at `audio_start`).
    pub fn forward_dit(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        reverse_idx: Option<&Tensor>,
        audio_start: usize,
    ) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(hidden)?;
        let (mut mixed, mut query) = match &self.mixer {
            Qwen35Mixer::Full(attn) => attn.forward_with_query(&normed, cos, sin, None)?,
            Qwen35Mixer::Linear(gdn) => {
                if let Some(rev) = reverse_idx {
                    let scan = normed.index_select(rev, 1)?;
                    let (m, q) = gdn.forward_with_query(&scan, None)?;
                    (m.index_select(rev, 1)?, q.index_select(rev, 1)?)
                } else {
                    gdn.forward_with_query(&normed, None)?
                }
            }
        };

        if let Some(refiner) = &self.refiner {
            let (b, seq_len, heads, width) = query.dims4()?;
            let audio_len = seq_len - audio_start;
            let audio_q = query
                .narrow(1, audio_start, audio_len)?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(DType::F32)?; // [B, heads, audio_len, width]
            let r_len = refiner.key.dim(0)?; // 16
            let rk = refiner
                .key
                .reshape((r_len, heads, width))?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .expand((b, heads, r_len, width))?
                .contiguous()?
                .to_dtype(DType::F32)?;
            let rv = refiner
                .value
                .reshape((r_len, heads, width))?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .expand((b, heads, r_len, width))?
                .contiguous()?
                .to_dtype(DType::F32)?;

            let scale = 1.0 / (width as f64).sqrt();
            let scores = (audio_q.matmul(&rk.transpose(2, 3)?)? * scale)?;
            let probs = ops::softmax_last_dim(&scores)?;
            let update = (probs
                .matmul(&rv)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, audio_len, heads * width))?
                * (refiner.scale as f64))?
                .to_dtype(mixed.dtype())?;

            let prefix_mixed = mixed.narrow(1, 0, audio_start)?;
            let audio_mixed = (mixed.narrow(1, audio_start, audio_len)? + update)?;
            mixed = Tensor::cat(&[&prefix_mixed, &audio_mixed], 1)?;
            let _ = &mut query;
        }

        let residual = (hidden + mixed)?;
        let mlp_out = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&residual)?)?;
        residual + mlp_out
    }
}
