//! Pure Rust implementation of the 50-block 56-head Omni-Modal MiniMaxDiT for MiniMax H3.
//! Evaluates 3D flow-matching denoiser on NVIDIA RTX 5090 using Candle on CUDA.
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};

use crate::inference::hadamard::{build_hadamard_matrix, rotate_activation};
use crate::inference::safetensors_loader::SafeTensorsFile;

pub const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const VISUAL_COND_TIMESTEP: f64 = 0.999;
pub const AUDIO_COND_TIMESTEP: f64 = 1.0;

/// Keyframe conditioning entry (`fl2va` / `MiniMaxH3AddGuide`) anchored at `resolved_frame_index`.
#[derive(Clone)]
pub struct MiniMaxKeyframeCond {
    pub resolved_frame_index: usize,
    pub video_latent: Option<Tensor>,
    pub audio_latent: Option<Tensor>,
}

/// Reference conditioning entry (`ref2va`) packed ahead of the target timeline.
#[derive(Clone)]
pub enum MiniMaxRefCond {
    Image { latent: Tensor },
    Audio { audio_latent: Tensor },
}

/// Complete conditioning payload for `PackedLayout` in `MiniMaxDiT::forward_step_packed`.
#[derive(Clone, Default)]
pub struct MiniMaxPackedConditioning {
    pub text_token_tags: Option<Vec<usize>>,
    pub keyframes: Vec<MiniMaxKeyframeCond>,
    pub refs: Vec<MiniMaxRefCond>,
}

/// Linear time shift for flow-matching sigmas
pub fn time_shift_sigma(sigma: f64, from_shift: f64, to_shift: f64) -> f64 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    (to_shift * base) / (1.0 + (to_shift - 1.0) * base)
}

/// Patchifies a 5D video latent [1, C, T, H, W] into 2D rows [T * (H/2) * (W/2), C * 1 * 2 * 2]
pub fn patchify_video(latent: &Tensor) -> CandleResult<Tensor> {
    let dims = latent.dims();
    let (b, c, t, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
    let (pt, ph, pw) = (1, 2, 2);
    let (t_p, h_p, w_p) = (t / pt, h / ph, w / pw);

    // [B, C, T_p, pt, H_p, ph, W_p, pw] -> permute to [B, T_p, H_p, W_p, C, pt, ph, pw]
    let reshaped = latent.contiguous()?.reshape(&[b, c, t_p, pt, h_p, ph, w_p, pw])?;
    let perm_order: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let permuted = reshaped.permute(&perm_order[..])?.contiguous()?;
    permuted.reshape((b * t_p * h_p * w_p, c * pt * ph * pw))
}

/// Unpatchifies 2D rows [T * (H/2) * (W/2), C * 1 * 2 * 2] back into 5D video latent [1, C, T, H, W]
pub fn unpatchify_video(
    rows: &Tensor,
    t_p: usize,
    h_p: usize,
    w_p: usize,
    c: usize,
) -> CandleResult<Tensor> {
    let (pt, ph, pw) = (1, 2, 2);
    // [1, T_p, H_p, W_p, C, pt, ph, pw] -> permute to [1, C, T_p, pt, H_p, ph, W_p, pw]
    let reshaped = rows.contiguous()?.reshape(&[1, t_p, h_p, w_p, c, pt, ph, pw])?;
    let perm_order: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    let permuted = reshaped.permute(&perm_order[..])?.contiguous()?;
    permuted.reshape((1, c, t_p * pt, h_p * ph, w_p * pw))
}

/// Packs 4D audio latent [1, C, CH, T] into 2D rows [CH * T, C]
pub fn pack_audio(latent: &Tensor) -> CandleResult<Tensor> {
    let dims = latent.dims();
    let (_b, c, ch, t) = (dims[0], dims[1], dims[2], dims[3]);
    let l0 = latent.get(0)?; // [C, CH, T]
    let permuted = l0.permute((1, 2, 0))?.contiguous()?; // [CH, T, C]
    permuted.reshape((ch * t, c))
}

/// Unpacks 2D rows [CH * T, C] back into 4D audio latent [1, C, CH, T]
pub fn unpack_audio(
    rows: &Tensor,
    ch: usize,
    t: usize,
    c: usize,
) -> CandleResult<Tensor> {
    let reshaped = rows.contiguous()?.reshape(&[1, ch, t, c])?;
    let perm_order: [usize; 4] = [0, 3, 1, 2];
    reshaped.permute(&perm_order[..])?.contiguous()
}

fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let n = dim / patch;
    (0..n)
        .map(|i| ((i as f64 * (ratio / n as f64)) + (1.0 - ratio) / 2.0) * 32.0)
        .collect()
}

fn frame_grid(h: usize, w: usize) -> (Vec<[f64; 2]>, (f64, f64)) {
    let area = ((h * w) as f64).sqrt();
    let hh = axis_from_sqrt_area(h, 2, area);
    let ww = axis_from_sqrt_area(w, 2, area);
    let mut grid = Vec::with_capacity(hh.len() * ww.len());
    for &h_val in &hh {
        for &w_val in &ww {
            grid.push([h_val, w_val]);
        }
    }
    let w_bounds = (ww[0], ww[ww.len() - 1]);
    (grid, w_bounds)
}

pub fn video_t_spans(n: usize) -> Vec<f64> {
    (0..n).map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]).collect()
}

pub fn video_t_grid(vt: usize, origin: f64) -> Vec<f64> {
    let mut grid = Vec::with_capacity(vt);
    let mut cumsum = 0.0;
    for k in 0..vt {
        grid.push(origin + cumsum);
        let frames_for_token = FRAME_PER_TOKEN[k % 5];
        let span = FRAME_RESCALE * frames_for_token;
        cumsum += span;
    }
    grid
}

/// Generates 3D position coordinates [S, 3] in FP32 for text, audio, and video with explicit temporal offset
pub fn build_position_ids_with_offset(
    s_text: usize,
    audio_t: usize,
    target_audio_w: (f64, f64),
    vt: usize,
    h_lat: usize,
    w_lat: usize,
    time_offset: f64,
    device: &Device,
) -> CandleResult<Tensor> {
    let (f_grid, _) = frame_grid(h_lat, w_lat);
    let cursor = s_text as f64 + time_offset;

    let s_audio = audio_t * 2;
    let s_video = vt * f_grid.len();
    let total_seq = s_text + s_audio + s_video;

    let mut coords = Vec::with_capacity(total_seq * 3);

    // 1. Text coordinates: [i, 0.0, 0.0]
    for i in 0..s_text {
        coords.push(i as f32);
        coords.push(0.0f32);
        coords.push(0.0f32);
    }

    // 2. Audio coordinates:
    // g[:t, 0] = cursor + i, g[:t, 2] = w_low
    // g[t:, 0] = cursor + i, g[t:, 2] = w_high
    for i in 0..audio_t {
        coords.push((cursor + i as f64) as f32);
        coords.push(0.0f32);
        coords.push(target_audio_w.0 as f32);
    }
    for i in 0..audio_t {
        coords.push((cursor + i as f64) as f32);
        coords.push(0.0f32);
        coords.push(target_audio_w.1 as f32);
    }

    // 3. Video coordinates:
    let t_grid = video_t_grid(vt, cursor);
    for t_val in t_grid {
        for patch in &f_grid {
            coords.push(t_val as f32);
            coords.push(patch[0] as f32);
            coords.push(patch[1] as f32);
        }
    }

    Tensor::from_vec(coords, (total_seq, 3), device)
}

/// Generates 3D position coordinates [S, 3] in FP32 for text, audio, and video
pub fn build_position_ids(
    s_text: usize,
    audio_t: usize,
    target_audio_w: (f64, f64),
    vt: usize,
    h_lat: usize,
    w_lat: usize,
    device: &Device,
) -> CandleResult<Tensor> {
    build_position_ids_with_offset(s_text, audio_t, target_audio_w, vt, h_lat, w_lat, 0.0, device)
}

/// Query-blocked scaled dot-product attention.
/// `q_scaled`: [1, H, S, D] (already multiplied by 1/sqrt(D)), `k_trans`: [1, H, D, S], `v`: [1, H, S, D].
/// Softmax is accumulated in FP32 per query block so peak memory is O(H * q_block * S) instead of O(H * S^2).
fn blocked_attention(
    q_scaled: &Tensor,
    k_trans: &Tensor,
    v: &Tensor,
    heads: usize,
    total_seq: usize,
    dtype: DType,
) -> CandleResult<Tensor> {
    const SCORE_BUDGET_BYTES: usize = 1 << 30; // ~1 GiB of FP32 scores per block
    let q_block = (SCORE_BUDGET_BYTES / (heads * total_seq.max(1) * 4)).clamp(64, total_seq.max(64));
    if q_block >= total_seq {
        let scores = q_scaled.matmul(k_trans)?.to_dtype(DType::F32)?;
        let attn_w = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
        return attn_w.matmul(v);
    }
    let mut outs = Vec::with_capacity(total_seq.div_ceil(q_block));
    let mut start = 0usize;
    while start < total_seq {
        let len = q_block.min(total_seq - start);
        let q_blk = q_scaled.narrow(2, start, len)?.contiguous()?;
        let scores = q_blk.matmul(k_trans)?.to_dtype(DType::F32)?; // [1, H, len, S]
        let attn_w = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
        drop(scores);
        outs.push(attn_w.matmul(v)?); // [1, H, len, D]
        start += len;
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    Tensor::cat(&refs, 2)
}

/// Generates RoPE cosine and sine tables in FP32 before casting to `dtype`
pub fn build_3d_rope_table(
    position_ids: &Tensor,
    inv_freq: &Tensor,
    dtype: DType,
) -> CandleResult<(Tensor, Tensor)> {
    // position_ids: [S, 3], inv_freq: [16]
    let s = position_ids.dim(0)?;
    let pos_exp = position_ids.to_dtype(DType::F32)?.reshape((s, 3, 1))?;
    let inv_exp = inv_freq.to_dtype(DType::F32)?.reshape((1, 1, inv_freq.elem_count()))?;
    let per_axis = pos_exp.broadcast_mul(&inv_exp)?; // [S, 3, 16]

    let t_f = per_axis.get_on_dim(1, 0)?; // [S, 16]
    let h_f = per_axis.get_on_dim(1, 1)?; // [S, 16]
    let w_f = per_axis.get_on_dim(1, 2)?; // [S, 16]

    let half = Tensor::cat(&[&t_f, &h_f, &w_f], 1)?; // [S, 48] in F32
    let cos = half.cos()?.to_dtype(dtype)?.reshape((s, 1, 48))?;
    let sin = half.sin()?.to_dtype(dtype)?.reshape((s, 1, 48))?;

    Ok((cos, sin))
}

/// Applies split-half 3D RoPE to Q and K with FP32 RMSNorm accumulation
pub fn apply_split_half_rope(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
) -> CandleResult<(Tensor, Tensor)> {
    let s = q.dim(0)?;
    let heads = 56;
    let head_dim = 128;

    let q_reshaped = q.reshape((s, heads, head_dim))?;
    let k_reshaped = k.reshape((s, heads, head_dim))?;

    // RMSNorm on Q and K in FP32 before casting back to BF16
    let q_normed = rms_norm(&q_reshaped, q_norm_w, 1e-5)?;
    let k_normed = rms_norm(&k_reshaped, k_norm_w, 1e-5)?;

    // First 96 coordinates are rotated (split into 48 and 48), remaining 32 are passed through
    let rot_dim = 96;
    let half_dim = 48;

    let q_rot = q_normed.narrow(2, 0, rot_dim)?;
    let q_pass = q_normed.narrow(2, rot_dim, head_dim - rot_dim)?;
    let k_rot = k_normed.narrow(2, 0, rot_dim)?;
    let k_pass = k_normed.narrow(2, rot_dim, head_dim - rot_dim)?;

    let q1 = q_rot.narrow(2, 0, half_dim)?;
    let q2 = q_rot.narrow(2, half_dim, half_dim)?;
    let k1 = k_rot.narrow(2, 0, half_dim)?;
    let k2 = k_rot.narrow(2, half_dim, half_dim)?;

    // q_rot_out = [c * q1 - s * q2, s * q1 + c * q2]
    let q_rot_1 = (q1.broadcast_mul(cos)? - q2.broadcast_mul(sin)?)?;
    let q_rot_2 = (q1.broadcast_mul(sin)? + q2.broadcast_mul(cos)?)?;
    let q_rot_out = Tensor::cat(&[&q_rot_1, &q_rot_2], 2)?;

    let k_rot_1 = (k1.broadcast_mul(cos)? - k2.broadcast_mul(sin)?)?;
    let k_rot_2 = (k1.broadcast_mul(sin)? + k2.broadcast_mul(cos)?)?;
    let k_rot_out = Tensor::cat(&[&k_rot_1, &k_rot_2], 2)?;

    let q_final = Tensor::cat(&[&q_rot_out, &q_pass], 2)?;
    let k_final = Tensor::cat(&[&k_rot_out, &k_pass], 2)?;

    Ok((q_final, k_final))
}

fn linear_2d(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
    let in_dims = x.dims();
    let last_dim = in_dims[in_dims.len() - 1];
    let prefix_len: usize = in_dims[..in_dims.len() - 1].iter().product();
    let x_flat = x.contiguous()?.reshape((prefix_len, last_dim))?;
    let w_t = weight.t()?.contiguous()?;
    let mut out_flat = x_flat.matmul(&w_t)?;
    if let Some(b) = bias {
        out_flat = out_flat.broadcast_add(b)?;
    }
    let mut out_shape = in_dims[..in_dims.len() - 1].to_vec();
    out_shape.push(out_flat.dim(candle_core::D::Minus1)?);
    out_flat.reshape(out_shape)
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let var = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (var + eps)?.sqrt()?.recip()?;
    let normed = x_f32.broadcast_mul(&norm)?.to_dtype(orig_dtype)?;
    normed.broadcast_mul(&weight.to_dtype(orig_dtype)?)
}

fn silu(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sig = candle_nn::ops::sigmoid(&x_f32)?;
    let out = x_f32.mul(&sig)?.to_dtype(orig_dtype)?;
    Ok(out)
}

/// TokenRefiner block weights
pub struct TokenRefinerBlockWeights {
    pub norm1: Tensor,
    pub qkv_w: Tensor,
    pub qn_w: Tensor,
    pub kn_w: Tensor,
    pub out_w: Tensor,
    pub norm2: Tensor,
    pub fc1_w: Tensor,
    pub fc2_w: Tensor,
}

/// Returns true when the host/unified-memory pool has >= 64 GiB RAM (e.g. 128 GB DGX Spark GB10)
/// so the 50-block DiT can keep pre-converted signed BF16 weights (`~38.5 GB`) resident in memory
/// instead of re-allocating and converting 200 INT8 weight matrices (`~135 GB` of temporary buffers)
/// on every single ODE denoising step.
fn should_preconvert_bf16_weights() -> bool {
    if let Ok(val) = std::env::var("RTI_PREDEQUANT_BF16") {
        let v = val.trim().to_ascii_lowercase();
        if v == "1" || v == "true" || v == "yes" {
            return true;
        }
        if v == "0" || v == "false" || v == "no" {
            return false;
        }
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        // >= 64 GiB unified/system memory (DGX Spark GB10 has ~120 GiB)
                        return kb >= 64 * 1024 * 1024;
                    }
                }
            }
        }
    }
    false
}

/// INT8 ConvRot linear weight kept resident on the GPU as raw two's-complement bytes (`U8 [out, in]`)
/// on 32 GB discrete GPUs, or pre-converted once to signed `BF16` (`[out, in]`) on >=64 GB unified-memory
/// systems (such as the 128 GB NVIDIA GB10 on DGX Spark) to eliminate ~135 GB/step of temporary dequantization traffic.
pub struct Int8Linear {
    pub w_u8: Option<Tensor>,
    pub w_signed_bf16: Option<Tensor>,
    pub scale_row: Tensor,
}

impl Int8Linear {
    fn load(sf: &SafeTensorsFile, w_key: &str, s_key: &str, device: &Device) -> CandleResult<Self> {
        let w_u8 = sf.load_raw_u8(w_key, device)?;
        let out_features = w_u8.dim(0)?;
        let scale_row = sf.load_tensor(s_key, device, DType::F32)?.reshape((1, out_features))?;
        if should_preconvert_bf16_weights() {
            let w_bf16 = w_u8.to_dtype(DType::BF16)?;
            let is_neg = w_u8.ge(128u8)?;
            drop(w_u8);
            let w_signed = is_neg.where_cond(&w_bf16.affine(1.0, -256.0)?, &w_bf16)?;
            drop(w_bf16);
            drop(is_neg);
            Ok(Self {
                w_u8: None,
                w_signed_bf16: Some(w_signed),
                scale_row,
            })
        } else {
            Ok(Self {
                w_u8: Some(w_u8),
                w_signed_bf16: None,
                scale_row,
            })
        }
    }

    /// Computes `x @ (W_int8 * scale)^T` for 2D `x: [N, in]`.
    /// The integer weights are converted to BF16 exactly (|w| <= 128 is representable), the matmul runs
    /// on integer-valued BF16 weights, and the per-output-channel scale is applied to the FP32 output.
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let dtype = x.dtype();
        let out = if let Some(ref w_signed) = self.w_signed_bf16 {
            if w_signed.dtype() == dtype {
                x.matmul(&w_signed.t()?)?
            } else {
                let w_cast = w_signed.to_dtype(dtype)?;
                x.matmul(&w_cast.t()?)?
            }
        } else if let Some(ref w_u8) = self.w_u8 {
            let w = w_u8.to_dtype(dtype)?;
            let is_neg = w_u8.ge(128u8)?;
            let w_signed = is_neg.where_cond(&w.affine(1.0, -256.0)?, &w)?;
            drop(w);
            let res = x.matmul(&w_signed.t()?)?;
            drop(w_signed);
            res
        } else {
            return Err(candle_core::Error::Msg("Int8Linear missing weights".into()));
        };
        out.to_dtype(DType::F32)?.broadcast_mul(&self.scale_row)?.to_dtype(dtype)
    }
}

/// MiniMax DiT Block weights (attention/MLP projections INT8-resident, dequantized per use)
pub struct MiniMaxDiTBlockWeights {
    pub adaln_wt: Tensor,
    pub adaln_b: Tensor,
    pub norm1_w: Tensor,
    pub norm2_w: Tensor,
    pub q_norm_w: Tensor,
    pub k_norm_w: Tensor,
    pub qkv: Int8Linear,
    pub out: Int8Linear,
    pub fc1: Int8Linear,
    pub fc2: Int8Linear,
}

/// Complete MiniMax DiT Model in Rust Candle
pub struct MiniMaxDiT {
    pub adaln_t_table: Tensor,
    pub inv_freq: Tensor,
    pub video_patch_proj_w: Tensor,
    pub video_patch_proj_b: Tensor,
    pub audio_patch_proj_w: Tensor,
    pub audio_patch_proj_b: Tensor,
    pub condition_proj_w: Tensor,
    pub condition_proj_b: Tensor,
    pub refiner_final_norm: Tensor,
    pub final_norm_w: Tensor,
    pub final_adaln_w: Tensor,
    pub final_adaln_b: Tensor,
    pub final_video_out_w: Tensor,
    pub final_video_out_b: Tensor,
    pub final_audio_out_w: Tensor,
    pub final_audio_out_b: Tensor,
    pub tr_blocks: Vec<TokenRefinerBlockWeights>,
    pub blocks: Vec<MiniMaxDiTBlockWeights>,
    pub h_256: Tensor,
}

impl MiniMaxDiT {
    /// Loads MiniMax DiT weights from SafeTensors onto CUDA device
    pub fn load(path: &Path, device: &Device, dtype: DType) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!("[RTI Pure Rust DiT] Loading MiniMax DiT SafeTensors weights from {:?} onto {:?}...", path, device);

        let sf = SafeTensorsFile::open(path)?;

        let adaln_t_table = sf.load_tensor("adaln_t_table", device, DType::F32)?;
        let inv_freq = sf.load_tensor("rope.inv_freq", device, DType::F32)?;

        // Keep input/output patch projections in FP32 to match upstream reference precision
        let video_patch_proj_w = sf.load_tensor("video_patch_proj.weight", device, DType::F32)?;
        let video_patch_proj_b = sf.load_tensor("video_patch_proj.bias", device, DType::F32)?;
        let audio_patch_proj_w = sf.load_tensor("audio_patch_proj.weight", device, DType::F32)?;
        let audio_patch_proj_b = sf.load_tensor("audio_patch_proj.bias", device, DType::F32)?;

        let condition_proj_w = sf.load_tensor("condition_proj.weight", device, dtype)?;
        let condition_proj_b = sf.load_tensor("condition_proj.bias", device, dtype)?;
        let refiner_final_norm = sf.load_tensor("token_refiner.final_norm.weight", device, dtype)?;

        let final_norm_w = sf.load_tensor("final_layer.norm.weight", device, dtype)?;
        let final_adaln_w = sf.load_tensor("final_layer.adaln_proj.linear.weight", device, DType::F32)?;
        let final_adaln_b = sf.load_tensor("final_layer.adaln_proj.linear.bias", device, DType::F32)?;
        let final_video_out_w = sf.load_tensor("final_layer.video_out.weight", device, DType::F32)?;
        let final_video_out_b = sf.load_tensor("final_layer.video_out.bias", device, DType::F32)?;
        let final_audio_out_w = sf.load_tensor("final_layer.audio_out.weight", device, DType::F32)?;
        let final_audio_out_b = sf.load_tensor("final_layer.audio_out.bias", device, DType::F32)?;

        let mut tr_blocks = Vec::with_capacity(2);
        for b in 0..2 {
            let p = format!("token_refiner.blocks.{}.", b);
            tr_blocks.push(TokenRefinerBlockWeights {
                norm1: sf.load_tensor(&format!("{}norm1.weight", p), device, dtype)?,
                qkv_w: sf.load_tensor(&format!("{}attn.qkv_proj.weight", p), device, dtype)?,
                qn_w: sf.load_tensor(&format!("{}attn.q_norm.weight", p), device, dtype)?,
                kn_w: sf.load_tensor(&format!("{}attn.k_norm.weight", p), device, dtype)?,
                out_w: sf.load_tensor(&format!("{}attn.out_proj.weight", p), device, dtype)?,
                norm2: sf.load_tensor(&format!("{}norm2.weight", p), device, dtype)?,
                fc1_w: sf.load_tensor(&format!("{}mlp.fc1.weight", p), device, dtype)?,
                fc2_w: sf.load_tensor(&format!("{}mlp.fc2.weight", p), device, dtype)?,
            });
        }

        println!("[RTI Pure Rust DiT] Loading 50 Transformer blocks with INT8-resident ConvRot weights (dequantized per use)...");
        let mut blocks = Vec::with_capacity(50);
        for i in 0..50 {
            let p = format!("blocks.{}.", i);
            let load_int8 = |name: &str| -> CandleResult<Int8Linear> {
                Int8Linear::load(&sf, &format!("{}{}.weight", p, name), &format!("{}{}.weight_scale", p, name), device)
            };
            let adaln_w = sf.load_tensor(&format!("{}adaln_proj.linear.weight", p), device, DType::F32)?;
            let adaln_wt = adaln_w.t()?.contiguous()?;
            drop(adaln_w);

            blocks.push(MiniMaxDiTBlockWeights {
                adaln_wt,
                adaln_b: sf.load_tensor(&format!("{}adaln_proj.linear.bias", p), device, DType::F32)?,
                norm1_w: sf.load_tensor(&format!("{}norm1.weight", p), device, dtype)?,
                norm2_w: sf.load_tensor(&format!("{}norm2.weight", p), device, dtype)?,
                q_norm_w: sf.load_tensor(&format!("{}attn.q_norm.weight", p), device, dtype)?,
                k_norm_w: sf.load_tensor(&format!("{}attn.k_norm.weight", p), device, dtype)?,
                qkv: load_int8("attn.qkv_proj")?,
                out: load_int8("attn.out_proj")?,
                fc1: load_int8("mlp.fc1")?,
                fc2: load_int8("mlp.fc2")?,
            });
        }

        let h_256 = build_hadamard_matrix(256, device, dtype)?;
        println!("[RTI Pure Rust DiT] Loaded in {:.2?}!", t0.elapsed());

        Ok(Self {
            adaln_t_table,
            inv_freq,
            video_patch_proj_w,
            video_patch_proj_b,
            audio_patch_proj_w,
            audio_patch_proj_b,
            condition_proj_w,
            condition_proj_b,
            refiner_final_norm,
            final_norm_w,
            final_adaln_w,
            final_adaln_b,
            final_video_out_w,
            final_video_out_b,
            final_audio_out_w,
            final_audio_out_b,
            tr_blocks,
            blocks,
            h_256,
        })
    }

    /// Refines Qwen text embeddings through the 2-block TokenRefiner
    pub fn refine_text(&self, text_5120: &Tensor) -> CandleResult<Tensor> {
        let dtype = text_5120.dtype();
        let mut h = linear_2d(text_5120, &self.condition_proj_w, Some(&self.condition_proj_b))?;
        let s = h.dim(1)?;
        let heads = 56;
        let head_dim = 128;
        let scale = 1.0 / (head_dim as f64).sqrt();

        for b in &self.tr_blocks {
            let h_norm = rms_norm(&h, &b.norm1, 1e-5)?;
            let qkv = linear_2d(&h_norm, &b.qkv_w, None)?.reshape((1, s, 3, heads, head_dim))?;

            let q_raw = qkv.get_on_dim(2, 0)?;
            let k_raw = qkv.get_on_dim(2, 1)?;
            let v_raw = qkv.get_on_dim(2, 2)?;

            let q = rms_norm(&q_raw, &b.qn_w, 1e-5)?.transpose(1, 2)?.contiguous()?; // [1, 56, S, 128]
            let k = rms_norm(&k_raw, &b.kn_w, 1e-5)?.transpose(1, 2)?.contiguous()?; // [1, 56, S, 128]
            let v = v_raw.transpose(1, 2)?.contiguous()?; // [1, 56, S, 128]

            let q_scaled = (q * scale)?.contiguous()?;
            let k_trans = k.transpose(2, 3)?.contiguous()?;
            let scores = q_scaled.matmul(&k_trans)?.to_dtype(DType::F32)?; // [1, 56, S, S]
            let attn_weights = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
            let attn_out = attn_weights.matmul(&v)?; // [1, 56, S, 128]
            let attn_flat = attn_out.transpose(1, 2)?.contiguous()?.reshape((1, s, heads * head_dim))?;

            h = (h + linear_2d(&attn_flat, &b.out_w, None)?)?;

            let h_norm2 = rms_norm(&h, &b.norm2, 1e-5)?;
            let fc1_out = linear_2d(&h_norm2, &b.fc1_w, None)?;
            let inner_dim = fc1_out.dim(candle_core::D::Minus1)? / 2;
            let gate = fc1_out.narrow(candle_core::D::Minus1, 0, inner_dim)?;
            let up = fc1_out.narrow(candle_core::D::Minus1, inner_dim, inner_dim)?;
            let act = (silu(&gate)? * up)?;
            let mlp_out = linear_2d(&act, &b.fc2_w, None)?;

            h = (h + mlp_out)?;
        }

        rms_norm(&h, &self.refiner_final_norm, 1e-5)
    }

    /// Executes one flow-matching forward denoising step returning (video_velocity, audio_velocity)
    pub fn forward_step(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        refined_text: &Tensor,
        device: &Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        self.forward_step_with_offset(video_latents, audio_latents, sigma_val, refined_text, 0.0, device)
    }

    /// Executes one flow-matching forward denoising step with temporal offset returning (video_velocity, audio_velocity)
    pub fn forward_step_with_offset(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        refined_text: &Tensor,
        time_offset: f64,
        device: &Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        self.forward_step_with_audio_sigma(
            video_latents,
            audio_latents,
            sigma_val,
            None,
            refined_text,
            time_offset,
            device,
        )
    }

    /// Interpolates the low-rank AdaLN timestep curve `adaln_t_table` for each unique normalized timestep `t = 1 - sigma`.
    fn interpolate_time_embeddings(&self, unique_t: &[f64]) -> CandleResult<Tensor> {
        let table_rows = self.adaln_t_table.dim(0)?;
        let mut t_embs = Vec::with_capacity(unique_t.len());
        for &t_val in unique_t {
            let pos_curve = (t_val.clamp(0.0, 1.0) * (table_rows - 1) as f64) as f32;
            let i0 = (pos_curve.floor() as usize).min(table_rows - 2);
            let frac = pos_curve - i0 as f32;
            let row0 = self.adaln_t_table.get(i0)?;
            let row1 = self.adaln_t_table.get(i0 + 1)?;
            let diff = (&row1 - &row0)?;
            t_embs.push((&row0 + (diff * frac as f64)?)?);
        }
        Tensor::stack(&t_embs, 0)
    }

    /// Evaluates the 50 DiT blocks and FinalLayer over a packed sequence `[S, 5376]`, returning `(v_pred_video, v_pred_audio)`.
    #[allow(clippy::too_many_arguments)]
    fn run_blocks_and_final(
        &self,
        mut h: Tensor,
        pos_ids: &Tensor,
        t_emb_all: &Tensor,
        unique_t_len: usize,
        mod_segments: &[(usize, usize, usize)],
        video_seg_start: usize,
        s_video: usize,
        t_row_v: usize,
        audio_seg_start: usize,
        s_audio: usize,
        t_row_a: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        audio_t: usize,
        dtype: DType,
    ) -> CandleResult<(Tensor, Tensor)> {
        let total_seq = h.dim(0)?;
        let (cos, sin) = build_3d_rope_table(pos_ids, &self.inv_freq, dtype)?;

        let heads = 56;
        let head_dim = 128;
        let scale = 1.0 / (head_dim as f64).sqrt();

        for block in &self.blocks {
            let m = t_emb_all.dim(0)?;
            let adaln_out = t_emb_all
                .matmul(&block.adaln_wt)?
                .broadcast_add(&block.adaln_b)?
                .reshape((m * 3, 6, 5376))?
                .to_dtype(dtype)?;

            let shift_msa = adaln_out.get_on_dim(1, 0)?;
            let scale_msa = adaln_out.get_on_dim(1, 1)?;
            let gate_msa = adaln_out.get_on_dim(1, 2)?;
            let shift_mlp = adaln_out.get_on_dim(1, 3)?;
            let scale_mlp = adaln_out.get_on_dim(1, 4)?;
            let gate_mlp = adaln_out.get_on_dim(1, 5)?;

            let h_norm1 = rms_norm(&h, &block.norm1_w, 1e-5)?;
            let mut h_mod_vec = Vec::with_capacity(mod_segments.len());
            for &(start, end, mod_row) in mod_segments {
                let seg = h_norm1.narrow(0, start, end - start)?;
                let sc = scale_msa.get(mod_row)?;
                let sh = shift_msa.get(mod_row)?;
                h_mod_vec.push(seg.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?);
            }
            let h_mod = Tensor::cat(&h_mod_vec.iter().collect::<Vec<_>>(), 0)?;

            let qkv_rot = rotate_activation(&h_mod, &self.h_256, 256)?;
            let qkv = block.qkv.forward(&qkv_rot)?;
            let q_raw = qkv.narrow(1, 0, heads * head_dim)?;
            let k_raw = qkv.narrow(1, heads * head_dim, heads * head_dim)?;
            let v_raw = qkv.narrow(1, 2 * heads * head_dim, heads * head_dim)?;

            let (q_rot, k_rot) = apply_split_half_rope(&q_raw, &k_raw, &cos, &sin, &block.q_norm_w, &block.k_norm_w)?;
            let v = v_raw.reshape((total_seq, heads, head_dim))?;

            let q_t = q_rot.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
            let k_t = k_rot.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
            let v_t = v.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;

            let q_scaled = (q_t * scale)?.contiguous()?;
            let k_trans = k_t.transpose(2, 3)?.contiguous()?;
            let attn_out = blocked_attention(&q_scaled, &k_trans, &v_t, heads, total_seq, dtype)?;
            let attn_flat = attn_out
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((total_seq, heads * head_dim))?;

            let attn_rot = rotate_activation(&attn_flat, &self.h_256, 256)?;
            let attn_proj = block.out.forward(&attn_rot)?;

            let mut h_attn_vec = Vec::with_capacity(mod_segments.len());
            for &(start, end, mod_row) in mod_segments {
                let x_seg = h.narrow(0, start, end - start)?;
                let proj_seg = attn_proj.narrow(0, start, end - start)?;
                let g = gate_msa.get(mod_row)?;
                h_attn_vec.push((x_seg + proj_seg.broadcast_mul(&g)?)?);
            }
            h = Tensor::cat(&h_attn_vec.iter().collect::<Vec<_>>(), 0)?;

            let h_norm2 = rms_norm(&h, &block.norm2_w, 1e-5)?;
            let mut h_mlp_vec = Vec::with_capacity(mod_segments.len());
            for &(start, end, mod_row) in mod_segments {
                let seg = h_norm2.narrow(0, start, end - start)?;
                let sc = scale_mlp.get(mod_row)?;
                let sh = shift_mlp.get(mod_row)?;
                h_mlp_vec.push(seg.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?);
            }
            let h_mlp_mod = Tensor::cat(&h_mlp_vec.iter().collect::<Vec<_>>(), 0)?;

            let fc1_rot = rotate_activation(&h_mlp_mod, &self.h_256, 256)?;
            let fc1_out = block.fc1.forward(&fc1_rot)?;
            let inner_dim = fc1_out.dim(1)? / 2;
            let gate = fc1_out.narrow(1, 0, inner_dim)?;
            let up = fc1_out.narrow(1, inner_dim, inner_dim)?;
            let mlp_act = (silu(&gate)? * up)?;

            let fc2_rot = rotate_activation(&mlp_act, &self.h_256, 256)?;
            let mlp_out = block.fc2.forward(&fc2_rot)?;

            let mut h_final_vec = Vec::with_capacity(mod_segments.len());
            for &(start, end, mod_row) in mod_segments {
                let x_seg = h.narrow(0, start, end - start)?;
                let out_seg = mlp_out.narrow(0, start, end - start)?;
                let g = gate_mlp.get(mod_row)?;
                h_final_vec.push((x_seg + out_seg.broadcast_mul(&g)?)?);
            }
            h = Tensor::cat(&h_final_vec.iter().collect::<Vec<_>>(), 0)?;
        }

        let fin_adaln = linear_2d(t_emb_all, &self.final_adaln_w, Some(&self.final_adaln_b))?
            .reshape((unique_t_len, 2, 5376))?;
        let shift = fin_adaln.get_on_dim(1, 0)?;
        let scale = fin_adaln.get_on_dim(1, 1)?;

        let video_h = h.narrow(0, video_seg_start, s_video)?;
        let video_norm = rms_norm(&video_h, &self.final_norm_w, 1e-5)?.to_dtype(DType::F32)?;
        let sc_v = scale.get(t_row_v)?;
        let sh_v = shift.get(t_row_v)?;
        let h_fin_v = video_norm.broadcast_mul(&(sc_v + 1.0)?)?.broadcast_add(&sh_v)?;
        let video_out = linear_2d(&h_fin_v, &self.final_video_out_w, Some(&self.final_video_out_b))?;
        let v_pred_video = unpatchify_video(&video_out, t_lat, h_lat / 2, w_lat / 2, 24)?.to_dtype(dtype)?;

        let audio_h = h.narrow(0, audio_seg_start, s_audio)?;
        let audio_norm = rms_norm(&audio_h, &self.final_norm_w, 1e-5)?.to_dtype(DType::F32)?;
        let sc_a = scale.get(t_row_a)?;
        let sh_a = shift.get(t_row_a)?;
        let h_fin_a = audio_norm.broadcast_mul(&(sc_a + 1.0)?)?.broadcast_add(&sh_a)?;
        let audio_out = linear_2d(&h_fin_a, &self.final_audio_out_w, Some(&self.final_audio_out_b))?;
        let v_pred_audio = unpack_audio(&audio_out, 2, audio_t, 32)?.to_dtype(dtype)?;

        Ok((v_pred_video, v_pred_audio))
    }

    /// Executes one flow-matching forward denoising step with explicit audio sigma override.
    pub fn forward_step_with_audio_sigma(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        audio_sigma_override: Option<f64>,
        refined_text: &Tensor,
        time_offset: f64,
        device: &Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        let dtype = video_latents.dtype();
        let dims = video_latents.dims();
        let (_b, _c, t_lat, h_lat, w_lat) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let audio_t = audio_latents.dim(candle_core::D::Minus1)?;

        let video_patches = patchify_video(&video_latents.to_dtype(DType::F32)?)?;
        let vp_wt = self.video_patch_proj_w.t()?.contiguous()?;
        let video_embed = video_patches
            .matmul(&vp_wt)?
            .broadcast_add(&self.video_patch_proj_b)?
            .to_dtype(dtype)?;

        let audio_rows = pack_audio(&audio_latents.to_dtype(DType::F32)?)?;
        let ap_wt = self.audio_patch_proj_w.t()?.contiguous()?;
        let audio_embed = audio_rows
            .matmul(&ap_wt)?
            .broadcast_add(&self.audio_patch_proj_b)?
            .to_dtype(dtype)?;

        let s_text = refined_text.dim(1)?;
        let s_audio = audio_embed.dim(0)?;
        let s_video = video_embed.dim(0)?;

        let text_flat = refined_text.get(0)?;
        let h = Tensor::cat(&[&text_flat, &audio_embed, &video_embed], 0)?;

        let (_, w_bounds) = frame_grid(h_lat, w_lat);
        let pos_ids = build_position_ids_with_offset(s_text, audio_t, w_bounds, t_lat, h_lat, w_lat, time_offset, device)?;

        let shift_v = 12.0f64;
        let shift_a = 3.0f64;
        let sigma_v = sigma_val.max(1e-6);
        let t_v = 1.0 - sigma_v;
        let sigma_a = audio_sigma_override
            .unwrap_or_else(|| time_shift_sigma(sigma_v, shift_v, shift_a))
            .clamp(0.0, 1.0);
        let t_a = 1.0 - sigma_a;

        let unique_t = if (t_v - t_a).abs() < 1e-6 {
            vec![t_v]
        } else if t_v < t_a {
            vec![t_v, t_a]
        } else {
            vec![t_a, t_v]
        };

        let t_row_v = unique_t.iter().position(|&x| (x - t_v).abs() < 1e-6).unwrap_or(0);
        let t_row_a = unique_t.iter().position(|&x| (x - t_a).abs() < 1e-6).unwrap_or(0);
        let t_emb_all = self.interpolate_time_embeddings(&unique_t)?;

        let mod_segments = [
            (0, s_text, t_row_v * 3 + 1),
            (s_text, s_text + s_audio, t_row_a * 3 + 2),
            (s_text + s_audio, s_text + s_audio + s_video, t_row_v * 3 + 0),
        ];

        self.run_blocks_and_final(
            h,
            &pos_ids,
            &t_emb_all,
            unique_t.len(),
            &mod_segments,
            s_text + s_audio,
            s_video,
            t_row_v,
            s_text,
            s_audio,
            t_row_a,
            t_lat,
            h_lat,
            w_lat,
            audio_t,
            dtype,
        )
    }

    /// Executes one flow-matching forward step using the full upstream `PackedLayout`
    /// (`[text | cond / cond_audio / ref_img / ref_audio | audio | video]`) from `comfy/ldm/minimax/model.py`.
    /// Keyframe and reference condition rows are pinned at `VISUAL_COND_TIMESTEP = 0.999` (`SEG_TAG = 0`)
    /// and `AUDIO_COND_TIMESTEP = 1.0` (`SEG_TAG = 2`) and are never denoised or overwritten.
    pub fn forward_step_packed(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        refined_text: &Tensor,
        cond: &MiniMaxPackedConditioning,
        device: &Device,
    ) -> CandleResult<(Tensor, Tensor)> {
        if cond.keyframes.is_empty() && cond.refs.is_empty() && cond.text_token_tags.is_none() {
            return self.forward_step(video_latents, audio_latents, sigma_val, refined_text, device);
        }

        let dtype = video_latents.dtype();
        let dims = video_latents.dims();
        let (_b, _c, t_lat, h_lat, w_lat) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let audio_t = audio_latents.dim(candle_core::D::Minus1)?;
        let s_text = refined_text.dim(1)?;

        let vp_wt = self.video_patch_proj_w.t()?.contiguous()?;
        let ap_wt = self.audio_patch_proj_w.t()?.contiguous()?;

        let project_video_patches = |patches: &Tensor| -> CandleResult<Tensor> {
            patches
                .matmul(&vp_wt)?
                .broadcast_add(&self.video_patch_proj_b)?
                .to_dtype(dtype)
        };
        let project_video = |lat: &Tensor| -> CandleResult<Tensor> {
            let patches = patchify_video(&lat.to_dtype(DType::F32)?)?;
            project_video_patches(&patches)
        };
        let project_cond_video = |lat: &Tensor| -> CandleResult<Tensor> {
            let patches = patchify_video(&lat.to_dtype(DType::F32)?)?;
            // Match upstream `_cond_video_rows` condition noise augmentation (`VISUAL_COND_TIMESTEP = 0.999`)
            let noise = Tensor::randn(0.0f32, 1.0f32, patches.dims(), device)?;
            let aug_patches = ((&patches * VISUAL_COND_TIMESTEP)? + (&noise * (1.0 - VISUAL_COND_TIMESTEP))?)?;
            project_video_patches(&aug_patches)
        };
        let project_audio = |lat: &Tensor| -> CandleResult<Tensor> {
            let rows = pack_audio(&lat.to_dtype(DType::F32)?)?;
            rows.matmul(&ap_wt)?
                .broadcast_add(&self.audio_patch_proj_b)?
                .to_dtype(dtype)
        };

        let (f_grid, w_bounds) = frame_grid(h_lat, w_lat);
        let frame_rows = f_grid.len();

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SegKind {
            Text,
            Cond,
            CondAudio,
            RefImg,
            RefAudio,
            Audio,
            Video,
        }
        impl SegKind {
            fn tag(self) -> usize {
                match self {
                    SegKind::Text => 1,
                    SegKind::Cond | SegKind::RefImg | SegKind::Video => 0,
                    SegKind::CondAudio | SegKind::RefAudio | SegKind::Audio => 2,
                }
            }
        }

        let mut h_pieces: Vec<Tensor> = Vec::new();
        let mut segments: Vec<(usize, usize, SegKind)> = Vec::new();
        let mut coords: Vec<f32> = Vec::new();
        let mut row = 0usize;

        // 1. Text segment
        h_pieces.push(refined_text.get(0)?);
        segments.push((row, row + s_text, SegKind::Text));
        for i in 0..s_text {
            coords.push(i as f32);
            coords.push(0.0f32);
            coords.push(0.0f32);
        }
        row += s_text;

        // Reference span sum determines where target `cursor` begins
        let mut cursor = s_text as f64;
        for r in &cond.refs {
            match r {
                MiniMaxRefCond::Image { .. } => cursor += 1.0,
                MiniMaxRefCond::Audio { audio_latent } => {
                    cursor += audio_latent.dim(candle_core::D::Minus1)? as f64;
                }
            }
        }

        // 2. Keyframe segments (`fl2va` / `AddGuide`) anchored on target `cursor` timeline
        for kf in &cond.keyframes {
            let cond_t = cursor + FRAME_RESCALE * (kf.resolved_frame_index as f64);
            if let Some(ref v_lat) = kf.video_latent {
                let vt = v_lat.dim(2)?;
                let n = vt * frame_rows;
                h_pieces.push(project_cond_video(v_lat)?);
                segments.push((row, row + n, SegKind::Cond));
                for t_val in video_t_grid(vt, cond_t) {
                    for patch in &f_grid {
                        coords.push(t_val as f32);
                        coords.push(patch[0] as f32);
                        coords.push(patch[1] as f32);
                    }
                }
                row += n;
            }
            if let Some(ref a_lat) = kf.audio_latent {
                let rt = a_lat.dim(candle_core::D::Minus1)?;
                if rt > 0 {
                    let n = rt * 2;
                    h_pieces.push(project_audio(a_lat)?);
                    segments.push((row, row + n, SegKind::CondAudio));
                    for i in 0..rt {
                        coords.push((cond_t + i as f64) as f32);
                        coords.push(0.0f32);
                        coords.push(w_bounds.0 as f32);
                    }
                    for i in 0..rt {
                        coords.push((cond_t + i as f64) as f32);
                        coords.push(0.0f32);
                        coords.push(w_bounds.1 as f32);
                    }
                    row += n;
                }
            }
        }

        // 3. Reference segments (`ref2va`) packed from `s_text` up to `cursor`
        let mut ref_cursor = s_text as f64;
        for r in &cond.refs {
            match r {
                MiniMaxRefCond::Image { latent } => {
                    let r_h = latent.dim(3)?;
                    let r_w = latent.dim(4)?;
                    let (r_frame, _) = frame_grid(r_h, r_w);
                    let n = r_frame.len();
                    h_pieces.push(project_cond_video(latent)?);
                    segments.push((row, row + n, SegKind::RefImg));
                    for patch in &r_frame {
                        coords.push(ref_cursor as f32);
                        coords.push(patch[0] as f32);
                        coords.push(patch[1] as f32);
                    }
                    row += n;
                    ref_cursor += 1.0;
                }
                MiniMaxRefCond::Audio { audio_latent } => {
                    let rt = audio_latent.dim(candle_core::D::Minus1)?;
                    if rt > 0 {
                        let n = rt * 2;
                        h_pieces.push(project_audio(audio_latent)?);
                        segments.push((row, row + n, SegKind::RefAudio));
                        for i in 0..rt {
                            coords.push((ref_cursor + i as f64) as f32);
                            coords.push(0.0f32);
                            coords.push(w_bounds.0 as f32);
                        }
                        for i in 0..rt {
                            coords.push((ref_cursor + i as f64) as f32);
                            coords.push(0.0f32);
                            coords.push(w_bounds.1 as f32);
                        }
                        row += n;
                    }
                    ref_cursor += rt as f64;
                }
            }
        }

        // 4. Target audio segment
        let audio_seg_start = row;
        let s_audio = audio_t * 2;
        h_pieces.push(project_audio(audio_latents)?);
        segments.push((row, row + s_audio, SegKind::Audio));
        for i in 0..audio_t {
            coords.push((cursor + i as f64) as f32);
            coords.push(0.0f32);
            coords.push(w_bounds.0 as f32);
        }
        for i in 0..audio_t {
            coords.push((cursor + i as f64) as f32);
            coords.push(0.0f32);
            coords.push(w_bounds.1 as f32);
        }
        row += s_audio;

        // 5. Target video segment
        let video_seg_start = row;
        let s_video = t_lat * frame_rows;
        h_pieces.push(project_video(video_latents)?);
        segments.push((row, row + s_video, SegKind::Video));
        for t_val in video_t_grid(t_lat, cursor) {
            for patch in &f_grid {
                coords.push(t_val as f32);
                coords.push(patch[0] as f32);
                coords.push(patch[1] as f32);
            }
        }
        row += s_video;

        let total_seq = row;
        let h_refs: Vec<&Tensor> = h_pieces.iter().collect();
        let h = Tensor::cat(&h_refs, 0)?;
        let pos_ids = Tensor::from_vec(coords, (total_seq, 3), device)?;

        let shift_v = 12.0f64;
        let shift_a = 3.0f64;
        let sigma_v = sigma_val.max(1e-6);
        let t_v = 1.0 - sigma_v;
        let sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a).clamp(0.0, 1.0);
        let t_a = 1.0 - sigma_a;
        let t_cond_v = t_v.max(VISUAL_COND_TIMESTEP);
        let t_cond_a = t_a.max(AUDIO_COND_TIMESTEP);

        let seg_time = |k: SegKind| -> f64 {
            match k {
                SegKind::Text | SegKind::Video => t_v,
                SegKind::Audio => t_a,
                SegKind::Cond | SegKind::RefImg => t_cond_v,
                SegKind::CondAudio | SegKind::RefAudio => t_cond_a,
            }
        };

        let mut unique_t: Vec<f64> = vec![t_v, t_a];
        for &(_a, _b, k) in &segments {
            let tv = seg_time(k);
            if !unique_t.iter().any(|&u| (u - tv).abs() < 1e-6) {
                unique_t.push(tv);
            }
        }
        unique_t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let find_t_row = |tv: f64| -> usize {
            unique_t
                .iter()
                .position(|&x| (x - tv).abs() < 1e-6)
                .unwrap_or(0)
        };
        let t_emb_all = self.interpolate_time_embeddings(&unique_t)?;

        let mut mod_segments: Vec<(usize, usize, usize)> = Vec::new();
        for &(a, b, kind) in &segments {
            let row_base = find_t_row(seg_time(kind)) * 3;
            if kind == SegKind::Text {
                if let Some(ref tags) = cond.text_token_tags {
                    if tags.len() == b - a && !tags.is_empty() {
                        let mut run_start = 0usize;
                        for i in 1..=(b - a) {
                            if i == b - a || tags[i] != tags[run_start] {
                                let tag = tags[run_start].min(2);
                                mod_segments.push((a + run_start, a + i, row_base + tag));
                                run_start = i;
                            }
                        }
                        continue;
                    }
                }
            }
            mod_segments.push((a, b, row_base + kind.tag()));
        }

        self.run_blocks_and_final(
            h,
            &pos_ids,
            &t_emb_all,
            unique_t.len(),
            &mod_segments,
            video_seg_start,
            s_video,
            find_t_row(t_v),
            audio_seg_start,
            s_audio,
            find_t_row(t_a),
            t_lat,
            h_lat,
            w_lat,
            audio_t,
            dtype,
        )
    }
}
