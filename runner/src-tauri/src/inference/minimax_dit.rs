//! Pure Rust implementation of the 50-block 56-head Omni-Modal MiniMaxDiT for MiniMax H3.
//! Evaluates 3D flow-matching denoiser on NVIDIA RTX 5090 using Candle on CUDA.
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::{Path, PathBuf};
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
    /// Optional immutable Shot-0 Sink latent `[1, 24, 1, H, W]` anchored pre-cursor (MovieRoll Sink+Recent).
    pub sink_latent: Option<Tensor>,
    /// Optional event-middle anchor latents `[1, 24, 1, H, W]` attended by shallow blocks only (MovieRoll HieraKV).
    pub mid_anchors: Vec<Tensor>,
    /// MovieRoll P5 context noise sigma (`0.0..=0.25`) applied to clean visual history latents while keeping
    /// AdaLN timestep pinned at `VISUAL_COND_TIMESTEP = 0.999`. `None` uses stock `0.001`.
    pub context_noise_sigma: Option<f64>,
    /// Optional deterministic seed for context noise perturbation so chained rollouts are bit-reproducible.
    pub context_noise_seed: Option<u64>,
    /// MovieRoll HieraKV depth gate: blocks `[0..k)` attend to `{Sink, MidAnchors, Recent}`, then
    /// `MidAnchors` are dropped before block `k` so blocks `[k..50)` attend only to `{Sink, Recent}`.
    pub hierakv_shallow_blocks: Option<usize>,
}

/// MovieRoll P5 context noise perturbation on clean visual condition patches:
/// `noised = (1 - sigma) * clean + sigma * eps`, while caller pins AdaLN timestep at `VISUAL_COND_TIMESTEP` (0.999).
pub fn apply_context_noise_patches(
    patches: &Tensor,
    sigma: f64,
    seed: Option<u64>,
    stream_tag: u64,
    device: &Device,
) -> CandleResult<Tensor> {
    let s = sigma.clamp(0.0, 0.25);
    if s <= 0.0 {
        return Ok(patches.clone());
    }
    let noise = crate::inference::minimax_pipeline::seeded_randn(
        seed,
        0xC07E_5EED_0000_0000u64 ^ stream_tag,
        patches.dims(),
        device,
    )?;
    (patches * (1.0 - s))? + (&noise * s)?
}

/// MovieRoll HieraKV sequence compaction at the shallow->deep block boundary (`_drop_middle_history`).
/// Drops rows `[drop_start..drop_end)` from `h`, `cos`, `sin` and remaps `mod_segments`,
/// `audio_seg_start`, and `video_seg_start` so deeper blocks `[k..50)` attend strictly to `{Sink, Recent}`.
#[allow(clippy::type_complexity)]
pub fn compact_hierakv_sequence(
    h: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    mod_segments: &[(usize, usize, usize)],
    audio_seg_start: usize,
    video_seg_start: usize,
    drop_start: usize,
    drop_end: usize,
) -> CandleResult<(Tensor, Tensor, Tensor, Vec<(usize, usize, usize)>, usize, usize)> {
    let total_seq = h.dim(0)?;
    if drop_end <= drop_start || drop_start >= total_seq {
        return Ok((
            h.clone(),
            cos.clone(),
            sin.clone(),
            mod_segments.to_vec(),
            audio_seg_start,
            video_seg_start,
        ));
    }
    let drop_end = drop_end.min(total_seq);
    let drop_len = drop_end - drop_start;

    let drop_rows = |t: &Tensor| -> CandleResult<Tensor> {
        let mut parts: Vec<Tensor> = Vec::with_capacity(2);
        if drop_start > 0 {
            parts.push(t.narrow(0, 0, drop_start)?);
        }
        if drop_end < total_seq {
            parts.push(t.narrow(0, drop_end, total_seq - drop_end)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 0)?.contiguous()
    };

    let h_new = drop_rows(h)?;
    let cos_new = drop_rows(cos)?;
    let sin_new = drop_rows(sin)?;

    let mut new_segs = Vec::with_capacity(mod_segments.len());
    for &(s, e, mrow) in mod_segments {
        if e <= drop_start {
            new_segs.push((s, e, mrow));
        } else if s >= drop_end {
            new_segs.push((s - drop_len, e - drop_len, mrow));
        } else {
            // Segment partially overlaps dropped range: keep non-dropped prefix/suffix pieces.
            if s < drop_start {
                new_segs.push((s, drop_start, mrow));
            }
            if e > drop_end {
                new_segs.push((drop_start, e - drop_len, mrow));
            }
        }
    }

    let remap_pos = |pos: usize| -> usize {
        if pos >= drop_end {
            pos - drop_len
        } else if pos > drop_start {
            drop_start
        } else {
            pos
        }
    };

    Ok((
        h_new,
        cos_new,
        sin_new,
        new_segs,
        remap_pos(audio_seg_start),
        remap_pos(video_seg_start),
    ))
}

/// Linear time shift for flow-matching sigmas
pub fn time_shift_sigma(sigma: f64, from_shift: f64, to_shift: f64) -> f64 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    (to_shift * base) / (1.0 + (to_shift - 1.0) * base)
}

/// Resolves the audio-stream sigma for packed DiT denoising.
/// When an explicit `audio_sigma_override` is provided (e.g. LightX2V `768p` with `shift_v = 6.0, shift_a = 3.0`),
/// uses that exact sigma instead of assuming the base `shift_v = 12.0 -> shift_a = 3.0` mapping.
pub fn resolve_packed_audio_sigma(sigma_v: f64, audio_sigma_override: Option<f64>) -> f64 {
    audio_sigma_override
        .unwrap_or_else(|| time_shift_sigma(sigma_v, 12.0, 3.0))
        .clamp(0.0, 1.0)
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

/// Query-blocked scaled dot-product attention fallback when FlashAttention-2 is unavailable.
/// `q_scaled`: [1, H, S, D] (already multiplied by 1/sqrt(D)), `k_trans`: [1, H, D, S], `v`: [1, H, S, D].
/// Softmax is accumulated in FP32 per query block so peak memory is O(H * q_block * S) instead of O(H * S^2).
fn blocked_attention(
    q_scaled: &Tensor,
    k_trans: &Tensor,
    v: &Tensor,
    heads: usize,
    total_seq: usize,
    dtype: DType,
    score_budget_bytes: usize,
) -> CandleResult<Tensor> {
    let budget = score_budget_bytes.max(256 << 20);
    let q_block = (budget / (heads * total_seq.max(1) * 4)).clamp(64, total_seq.max(64));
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

/// Hardware-accelerated scaled dot-product attention.
/// Takes `q_shd`, `k_shd`, `v_shd` in `[S, H, D]` layout and returns `[S, H * D]`.
/// Uses fused CUDA FlashAttention-2 (`candle-flash-attn`) when compiled with `--features flash-attn`
/// on compatible CUDA GPUs (zero `[H, S, S]` DRAM materialization, zero transpose copies),
/// falling back gracefully to `blocked_attention` on CPU or non-FlashAttention builds.
#[allow(clippy::too_many_arguments)]
fn fast_sdpa(
    q_shd: &Tensor,
    k_shd: &Tensor,
    v_shd: &Tensor,
    scale: f64,
    heads: usize,
    head_dim: usize,
    total_seq: usize,
    dtype: DType,
    use_flash_attn: bool,
    score_budget_bytes: usize,
) -> CandleResult<Tensor> {
    #[cfg(feature = "flash-attn")]
    if use_flash_attn
        && q_shd.device().is_cuda()
        && matches!(dtype, DType::BF16 | DType::F16)
        && head_dim <= 256
        && head_dim % 8 == 0
    {
        let q_4d = q_shd.contiguous()?.unsqueeze(0)?; // [1, S, H, D]
        let k_4d = k_shd.contiguous()?.unsqueeze(0)?;
        let v_4d = v_shd.contiguous()?.unsqueeze(0)?;
        let out_4d = candle_flash_attn::flash_attn(&q_4d, &k_4d, &v_4d, scale as f32, false)?;
        return out_4d.squeeze(0)?.reshape((total_seq, heads * head_dim));
    }
    let _ = use_flash_attn;

    let q_t = q_shd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
    let k_t = k_shd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
    let v_t = v_shd.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
    let q_scaled = (q_t * scale)?.contiguous()?;
    let k_trans = k_t.transpose(2, 3)?.contiguous()?;
    let attn_out = blocked_attention(
        &q_scaled,
        &k_trans,
        &v_t,
        heads,
        total_seq,
        dtype,
        score_budget_bytes,
    )?;
    attn_out
        .squeeze(0)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((total_seq, heads * head_dim))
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
    if x.device().is_cuda() && x.is_contiguous() {
        let w = if weight.dtype() == orig_dtype && weight.is_contiguous() {
            weight.clone()
        } else {
            weight.to_dtype(orig_dtype)?.contiguous()?
        };
        return candle_nn::ops::rms_norm(x, &w, eps as f32);
    }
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

/// Specification for a single `.safetensors` LoRA adapter with optional step-range gating.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub strength: f64,
    pub start_step: Option<usize>,
    pub end_step: Option<usize>,
}

impl LoraSpec {
    pub fn full(path: PathBuf, strength: f64) -> Self {
        Self {
            path,
            strength,
            start_step: None,
            end_step: None,
        }
    }

    pub fn is_step_gated(&self) -> bool {
        self.start_step.is_some() || self.end_step.is_some()
    }
}

/// Resolved `(lora_A/down key, lora_B/up key, optional alpha key)` inside a SafeTensors archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoraKeys {
    pub a_key: String,
    pub b_key: String,
    pub alpha_key: Option<String>,
}

/// Resolves a LoRA layer's tensor keys in an adapter SafeTensors archive, supporting:
/// - bare `blocks.{i}...` and ComfyUI `diffusion_model.blocks.{i}...` prefixes
/// - `lora_A.weight`/`lora_B.weight` AND `lora_down.weight`/`lora_up.weight` layouts
pub(crate) fn resolve_lora_keys(asf: &SafeTensorsFile, layer_prefix: &str) -> Option<LoraKeys> {
    let dm_prefix = format!("diffusion_model.{}", layer_prefix);
    let prefixes = [layer_prefix, dm_prefix.as_str()];
    let suffixes = [
        ("lora_A.weight", "lora_B.weight"),
        ("lora_down.weight", "lora_up.weight"),
    ];
    for p in prefixes {
        for (sa, sb) in suffixes {
            let a_key = format!("{}.{}", p, sa);
            let b_key = format!("{}.{}", p, sb);
            if asf.contains(&a_key) && asf.contains(&b_key) {
                let alpha_cand = format!("{}.alpha", p);
                let alpha_key = if asf.contains(&alpha_cand) {
                    Some(alpha_cand)
                } else {
                    None
                };
                return Some(LoraKeys {
                    a_key,
                    b_key,
                    alpha_key,
                });
            }
        }
    }
    None
}

/// Resolves a LoRA layer prefix in an adapter SafeTensors archive, checking both the bare
/// `blocks.{i}...` layout (Lakonik `pi-H3`) and the ComfyUI `diffusion_model.blocks.{i}...`
/// layout (LightX2V `MiniMax-H3 Turbo`, `H3_Combat_V2`, `H3-ANIME-LORA`).
#[allow(dead_code)]
pub(crate) fn resolve_lora_prefix(asf: &SafeTensorsFile, layer_prefix: &str) -> Option<String> {
    resolve_lora_keys(asf, layer_prefix).map(|k| {
        k.a_key
            .strip_suffix(".lora_A.weight")
            .or_else(|| k.a_key.strip_suffix(".lora_down.weight"))
            .unwrap_or(&k.a_key)
            .to_string()
    })
}

fn compute_lora_effective_scale(
    asf: &SafeTensorsFile,
    keys: &LoraKeys,
    rank: usize,
    strength: f64,
) -> CandleResult<f64> {
    let base_scale = if let Some(ref alpha_key) = keys.alpha_key {
        let alpha_t = asf.load_tensor(alpha_key, &Device::Cpu, DType::F32)?;
        let alpha_val = alpha_t
            .flatten_all()?
            .to_vec1::<f32>()?
            .first()
            .copied()
            .unwrap_or(rank as f32) as f64;
        alpha_val / (rank as f64)
    } else {
        // ComfyUI `LoRAAdapter.calculate_weight`: absent `.alpha` defaults to scale = 1.0
        1.0
    };
    Ok(base_scale * strength)
}

/// Computes `base_w + (strength * alpha / rank) * (B @ A)` in FP32 and casts back to `dtype`.
/// Used for dense (non-ConvRot) linear weights such as `token_refiner.blocks.{0,1}.*`.
#[allow(dead_code)]
pub(crate) fn merge_dense_lora(
    base_w: Tensor,
    asf: &SafeTensorsFile,
    lora_prefix: &str,
    device: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let keys = resolve_lora_keys(asf, lora_prefix).ok_or_else(|| {
        candle_core::Error::Msg(format!("LoRA keys not found for '{}'", lora_prefix))
    })?;
    merge_dense_loras(base_w, &[(asf, &keys, 1.0)], device, dtype)
}

/// Merges one or more LoRAs onto a dense weight matrix in FP32 and casts back to `dtype`.
pub(crate) fn merge_dense_loras(
    base_w: Tensor,
    adapters: &[(&SafeTensorsFile, &LoraKeys, f64)],
    device: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    if adapters.is_empty() {
        return Ok(base_w);
    }
    let mut acc = base_w.to_dtype(DType::F32)?;
    for &(asf, keys, strength) in adapters {
        if strength.abs() < 1e-8 {
            continue;
        }
        let a_f32 = asf.load_tensor(&keys.a_key, device, DType::F32)?;
        let rank = a_f32.dim(0)?;
        if rank == 0 {
            return Err(candle_core::Error::Msg(format!("LoRA '{}' has rank 0", keys.a_key)));
        }
        let lora_scale = compute_lora_effective_scale(asf, keys, rank, strength)?;
        let b_f32 = asf.load_tensor(&keys.b_key, device, DType::F32)?;
        let mut delta = b_f32.matmul(&a_f32)?;
        if (lora_scale - 1.0).abs() >= 1e-7 {
            delta = (delta * lora_scale)?;
        }
        acc = (acc + delta)?;
    }
    acc.to_dtype(dtype)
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

/// Hardware-detected optimization profile for MiniMax-H3 / pi-H3 inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareOptProfile {
    pub total_mem_gib: u64,
    /// Pre-convert INT8 ConvRot weights, bake per-channel scales, un-rotate Hadamard `H_256`,
    /// and fold LoRA deltas into a single contiguous pre-transposed BF16 matrix (`~38.5 GiB`).
    pub fuse_bf16_unrotated_weights: bool,
    /// Keep loaded DiT / DWD / Audio VAE models resident in GPU/unified memory across takes.
    pub keep_models_resident: bool,
    /// Use fused CUDA FlashAttention-2 (`candle-flash-attn`) when compiled in and running on CUDA.
    pub use_flash_attn: bool,
    /// Per-block FP32 score budget for fallback `blocked_attention`.
    pub attention_score_budget_bytes: usize,
}

fn parse_env_bool(key: &str) -> Option<bool> {
    let raw = std::env::var(key).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Detects total unified/system RAM in GiB on Linux (`/proc/meminfo`, e.g. 121 GiB on DGX Spark GB10).
/// On discrete-GPU hosts (Windows), returns 0 unless overridden so 32 GB discrete GPUs keep INT8-resident weights.
pub fn detect_unified_memory_gib() -> u64 {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb / (1024 * 1024);
                    }
                }
            }
        }
    }
    0
}

pub fn build_hardware_opt_profile(
    total_mem_gib: u64,
    is_cuda: bool,
    auto_unload_models: bool,
    flash_attn_compiled: bool,
    disable_flash_attn: bool,
    fuse_override: Option<bool>,
    resident_override: Option<bool>,
    budget_mib_override: Option<usize>,
) -> HardwareOptProfile {
    let fuse_bf16_unrotated_weights = fuse_override.unwrap_or(total_mem_gib >= 64);
    let keep_models_resident = match resident_override {
        Some(v) => v && !auto_unload_models,
        None => total_mem_gib >= 96 && !auto_unload_models && is_cuda,
    };
    let use_flash_attn = flash_attn_compiled && is_cuda && !disable_flash_attn;
    let budget_mib = budget_mib_override.unwrap_or(if total_mem_gib >= 64 { 4096 } else { 1024 });
    HardwareOptProfile {
        total_mem_gib,
        fuse_bf16_unrotated_weights,
        keep_models_resident,
        use_flash_attn,
        attention_score_budget_bytes: budget_mib.saturating_mul(1024 * 1024),
    }
}

pub fn detect_hardware_opt_profile(device: &Device) -> HardwareOptProfile {
    let total_mem_gib = detect_unified_memory_gib();
    let auto_unload = parse_env_bool("RTI_AUTO_UNLOAD_MODELS").unwrap_or(false);
    let fuse_override = parse_env_bool("RTI_FUSE_BF16_WEIGHTS")
        .or_else(|| parse_env_bool("RTI_PREDEQUANT_BF16"));
    let resident_override = parse_env_bool("RTI_RESIDENT_MODEL_CACHE");
    let disable_flash = parse_env_bool("RTI_DISABLE_FLASH_ATTN").unwrap_or(false);
    let budget_mib = std::env::var("RTI_ATTENTION_BUDGET_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m >= 256);
    build_hardware_opt_profile(
        total_mem_gib,
        device.is_cuda(),
        auto_unload,
        cfg!(feature = "flash-attn"),
        disable_flash,
        fuse_override,
        resident_override,
        budget_mib,
    )
}

/// Low-rank LoRA branch attached to an `Int8Linear` layer.
/// Supports both pre-rotated INT8 ConvRot basis (`a_t` rotated by `H_256`) and unrotated fused BF16
/// basis, as well as optional inclusive/exclusive denoising step gating (`[start_step, end_step)`).
pub struct LoraBranch {
    pub a_rot_t: Tensor,
    pub b_t: Tensor,
    pub scale: f64,
    pub start_step: Option<usize>,
    pub end_step: Option<usize>,
}

impl LoraBranch {
    pub fn is_active(&self, step_idx: usize) -> bool {
        self.start_step.map_or(true, |s| step_idx >= s)
            && self.end_step.map_or(true, |e| step_idx < e)
    }

    pub(crate) fn load_with_options(
        sf: &SafeTensorsFile,
        keys: &LoraKeys,
        strength: f64,
        start_step: Option<usize>,
        end_step: Option<usize>,
        rotate_with_h256: Option<&Tensor>,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let a_f32 = sf.load_tensor(&keys.a_key, device, DType::F32)?;
        let rank = a_f32.dim(0)?;
        if rank == 0 {
            return Err(candle_core::Error::Msg(format!("LoRA '{}' has rank 0", keys.a_key)));
        }
        let scale = compute_lora_effective_scale(sf, keys, rank, strength)?;
        let a_basis = if let Some(h_256_f32) = rotate_with_h256 {
            rotate_activation(&a_f32, h_256_f32, 256)?
        } else {
            a_f32
        };
        let a_rot_t = a_basis.to_dtype(dtype)?.t()?.contiguous()?;
        let b_t = sf.load_tensor(&keys.b_key, device, dtype)?.t()?.contiguous()?;

        Ok(Self {
            a_rot_t,
            b_t,
            scale,
            start_step,
            end_step,
        })
    }

    #[allow(dead_code)]
    pub fn load_convrot(
        sf: &SafeTensorsFile,
        prefix: &str,
        h_256_f32: &Tensor,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let keys = resolve_lora_keys(sf, prefix).ok_or_else(|| {
            candle_core::Error::Msg(format!("LoRA keys not found for '{}'", prefix))
        })?;
        Self::load_with_options(sf, &keys, 1.0, None, None, Some(h_256_f32), device, dtype)
    }

    pub fn forward(&self, x_in: &Tensor) -> CandleResult<Tensor> {
        let dtype = x_in.dtype();
        let a_t = if self.a_rot_t.dtype() == dtype {
            self.a_rot_t.clone()
        } else {
            self.a_rot_t.to_dtype(dtype)?
        };
        let b_t = if self.b_t.dtype() == dtype {
            self.b_t.clone()
        } else {
            self.b_t.to_dtype(dtype)?
        };
        let delta = x_in.matmul(&a_t)?.matmul(&b_t)?;
        if (self.scale - 1.0).abs() < 1e-7 {
            Ok(delta)
        } else {
            delta * self.scale
        }
    }
}

/// INT8 ConvRot linear weight kept resident on the GPU as raw two's-complement bytes (`U8 [out, in]`)
/// on 32 GB discrete GPUs, or algebraically fused once at load time into a single unrotated, scale-baked,
/// LoRA-folded, pre-transposed BF16 matrix (`w_fused_t: [in, out]`) on >=64 GB unified-memory systems
/// (such as the 128 GB NVIDIA GB10 on DGX Spark) to eliminate Hadamard rotations, FP32 scale casts,
/// and runtime LoRA GEMMs on every single denoising step.
/// Step-gated LoRAs (`start_step`/`end_step`) remain in `loras` and activate dynamically per step.
pub struct Int8Linear {
    pub w_u8: Option<Tensor>,
    pub w_signed_bf16: Option<Tensor>,
    /// Pre-unrotated, scale-baked, static-LoRA-folded, pre-transposed contiguous `[in, out]` weight.
    pub w_fused_t: Option<Tensor>,
    pub scale_row: Tensor,
    pub loras: Vec<LoraBranch>,
}

impl Int8Linear {
    pub fn is_unrotated_fused(&self) -> bool {
        self.w_fused_t.is_some()
    }

    #[allow(dead_code)]
    fn load(sf: &SafeTensorsFile, w_key: &str, s_key: &str, device: &Device) -> CandleResult<Self> {
        Self::load_with_loras(sf, w_key, s_key, Vec::new(), device)
    }

    fn load_with_loras(
        sf: &SafeTensorsFile,
        w_key: &str,
        s_key: &str,
        loras: Vec<LoraBranch>,
        device: &Device,
    ) -> CandleResult<Self> {
        let w_u8 = sf.load_raw_u8(w_key, device)?;
        let out_features = w_u8.dim(0)?;
        let scale_row = sf.load_tensor(s_key, device, DType::F32)?.reshape((1, out_features))?;
        Ok(Self {
            w_u8: Some(w_u8),
            w_signed_bf16: None,
            w_fused_t: None,
            scale_row,
            loras,
        })
    }

    /// Algebraically fuses `((W_int8 * scale) @ H_256) + sum(strength_k * (alpha_k/rank_k) * (B_k @ A_k))`
    /// in FP32 once at load time and stores the result pre-transposed & contiguous as `[in, out]` in `dtype`.
    /// Any step-gated `runtime_loras` are kept unrotated in `self.loras` and added dynamically on active steps.
    #[allow(clippy::too_many_arguments)]
    fn load_fused_unrotated_multi(
        sf: &SafeTensorsFile,
        w_key: &str,
        s_key: &str,
        static_loras: &[(&SafeTensorsFile, &LoraKeys, f64)],
        runtime_loras: Vec<LoraBranch>,
        h_256_f32: &Tensor,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let w_u8 = sf.load_raw_u8(w_key, device)?;
        let out_features = w_u8.dim(0)?;
        let scale_col = sf.load_tensor(s_key, device, DType::F32)?.reshape((out_features, 1))?;

        let w_f32 = w_u8.to_dtype(DType::F32)?;
        let is_neg = w_u8.ge(128u8)?;
        drop(w_u8);
        let w_signed = is_neg.where_cond(&w_f32.affine(1.0, -256.0)?, &w_f32)?;
        drop(w_f32);
        drop(is_neg);

        let w_scaled = w_signed.broadcast_mul(&scale_col)?;
        drop(w_signed);
        let mut w_unrot = rotate_activation(&w_scaled, h_256_f32, 256)?;
        drop(w_scaled);

        for &(asf, keys, strength) in static_loras {
            if strength.abs() < 1e-8 {
                continue;
            }
            let a_f32 = asf.load_tensor(&keys.a_key, device, DType::F32)?;
            let rank = a_f32.dim(0)?;
            if rank == 0 {
                return Err(candle_core::Error::Msg(format!("LoRA '{}' has rank 0", keys.a_key)));
            }
            let lora_scale = compute_lora_effective_scale(asf, keys, rank, strength)?;
            let b_f32 = asf.load_tensor(&keys.b_key, device, DType::F32)?;
            let mut delta = b_f32.matmul(&a_f32)?;
            drop(b_f32);
            drop(a_f32);
            if (lora_scale - 1.0).abs() >= 1e-7 {
                delta = (delta * lora_scale)?;
            }
            w_unrot = (w_unrot + delta)?;
        }

        let w_fused_t = w_unrot.to_dtype(dtype)?.t()?.contiguous()?;
        drop(w_unrot);
        let scale_row = scale_col.reshape((1, out_features))?;
        Ok(Self {
            w_u8: None,
            w_signed_bf16: None,
            w_fused_t: Some(w_fused_t),
            scale_row,
            loras: runtime_loras,
        })
    }

    /// Computes `x @ W_eff^T` for 2D `x: [N, in]`, applying any runtime LoRA branches active at `step_idx`.
    #[allow(dead_code)]
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        self.forward_at_step(x, 0)
    }

    pub fn forward_at_step(&self, x: &Tensor, step_idx: usize) -> CandleResult<Tensor> {
        let dtype = x.dtype();
        let mut base_out = if let Some(ref w_t) = self.w_fused_t {
            if w_t.dtype() == dtype {
                x.matmul(w_t)?
            } else {
                let w_cast = w_t.to_dtype(dtype)?;
                x.matmul(&w_cast)?
            }
        } else {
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
            out.to_dtype(DType::F32)?.broadcast_mul(&self.scale_row)?.to_dtype(dtype)?
        };
        for branch in &self.loras {
            if branch.is_active(step_idx) {
                let delta = branch.forward(x)?;
                base_out = (base_out + delta)?;
            }
        }
        Ok(base_out)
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
    pub opt_profile: HardwareOptProfile,
}

/// Pre-final-layer video hidden states captured on the final sampling step for DWD pixel decoding.
pub struct DiTDwdFeatures {
    /// Video segment hidden states `[t_lat * (h_lat/2) * (w_lat/2), 5376]` right after block 49.
    pub video_hidden: Tensor,
    /// Interpolated low-rank timestep embedding `[8]` (`F32`) for the target video timestep `t_v`.
    pub t_emb_video: Tensor,
}

/// Output of one MiniMaxDiT denoising step with optional DWD hidden-state capture.
pub struct DiTStepOutput {
    /// Video velocity prediction `[1, 24, t_lat, h_lat, w_lat]` (omitted on final DWD step when unneeded).
    pub v_pred_video: Option<Tensor>,
    /// Audio velocity prediction `[1, 32, 2, audio_t]`.
    pub v_pred_audio: Tensor,
    /// Captured video hidden states and timestep embedding when `capture_dwd == true`.
    pub dwd_features: Option<DiTDwdFeatures>,
}

impl MiniMaxDiT {
    /// Loads MiniMax DiT weights from SafeTensors onto CUDA device
    pub fn load(path: &Path, device: &Device, dtype: DType) -> CandleResult<Self> {
        Self::load_with_adapter(path, None, device, dtype)
    }

    /// Loads base MiniMax DiT weights with an optional single adapter overlay (DWD or LoRA).
    pub fn load_with_adapter(
        path: &Path,
        adapter_path: Option<&Path>,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        match adapter_path {
            Some(ap) => {
                let spec = [LoraSpec::full(ap.to_path_buf(), 1.0)];
                Self::load_with_adapters(path, Some(ap), &spec, device, dtype)
            }
            None => Self::load_with_adapters(path, None, &[], device, dtype),
        }
    }

    /// Loads base MiniMax DiT weights with an optional full-replacement overlay (e.g. Lakonik `pi-H3`
    /// DWD adapter) and zero or more stackable/step-gated `.safetensors` LoRAs.
    pub fn load_with_adapters(
        path: &Path,
        overlay_path: Option<&Path>,
        loras: &[LoraSpec],
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!(
            "[RTI Pure Rust DiT] Loading MiniMax DiT base {:?} (overlay={:?}, loras={}) onto {:?}...",
            path,
            overlay_path.and_then(|p| p.file_name()),
            loras.len(),
            device
        );
        for (idx, l) in loras.iter().enumerate() {
            println!(
                "  [LoRA #{}] {:?} strength={:.2} steps=[{:?}..{:?})",
                idx + 1,
                l.path.file_name().unwrap_or_default(),
                l.strength,
                l.start_step,
                l.end_step
            );
        }

        let sf = SafeTensorsFile::open(path)?;
        let adapter_sf = match overlay_path {
            Some(ap) => Some(SafeTensorsFile::open(ap)?),
            None => None,
        };
        let mut opened_loras: Vec<(SafeTensorsFile, &LoraSpec)> = Vec::with_capacity(loras.len());
        for spec in loras {
            // Avoid opening the exact same overlay archive twice if it is only used for full replacements
            opened_loras.push((SafeTensorsFile::open(&spec.path)?, spec));
        }
        let load_overlay = |name: &str, dt: DType| -> CandleResult<Tensor> {
            if let Some(ref asf) = adapter_sf {
                if asf.contains(name) {
                    return asf.load_tensor(name, device, dt);
                }
            }
            sf.load_tensor(name, device, dt)
        };

        let h_256_f32 = build_hadamard_matrix(256, device, DType::F32)?;
        let h_256 = h_256_f32.to_dtype(dtype)?;

        let adaln_t_table = load_overlay("adaln_t_table", DType::F32)?;
        let inv_freq = load_overlay("rope.inv_freq", DType::F32)?;

        // Keep input/output patch projections in FP32 to match upstream reference precision
        let video_patch_proj_w = load_overlay("video_patch_proj.weight", DType::F32)?;
        let video_patch_proj_b = load_overlay("video_patch_proj.bias", DType::F32)?;
        let audio_patch_proj_w = load_overlay("audio_patch_proj.weight", DType::F32)?;
        let audio_patch_proj_b = load_overlay("audio_patch_proj.bias", DType::F32)?;

        let condition_proj_w = load_overlay("condition_proj.weight", dtype)?;
        let condition_proj_b = load_overlay("condition_proj.bias", dtype)?;
        let refiner_final_norm = load_overlay("token_refiner.final_norm.weight", dtype)?;

        let final_norm_w = load_overlay("final_layer.norm.weight", dtype)?;
        let final_adaln_w = load_overlay("final_layer.adaln_proj.linear.weight", DType::F32)?;
        let final_adaln_b = load_overlay("final_layer.adaln_proj.linear.bias", DType::F32)?;
        let final_video_out_w = load_overlay("final_layer.video_out.weight", DType::F32)?;
        let final_video_out_b = load_overlay("final_layer.video_out.bias", DType::F32)?;
        let final_audio_out_w = load_overlay("final_layer.audio_out.weight", DType::F32)?;
        let final_audio_out_b = load_overlay("final_layer.audio_out.bias", DType::F32)?;

        let mut lora_layers_loaded = 0usize;
        let mut tr_blocks = Vec::with_capacity(2);
        for b in 0..2 {
            let p = format!("token_refiner.blocks.{}.", b);
            let mut maybe_merge_tr = |sub: &str, w: Tensor| -> CandleResult<Tensor> {
                let layer_prefix = format!("{}{}", p, sub);
                let mut active: Vec<(&SafeTensorsFile, LoraKeys, f64)> = Vec::new();
                for (lsf, spec) in &opened_loras {
                    // For token refiner (runs once before sampling), include full-run and step-0-active LoRAs.
                    if spec.start_step.map_or(true, |s| s == 0) {
                        if let Some(keys) = resolve_lora_keys(lsf, &layer_prefix) {
                            lora_layers_loaded += 1;
                            active.push((lsf, keys, spec.strength));
                        }
                    }
                }
                if active.is_empty() {
                    return Ok(w);
                }
                let refs: Vec<(&SafeTensorsFile, &LoraKeys, f64)> =
                    active.iter().map(|(sf_ref, k, st)| (*sf_ref, k, *st)).collect();
                merge_dense_loras(w, &refs, device, dtype)
            };
            let qkv_raw = load_overlay(&format!("{}attn.qkv_proj.weight", p), dtype)?;
            let out_raw = load_overlay(&format!("{}attn.out_proj.weight", p), dtype)?;
            let fc1_raw = load_overlay(&format!("{}mlp.fc1.weight", p), dtype)?;
            let fc2_raw = load_overlay(&format!("{}mlp.fc2.weight", p), dtype)?;
            tr_blocks.push(TokenRefinerBlockWeights {
                norm1: load_overlay(&format!("{}norm1.weight", p), dtype)?,
                qkv_w: maybe_merge_tr("attn.qkv_proj", qkv_raw)?,
                qn_w: load_overlay(&format!("{}attn.q_norm.weight", p), dtype)?,
                kn_w: load_overlay(&format!("{}attn.k_norm.weight", p), dtype)?,
                out_w: maybe_merge_tr("attn.out_proj", out_raw)?,
                norm2: load_overlay(&format!("{}norm2.weight", p), dtype)?,
                fc1_w: maybe_merge_tr("mlp.fc1", fc1_raw)?,
                fc2_w: maybe_merge_tr("mlp.fc2", fc2_raw)?,
            });
        }

        let opt_profile = detect_hardware_opt_profile(device);
        println!(
            "[RTI Pure Rust DiT] Hardware Opt Profile: unified_ram={} GiB | fused_unrot_bf16={} | flash_attn={} | resident_cache={} | attn_budget={} MiB",
            opt_profile.total_mem_gib,
            opt_profile.fuse_bf16_unrotated_weights,
            opt_profile.use_flash_attn,
            opt_profile.keep_models_resident,
            opt_profile.attention_score_budget_bytes / (1024 * 1024)
        );
        if opt_profile.fuse_bf16_unrotated_weights {
            println!("[RTI Pure Rust DiT] Loading 50 Transformer blocks with FUSED unrotated BF16 + Scale + LoRA weights...");
        } else {
            println!("[RTI Pure Rust DiT] Loading 50 Transformer blocks with INT8-resident ConvRot weights...");
        }
        let mut blocks = Vec::with_capacity(50);
        let mut full_replaced_layers = 0usize;

        for i in 0..50 {
            let p = format!("blocks.{}.", i);
            let mut load_int8_overlay = |name: &str| -> CandleResult<Int8Linear> {
                let layer_prefix = format!("{}{}", p, name);
                let w_key = format!("{}.weight", layer_prefix);
                let s_key = format!("{}.weight_scale", layer_prefix);
                let (base_sf, is_replaced) = if let Some(ref asf) = adapter_sf {
                    if asf.contains(&w_key) && asf.contains(&s_key) {
                        full_replaced_layers += 1;
                        (asf, true)
                    } else {
                        (&sf, false)
                    }
                } else {
                    (&sf, false)
                };

                let mut static_loras: Vec<(&SafeTensorsFile, LoraKeys, f64)> = Vec::new();
                let mut runtime_loras: Vec<LoraBranch> = Vec::new();
                if !is_replaced {
                    for (lsf, spec) in &opened_loras {
                        if let Some(keys) = resolve_lora_keys(lsf, &layer_prefix) {
                            lora_layers_loaded += 1;
                            if opt_profile.fuse_bf16_unrotated_weights && !spec.is_step_gated() {
                                static_loras.push((lsf, keys, spec.strength));
                            } else {
                                let rot = if opt_profile.fuse_bf16_unrotated_weights {
                                    None
                                } else {
                                    Some(&h_256_f32)
                                };
                                runtime_loras.push(LoraBranch::load_with_options(
                                    lsf,
                                    &keys,
                                    spec.strength,
                                    spec.start_step,
                                    spec.end_step,
                                    rot,
                                    device,
                                    dtype,
                                )?);
                            }
                        }
                    }
                }

                if opt_profile.fuse_bf16_unrotated_weights {
                    let static_refs: Vec<(&SafeTensorsFile, &LoraKeys, f64)> =
                        static_loras.iter().map(|(s, k, st)| (*s, k, *st)).collect();
                    Int8Linear::load_fused_unrotated_multi(
                        base_sf,
                        &w_key,
                        &s_key,
                        &static_refs,
                        runtime_loras,
                        &h_256_f32,
                        device,
                        dtype,
                    )
                } else {
                    Int8Linear::load_with_loras(base_sf, &w_key, &s_key, runtime_loras, device)
                }
            };

            let adaln_w = load_overlay(&format!("{}adaln_proj.linear.weight", p), DType::F32)?;
            let adaln_wt = adaln_w.t()?.contiguous()?;
            drop(adaln_w);

            let adaln_b = load_overlay(&format!("{}adaln_proj.linear.bias", p), DType::F32)?;
            let norm1_w = load_overlay(&format!("{}norm1.weight", p), dtype)?;
            let norm2_w = load_overlay(&format!("{}norm2.weight", p), dtype)?;
            let q_norm_w = load_overlay(&format!("{}attn.q_norm.weight", p), dtype)?;
            let k_norm_w = load_overlay(&format!("{}attn.k_norm.weight", p), dtype)?;
            let qkv = load_int8_overlay("attn.qkv_proj")?;
            let out = load_int8_overlay("attn.out_proj")?;
            let fc1 = load_int8_overlay("mlp.fc1")?;
            let fc2 = load_int8_overlay("mlp.fc2")?;

            blocks.push(MiniMaxDiTBlockWeights {
                adaln_wt,
                adaln_b,
                norm1_w,
                norm2_w,
                q_norm_w,
                k_norm_w,
                qkv,
                out,
                fc1,
                fc2,
            });
        }

        if adapter_sf.is_some() {
            println!(
                "[RTI Pure Rust DiT] Loaded base + adapter in {:.2?} (LoRA layers={}, full INT8 ConvRot replacements={})!",
                t0.elapsed(),
                lora_layers_loaded,
                full_replaced_layers
            );
        } else {
            println!("[RTI Pure Rust DiT] Loaded in {:.2?}!", t0.elapsed());
        }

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
            opt_profile,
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

    /// Evaluates the 50 DiT blocks and FinalLayer over a packed sequence `[S, 5376]`.
    /// When `capture_dwd == true`, captures pre-final-layer video hidden states `h[va:vb]` and
    /// `t_emb_all[t_row_v]` for direct DWD pixel decoding AND ALSO evaluates `final_layer.video_out`
    /// (< 2 ms) so dual-head latent tail handoff gets exact `v_pred_video` alongside DWD pixels.
    /// When `hierakv_drop_range == Some((k, start, end))`, drops mid-anchor rows `[start..end)`
    /// right before block `k` (MovieRoll HieraKV shallow-full / deep-sink-recent compression).
    #[allow(clippy::too_many_arguments)]
    fn run_blocks_and_final_ex(
        &self,
        mut h: Tensor,
        pos_ids: &Tensor,
        t_emb_all: &Tensor,
        unique_t_len: usize,
        mod_segments: &[(usize, usize, usize)],
        mut video_seg_start: usize,
        s_video: usize,
        t_row_v: usize,
        mut audio_seg_start: usize,
        s_audio: usize,
        t_row_a: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        audio_t: usize,
        dtype: DType,
        capture_dwd: bool,
        hierakv_drop_range: Option<(usize, usize, usize)>,
        step_idx: usize,
        on_block: Option<&dyn Fn(usize, usize)>,
    ) -> CandleResult<DiTStepOutput> {
        let mut total_seq = h.dim(0)?;
        let (mut cos, mut sin) = build_3d_rope_table(pos_ids, &self.inv_freq, dtype)?;
        let mut active_mod_segments: Vec<(usize, usize, usize)> = mod_segments.to_vec();

        let heads = 56;
        let head_dim = 128;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let num_blocks = self.blocks.len();

        for (block_idx, block) in self.blocks.iter().enumerate() {
            if let Some((drop_at_block, drop_start, drop_end)) = hierakv_drop_range {
                if block_idx == drop_at_block && drop_end > drop_start {
                    let (h_c, cos_c, sin_c, segs_c, aud_c, vid_c) = compact_hierakv_sequence(
                        &h,
                        &cos,
                        &sin,
                        &active_mod_segments,
                        audio_seg_start,
                        video_seg_start,
                        drop_start,
                        drop_end,
                    )?;
                    h = h_c;
                    cos = cos_c;
                    sin = sin_c;
                    active_mod_segments = segs_c;
                    audio_seg_start = aud_c;
                    video_seg_start = vid_c;
                    total_seq = h.dim(0)?;
                }
            }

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
            let mut h_mod_vec = Vec::with_capacity(active_mod_segments.len());
            for &(start, end, mod_row) in &active_mod_segments {
                let seg = h_norm1.narrow(0, start, end - start)?;
                let sc = scale_msa.get(mod_row)?;
                let sh = shift_msa.get(mod_row)?;
                h_mod_vec.push(seg.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?);
            }
            let h_mod = Tensor::cat(&h_mod_vec.iter().collect::<Vec<_>>(), 0)?;

            let qkv = if block.qkv.is_unrotated_fused() {
                block.qkv.forward_at_step(&h_mod, step_idx)?
            } else {
                let qkv_rot = rotate_activation(&h_mod, &self.h_256, 256)?;
                block.qkv.forward_at_step(&qkv_rot, step_idx)?
            };
            let q_raw = qkv.narrow(1, 0, heads * head_dim)?;
            let k_raw = qkv.narrow(1, heads * head_dim, heads * head_dim)?;
            let v_raw = qkv.narrow(1, 2 * heads * head_dim, heads * head_dim)?;

            let (q_rot, k_rot) = apply_split_half_rope(&q_raw, &k_raw, &cos, &sin, &block.q_norm_w, &block.k_norm_w)?;
            let v = v_raw.reshape((total_seq, heads, head_dim))?;

            let attn_flat = fast_sdpa(
                &q_rot,
                &k_rot,
                &v,
                scale,
                heads,
                head_dim,
                total_seq,
                dtype,
                self.opt_profile.use_flash_attn,
                self.opt_profile.attention_score_budget_bytes,
            )?;

            let attn_proj = if block.out.is_unrotated_fused() {
                block.out.forward_at_step(&attn_flat, step_idx)?
            } else {
                let attn_rot = rotate_activation(&attn_flat, &self.h_256, 256)?;
                block.out.forward_at_step(&attn_rot, step_idx)?
            };

            let mut h_attn_vec = Vec::with_capacity(active_mod_segments.len());
            for &(start, end, mod_row) in &active_mod_segments {
                let x_seg = h.narrow(0, start, end - start)?;
                let proj_seg = attn_proj.narrow(0, start, end - start)?;
                let g = gate_msa.get(mod_row)?;
                h_attn_vec.push((x_seg + proj_seg.broadcast_mul(&g)?)?);
            }
            h = Tensor::cat(&h_attn_vec.iter().collect::<Vec<_>>(), 0)?;

            let h_norm2 = rms_norm(&h, &block.norm2_w, 1e-5)?;
            let mut h_mlp_vec = Vec::with_capacity(active_mod_segments.len());
            for &(start, end, mod_row) in &active_mod_segments {
                let seg = h_norm2.narrow(0, start, end - start)?;
                let sc = scale_mlp.get(mod_row)?;
                let sh = shift_mlp.get(mod_row)?;
                h_mlp_vec.push(seg.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?);
            }
            let h_mlp_mod = Tensor::cat(&h_mlp_vec.iter().collect::<Vec<_>>(), 0)?;

            let fc1_out = if block.fc1.is_unrotated_fused() {
                block.fc1.forward_at_step(&h_mlp_mod, step_idx)?
            } else {
                let fc1_rot = rotate_activation(&h_mlp_mod, &self.h_256, 256)?;
                block.fc1.forward_at_step(&fc1_rot, step_idx)?
            };
            let inner_dim = fc1_out.dim(1)? / 2;
            let gate = fc1_out.narrow(1, 0, inner_dim)?;
            let up = fc1_out.narrow(1, inner_dim, inner_dim)?;
            let mlp_act = (silu(&gate)? * up)?;

            let mlp_out = if block.fc2.is_unrotated_fused() {
                block.fc2.forward_at_step(&mlp_act, step_idx)?
            } else {
                let fc2_rot = rotate_activation(&mlp_act, &self.h_256, 256)?;
                block.fc2.forward_at_step(&fc2_rot, step_idx)?
            };

            let mut h_final_vec = Vec::with_capacity(active_mod_segments.len());
            for &(start, end, mod_row) in &active_mod_segments {
                let x_seg = h.narrow(0, start, end - start)?;
                let out_seg = mlp_out.narrow(0, start, end - start)?;
                let g = gate_mlp.get(mod_row)?;
                h_final_vec.push((x_seg + out_seg.broadcast_mul(&g)?)?);
            }
            h = Tensor::cat(&h_final_vec.iter().collect::<Vec<_>>(), 0)?;

            let done = block_idx + 1;
            if done % 5 == 0 || done == num_blocks {
                if let Some(cb) = on_block {
                    cb(done, num_blocks);
                }
            }
        }

        let fin_adaln = linear_2d(t_emb_all, &self.final_adaln_w, Some(&self.final_adaln_b))?
            .reshape((unique_t_len, 2, 5376))?;
        let shift = fin_adaln.get_on_dim(1, 0)?;
        let scale = fin_adaln.get_on_dim(1, 1)?;

        let video_h = h.narrow(0, video_seg_start, s_video)?;
        let dwd_features = if capture_dwd {
            let t_emb_video = t_emb_all.get(t_row_v)?.contiguous()?;
            Some(DiTDwdFeatures {
                video_hidden: video_h.contiguous()?,
                t_emb_video,
            })
        } else {
            None
        };
        // Always evaluate `final_layer.video_out` (< 2 ms) so pi-H3 DWD receives BOTH direct
        // pixel hidden states AND exact denoised 3D latent velocity for zero-roundtrip continuation.
        let v_pred_video = {
            let video_norm = rms_norm(&video_h, &self.final_norm_w, 1e-5)?.to_dtype(DType::F32)?;
            let sc_v = scale.get(t_row_v)?;
            let sh_v = shift.get(t_row_v)?;
            let h_fin_v = video_norm.broadcast_mul(&(sc_v + 1.0)?)?.broadcast_add(&sh_v)?;
            let video_out = linear_2d(&h_fin_v, &self.final_video_out_w, Some(&self.final_video_out_b))?;
            Some(unpatchify_video(&video_out, t_lat, h_lat / 2, w_lat / 2, 24)?.to_dtype(dtype)?)
        };

        let audio_h = h.narrow(0, audio_seg_start, s_audio)?;
        let audio_norm = rms_norm(&audio_h, &self.final_norm_w, 1e-5)?.to_dtype(DType::F32)?;
        let sc_a = scale.get(t_row_a)?;
        let sh_a = shift.get(t_row_a)?;
        let h_fin_a = audio_norm.broadcast_mul(&(sc_a + 1.0)?)?.broadcast_add(&sh_a)?;
        let audio_out = linear_2d(&h_fin_a, &self.final_audio_out_w, Some(&self.final_audio_out_b))?;
        let v_pred_audio = unpack_audio(&audio_out, 2, audio_t, 32)?.to_dtype(dtype)?;

        Ok(DiTStepOutput {
            v_pred_video,
            v_pred_audio,
            dwd_features,
        })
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
        let out = self.forward_step_with_audio_sigma_ex(
            video_latents,
            audio_latents,
            sigma_val,
            audio_sigma_override,
            refined_text,
            time_offset,
            false,
            device,
        )?;
        let v_pred_video = out
            .v_pred_video
            .ok_or_else(|| candle_core::Error::Msg("Expected video velocity output".into()))?;
        Ok((v_pred_video, out.v_pred_audio))
    }

    /// Executes one flow-matching forward denoising step with explicit audio sigma override and optional DWD feature capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_with_audio_sigma_ex(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        audio_sigma_override: Option<f64>,
        refined_text: &Tensor,
        time_offset: f64,
        capture_dwd: bool,
        device: &Device,
    ) -> CandleResult<DiTStepOutput> {
        self.forward_step_with_audio_sigma_progress(
            video_latents,
            audio_latents,
            sigma_val,
            audio_sigma_override,
            refined_text,
            time_offset,
            capture_dwd,
            device,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_with_audio_sigma_progress(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        audio_sigma_override: Option<f64>,
        refined_text: &Tensor,
        time_offset: f64,
        capture_dwd: bool,
        device: &Device,
        on_block: Option<&dyn Fn(usize, usize)>,
    ) -> CandleResult<DiTStepOutput> {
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

        self.run_blocks_and_final_ex(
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
            capture_dwd,
            None,
            0,
            on_block,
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
        let out = self.forward_step_packed_dwd(
            video_latents,
            audio_latents,
            sigma_val,
            refined_text,
            cond,
            false,
            device,
        )?;
        let v_pred_video = out
            .v_pred_video
            .ok_or_else(|| candle_core::Error::Msg("Expected video velocity output".into()))?;
        Ok((v_pred_video, out.v_pred_audio))
    }

    /// Executes one packed flow-matching forward step with optional DWD pre-final-layer video hidden-state capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_packed_dwd(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        refined_text: &Tensor,
        cond: &MiniMaxPackedConditioning,
        capture_dwd: bool,
        device: &Device,
    ) -> CandleResult<DiTStepOutput> {
        self.forward_step_packed_dwd_with_progress(
            video_latents,
            audio_latents,
            sigma_val,
            refined_text,
            cond,
            capture_dwd,
            device,
            None,
        )
    }

    /// Executes one packed flow-matching forward step with optional DWD capture and per-block progress callback.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_packed_dwd_with_progress(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        refined_text: &Tensor,
        cond: &MiniMaxPackedConditioning,
        capture_dwd: bool,
        device: &Device,
        on_block: Option<&dyn Fn(usize, usize)>,
    ) -> CandleResult<DiTStepOutput> {
        self.forward_step_packed_dwd_with_audio_sigma_progress(
            video_latents,
            audio_latents,
            sigma_val,
            None,
            refined_text,
            cond,
            capture_dwd,
            device,
            on_block,
        )
    }

    /// Executes one packed flow-matching forward step with explicit audio sigma override,
    /// step index (for step-gated LoRAs), optional DWD capture, and per-block progress callback.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_packed_dwd_with_audio_sigma_progress(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        audio_sigma_override: Option<f64>,
        refined_text: &Tensor,
        cond: &MiniMaxPackedConditioning,
        capture_dwd: bool,
        device: &Device,
        on_block: Option<&dyn Fn(usize, usize)>,
    ) -> CandleResult<DiTStepOutput> {
        self.forward_step_packed_dwd_with_audio_sigma_step_progress(
            video_latents,
            audio_latents,
            sigma_val,
            audio_sigma_override,
            refined_text,
            cond,
            capture_dwd,
            0,
            device,
            on_block,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_packed_dwd_with_audio_sigma_step_progress(
        &self,
        video_latents: &Tensor,
        audio_latents: &Tensor,
        sigma_val: f64,
        audio_sigma_override: Option<f64>,
        refined_text: &Tensor,
        cond: &MiniMaxPackedConditioning,
        capture_dwd: bool,
        step_idx: usize,
        device: &Device,
        on_block: Option<&dyn Fn(usize, usize)>,
    ) -> CandleResult<DiTStepOutput> {
        if cond.keyframes.is_empty()
            && cond.refs.is_empty()
            && cond.sink_latent.is_none()
            && cond.mid_anchors.is_empty()
            && cond.text_token_tags.is_none()
        {
            return self.forward_step_with_audio_sigma_progress(
                video_latents,
                audio_latents,
                sigma_val,
                audio_sigma_override,
                refined_text,
                0.0,
                capture_dwd,
                device,
                on_block,
            );
        }

        let dtype = video_latents.dtype();
        let dims = video_latents.dims();
        let (_b, _c, t_lat, h_lat, w_lat) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let audio_t = audio_latents.dim(candle_core::D::Minus1)?;
        let s_text = refined_text.dim(1)?;

        let vp_wt = self.video_patch_proj_w.t()?.contiguous()?;
        let ap_wt = self.audio_patch_proj_w.t()?.contiguous()?;
        let sigma_ctx = cond
            .context_noise_sigma
            .unwrap_or(1.0 - VISUAL_COND_TIMESTEP)
            .clamp(0.0, 0.25);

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
        let project_cond_video = |lat: &Tensor, stream_tag: u64| -> CandleResult<Tensor> {
            let patches = patchify_video(&lat.to_dtype(DType::F32)?)?;
            // MovieRoll P5 context noise: perturb clean history by `sigma_ctx` while keeping
            // AdaLN conditioning timestep pinned at `VISUAL_COND_TIMESTEP = 0.999`.
            let aug_patches = apply_context_noise_patches(
                &patches,
                sigma_ctx,
                cond.context_noise_seed,
                stream_tag,
                device,
            )?;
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
            Sink,
            MidAnchor,
            RefImg,
            RefAudio,
            Audio,
            Video,
        }
        impl SegKind {
            fn tag(self) -> usize {
                match self {
                    SegKind::Text => 1,
                    SegKind::Cond | SegKind::Sink | SegKind::MidAnchor | SegKind::RefImg | SegKind::Video => 0,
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

        // Pre-cursor reference span sum (Sink + MidAnchors + Ref2VA refs) determines target `cursor`
        let mut cursor = s_text as f64;
        if cond.sink_latent.is_some() {
            cursor += 1.0;
        }
        cursor += cond.mid_anchors.len() as f64;
        for r in &cond.refs {
            match r {
                MiniMaxRefCond::Image { .. } => cursor += 1.0,
                MiniMaxRefCond::Audio { audio_latent } => {
                    cursor += audio_latent.dim(candle_core::D::Minus1)? as f64;
                }
            }
        }

        // 2. Keyframe segments (`fl2va` / `AddGuide` / multi-latent tail) anchored on target `cursor` timeline
        for (kf_idx, kf) in cond.keyframes.iter().enumerate() {
            let cond_t = cursor + FRAME_RESCALE * (kf.resolved_frame_index as f64);
            if let Some(ref v_lat) = kf.video_latent {
                let vt = v_lat.dim(2)?;
                let n = vt * frame_rows;
                h_pieces.push(project_cond_video(v_lat, 100 + kf_idx as u64)?);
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

        // 3A. Immutable Shot-0 Sink + optional HieraKV shallow-only Mid-Anchors packed pre-cursor
        let mut ref_cursor = s_text as f64;
        if let Some(ref sink_lat) = cond.sink_latent {
            let r_h = sink_lat.dim(3)?;
            let r_w = sink_lat.dim(4)?;
            let (r_frame, _) = frame_grid(r_h, r_w);
            let n = r_frame.len();
            h_pieces.push(project_cond_video(sink_lat, 200)?);
            segments.push((row, row + n, SegKind::Sink));
            for patch in &r_frame {
                coords.push(ref_cursor as f32);
                coords.push(patch[0] as f32);
                coords.push(patch[1] as f32);
            }
            row += n;
            ref_cursor += 1.0;
        }

        let mid_row_start = row;
        for (m_idx, mid_lat) in cond.mid_anchors.iter().enumerate() {
            let r_h = mid_lat.dim(3)?;
            let r_w = mid_lat.dim(4)?;
            let (r_frame, _) = frame_grid(r_h, r_w);
            let n = r_frame.len();
            h_pieces.push(project_cond_video(mid_lat, 300 + m_idx as u64)?);
            segments.push((row, row + n, SegKind::MidAnchor));
            for patch in &r_frame {
                coords.push(ref_cursor as f32);
                coords.push(patch[0] as f32);
                coords.push(patch[1] as f32);
            }
            row += n;
            ref_cursor += 1.0;
        }
        let mid_row_end = row;
        let hierakv_drop_range = match cond.hierakv_shallow_blocks {
            Some(k) if k > 0 && k < self.blocks.len() && mid_row_end > mid_row_start => {
                Some((k, mid_row_start, mid_row_end))
            }
            _ => None,
        };

        // 3B. Reference segments (`ref2va`) packed up to `cursor`
        for (r_idx, r) in cond.refs.iter().enumerate() {
            match r {
                MiniMaxRefCond::Image { latent } => {
                    let r_h = latent.dim(3)?;
                    let r_w = latent.dim(4)?;
                    let (r_frame, _) = frame_grid(r_h, r_w);
                    let n = r_frame.len();
                    h_pieces.push(project_cond_video(latent, 400 + r_idx as u64)?);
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

        let sigma_v = sigma_val.max(1e-6);
        let t_v = 1.0 - sigma_v;
        let sigma_a = resolve_packed_audio_sigma(sigma_v, audio_sigma_override);
        let t_a = 1.0 - sigma_a;
        let t_cond_v = t_v.max(VISUAL_COND_TIMESTEP);
        let t_cond_a = t_a.max(AUDIO_COND_TIMESTEP);

        let seg_time = |k: SegKind| -> f64 {
            match k {
                SegKind::Text | SegKind::Video => t_v,
                SegKind::Audio => t_a,
                SegKind::Cond | SegKind::Sink | SegKind::MidAnchor | SegKind::RefImg => t_cond_v,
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

        self.run_blocks_and_final_ex(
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
            capture_dwd,
            hierakv_drop_range,
            step_idx,
            on_block,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convrot_prerotated_lora_matches_unrotated_lora() -> CandleResult<()> {
        let dev = Device::Cpu;
        let h_256 = build_hadamard_matrix(256, &dev, DType::F32)?;
        let n = 4usize;
        let in_dim = 512usize;
        let rank = 16usize;
        let out_dim = 32usize;

        let x_vals: Vec<f32> = (0..(n * in_dim)).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let a_vals: Vec<f32> = (0..(rank * in_dim)).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
        let b_vals: Vec<f32> = (0..(out_dim * rank)).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();

        let x = Tensor::from_vec(x_vals, (n, in_dim), &dev)?;
        let lora_a = Tensor::from_vec(a_vals, (rank, in_dim), &dev)?;
        let lora_b = Tensor::from_vec(b_vals, (out_dim, rank), &dev)?;

        // Ground truth in unrotated basis: (x @ A^T) @ B^T
        let expected = x.matmul(&lora_a.t()?)?.matmul(&lora_b.t()?)?;

        // ConvRot path: rotate x and pre-rotate A by orthogonal H_256
        let x_rot = rotate_activation(&x, &h_256, 256)?;
        let a_rot = rotate_activation(&lora_a, &h_256, 256)?;
        let branch = LoraBranch {
            a_rot_t: a_rot.t()?.contiguous()?,
            b_t: lora_b.t()?.contiguous()?,
            scale: 1.0,
            start_step: None,
            end_step: None,
        };
        let actual = branch.forward(&x_rot)?;

        let max_err = (actual - expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "ConvRot LoRA max error too large: {}", max_err);
        Ok(())
    }

    #[test]
    fn int8_linear_with_lora_adds_delta_accurately() -> CandleResult<()> {
        let dev = Device::Cpu;
        // 4x256 INT8 weight all = 2, scale = 0.5 -> effective weight = 1.0
        let w_u8 = Tensor::from_vec(vec![2u8; 4 * 256], (4, 256), &dev)?;
        let scale_row = Tensor::from_vec(vec![0.5f32; 4], (1, 4), &dev)?;
        let a_rot_t = Tensor::from_vec(vec![0.25f32; 256 * 2], (256, 2), &dev)?;
        let b_t = Tensor::from_vec(vec![0.5f32; 2 * 4], (2, 4), &dev)?;

        let lin = Int8Linear {
            w_u8: Some(w_u8),
            w_signed_bf16: None,
            w_fused_t: None,
            scale_row,
            loras: vec![LoraBranch {
                a_rot_t,
                b_t,
                scale: 1.0,
                start_step: None,
                end_step: None,
            }],
        };

        let x = Tensor::ones((1, 256), DType::F32, &dev)?;
        let y = lin.forward(&x)?.flatten_all()?.to_vec1::<f32>()?;
        // base = 256 * 1.0 = 256.0; lora = (256 * 0.25) * 0.5 * 2 = 64.0; total = 320.0
        for val in y {
            assert!((val - 320.0).abs() < 1e-3, "unexpected output {}", val);
        }
        Ok(())
    }

    #[test]
    fn fused_unrotated_weights_match_convrot_int8_plus_lora() -> CandleResult<()> {
        let dev = Device::Cpu;
        let h_256 = build_hadamard_matrix(256, &dev, DType::F32)?;
        let n = 3usize;
        let in_dim = 512usize;
        let out_dim = 16usize;
        let rank = 8usize;
        let lora_scale = 0.75f64;

        let x_vals: Vec<f32> = (0..(n * in_dim)).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let w_u8_vals: Vec<u8> = (0..(out_dim * in_dim)).map(|i| ((i * 7 + 3) % 256) as u8).collect();
        let scale_vals: Vec<f32> = (0..out_dim).map(|i| 0.01 + (i as f32) * 0.002).collect();
        let a_vals: Vec<f32> = (0..(rank * in_dim)).map(|i| ((i % 19) as f32 - 9.0) * 0.02).collect();
        let b_vals: Vec<f32> = (0..(out_dim * rank)).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();

        let x = Tensor::from_vec(x_vals, (n, in_dim), &dev)?;
        let w_u8 = Tensor::from_vec(w_u8_vals, (out_dim, in_dim), &dev)?;
        let scale_row = Tensor::from_vec(scale_vals.clone(), (1, out_dim), &dev)?;
        let scale_col = Tensor::from_vec(scale_vals, (out_dim, 1), &dev)?;
        let lora_a = Tensor::from_vec(a_vals, (rank, in_dim), &dev)?;
        let lora_b = Tensor::from_vec(b_vals, (out_dim, rank), &dev)?;

        // Reference path: rotate x by H_256, run INT8 ConvRot linear + pre-rotated LoRA
        let a_rot = rotate_activation(&lora_a, &h_256, 256)?;
        let ref_lin = Int8Linear {
            w_u8: Some(w_u8.clone()),
            w_signed_bf16: None,
            w_fused_t: None,
            scale_row: scale_row.clone(),
            loras: vec![LoraBranch {
                a_rot_t: a_rot.t()?.contiguous()?,
                b_t: lora_b.t()?.contiguous()?,
                scale: lora_scale,
                start_step: None,
                end_step: None,
            }],
        };
        let x_rot = rotate_activation(&x, &h_256, 256)?;
        let expected = ref_lin.forward(&x_rot)?;

        // Fused unrotated path: bake (W_int8 * scale) @ H_256 + lora_scale * (B @ A), skip runtime rotation
        let w_f32 = w_u8.to_dtype(DType::F32)?;
        let is_neg = w_u8.ge(128u8)?;
        let w_signed = is_neg.where_cond(&w_f32.affine(1.0, -256.0)?, &w_f32)?;
        let w_unrot = rotate_activation(&w_signed.broadcast_mul(&scale_col)?, &h_256, 256)?;
        let delta = (lora_b.matmul(&lora_a)? * lora_scale)?;
        let w_fused_t = (w_unrot + delta)?.t()?.contiguous()?;
        let fused_lin = Int8Linear {
            w_u8: None,
            w_signed_bf16: None,
            w_fused_t: Some(w_fused_t),
            scale_row,
            loras: Vec::new(),
        };
        assert!(fused_lin.is_unrotated_fused());
        let actual = fused_lin.forward(&x)?;

        let max_err = (actual - expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "Fused unrotated linear max error too large: {}", max_err);
        Ok(())
    }

    #[test]
    fn hardware_opt_profile_adapts_to_dgx_spark_vs_32gb_gpu() {
        // 121 GiB DGX Spark with flash-attn compiled in -> all optimizations ON
        let spark = build_hardware_opt_profile(121, true, false, true, false, None, None, None);
        assert!(spark.fuse_bf16_unrotated_weights);
        assert!(spark.keep_models_resident);
        assert!(spark.use_flash_attn);
        assert_eq!(spark.attention_score_budget_bytes, 4096 * 1024 * 1024);

        // DGX Spark with auto-unload enabled -> resident cache OFF, fusion + flash-attn ON
        let spark_unload = build_hardware_opt_profile(121, true, true, true, false, None, None, None);
        assert!(spark_unload.fuse_bf16_unrotated_weights);
        assert!(!spark_unload.keep_models_resident);
        assert!(spark_unload.use_flash_attn);

        // 32 GB discrete GPU -> keeps compact INT8 weights, no resident cache, uses flash-attn if compiled
        let rtx = build_hardware_opt_profile(0, true, false, true, false, None, None, None);
        assert!(!rtx.fuse_bf16_unrotated_weights);
        assert!(!rtx.keep_models_resident);
        assert!(rtx.use_flash_attn);
        assert_eq!(rtx.attention_score_budget_bytes, 1024 * 1024 * 1024);

        // CPU fallback -> no flash-attn, no resident cache
        let cpu = build_hardware_opt_profile(128, false, false, true, false, None, None, None);
        assert!(!cpu.use_flash_attn);
        assert!(!cpu.keep_models_resident);
    }

    #[test]
    fn context_noise_is_deterministic_and_preserves_clean_at_zero() -> CandleResult<()> {
        let dev = Device::Cpu;
        let clean = Tensor::ones((8, 16), DType::F32, &dev)?;
        let untouched = apply_context_noise_patches(&clean, 0.0, Some(42), 1, &dev)?;
        let max_zero_diff = (untouched - &clean)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert_eq!(max_zero_diff, 0.0);

        let a = apply_context_noise_patches(&clean, 0.05, Some(12345), 100, &dev)?;
        let b = apply_context_noise_patches(&clean, 0.05, Some(12345), 100, &dev)?;
        let c = apply_context_noise_patches(&clean, 0.05, Some(12345), 101, &dev)?;
        let max_ab = (&a - &b)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert_eq!(max_ab, 0.0, "context noise must be deterministic per seed+tag");
        let max_ac = (&a - &c)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_ac > 1e-3, "distinct stream tags must draw independent noise");
        Ok(())
    }

    #[test]
    fn hierakv_sequence_compaction_drops_mid_anchors_and_remaps_offsets() -> CandleResult<()> {
        let dev = Device::Cpu;
        // Sequence layout: [Text 0..3 | Cond 3..5 | Sink 5..7 | Mid 7..11 | Audio 11..13 | Video 13..16]
        let rows: Vec<f32> = (0..16).flat_map(|r| [r as f32, (r * 10) as f32]).collect();
        let h = Tensor::from_vec(rows, (16, 2), &dev)?;
        let cos = Tensor::arange(0u32, 16u32, &dev)?.to_dtype(DType::F32)?.reshape((16, 1, 1))?;
        let sin = (&cos * 2.0)?;
        let segs = vec![(0, 3, 1), (3, 5, 0), (5, 7, 0), (7, 11, 0), (11, 13, 2), (13, 16, 0)];

        let (h_c, cos_c, sin_c, segs_c, aud_c, vid_c) =
            compact_hierakv_sequence(&h, &cos, &sin, &segs, 11, 13, 7, 11)?;

        assert_eq!(h_c.dims(), &[12, 2]);
        assert_eq!(cos_c.dims(), &[12, 1, 1]);
        assert_eq!(sin_c.dims(), &[12, 1, 1]);
        assert_eq!(aud_c, 7);
        assert_eq!(vid_c, 9);
        assert_eq!(segs_c, vec![(0, 3, 1), (3, 5, 0), (5, 7, 0), (7, 9, 2), (9, 12, 0)]);

        // Verify audio/video rows kept exact original values (rows 11..16 -> indices 7..12)
        let kept_first_col: Vec<f32> = h_c.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(kept_first_col, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        Ok(())
    }

    #[test]
    fn lora_prefix_resolution_and_token_refiner_merge_support_comfy_diffusion_model_prefix() -> CandleResult<()> {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join(format!("test_lightx2v_lora_{}.safetensors", uuid::Uuid::new_v4()));

        // Base weight [2, 3], rank 2, alpha = 1.0 => scale = 0.5
        let base_w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), &dev)?;
        let a_t = Tensor::from_vec(vec![1.0f32, 0.0, 2.0, 0.0, 1.0, -1.0], (2, 3), &dev)?;
        let b_t = Tensor::from_vec(vec![2.0f32, 1.0, -1.0, 3.0], (2, 2), &dev)?;
        let alpha_t = Tensor::from_vec(vec![1.0f32], (1,), &dev)?;

        let mut tensors = std::collections::HashMap::new();
        tensors.insert("diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight".to_string(), a_t.clone());
        tensors.insert("diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight".to_string(), b_t.clone());
        tensors.insert("diffusion_model.token_refiner.blocks.0.attn.qkv_proj.alpha".to_string(), alpha_t.clone());
        tensors.insert("blocks.1.mlp.fc1.lora_A.weight".to_string(), a_t.clone());
        tensors.insert("blocks.1.mlp.fc1.lora_B.weight".to_string(), b_t.clone());
        tensors.insert("blocks.1.mlp.fc1.alpha".to_string(), alpha_t);
        safetensors::tensor::serialize_to_file(
            tensors.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            &path,
        ).map_err(|e| candle_core::Error::Msg(e.to_string()))?;

        let sf = SafeTensorsFile::open(&path)?;
        let tr_prefix = resolve_lora_prefix(&sf, "token_refiner.blocks.0.attn.qkv_proj")
            .expect("should match diffusion_model. prefix");
        assert_eq!(tr_prefix, "diffusion_model.token_refiner.blocks.0.attn.qkv_proj");

        let bare_prefix = resolve_lora_prefix(&sf, "blocks.1.mlp.fc1")
            .expect("should match bare prefix");
        assert_eq!(bare_prefix, "blocks.1.mlp.fc1");
        assert!(resolve_lora_prefix(&sf, "blocks.9.mlp.fc2").is_none());

        let merged = merge_dense_lora(base_w.clone(), &sf, &tr_prefix, &dev, DType::F32)?;
        let expected = (&base_w + &(b_t.matmul(&a_t)? * 0.5)?)?;
        let max_err = (merged - expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        let _ = std::fs::remove_file(&path);
        assert!(max_err < 1e-6, "merge_dense_lora max err too high: {}", max_err);
        Ok(())
    }

    #[test]
    fn resolve_packed_audio_sigma_respects_explicit_override() {
        // LightX2V 768p uses shift_v = 6.0, shift_a = 3.0:
        // at q = 0.25, sigma_v = 6*0.25 / (1 + 5*0.25) = 2/3, sigma_a = 3*0.25 / (1 + 2*0.25) = 0.5
        let sigma_v = 2.0 / 3.0;
        let explicit_a = resolve_packed_audio_sigma(sigma_v, Some(0.5));
        assert!((explicit_a - 0.5).abs() < 1e-9, "expected 0.5, got {}", explicit_a);

        // Fallback (None) retains stock shift_v = 12.0 -> shift_a = 3.0 (gives 1/3 at sigma_v = 2/3)
        let fallback_a = resolve_packed_audio_sigma(sigma_v, None);
        assert!(
            (fallback_a - (1.0 / 3.0)).abs() < 1e-6,
            "expected ~0.333333, got {}",
            fallback_a
        );
    }

    #[test]
    fn stacked_and_step_gated_loras_match_exact_math() -> CandleResult<()> {
        let dev = Device::Cpu;
        let base_t = Tensor::zeros((2, 3), DType::F32, &dev)?;
        let a1 = Tensor::ones((2, 1), DType::F32, &dev)?;
        let b1 = Tensor::ones((1, 3), DType::F32, &dev)?;
        let a2 = Tensor::from_vec(vec![2.0f32, -1.0], (2, 1), &dev)?;
        let b2 = Tensor::from_vec(vec![1.0f32, 0.5, -1.0], (1, 3), &dev)?;

        let lin = Int8Linear {
            w_u8: None,
            w_signed_bf16: None,
            w_fused_t: Some(base_t),
            scale_row: Tensor::ones((1, 3), DType::F32, &dev)?,
            loras: vec![
                LoraBranch {
                    a_rot_t: a1,
                    b_t: b1,
                    scale: 0.7,
                    start_step: Some(0),
                    end_step: Some(5),
                },
                LoraBranch {
                    a_rot_t: a2,
                    b_t: b2,
                    scale: 0.5,
                    start_step: Some(5),
                    end_step: Some(8),
                },
            ],
        };
        let x = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &dev)?;
        // Step 2: only branch 1 active -> (1+2)*0.7 = 2.1 across all 3 outputs
        let y2 = lin.forward_at_step(&x, 2)?.flatten_all()?.to_vec1::<f32>()?;
        for v in y2 {
            assert!((v - 2.1).abs() < 1e-5, "step 2 expected 2.1, got {}", v);
        }
        // Step 6: only branch 2 active -> (1*2 + 2*(-1)) = 0.0
        let y6 = lin.forward_at_step(&x, 6)?.flatten_all()?.to_vec1::<f32>()?;
        for v in y6 {
            assert!(v.abs() < 1e-5, "step 6 expected 0.0, got {}", v);
        }
        Ok(())
    }

    #[test]
    fn resolve_lora_keys_supports_down_up_and_strength() -> CandleResult<()> {
        let dev = Device::Cpu;
        let path = std::env::temp_dir().join(format!("test_downup_lora_{}.safetensors", std::process::id()));
        let base_w = Tensor::zeros((2, 3), DType::F32, &dev)?;
        let a_t = Tensor::ones((2, 3), DType::F32, &dev)?;
        let b_t = Tensor::ones((2, 2), DType::F32, &dev)?;
        let mut tensors = std::collections::HashMap::new();
        tensors.insert("diffusion_model.blocks.0.mlp.fc1.lora_down.weight".to_string(), a_t);
        tensors.insert("diffusion_model.blocks.0.mlp.fc1.lora_up.weight".to_string(), b_t);
        safetensors::tensor::serialize_to_file(
            tensors.iter().map(|(k, v)| (k.as_str(), v)),
            None,
            &path,
        ).map_err(|e| candle_core::Error::Msg(e.to_string()))?;

        let sf = SafeTensorsFile::open(&path)?;
        let keys = resolve_lora_keys(&sf, "blocks.0.mlp.fc1").expect("should resolve lora_down/up");
        assert!(keys.alpha_key.is_none());
        let merged = merge_dense_loras(base_w, &[(&sf, &keys, -0.5)], &dev, DType::F32)?;
        let vals = merged.flatten_all()?.to_vec1::<f32>()?;
        let _ = std::fs::remove_file(&path);
        // (B @ A) = all 2.0; absent alpha -> 1.0 * (-0.5) = -1.0
        for v in vals {
            assert!((v + 1.0).abs() < 1e-5, "expected -1.0, got {}", v);
        }
        Ok(())
    }
}
