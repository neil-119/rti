//! Pure Rust implementation of the Lakonik `pi-H3` DWD (Decoding Without a Decoder) Pixel Head
//! (`MiniMaxH3DWDNormOut` + 8-layer shifted-window `SolH3DWDHead`) in Candle.
//!
//! Decodes the final-step pre-final-layer video hidden states directly from the MiniMax-H3 DiT
//! into RGB frames without running the 36-layer Video VAE decoder.
//!
//! References:
//! - `Lakonik/ComfyUI-piFlow`: `modules/architectures/minimax_h3_dwd.py`, `modules/architectures/sol_h3.py`
//! - `Comfy-Org/ComfyUI`: `comfy/ldm/minimax/vae.py` (`NonCausalViT3DDecoder`)
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};

use crate::inference::hadamard::build_hadamard_matrix;
use crate::inference::minimax_vae::{
    apply_vae_rope, layer_norm, linear_2d, load_linear_weight, rms_norm, silu, VaeBlockWeights,
};
use crate::inference::safetensors_loader::SafeTensorsFile;

/// Sol-H3 DWD patch geometry matching `modules/architectures/sol_h3.py`.
pub const DWD_PATCH: usize = 16;
pub const DWD_PATCH_T: usize = 4;
pub const DWD_OUT_CH: usize = 3;
/// Frames dropped from the first latent of every native 5-latent temporal block (`first_t = 1`).
pub const DWD_FRAMES_TO_TRIM: usize = 3;
/// Native temporal block size (5 latents -> 1 + 4*4 = 17 frames; trailing 2 latents -> 1 + 4 = 5 frames).
pub const DWD_BLOCK_T: usize = 5;
/// Local spatial attention window size in Sol tokens (16x16 tokens = 256x256 px).
pub const DWD_WINDOW_HW: usize = 16;
/// Temporal window shift on odd layers.
pub const DWD_TIME_SHIFT: usize = 2;
/// Number of global tokens per native block (4 learned register tokens + 1 zero mask token).
pub const DWD_NUM_GLOBAL: usize = 5;

/// Affine RGB color codec of `SolH3DWDHead` (`COLOR_MEAN` / `COLOR_STD` -> `[-1, 1]`).
pub const DWD_COLOR_MEAN: [f32; 3] = [-0.03, -0.088, -0.188];
pub const DWD_COLOR_STD: [f32; 3] = [0.458, 0.448, 0.45];

/// Affine-free LayerNorm over the last dimension (`eps = 1e-5`), computed in FP32.
fn affine_free_layer_norm(x: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean = x_f32.mean_keepdim(candle_core::D::Minus1)?;
    let centered = x_f32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv_std = (var + eps)?.sqrt()?.recip()?;
    centered.broadcast_mul(&inv_std)
}

/// DWD output norm: affine-free `LayerNorm(x, eps=1e-5) * (1 + scale) + shift`,
/// where `(scale, shift) = linear(silu(t_emb)).chunk(2, dim=-1)`.
/// Note: `scale` is the first half `[0..hidden]` and `shift` is the second half `[hidden..2*hidden]`,
/// matching `MiniMaxH3DWDNormOut` in `modules/architectures/minimax_h3_dwd.py`.
pub struct MiniMaxH3DWDNormOut {
    pub linear_w: Tensor,
    pub linear_b: Tensor,
    pub hidden: usize,
    pub eps: f64,
}

impl MiniMaxH3DWDNormOut {
    pub fn load(sf: &SafeTensorsFile, device: &Device) -> CandleResult<Self> {
        let linear_w = sf.load_tensor("dwd_norm_out.linear.weight", device, DType::F32)?;
        let linear_b = sf.load_tensor("dwd_norm_out.linear.bias", device, DType::F32)?;
        let out_dim = linear_w.dim(0)?;
        if out_dim % 2 != 0 || out_dim == 0 {
            return Err(candle_core::Error::Msg(format!(
                "Invalid dwd_norm_out.linear.weight out_dim: {}",
                out_dim
            )));
        }
        Ok(Self {
            linear_w,
            linear_b,
            hidden: out_dim / 2,
            eps: 1e-5,
        })
    }

    /// Modulates `[S, hidden]` video hidden states using `[t_dim]` (`F32`) video timestep embedding.
    pub fn forward(&self, x: &Tensor, t_emb_video: &Tensor) -> CandleResult<Tensor> {
        let orig_dtype = x.dtype();
        let t_in = if t_emb_video.rank() == 1 {
            t_emb_video.to_dtype(DType::F32)?.unsqueeze(0)?
        } else {
            t_emb_video.to_dtype(DType::F32)?
        };
        let t_act = silu(&t_in)?;
        let mod_out = linear_2d(&t_act, &self.linear_w, Some(&self.linear_b))?;
        let scale = mod_out.narrow(1, 0, self.hidden)?;
        let shift = mod_out.narrow(1, self.hidden, self.hidden)?;

        let normed = affine_free_layer_norm(x, self.eps)?;
        let modulated = normed
            .broadcast_mul(&(scale + 1.0)?)?
            .broadcast_add(&shift)?;
        modulated.to_dtype(orig_dtype)
    }
}

/// One 3D local attention window scheduled to execute when `last_block` becomes ready.
#[derive(Clone, Debug)]
struct WindowTask {
    /// 1 or 2 consecutive block indices spanned by this temporal window.
    b0: usize,
    b1: Option<usize>,
    /// Query indices into the concatenated `[b0]` or `[b0, b1]` live Q/K/V tensor.
    qi: Vec<u32>,
    /// Key/value indices (`qi` followed by the global token indices of `b0` and optional `b1`).
    ki: Vec<u32>,
    /// Number of leading query rows in `qi` that belong to `b0`.
    n_in_b0: usize,
    /// Number of trailing query rows in `qi` that belong to `b1` (0 if single-block window).
    n_in_b1: usize,
}

/// Precomputed schedule and RoPE coordinate tables for one shift parity (even or odd layers).
#[derive(Clone, Debug)]
struct ShiftPlan {
    /// Per-block window-local 3D RoPE IDs `[row_len[b], 3]` flattened (`row_len[b] * 3` floats).
    block_ids: Vec<Vec<f32>>,
    /// Windows dispatched immediately after block `b` computes its Q/K/V.
    windows_at: Vec<Vec<WindowTask>>,
    /// Blocks whose final window finishes at iteration `b` (`done_at[c] == b`).
    blocks_at: Vec<Vec<usize>>,
    /// For each block `c`, inverse permutation `inv_perm[c][row_in_block] = pos_in_cat_chunks`
    /// restoring exact `(t_local, y, x) + global` order from concatenated window chunks + global rows.
    inv_perm: Vec<Vec<u32>>,
}

/// Complete CPU geometry tables matching `NonCausalViT3DDecoder._build_geometry(T, H, W)`.
#[derive(Clone, Debug)]
struct SolH3Geometry {
    nb: usize,
    /// Number of latent frames `n_b` in each block (`5` except possibly trailing block).
    block_t: Vec<usize>,
    /// Number of spatial-temporal patch tokens `n_b * H * W` per block.
    tok_len: Vec<usize>,
    /// Total rows per block `tok_len[b] + S`.
    row_len: Vec<usize>,
    /// `[even_plan, odd_plan]` indexed by `layer_idx % 2`.
    shifts: [ShiftPlan; 2],
}

fn axis_spans(n: usize, shift: usize, size: usize) -> Vec<(usize, usize)> {
    let count = (n + shift + size - 1) / size;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let lo = (i * size).saturating_sub(shift);
        let hi = ((i + 1) * size).saturating_sub(shift).min(n);
        if hi > lo {
            out.push((lo, hi));
        }
    }
    out
}

impl SolH3Geometry {
    fn build(t_len: usize, h_len: usize, w_len: usize) -> CandleResult<Self> {
        if t_len == 0 || h_len == 0 || w_len == 0 {
            return Err(candle_core::Error::Msg(format!(
                "SolH3Geometry requires non-zero (T, H, W), got ({}, {}, {})",
                t_len, h_len, w_len
            )));
        }
        let tb = DWD_BLOCK_T;
        let ws = DWD_WINDOW_HW;
        let s_glob = DWD_NUM_GLOBAL;
        let hw = h_len * w_len;
        let nb = (t_len + tb - 1) / tb;

        let mut block_t = Vec::with_capacity(nb);
        let mut tok_len = Vec::with_capacity(nb);
        let mut row_len = Vec::with_capacity(nb);
        for b in 0..nb {
            let t0 = b * tb;
            let n_b = (t0 + tb).min(t_len) - t0;
            block_t.push(n_b);
            tok_len.push(n_b * hw);
            row_len.push(n_b * hw + s_glob);
        }

        let build_shift = |s_hw: usize, s_t: usize| -> CandleResult<ShiftPlan> {
            // 1. Window-local 3D RoPE coordinates in [-1, 1]; global rows keep [0, 0, 0].
            let mut block_ids = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut coords = vec![0.0f32; row_len[b] * 3];
                let t0 = b * tb;
                let mut ptr = 0usize;
                for dt in 0..block_t[b] {
                    let t_abs = t0 + dt;
                    let id_t = ((((t_abs + s_t) % tb) as f64 + 0.5) / tb as f64 * 2.0 - 1.0) as f32;
                    for y in 0..h_len {
                        let id_y = ((((y + s_hw) % ws) as f64 + 0.5) / ws as f64 * 2.0 - 1.0) as f32;
                        for x in 0..w_len {
                            let id_x = ((((x + s_hw) % ws) as f64 + 0.5) / ws as f64 * 2.0 - 1.0) as f32;
                            coords[ptr] = id_t;
                            coords[ptr + 1] = id_y;
                            coords[ptr + 2] = id_x;
                            ptr += 3;
                        }
                    }
                }
                // Trailing S global rows remain 0.0 (no rotation).
                block_ids.push(coords);
            }

            // 2. Partition (T, H, W) into shifted windows and schedule each window at its last block.
            let mut windows_at: Vec<Vec<WindowTask>> = vec![Vec::new(); nb];
            let mut done_at: Vec<usize> = vec![0; nb];
            let mut chunk_order: Vec<Vec<usize>> = (0..nb)
                .map(|b| Vec::with_capacity(row_len[b]))
                .collect();

            let t_spans = axis_spans(t_len, s_t, tb);
            let y_spans = axis_spans(h_len, s_hw, ws);
            let x_spans = axis_spans(w_len, s_hw, ws);

            for &(t_lo, t_hi) in &t_spans {
                let b0 = t_lo / tb;
                let b1_raw = (t_hi - 1) / tb;
                let b1 = if b1_raw != b0 { Some(b1_raw) } else { None };
                let last_b = b1.unwrap_or(b0);

                // Global key indices in the concatenated [b0] or [b0, b1] buffer.
                let mut gk: Vec<u32> = Vec::with_capacity(if b1.is_some() { 2 * s_glob } else { s_glob });
                for g in 0..s_glob {
                    gk.push((tok_len[b0] + g) as u32);
                }
                if let Some(b1_idx) = b1 {
                    let b1_base = row_len[b0];
                    for g in 0..s_glob {
                        gk.push((b1_base + tok_len[b1_idx] + g) as u32);
                    }
                }

                for &(y_lo, y_hi) in &y_spans {
                    for &(x_lo, x_hi) in &x_spans {
                        let win_t = t_hi - t_lo;
                        let win_y = y_hi - y_lo;
                        let win_x = x_hi - x_lo;
                        let mut qi = Vec::with_capacity(win_t * win_y * win_x);
                        let mut n_in_b0 = 0usize;
                        let mut n_in_b1 = 0usize;

                        for t_abs in t_lo..t_hi {
                            let blk = t_abs / tb;
                            let dt = t_abs - blk * tb;
                            let is_b0 = blk == b0;
                            let concat_offset = if is_b0 { 0 } else { row_len[b0] };
                            for y in y_lo..y_hi {
                                for x in x_lo..x_hi {
                                    let local_row = dt * hw + y * w_len + x;
                                    qi.push((concat_offset + local_row) as u32);
                                    if is_b0 {
                                        n_in_b0 += 1;
                                        chunk_order[b0].push(local_row);
                                    } else {
                                        n_in_b1 += 1;
                                        chunk_order[blk].push(local_row);
                                    }
                                }
                            }
                        }

                        let mut ki = Vec::with_capacity(qi.len() + gk.len());
                        ki.extend_from_slice(&qi);
                        ki.extend_from_slice(&gk);

                        windows_at[last_b].push(WindowTask {
                            b0,
                            b1,
                            qi,
                            ki,
                            n_in_b0,
                            n_in_b1,
                        });
                    }
                }

                done_at[b0] = done_at[b0].max(last_b);
                if let Some(b1_idx) = b1 {
                    done_at[b1_idx] = done_at[b1_idx].max(last_b);
                }
            }

            let mut blocks_at: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for c in 0..nb {
                blocks_at[done_at[c]].push(c);
            }

            // 3. Append each block's S global rows last (matching runtime append order in `blocks_at`),
            //    verify exact bijection over `0..row_len[c]`, and invert into `inv_perm[c]`.
            let mut inv_perm = Vec::with_capacity(nb);
            for c in 0..nb {
                for g in 0..s_glob {
                    chunk_order[c].push(tok_len[c] + g);
                }
                if chunk_order[c].len() != row_len[c] {
                    return Err(candle_core::Error::Msg(format!(
                        "SolH3Geometry partition mismatch on block {}: got {}, expected {}",
                        c,
                        chunk_order[c].len(),
                        row_len[c]
                    )));
                }
                let mut inv = vec![u32::MAX; row_len[c]];
                for (chunk_pos, &dest_row) in chunk_order[c].iter().enumerate() {
                    if dest_row >= row_len[c] || inv[dest_row] != u32::MAX {
                        return Err(candle_core::Error::Msg(format!(
                            "SolH3Geometry duplicate/out-of-range row {} on block {}",
                            dest_row, c
                        )));
                    }
                    inv[dest_row] = chunk_pos as u32;
                }
                inv_perm.push(inv);
            }

            Ok(ShiftPlan {
                block_ids,
                windows_at,
                blocks_at,
                inv_perm,
            })
        };

        let even_plan = build_shift(0, 0)?;
        let odd_plan = build_shift(ws / 2, DWD_TIME_SHIFT)?;

        Ok(Self {
            nb,
            block_t,
            tok_len,
            row_len,
            shifts: [even_plan, odd_plan],
        })
    }
}

/// 8-layer `SolH3DWDHead` pixel refiner (`dwd_pixel_refiner.*`).
pub struct SolH3DWDHead {
    pub feature_expand_w: Tensor,
    pub feature_expand_b: Tensor,
    pub register_tokens: Tensor,
    pub blocks: Vec<VaeBlockWeights>,
    pub norm_out_w: Tensor,
    pub norm_out_b: Tensor,
    pub first_frame_proj_out_w: Tensor,
    pub first_frame_proj_out_b: Tensor,
    pub proj_out_w: Tensor,
    pub proj_out_b: Tensor,
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
}

impl SolH3DWDHead {
    pub fn load(sf: &SafeTensorsFile, device: &Device, dtype: DType) -> CandleResult<Self> {
        let h_256_f32 = build_hadamard_matrix(256, device, DType::F32)?;

        let feature_expand_w = load_linear_weight(
            sf,
            "dwd_pixel_refiner.feature_expand.weight",
            device,
            dtype,
            &h_256_f32,
        )?;
        let feature_expand_b = sf.load_tensor("dwd_pixel_refiner.feature_expand.bias", device, dtype)?;
        let register_tokens = sf.load_tensor("dwd_pixel_refiner.register_tokens", device, dtype)?;
        let norm_out_w = sf.load_tensor("dwd_pixel_refiner.norm_out.weight", device, dtype)?;
        let norm_out_b = sf.load_tensor("dwd_pixel_refiner.norm_out.bias", device, dtype)?;
        let first_frame_proj_out_w = load_linear_weight(
            sf,
            "dwd_pixel_refiner.first_frame_proj_out.weight",
            device,
            dtype,
            &h_256_f32,
        )?;
        let first_frame_proj_out_b =
            sf.load_tensor("dwd_pixel_refiner.first_frame_proj_out.bias", device, dtype)?;
        let proj_out_w = load_linear_weight(
            sf,
            "dwd_pixel_refiner.proj_out.weight",
            device,
            dtype,
            &h_256_f32,
        )?;
        let proj_out_b = sf.load_tensor("dwd_pixel_refiner.proj_out.bias", device, dtype)?;

        let dim = norm_out_w.dim(0)?;
        let dim_head = 64usize;
        if dim == 0 || dim % dim_head != 0 {
            return Err(candle_core::Error::Msg(format!(
                "Invalid SolH3DWDHead dim {} (must be divisible by {})",
                dim, dim_head
            )));
        }
        let heads = dim / dim_head;

        let mut num_layers = 0usize;
        while sf.contains(&format!("dwd_pixel_refiner.blocks.{}.norm1.weight", num_layers)) {
            num_layers += 1;
        }
        if num_layers == 0 {
            return Err(candle_core::Error::Msg(
                "No dwd_pixel_refiner.blocks.* layers found in adapter safetensors".into(),
            ));
        }

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("dwd_pixel_refiner.blocks.{}.", i);
            blocks.push(VaeBlockWeights {
                norm1_w: sf.load_tensor(&format!("{}norm1.weight", p), device, dtype)?,
                to_qkv_w: load_linear_weight(sf, &format!("{}attn.to_qkv.weight", p), device, dtype, &h_256_f32)?,
                to_qkv_b: sf.load_tensor(&format!("{}attn.to_qkv.bias", p), device, dtype)?,
                to_out_w: load_linear_weight(sf, &format!("{}attn.to_out.weight", p), device, dtype, &h_256_f32)?,
                to_out_b: sf.load_tensor(&format!("{}attn.to_out.bias", p), device, dtype)?,
                scale1: sf.load_tensor(&format!("{}scale1", p), device, dtype)?,
                norm2_w: sf.load_tensor(&format!("{}norm2.weight", p), device, dtype)?,
                ff_w1_w: load_linear_weight(sf, &format!("{}ff.w1.weight", p), device, dtype, &h_256_f32)?,
                ff_w1_b: sf.load_tensor(&format!("{}ff.w1.bias", p), device, dtype)?,
                ff_w2_w: load_linear_weight(sf, &format!("{}ff.w2.weight", p), device, dtype, &h_256_f32)?,
                ff_w2_b: sf.load_tensor(&format!("{}ff.w2.bias", p), device, dtype)?,
                scale2: sf.load_tensor(&format!("{}scale2", p), device, dtype)?,
            });
        }

        Ok(Self {
            feature_expand_w,
            feature_expand_b,
            register_tokens,
            blocks,
            norm_out_w,
            norm_out_b,
            first_frame_proj_out_w,
            first_frame_proj_out_b,
            proj_out_w,
            proj_out_b,
            dim,
            heads,
            dim_head,
        })
    }

    /// Computes scaled dot-product attention for `q: [Lq, heads, dh]`, `k, v: [Lk, heads, dh]`
    /// with FP32 softmax accumulation, returning `[Lq, dim]`.
    fn sdpa(&self, q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, dtype: DType) -> CandleResult<Tensor> {
        let lq = q.dim(0)?;
        let q_t = q.transpose(0, 1)?.contiguous()?; // [heads, Lq, dh]
        let k_t = k.transpose(0, 1)?.transpose(1, 2)?.contiguous()?; // [heads, dh, Lk]
        let v_t = v.transpose(0, 1)?.contiguous()?; // [heads, Lk, dh]

        let q_scaled = (q_t * scale)?.contiguous()?;
        let scores = q_scaled.matmul(&k_t)?.to_dtype(DType::F32)?;
        let weights = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
        let out = weights.matmul(&v_t)?; // [heads, Lq, dh]
        out.transpose(0, 1)?.contiguous()?.reshape((lq, self.dim))
    }

    /// Runs `expand` -> 8-layer shifted-window `refine` -> dual projection + affine RGB color decode.
    ///
    /// Input `features`: `[lat_t * (lat_h / 2) * (lat_w / 2), 5376]` (post-`dwd_norm_out`).
    /// Output: `[1, 3, num_frames, lat_h * 16, lat_w * 16]` in `[0.0, 1.0]` (`F32` on CPU).
    pub fn forward(
        &self,
        features: &Tensor,
        lat_t: usize,
        lat_h: usize,
        lat_w: usize,
        device: &Device,
    ) -> CandleResult<Tensor> {
        let dtype = self.feature_expand_w.dtype();
        let h_tok = lat_h / 2;
        let w_tok = lat_w / 2;
        let e_h = 2usize;
        let e_w = 2usize;
        let t_sol = lat_t;
        let h_sol = h_tok * e_h;
        let w_sol = w_tok * e_w;
        let s_glob = DWD_NUM_GLOBAL;

        let geo = SolH3Geometry::build(t_sol, h_sol, w_sol)?;

        // 1. Expand DiT tokens [t, h_tok * w_tok, 5376] into block-major Sol tokens + 5 global tokens/block
        let reg0 = self.register_tokens.get(0)?.to_dtype(dtype)?; // [4, D]
        let mask_tok = Tensor::zeros((1, self.dim), dtype, device)?;
        let global_rows = Tensor::cat(&[&reg0, &mask_tok], 0)?; // [5, D]

        let frames = features
            .to_dtype(dtype)?
            .contiguous()?
            .reshape((t_sol, h_tok * w_tok, features.dim(1)?))?;

        let mut x_blocks: Vec<Tensor> = Vec::with_capacity(geo.nb);
        for b in 0..geo.nb {
            let t0 = b * DWD_BLOCK_T;
            let n_b = geo.block_t[b];
            let f_blk = frames.narrow(0, t0, n_b)?;
            let expanded = linear_2d(&f_blk, &self.feature_expand_w, Some(&self.feature_expand_b))?
                .reshape((n_b, h_tok, w_tok, e_h, e_w, self.dim))?
                .permute((0, 1, 3, 2, 4, 5))?
                .contiguous()?
                .reshape((n_b * h_sol * w_sol, self.dim))?;
            x_blocks.push(Tensor::cat(&[&expanded, &global_rows], 0)?);
        }
        drop(frames);

        // 2. Precompute 3D RoPE inverse frequencies (rot_dim = 48, base = 100.0, 3 axes -> 24 pairs)
        let rot_dim = 48usize;
        let mut inv_freq = Vec::with_capacity(8);
        for i in 0..8 {
            let exponent = (2 * i) as f64 * 3.0 / (rot_dim as f64);
            inv_freq.push((1.0 / 100.0f64.powf(exponent)) as f32);
        }
        let inv_t = Tensor::from_slice(&inv_freq, (1, 1, 1, 8), device)?;
        let scale = 1.0 / (self.dim_head as f64).sqrt();

        // 3. 8-layer shifted-window Sol-H3 refinement (ring=2 live Q/K/V blocks)
        for (li, blk) in self.blocks.iter().enumerate() {
            let shift = &geo.shifts[li % 2];
            let mut q_live: Vec<Option<Tensor>> = vec![None; geo.nb];
            let mut k_live: Vec<Option<Tensor>> = vec![None; geo.nb];
            let mut v_live: Vec<Option<Tensor>> = vec![None; geo.nb];
            let mut out_chunks: Vec<Vec<Tensor>> = vec![Vec::new(); geo.nb];
            let mut global_out_live: Vec<Option<Tensor>> = vec![None; geo.nb];

            for b in 0..geo.nb {
                let len_b = geo.row_len[b];
                let h_n1 = rms_norm(&x_blocks[b], Some(&blk.norm1_w), 1e-5)?;
                let qkv = linear_2d(&h_n1, &blk.to_qkv_w, Some(&blk.to_qkv_b))?
                    .reshape((1, len_b, self.heads, 3 * self.dim_head))?;

                let q_raw = qkv.narrow(3, 0, self.dim_head)?;
                let k_raw = qkv.narrow(3, self.dim_head, self.dim_head)?;
                let v_raw = qkv.narrow(3, 2 * self.dim_head, self.dim_head)?;

                let q_norm = rms_norm(&q_raw, None, 1e-5)?;
                let k_norm = rms_norm(&k_raw, None, 1e-5)?;

                let ids_b = Tensor::from_slice(&shift.block_ids[b], (1, len_b, 3), device)?;
                let angles = (ids_b.unsqueeze(3)?.broadcast_mul(&inv_t)? * (2.0 * std::f64::consts::PI))?
                    .reshape((1, len_b, 24))?;
                let cos = angles.cos()?.to_dtype(dtype)?.reshape((1, len_b, 1, 24))?;
                let sin = angles.sin()?.to_dtype(dtype)?.reshape((1, len_b, 1, 24))?;

                let q_rope = apply_vae_rope(&q_norm, &cos, &sin, rot_dim)?.squeeze(0)?.contiguous()?;
                let k_rope = apply_vae_rope(&k_norm, &cos, &sin, rot_dim)?.squeeze(0)?.contiguous()?;
                let v_blk = v_raw.squeeze(0)?.contiguous()?;

                // Global rows of block `b` attend to all rows of block `b`
                let q_g = q_rope.narrow(0, geo.tok_len[b], s_glob)?;
                let g_out = self.sdpa(&q_g, &k_rope, &v_blk, scale, dtype)?;
                global_out_live[b] = Some(g_out);

                q_live[b] = Some(q_rope);
                k_live[b] = Some(k_rope);
                v_live[b] = Some(v_blk);

                // Run all local windows whose last block is `b`
                for win in &shift.windows_at[b] {
                    let (q_src, k_src, v_src) = match win.b1 {
                        None => (
                            q_live[win.b0].as_ref().expect("b0 q live").clone(),
                            k_live[win.b0].as_ref().expect("b0 k live").clone(),
                            v_live[win.b0].as_ref().expect("b0 v live").clone(),
                        ),
                        Some(b1) => (
                            Tensor::cat(
                                &[
                                    q_live[win.b0].as_ref().expect("b0 q live"),
                                    q_live[b1].as_ref().expect("b1 q live"),
                                ],
                                0,
                            )?,
                            Tensor::cat(
                                &[
                                    k_live[win.b0].as_ref().expect("b0 k live"),
                                    k_live[b1].as_ref().expect("b1 k live"),
                                ],
                                0,
                            )?,
                            Tensor::cat(
                                &[
                                    v_live[win.b0].as_ref().expect("b0 v live"),
                                    v_live[b1].as_ref().expect("b1 v live"),
                                ],
                                0,
                            )?,
                        ),
                    };

                    let qi_t = Tensor::from_slice(&win.qi, win.qi.len(), device)?;
                    let ki_t = Tensor::from_slice(&win.ki, win.ki.len(), device)?;
                    let q_w = q_src.index_select(&qi_t, 0)?;
                    let k_w = k_src.index_select(&ki_t, 0)?;
                    let v_w = v_src.index_select(&ki_t, 0)?;

                    let w_out = self.sdpa(&q_w, &k_w, &v_w, scale, dtype)?;
                    if win.n_in_b0 > 0 {
                        out_chunks[win.b0].push(w_out.narrow(0, 0, win.n_in_b0)?);
                    }
                    if let Some(b1) = win.b1 {
                        if win.n_in_b1 > 0 {
                            out_chunks[b1].push(w_out.narrow(0, win.n_in_b0, win.n_in_b1)?);
                        }
                    }
                }

                // Finalize any blocks whose last window just completed
                for &c in &shift.blocks_at[b] {
                    q_live[c] = None;
                    k_live[c] = None;
                    v_live[c] = None;

                    let mut chunks = std::mem::take(&mut out_chunks[c]);
                    if let Some(g_out) = global_out_live[c].take() {
                        chunks.push(g_out);
                    }
                    let chunk_refs: Vec<&Tensor> = chunks.iter().collect();
                    let cat_out = Tensor::cat(&chunk_refs, 0)?.contiguous()?;
                    let inv_t_c = Tensor::from_slice(&shift.inv_perm[c], shift.inv_perm[c].len(), device)?;
                    let attn_out_c = cat_out.index_select(&inv_t_c, 0)?;

                    // Post-attention: out-projection + residual, then SwiGLU FFN + residual
                    let proj = linear_2d(&attn_out_c, &blk.to_out_w, Some(&blk.to_out_b))?;
                    let h = (&x_blocks[c] + proj.broadcast_mul(&blk.scale1)?)?;

                    let h_n2 = rms_norm(&h, Some(&blk.norm2_w), 1e-5)?;
                    let ff1 = linear_2d(&h_n2, &blk.ff_w1_w, Some(&blk.ff_w1_b))?;
                    let inner_dim = ff1.dim(candle_core::D::Minus1)? / 2;
                    let gate = ff1.narrow(candle_core::D::Minus1, 0, inner_dim)?;
                    let up = ff1.narrow(candle_core::D::Minus1, inner_dim, inner_dim)?;
                    let mlp_act = (silu(&gate)? * up)?;
                    let ff2 = linear_2d(&mlp_act, &blk.ff_w2_w, Some(&blk.ff_w2_b))?;

                    x_blocks[c] = (h + ff2.broadcast_mul(&blk.scale2)?)?;
                }
            }
        }

        // 4. Dual output projection per native block + Affine RGB color decode
        let first_t = DWD_PATCH_T - DWD_FRAMES_TO_TRIM; // 1
        let px_h = h_sol * DWD_PATCH;
        let px_w = w_sol * DWD_PATCH;
        let color_mean = Tensor::from_slice(&DWD_COLOR_MEAN, (1, 3, 1, 1), &Device::Cpu)?;
        let color_std = Tensor::from_slice(&DWD_COLOR_STD, (1, 3, 1, 1), &Device::Cpu)?;

        let mut frame_blocks_cpu: Vec<Tensor> = Vec::with_capacity(geo.nb);
        for b in 0..geo.nb {
            let n_b = geo.block_t[b];
            let patch_tokens = x_blocks[b].narrow(0, 0, geo.tok_len[b])?;
            let y = layer_norm(&patch_tokens, &self.norm_out_w, &self.norm_out_b, 1e-5)?
                .reshape((n_b, h_sol, w_sol, self.dim))?;

            let mut parts: Vec<Tensor> = Vec::with_capacity(2);
            // First latent of every 5-latent block -> 1 frame (`first_frame_proj_out`)
            let y0 = y.narrow(0, 0, 1)?.reshape((h_sol * w_sol, self.dim))?;
            let f0 = linear_2d(&y0, &self.first_frame_proj_out_w, Some(&self.first_frame_proj_out_b))?
                .reshape((h_sol, w_sol, DWD_OUT_CH, first_t, DWD_PATCH, DWD_PATCH))?
                .permute((3, 2, 0, 4, 1, 5))?
                .contiguous()?
                .reshape((first_t, DWD_OUT_CH, px_h, px_w))?;
            parts.push(f0);

            // Remaining latents 1..n_b -> 4 frames each (`proj_out`)
            if n_b > 1 {
                let y_rest = y.narrow(0, 1, n_b - 1)?.reshape(((n_b - 1) * h_sol * w_sol, self.dim))?;
                let f_rest = linear_2d(&y_rest, &self.proj_out_w, Some(&self.proj_out_b))?
                    .reshape(&[n_b - 1, h_sol, w_sol, DWD_OUT_CH, DWD_PATCH_T, DWD_PATCH, DWD_PATCH])?
                    .permute(&[0usize, 4, 3, 1, 5, 2, 6][..])?
                    .contiguous()?
                    .reshape(((n_b - 1) * DWD_PATCH_T, DWD_OUT_CH, px_h, px_w))?;
                parts.push(f_rest);
            }

            let block_px = if parts.len() == 1 {
                parts.pop().unwrap()
            } else {
                Tensor::cat(&[&parts[0], &parts[1]], 0)?
            };

            // Affine RGB decode in FP32 on CPU: ((px * std + mean).clamp(-1, 1) + 1) * 0.5 -> [0, 1]
            let px_cpu = block_px.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let neg1_1 = px_cpu
                .broadcast_mul(&color_std)?
                .broadcast_add(&color_mean)?
                .clamp(-1.0f32, 1.0f32)?;
            let rgb_01 = ((neg1_1 + 1.0)? * 0.5)?;
            frame_blocks_cpu.push(rgb_01);
        }

        let refs: Vec<&Tensor> = frame_blocks_cpu.iter().collect();
        let all_frames = Tensor::cat(&refs, 0)?; // [F, 3, H_px, W_px]
        // Return [1, 3, F, H_px, W_px] matching `MiniMaxH3VideoVAE::decode` output layout!
        all_frames.permute((1, 0, 2, 3))?.contiguous()?.unsqueeze(0)
    }
}

/// Complete `pi-H3` DWD Pixel Decoder (`dwd_norm_out` + `SolH3DWDHead`).
pub struct MiniMaxH3DWD {
    pub dwd_norm_out: MiniMaxH3DWDNormOut,
    pub refiner: SolH3DWDHead,
}

impl MiniMaxH3DWD {
    /// Loads the DWD output norm and 8-layer `SolH3DWDHead` directly from
    /// `pi_h3_2step_dwd_adapter_int8_convrot.safetensors`.
    pub fn load(adapter_path: &Path, device: &Device, dtype: DType) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!(
            "[RTI Pure Rust DWD] Loading SolH3DWDHead from {:?} onto {:?}...",
            adapter_path, device
        );
        let sf = SafeTensorsFile::open(adapter_path)?;
        let dwd_norm_out = MiniMaxH3DWDNormOut::load(&sf, device)?;
        let refiner = SolH3DWDHead::load(&sf, device, dtype)?;
        println!(
            "[RTI Pure Rust DWD] Loaded {}-layer SolH3DWDHead in {:.2?}!",
            refiner.blocks.len(),
            t0.elapsed()
        );
        Ok(Self {
            dwd_norm_out,
            refiner,
        })
    }

    /// Decodes final-step DiT video hidden states `[lat_t * (lat_h/2) * (lat_w/2), 5376]`
    /// and video timestep embedding `[8]` into `[1, 3, num_frames, lat_h * 16, lat_w * 16]` in `[0.0, 1.0]` on CPU.
    pub fn decode(
        &self,
        video_hidden: &Tensor,
        t_emb_video: &Tensor,
        lat_t: usize,
        lat_h: usize,
        lat_w: usize,
        device: &Device,
    ) -> CandleResult<Tensor> {
        let t0 = Instant::now();
        let normed = self.dwd_norm_out.forward(video_hidden, t_emb_video)?;
        let frames = self.refiner.forward(&normed, lat_t, lat_h, lat_w, device)?;
        println!(
            "[RTI Pure Rust DWD] Decoded {} frames ({}x{}) directly without Video VAE in {:.2?}",
            frames.dim(2)?,
            frames.dim(4)?,
            frames.dim(3)?,
            t0.elapsed()
        );
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sol_h3_geometry_exact_partition_multiple_shapes() -> CandleResult<()> {
        for &(t, h, w) in &[(2, 8, 8), (7, 20, 28), (12, 30, 44), (72, 30, 44)] {
            let geo = SolH3Geometry::build(t, h, w)?;
            let expected_nb = (t + DWD_BLOCK_T - 1) / DWD_BLOCK_T;
            assert_eq!(geo.nb, expected_nb);
            assert_eq!(geo.block_t.iter().sum::<usize>(), t);
            for s in 0..2 {
                assert_eq!(geo.shifts[s].inv_perm.len(), expected_nb);
                for b in 0..expected_nb {
                    let mut sorted = geo.shifts[s].inv_perm[b].clone();
                    sorted.sort_unstable();
                    let expected: Vec<u32> = (0..geo.row_len[b] as u32).collect();
                    assert_eq!(sorted, expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dwd_norm_out_uses_silu_and_scale_then_shift() -> CandleResult<()> {
        let dev = Device::Cpu;
        // hidden = 2, t_dim = 2
        // scale = [1.0, 2.0], shift = [0.5, -0.5] regardless of t_emb via zero weight + bias
        let linear_w = Tensor::zeros((4, 2), DType::F32, &dev)?;
        let linear_b = Tensor::from_slice(&[1.0f32, 2.0, 0.5, -0.5], 4, &dev)?;
        let norm_out = MiniMaxH3DWDNormOut {
            linear_w,
            linear_b,
            hidden: 2,
            eps: 1e-5,
        };

        // x = [[0.0, 2.0]] -> mean = 1.0, centered = [-1.0, 1.0], var = 1.0 -> normed ≈ [-1.0, 1.0]
        // out = [-1*(1+1)+0.5, 1*(1+2)-0.5] = [-1.5, 2.5]
        let x = Tensor::from_slice(&[0.0f32, 2.0], (1, 2), &dev)?;
        let t_emb = Tensor::from_slice(&[0.5f32, -0.5], 2, &dev)?;
        let y = norm_out.forward(&x, &t_emb)?.flatten_all()?.to_vec1::<f32>()?;
        assert!((y[0] - (-1.5)).abs() < 1e-3, "y[0]={}", y[0]);
        assert!((y[1] - 2.5).abs() < 1e-3, "y[1]={}", y[1]);
        Ok(())
    }

    #[test]
    fn sol_h3_dwd_head_synthetic_shape_and_range() -> CandleResult<()> {
        let dev = Device::Cpu;
        let dim = 64usize; // 1 head * 64 dim_head
        let dit_hidden = 16usize;
        let lat_t = 7usize; // block0=5 (17 frames) + block1=2 (5 frames) = 22 frames
        let lat_h = 4usize; // 64 px
        let lat_w = 4usize; // 64 px

        let make_block = || -> CandleResult<VaeBlockWeights> {
            Ok(VaeBlockWeights {
                norm1_w: Tensor::ones(dim, DType::F32, &dev)?,
                to_qkv_w: Tensor::zeros((3 * dim, dim), DType::F32, &dev)?,
                to_qkv_b: Tensor::zeros(3 * dim, DType::F32, &dev)?,
                to_out_w: Tensor::zeros((dim, dim), DType::F32, &dev)?,
                to_out_b: Tensor::zeros(dim, DType::F32, &dev)?,
                scale1: Tensor::ones(dim, DType::F32, &dev)?,
                norm2_w: Tensor::ones(dim, DType::F32, &dev)?,
                ff_w1_w: Tensor::zeros((dim * 8, dim), DType::F32, &dev)?,
                ff_w1_b: Tensor::zeros(dim * 8, DType::F32, &dev)?,
                ff_w2_w: Tensor::zeros((dim, dim * 4), DType::F32, &dev)?,
                ff_w2_b: Tensor::zeros(dim, DType::F32, &dev)?,
                scale2: Tensor::ones(dim, DType::F32, &dev)?,
            })
        };

        let head = SolH3DWDHead {
            feature_expand_w: Tensor::zeros((4 * dim, dit_hidden), DType::F32, &dev)?,
            feature_expand_b: Tensor::zeros(4 * dim, DType::F32, &dev)?,
            register_tokens: Tensor::zeros((1, 4, dim), DType::F32, &dev)?,
            blocks: vec![make_block()?, make_block()?],
            norm_out_w: Tensor::ones(dim, DType::F32, &dev)?,
            norm_out_b: Tensor::zeros(dim, DType::F32, &dev)?,
            first_frame_proj_out_w: Tensor::zeros((DWD_OUT_CH * 1 * DWD_PATCH * DWD_PATCH, dim), DType::F32, &dev)?,
            first_frame_proj_out_b: Tensor::zeros(DWD_OUT_CH * 1 * DWD_PATCH * DWD_PATCH, DType::F32, &dev)?,
            proj_out_w: Tensor::zeros((DWD_OUT_CH * DWD_PATCH_T * DWD_PATCH * DWD_PATCH, dim), DType::F32, &dev)?,
            proj_out_b: Tensor::zeros(DWD_OUT_CH * DWD_PATCH_T * DWD_PATCH * DWD_PATCH, DType::F32, &dev)?,
            dim,
            heads: 1,
            dim_head: 64,
        };

        let features = Tensor::zeros((lat_t * (lat_h / 2) * (lat_w / 2), dit_hidden), DType::F32, &dev)?;
        let out = head.forward(&features, lat_t, lat_h, lat_w, &dev)?;
        assert_eq!(out.dims(), &[1, 3, 22, lat_h * 16, lat_w * 16]);
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        assert!(vals.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        // Zero raw output -> (COLOR_MEAN + 1) * 0.5: R=0.485, G=0.456, B=0.406 (exact ImageNet mean!)
        assert!((vals[0] - 0.485).abs() < 1e-4, "expected R=0.485, got {}", vals[0]);
        Ok(())
    }
}
