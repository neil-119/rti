//! Pure Rust implementation of the 3D ViT Video VAE Decoder for MiniMax H3.
//! Decodes 24-channel flow-matched video latents into full-resolution RGB video frames
//! on NVIDIA RTX 5090 using Candle on CUDA.
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};

use crate::inference::hadamard::build_hadamard_matrix;
use crate::inference::safetensors_loader::SafeTensorsFile;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub const LATENTS_MEAN: [f32; 24] = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
];

pub const LATENTS_STD: [f32; 24] = [
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
];

pub(crate) fn linear_2d(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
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

pub(crate) fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let var = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (var + eps)?.sqrt()?.recip()?;
    let normed = x_f32.broadcast_mul(&norm)?.to_dtype(orig_dtype)?;
    if let Some(w) = weight {
        normed.broadcast_mul(w)
    } else {
        Ok(normed)
    }
}

pub(crate) fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean = x_f32.mean_keepdim(candle_core::D::Minus1)?;
    let centered = x_f32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let norm = (var + eps)?.sqrt()?.recip()?;
    let normed = centered.broadcast_mul(&norm)?.to_dtype(orig_dtype)?;
    normed.broadcast_mul(weight)?.broadcast_add(bias)
}

pub(crate) fn silu(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sig = candle_nn::ops::sigmoid(&x_f32)?;
    let out = x_f32.mul(&sig)?.to_dtype(orig_dtype)?;
    Ok(out)
}

/// Computes 3D RoPE coordinates for VAE
pub fn create_vae_token_ids(t: usize, h: usize, w: usize, device: &Device) -> CandleResult<Tensor> {
    let num_tokens = t * h * w;
    let mut coords = Vec::with_capacity(num_tokens * 3);

    for it in 0..t {
        let t_norm = (it as f64 + 0.5) / t as f64 * 2.0 - 1.0;
        for ih in 0..h {
            let h_norm = (ih as f64 + 0.5) / h as f64 * 2.0 - 1.0;
            for iw in 0..w {
                let w_norm = (iw as f64 + 0.5) / w as f64 * 2.0 - 1.0;
                coords.push(t_norm as f32);
                coords.push(h_norm as f32);
                coords.push(w_norm as f32);
            }
        }
    }
    Tensor::from_vec(coords, (1, num_tokens, 3), device)
}

/// Applies 3D RoPE to Q and K in VAE attention
pub fn apply_vae_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot_dim: usize,
) -> CandleResult<Tensor> {
    let x_rot = x.narrow(candle_core::D::Minus1, 0, rot_dim)?;
    let x_pass = x.narrow(candle_core::D::Minus1, rot_dim, x.dim(candle_core::D::Minus1)? - rot_dim)?;

    let half = rot_dim / 2;
    let x1 = x_rot.narrow(candle_core::D::Minus1, 0, half)?;
    let x2 = x_rot.narrow(candle_core::D::Minus1, half, half)?;

    // out1 = c * x1 - s * x2, out2 = s * x1 + c * x2
    let out1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
    let out2 = (x1.broadcast_mul(sin)? + x2.broadcast_mul(cos)?)?;
    let x_rotated = Tensor::cat(&[&out1, &out2], candle_core::D::Minus1)?;
    Tensor::cat(&[&x_rotated, &x_pass], candle_core::D::Minus1)
}

/// VAE Transformer block weights
pub struct VaeBlockWeights {
    pub norm1_w: Tensor,
    pub to_qkv_w: Tensor,
    pub to_qkv_b: Tensor,
    pub to_out_w: Tensor,
    pub to_out_b: Tensor,
    pub scale1: Tensor,
    pub norm2_w: Tensor,
    pub ff_w1_w: Tensor,
    pub ff_w1_b: Tensor,
    pub ff_w2_w: Tensor,
    pub ff_w2_b: Tensor,
    pub scale2: Tensor,
}

/// Complete MiniMax H3 3D ViT Video VAE Decoder in Candle
pub struct MiniMaxH3VideoVAE {
    pub post_quant_conv_w: Tensor,
    pub post_quant_conv_b: Tensor,
    pub x_embedder_w: Tensor,
    pub x_embedder_b: Tensor,
    pub register_tokens: Tensor,
    pub norm_out_w: Tensor,
    pub norm_out_b: Tensor,
    pub proj_out_w: Tensor,
    pub proj_out_b: Tensor,
    pub blocks: Vec<VaeBlockWeights>,
    pub h_256: Tensor,
}

/// Loads and dequantizes an INT8 ConvRot linear weight matrix in FP32 before casting to `dtype`,
/// matching `torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype`.
pub(crate) fn load_linear_weight(
    sf: &SafeTensorsFile,
    name: &str,
    device: &Device,
    dtype: DType,
    h_256_f32: &Tensor,
) -> CandleResult<Tensor> {
    let scale_name = format!("{}_scale", name);
    if let Ok(scale_f32) = sf.load_tensor(&scale_name, device, DType::F32) {
        let w_f32 = sf.load_tensor(name, device, DType::F32)?;
        let scaled = w_f32.broadcast_mul(&scale_f32)?;
        let rotated = crate::inference::hadamard::rotate_activation(&scaled, h_256_f32, 256)?;
        rotated.to_dtype(dtype)
    } else {
        sf.load_tensor(name, device, dtype)
    }
}

pub fn split_tiles(
    input_len: usize,
    tile_size: usize,
    tile_overlap_min: usize,
    vae_ratio: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile_size >= input_len {
        return (vec![0], vec![input_len], vec![]);
    }
    let mut n = (input_len + tile_size - 1) / tile_size;
    let mut overlaps;
    let remaining;
    loop {
        overlaps = vec![tile_overlap_min; n - 1];
        let sum_overlaps: usize = overlaps.iter().sum();
        let total = tile_size * n;
        if total < sum_overlaps + input_len {
            n += 1;
            continue;
        }
        remaining = total - sum_overlaps - input_len;
        break;
    }
    let remaining_units = remaining / vae_ratio;
    for i in 0..remaining_units {
        overlaps[i % (n - 1)] += vae_ratio;
    }
    let mut tile_start_idx = vec![0];
    for i in 0..(n - 1) {
        let last = *tile_start_idx.last().unwrap();
        tile_start_idx.push(last + tile_size - overlaps[i]);
    }
    (tile_start_idx, vec![tile_size; n], overlaps)
}

pub fn blend_tensors(
    a: &Tensor,
    b: &Tensor,
    blend_extent: usize,
    dim: usize,
    device: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let dim_a = a.dim(dim)?;
    let dim_b = b.dim(dim)?;
    let extent = blend_extent.min(dim_a).min(dim_b);
    if extent == 0 {
        return Ok(b.clone());
    }

    let mut w_a = Vec::with_capacity(extent);
    let mut w_b = Vec::with_capacity(extent);
    for pos in 0..extent {
        let frac = pos as f32 / extent as f32;
        w_a.push(1.0f32 - frac);
        w_b.push(frac);
    }

    let mut weight_shape = vec![1usize; a.dims().len()];
    weight_shape[dim] = extent;

    let wa_tensor = Tensor::from_vec(w_a, weight_shape.clone(), device)?;
    let wb_tensor = Tensor::from_vec(w_b, weight_shape, device)?;

    let slice_a = a.narrow(dim, dim_a - extent, extent)?.to_dtype(DType::F32)?;
    let slice_b = b.narrow(dim, 0, extent)?.to_dtype(DType::F32)?;

    let blended = (slice_a.broadcast_mul(&wa_tensor)? + slice_b.broadcast_mul(&wb_tensor)?)?.to_dtype(dtype)?;

    if extent < dim_b {
        let slice_b_rest = b.narrow(dim, extent, dim_b - extent)?;
        Tensor::cat(&[&blended, &slice_b_rest], dim)
    } else {
        Ok(blended)
    }
}

impl MiniMaxH3VideoVAE {
    /// Loads VAE weights from SafeTensors onto CUDA device
    pub fn load(path: &Path, device: &Device, dtype: DType) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!("[RTI Pure Rust VAE] Loading 3D ViT Video VAE weights from {:?} onto {:?}...", path, device);

        let h_256_f32 = build_hadamard_matrix(256, device, DType::F32)?;
        let h_256 = h_256_f32.to_dtype(dtype)?;
        let sf = SafeTensorsFile::open(path)?;

        let post_quant_conv_w = sf.load_tensor("post_quant_conv.weight", device, dtype)?;
        let post_quant_conv_b = sf.load_tensor("post_quant_conv.bias", device, dtype)?;

        let x_embedder_w = sf.load_tensor("decoder.x_embedder.weight", device, dtype)?;
        let x_embedder_b = sf.load_tensor("decoder.x_embedder.bias", device, dtype)?;
        let register_tokens = sf.load_tensor("decoder.register_tokens", device, dtype)?;

        let norm_out_w = sf.load_tensor("decoder.norm_out.weight", device, dtype)?;
        let norm_out_b = sf.load_tensor("decoder.norm_out.bias", device, dtype)?;
        let proj_out_w = load_linear_weight(&sf, "decoder.proj_out.weight", device, dtype, &h_256_f32)?;
        let proj_out_b = sf.load_tensor("decoder.proj_out.bias", device, dtype)?;

        println!("[RTI Pure Rust VAE] Loading and dequantizing 36 Decoder Transformer blocks (FP32 ConvRot)...");
        let mut blocks = Vec::with_capacity(36);
        for i in 0..36 {
            let p = format!("decoder.transformer_blocks.{}.", i);
            blocks.push(VaeBlockWeights {
                norm1_w: sf.load_tensor(&format!("{}norm1.weight", p), device, dtype)?,
                to_qkv_w: load_linear_weight(&sf, &format!("{}attn.to_qkv.weight", p), device, dtype, &h_256_f32)?,
                to_qkv_b: sf.load_tensor(&format!("{}attn.to_qkv.bias", p), device, dtype)?,
                to_out_w: load_linear_weight(&sf, &format!("{}attn.to_out.weight", p), device, dtype, &h_256_f32)?,
                to_out_b: sf.load_tensor(&format!("{}attn.to_out.bias", p), device, dtype)?,
                scale1: sf.load_tensor(&format!("{}scale1", p), device, dtype)?,
                norm2_w: sf.load_tensor(&format!("{}norm2.weight", p), device, dtype)?,
                ff_w1_w: load_linear_weight(&sf, &format!("{}ff.w1.weight", p), device, dtype, &h_256_f32)?,
                ff_w1_b: sf.load_tensor(&format!("{}ff.w1.bias", p), device, dtype)?,
                ff_w2_w: load_linear_weight(&sf, &format!("{}ff.w2.weight", p), device, dtype, &h_256_f32)?,
                ff_w2_b: sf.load_tensor(&format!("{}ff.w2.bias", p), device, dtype)?,
                scale2: sf.load_tensor(&format!("{}scale2", p), device, dtype)?,
            });
        }

        println!("[RTI Pure Rust VAE] Loaded in {:.2?}!", t0.elapsed());

        Ok(Self {
            post_quant_conv_w,
            post_quant_conv_b,
            x_embedder_w,
            x_embedder_b,
            register_tokens,
            norm_out_w,
            norm_out_b,
            proj_out_w,
            proj_out_b,
            blocks,
            h_256,
        })
    }

    /// Decodes a single spatial tile of latent features [1, 24, total_t, h_lat, w_lat]
    pub fn decode_pixels(&self, z: &Tensor, device: &Device) -> CandleResult<Tensor> {
        let dtype = z.dtype();
        let dims = z.dims();
        let (total_t, h_lat, w_lat) = (dims[2], dims[3], dims[4]);

        // 1. post_quant_conv: 1x1x1 conv on 24 channels
        let z_flat = z.permute((0, 2, 3, 4, 1))?.contiguous()?.reshape((total_t * h_lat * w_lat, 24))?;
        let pq_weight = self.post_quant_conv_w.reshape((24, 24))?;
        let z_conv = linear_2d(&z_flat, &pq_weight, Some(&self.post_quant_conv_b))?;

        // 2. x_embedder: Linear(24, 2048)
        let mut h = linear_2d(&z_conv, &self.x_embedder_w, Some(&self.x_embedder_b))?.unsqueeze(0)?;
        let num_patches = h.dim(1)?;

        // 3. Append register tokens [1, 4, 2048] and mask token [1, 1, 2048]
        let mask_token = Tensor::zeros((1, 1, 2048), dtype, device)?;
        h = Tensor::cat(&[&h, &self.register_tokens, &mask_token], 1)?;
        let total_tokens = h.dim(1)?;

        // 4. 3D RoPE positional embedding in FP32
        let img_ids = create_vae_token_ids(total_t, h_lat, w_lat, device)?;
        let suffix_ids = Tensor::zeros((1, 5, 3), DType::F32, device)?;
        let full_ids = Tensor::cat(&[&img_ids, &suffix_ids], 1)?;

        let rot_dim = 48;
        let mut inv_freq = Vec::with_capacity(8);
        for i in 0..8 {
            let exponent = (2 * i) as f64 * 3.0 / 48.0;
            inv_freq.push((1.0 / 100.0f64.powf(exponent)) as f32);
        }
        let inv_t = Tensor::from_slice(&inv_freq, (1, 1, 1, 8), device)?;
        let angles = (full_ids.unsqueeze(3)?.broadcast_mul(&inv_t)? * (2.0 * std::f64::consts::PI))?
            .reshape((1, total_tokens, 24))?;
        let cos = angles.cos()?.to_dtype(dtype)?.reshape((1, total_tokens, 1, 24))?;
        let sin = angles.sin()?.to_dtype(dtype)?.reshape((1, total_tokens, 1, 24))?;

        // 5. 36 Transformer blocks
        let heads = 32;
        let dim_head = 64;
        let scale = 1.0 / (dim_head as f64).sqrt();

        for block in self.blocks.iter() {
            // Attention
            let h_norm1 = rms_norm(&h, Some(&block.norm1_w), 1e-5)?;
            let qkv = linear_2d(&h_norm1, &block.to_qkv_w, Some(&block.to_qkv_b))?
                .reshape((1, total_tokens, heads, 3 * dim_head))?;

            let q_raw = qkv.narrow(3, 0, dim_head)?;
            let k_raw = qkv.narrow(3, dim_head, dim_head)?;
            let v_raw = qkv.narrow(3, 2 * dim_head, dim_head)?;

            let q_norm = rms_norm(&q_raw, None, 1e-5)?;
            let k_norm = rms_norm(&k_raw, None, 1e-5)?;

            let q_rope = apply_vae_rope(&q_norm, &cos, &sin, rot_dim)?;
            let k_rope = apply_vae_rope(&k_norm, &cos, &sin, rot_dim)?;

            let q_t = q_rope.transpose(1, 2)?.contiguous()?;
            let k_t = k_rope.transpose(1, 2)?.contiguous()?;
            let v_t = v_raw.transpose(1, 2)?.contiguous()?;

            // FP32 softmax accumulation to prevent BF16 precision loss over 1,797 tile tokens
            let q_scaled = (q_t * scale)?.contiguous()?;
            let k_trans = k_t.transpose(2, 3)?.contiguous()?;
            let scores = q_scaled.matmul(&k_trans)?.to_dtype(DType::F32)?;
            let attn_weights = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
            let attn_out = attn_weights.matmul(&v_t)?;
            let attn_flat = attn_out.transpose(1, 2)?.contiguous()?.reshape((1, total_tokens, heads * dim_head))?;

            let out = linear_2d(&attn_flat, &block.to_out_w, Some(&block.to_out_b))?;
            h = (h + out.broadcast_mul(&block.scale1)?)?;

            // FeedForward
            let h_norm2 = rms_norm(&h, Some(&block.norm2_w), 1e-5)?;
            let ff1 = linear_2d(&h_norm2, &block.ff_w1_w, Some(&block.ff_w1_b))?;
            let inner_dim = ff1.dim(candle_core::D::Minus1)? / 2;
            let gate = ff1.narrow(candle_core::D::Minus1, 0, inner_dim)?;
            let up = ff1.narrow(candle_core::D::Minus1, inner_dim, inner_dim)?;
            let mlp_act = (silu(&gate)? * up)?;
            let ff2 = linear_2d(&mlp_act, &block.ff_w2_w, Some(&block.ff_w2_b))?;

            h = (h + ff2.broadcast_mul(&block.scale2)?)?;
        }

        // 6. Output projection: norm_out -> proj_out
        let h_norm_out = layer_norm(&h, &self.norm_out_w, &self.norm_out_b, 1e-5)?;
        let output = linear_2d(&h_norm_out, &self.proj_out_w, Some(&self.proj_out_b))?;

        // Slice to original num_patches (discard suffix tokens)
        let patch_out = output.narrow(1, 0, num_patches)?;

        // Reshape: [1, total_t, h_lat, w_lat, 3, 4, 16, 16] -> [1, 3, total_t * 4, h_lat * 16, w_lat * 16]
        let reshaped = patch_out.contiguous()?.reshape(&[1, total_t, h_lat, w_lat, 3, 4, 16, 16])?;
        let perm_order: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
        let permuted = reshaped.permute(&perm_order[..])?.contiguous()?;

        permuted.reshape((1, 3, total_t * 4, h_lat * 16, w_lat * 16))
    }

    /// Computes `(pad_tokens, num_chunks)` matching `MiniMaxH3VideoVAE._decode_temporal_chunks` in `comfy/ldm/minimax/vae.py`.
    fn decode_temporal_chunks(z_len: usize) -> (usize, usize) {
        let token_drop = 3usize;
        let tokens_chunk_size = 5usize;
        let pseudo_total = z_len + token_drop;
        let mut pad_tokens = (tokens_chunk_size - (pseudo_total % tokens_chunk_size)) % tokens_chunk_size;
        let total = pseudo_total + pad_tokens;
        let mut num_chunks = (total / tokens_chunk_size).saturating_sub(1);
        if num_chunks < 1 {
            pad_tokens += tokens_chunk_size;
            num_chunks = 1;
        }
        (pad_tokens, num_chunks)
    }

    /// Computes exact target frame count matching `MiniMaxH3VideoVAE._decode_temporal_frame_plan` in `comfy/ldm/minimax/vae.py`.
    fn decode_temporal_frame_plan(z_len_padded: usize, num_chunks: usize, pad_tokens: usize) -> usize {
        let tokens_chunk_size = 5usize;
        let token_overlap = 2usize;
        let vae_ratio_t = 4usize;
        let frame_pre_padding = 3usize;
        let chunk_dec = tokens_chunk_size * vae_ratio_t; // 20
        let split_count = 2usize;

        let mut total_frames = 0usize;
        let mut final_overlap_frames = 0usize;

        for i in 0..num_chunks {
            let t_start = i * tokens_chunk_size;
            let t_end = t_start + tokens_chunk_size + token_overlap;
            let clip_token_len = t_end.min(z_len_padded).saturating_sub(t_start.min(z_len_padded));
            let clip_frame_len = clip_token_len * vae_ratio_t;

            for j in 0..split_count {
                let f_start = j * chunk_dec;
                let f_end = (f_start + chunk_dec).min(clip_frame_len);
                let chunk_frames = f_end.saturating_sub(f_start).saturating_sub(frame_pre_padding);
                if j == 0 {
                    total_frames += chunk_frames;
                } else {
                    final_overlap_frames = chunk_frames;
                }
            }
        }
        total_frames += final_overlap_frames;

        let pad_frames = if pad_tokens == 0 {
            0usize
        } else {
            let z_before = z_len_padded.saturating_sub(pad_tokens);
            let mut pf = 0usize;
            for k in 0..pad_tokens {
                if (z_before + k) % tokens_chunk_size == 0 {
                    pf += 1; // clip_length (17) % vae_ratio_t (4) == 1
                } else {
                    pf += vae_ratio_t;
                }
            }
            pf
        };
        total_frames.saturating_sub(pad_frames).max(1)
    }

    /// Decodes a 7-token (or `t_clip`-token) latent clip `[1, 24, t_clip, H_lat, W_lat]` (already un-normalized)
    /// into raw un-finalized pixel space `[1, 3, t_clip * 4, H_lat * 16, W_lat * 16]` with spatial tiling.
    fn tiled_decode_clip(&self, z: &Tensor, device: &Device) -> CandleResult<Tensor> {
        let dtype = z.dtype();
        let dims = z.dims();
        let (_b, _c, _t_lat, h_lat, w_lat) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let height = h_lat * 16;
        let width = w_lat * 16;

        let (y_idx, y_len, y_overlap) = split_tiles(height, 256, 64, 16);
        let (x_idx, x_len, x_overlap) = split_tiles(width, 256, 64, 16);

        let mut row_strips: Vec<Tensor> = Vec::with_capacity(y_idx.len());
        let mut prev_row_overlap: Option<Tensor> = None;

        for (i, (&i_pos, &i_len)) in y_idx.iter().zip(y_len.iter()).enumerate() {
            let zi = i_pos / 16;
            let zl = i_len / 16;
            let z_row = z.narrow(3, zi, zl)?;

            let mut left_tail: Option<Tensor> = None;
            let mut col_pieces: Vec<Tensor> = Vec::with_capacity(x_idx.len());

            for (j, (&j_pos, &j_len)) in x_idx.iter().zip(x_len.iter()).enumerate() {
                let xj = j_pos / 16;
                let xl = j_len / 16;
                let tile_z = z_row.narrow(4, xj, xl)?;

                let mut tile = self.decode_pixels(&tile_z, device)?;

                if j > 0 {
                    let overlap = x_overlap[j - 1];
                    let tail = left_tail.take().expect("left_tail missing");
                    tile = blend_tensors(&tail, &tile, overlap, 4, device, dtype)?;
                }

                if j < x_idx.len() - 1 {
                    let next_overlap = x_overlap[j];
                    let w_cur = tile.dim(4)?;
                    left_tail = Some(tile.narrow(4, w_cur - next_overlap, next_overlap)?);
                    col_pieces.push(tile.narrow(4, 0, w_cur - next_overlap)?);
                } else {
                    col_pieces.push(tile);
                }
            }

            let col_refs: Vec<&Tensor> = col_pieces.iter().collect();
            let mut full_row = Tensor::cat(&col_refs, 4)?;

            if i > 0 {
                let overlap = y_overlap[i - 1];
                let strip = prev_row_overlap.take().expect("prev_row_overlap missing");
                full_row = blend_tensors(&strip, &full_row, overlap, 3, device, dtype)?;
            }

            if i < y_idx.len() - 1 {
                let next_overlap = y_overlap[i];
                let h_cur = full_row.dim(3)?;
                prev_row_overlap = Some(full_row.narrow(3, h_cur - next_overlap, next_overlap)?);
                row_strips.push(full_row.narrow(3, 0, h_cur - next_overlap)?);
            } else {
                row_strips.push(full_row);
            }
        }

        let row_refs: Vec<&Tensor> = row_strips.iter().collect();
        Tensor::cat(&row_refs, 3)
    }

    fn finalize_pixels(part: &Tensor, device: &Device) -> CandleResult<Tensor> {
        let px_mean = Tensor::from_slice(&IMAGENET_MEAN, (1, 3, 1, 1, 1), device)?;
        let px_std = Tensor::from_slice(&IMAGENET_STD, (1, 3, 1, 1, 1), device)?;
        part.to_dtype(DType::F32)?
            .broadcast_mul(&px_std)?
            .broadcast_add(&px_mean)?
            .clamp(0.0f32, 1.0f32)
    }

    /// Decodes flow-matched latents `[1, 24, T, H, W]` to full RGB video frames
    /// matching `MiniMaxH3VideoVAE.decode` / `decode_temporal` in `comfy/ldm/minimax/vae.py` 1:1.
    pub fn decode(&self, video_latents: &Tensor, device: &Device) -> CandleResult<Tensor> {
        let t0 = Instant::now();
        let dtype = self.x_embedder_w.dtype();
        let dims = video_latents.dims();
        let (_b, _c, t_lat, h_lat, w_lat) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        if t_lat == 0 {
            return Err(candle_core::Error::Msg("video_latents must have t >= 1".into()));
        }

        // 1. Un-normalize latents: z = video_latents * LATENTS_STD + LATENTS_MEAN
        let lat_mean = Tensor::from_slice(&LATENTS_MEAN, (1, 24, 1, 1, 1), device)?;
        let lat_std = Tensor::from_slice(&LATENTS_STD, (1, 24, 1, 1, 1), device)?;
        let mut z = video_latents
            .to_dtype(DType::F32)?
            .broadcast_mul(&lat_std)?
            .broadcast_add(&lat_mean)?
            .to_dtype(dtype)?;

        if t_lat == 1 {
            let z_rep = z.repeat((1, 1, 5, 1, 1))?;
            let raw = self.tiled_decode_clip(&z_rep, device)?;
            let first = raw.narrow(2, 3, 1)?;
            return Self::finalize_pixels(&first, device);
        }

        let tokens_chunk_size = 5usize;
        let token_overlap = 2usize;
        let vae_ratio_t = 4usize;
        let frame_pre_padding = 3usize;
        let frame_overlap = 5usize;
        let chunk_dec = tokens_chunk_size * vae_ratio_t; // 20
        let split_count = 2usize;

        let (pad_tokens, num_chunks) = Self::decode_temporal_chunks(t_lat);
        let target_frames = Self::decode_temporal_frame_plan(t_lat + pad_tokens, num_chunks, pad_tokens);

        println!(
            "[RTI Pure Rust VAE] decode_temporal: {} latent frames (pad_tokens={}, num_chunks={}) -> {} target frames ({}x{})",
            t_lat,
            pad_tokens,
            num_chunks,
            target_frames,
            w_lat * 16,
            h_lat * 16
        );

        if pad_tokens > 0 {
            let pad_z = z.narrow(2, t_lat - 1, 1)?.repeat((1, 1, pad_tokens, 1, 1))?;
            z = Tensor::cat(&[&z, &pad_z], 2)?;
        }
        let z_padded_len = z.dim(2)?;

        let mut out_parts_cpu: Vec<Tensor> = Vec::with_capacity(num_chunks + 1);
        let mut write_pos = 0usize;
        let mut dec_overlap: Option<Tensor> = None;

        for i in 0..num_chunks {
            let t_start = i * tokens_chunk_size;
            let t_end = (t_start + tokens_chunk_size + token_overlap).min(z_padded_len);
            let clip_z = z.narrow(2, t_start, t_end - t_start)?;
            let clip_dec = self.tiled_decode_clip(&clip_z, device)?;
            let clip_frames = clip_dec.dim(2)?;

            for j in 0..split_count {
                let f_start = j * chunk_dec;
                let f_end = (f_start + chunk_dec).min(clip_frames);
                if f_end <= f_start + frame_pre_padding {
                    continue;
                }
                let mut clip_dec_chunk = clip_dec.narrow(
                    2,
                    f_start + frame_pre_padding,
                    f_end - f_start - frame_pre_padding,
                )?;

                if j == 0 {
                    if let Some(ov) = dec_overlap.take() {
                        clip_dec_chunk = blend_tensors(&ov, &clip_dec_chunk, frame_overlap, 2, device, dtype)?;
                    }
                    let part_frames = clip_dec_chunk.dim(2)?;
                    let copy_frames = part_frames.min(target_frames.saturating_sub(write_pos));
                    if copy_frames > 0 {
                        let fin = Self::finalize_pixels(&clip_dec_chunk.narrow(2, 0, copy_frames)?, device)?;
                        out_parts_cpu.push(fin.to_device(&Device::Cpu)?);
                        write_pos += copy_frames;
                    }
                } else {
                    dec_overlap = Some(clip_dec_chunk.contiguous()?);
                }
            }

            if i + 1 == num_chunks {
                if let Some(ov) = dec_overlap.take() {
                    let part_frames = ov.dim(2)?;
                    let copy_frames = part_frames.min(target_frames.saturating_sub(write_pos));
                    if copy_frames > 0 {
                        let fin = Self::finalize_pixels(&ov.narrow(2, 0, copy_frames)?, device)?;
                        out_parts_cpu.push(fin.to_device(&Device::Cpu)?);
                        write_pos += copy_frames;
                    }
                }
            }
        }

        let refs: Vec<&Tensor> = out_parts_cpu.iter().collect();
        let full_video = Tensor::cat(&refs, 2)?;
        println!(
            "[RTI Pure Rust VAE] Video seamlessly decoded in {:.2?}! Shape: {:?}",
            t0.elapsed(),
            full_video.dims()
        );
        Ok(full_video)
    }

    /// Encodes a single RGB24 image (`width x height`, 3 bytes per pixel) into a standardized
    /// 24-channel MiniMax H3 3D ViT Video VAE latent `[1, 24, 1, height / 16, width / 16]`
    /// using the real neural `encoder.*` and `quant_conv.*` weights from `minimax_h3_video_vae_int8_convrot.safetensors`.
    /// Matches `CausalConv3d` with `autopad="causal_zero"` (`weight[:, :, -1:, :, :]`) in `comfy/ldm/minimax/vae.py`.
    pub fn encode_rgb_image(
        vae_path: &Path,
        rgb: &[u8],
        width: usize,
        height: usize,
        device: &Device,
    ) -> CandleResult<Tensor> {
        let expected = width * height * 3;
        if rgb.len() < expected {
            return Err(candle_core::Error::Msg(format!(
                "RGB slice length ({}) < expected ({})",
                rgb.len(),
                expected
            )));
        }
        let t0 = Instant::now();
        let sf = SafeTensorsFile::open(vae_path)?;

        // 1. Convert RGB24 [H, W, 3] into ImageNet-normalized [1, 3, H, W] FP32 tensor for the 3D ResNet Encoder
        let plane = width * height;
        let mut chw = vec![0.0f32; 3 * plane];
        for y in 0..height {
            for x in 0..width {
                let p = y * width + x;
                let idx = p * 3;
                let r = (rgb[idx] as f32 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
                let g = (rgb[idx + 1] as f32 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
                let b = (rgb[idx + 2] as f32 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
                chw[p] = r;
                chw[plane + p] = g;
                chw[2 * plane + p] = b;
            }
        }
        let mut h = Tensor::from_vec(chw, (1, 3, height, width), device)?;

        // Helper: `CausalConv3d` on a single frame (`x.shape[2] == 1`) with `autopad="causal_zero"`:
        // Because causal front padding pads `t = -2, -1` with zeros, only the final temporal tap
        // `w5[:, :, -1, :, :]` (`k_t - 1`) is convolved with `x`.
        let conv3d_causal_zero = |x: &Tensor, w_name: &str, b_name: &str, padding: usize, stride: usize| -> CandleResult<Tensor> {
            let w5 = sf.load_tensor(w_name, device, DType::F32)?;
            let w4 = if w5.dims().len() == 5 {
                let kt = w5.dim(2)?;
                w5.narrow(2, kt - 1, 1)?.squeeze(2)?
            } else {
                w5
            };
            let b = sf.load_tensor(b_name, device, DType::F32)?;
            let out = if stride == 2 && padding == 0 {
                // Asymmetric LDM downsample padding: pad right=1, bottom=1
                let x_pad = x.pad_with_zeros(3, 0, 1)?.pad_with_zeros(2, 0, 1)?;
                x_pad.conv2d(&w4, 0, 2, 1, 1)?
            } else {
                x.conv2d(&w4, padding, stride, 1, 1)?
            };
            let b_4d = b.reshape((1, b.elem_count(), 1, 1))?;
            out.broadcast_add(&b_4d)
        };

        // Helper: GroupNorm (32 groups, eps = 1e-6)
        let group_norm_32 = |x: &Tensor, w_name: &str, b_name: &str| -> CandleResult<Tensor> {
            let dims = x.dims();
            let (b_sz, c, h_sp, w_sp) = (dims[0], dims[1], dims[2], dims[3]);
            let groups = 32usize;
            let xg = x.reshape((b_sz, groups, c / groups, h_sp, w_sp))?;
            let mean = xg.mean_keepdim(2)?.mean_keepdim(3)?.mean_keepdim(4)?;
            let centered = xg.broadcast_sub(&mean)?;
            let var = centered.sqr()?.mean_keepdim(2)?.mean_keepdim(3)?.mean_keepdim(4)?;
            let inv_std = (var + 1e-6)?.sqrt()?.recip()?;
            let normed = centered.broadcast_mul(&inv_std)?.reshape((b_sz, c, h_sp, w_sp))?;
            let w = sf.load_tensor(w_name, device, DType::F32)?.reshape((1, c, 1, 1))?;
            let b = sf.load_tensor(b_name, device, DType::F32)?.reshape((1, c, 1, 1))?;
            normed.broadcast_mul(&w)?.broadcast_add(&b)
        };

        // 2. encoder.conv_in: [128, 3, 3, 3, 3]
        h = conv3d_causal_zero(&h, "encoder.conv_in.weight", "encoder.conv_in.bias", 1, 1)?;

        // 3. encoder.down.0..5 (2 ResNet blocks per stage; stages 0..3 have spatial stride-2 downsample)
        for stage in 0..6 {
            for blk in 0..2 {
                let p = format!("encoder.down.{}.block.{}.", stage, blk);
                let mut r = group_norm_32(&h, &format!("{}norm1.weight", p), &format!("{}norm1.bias", p))?;
                r = silu(&r)?;
                r = conv3d_causal_zero(&r, &format!("{}conv1.weight", p), &format!("{}conv1.bias", p), 1, 1)?;
                r = group_norm_32(&r, &format!("{}norm2.weight", p), &format!("{}norm2.bias", p))?;
                r = silu(&r)?;
                r = conv3d_causal_zero(&r, &format!("{}conv2.weight", p), &format!("{}conv2.bias", p), 1, 1)?;

                let shortcut_w = format!("{}nin_shortcut.weight", p);
                let shortcut_b = format!("{}nin_shortcut.bias", p);
                let residual = if sf.tensor_shape(&shortcut_w).is_ok() {
                    conv3d_causal_zero(&h, &shortcut_w, &shortcut_b, 0, 1)?
                } else {
                    h
                };
                h = (residual + r)?;
            }

            let ds_w = format!("encoder.down.{}.downsample.conv.weight", stage);
            let ds_b = format!("encoder.down.{}.downsample.conv.bias", stage);
            if sf.tensor_shape(&ds_w).is_ok() {
                h = conv3d_causal_zero(&h, &ds_w, &ds_b, 0, 2)?;
            }
        }

        // 4. encoder.norm_out -> SiLU -> encoder.conv_out -> quant_conv
        h = group_norm_32(&h, "encoder.norm_out.weight", "encoder.norm_out.bias")?;
        h = silu(&h)?;
        h = conv3d_causal_zero(&h, "encoder.conv_out.weight", "encoder.conv_out.bias", 1, 1)?;
        h = conv3d_causal_zero(&h, "quant_conv.weight", "quant_conv.bias", 0, 1)?;

        // 5. Extract posterior mean (first 24 channels) and standardize: (mean - LATENTS_MEAN) / LATENTS_STD
        let mean_24 = h.narrow(1, 0, 24)?.unsqueeze(2)?; // [1, 24, 1, lat_h, lat_w]
        let lat_mean = Tensor::from_slice(&LATENTS_MEAN, (1, 24, 1, 1, 1), device)?;
        let lat_std = Tensor::from_slice(&LATENTS_STD, (1, 24, 1, 1, 1), device)?;
        let z_norm = mean_24.broadcast_sub(&lat_mean)?.broadcast_div(&lat_std)?;
        let z_rms = z_norm.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;

        println!(
            "[RTI Pure Rust VAE] Encoded reference image ({}x{}) to neural latent {:?} (rms={:.3}) in {:.2?}!",
            width,
            height,
            z_norm.dims(),
            z_rms,
            t0.elapsed()
        );
        Ok(z_norm)
    }

    /// Encodes a multi-frame RGB24 video (`frames_rgb.len()` frames of `width x height x 3`)
    /// into normalized 3D video latents `[1, 24, lat_t, height/16, width/16]` matching
    /// `MiniMaxH3VideoVAE.encode_temporal` in `comfy/ldm/minimax/vae.py`:
    /// - `space_down = (2, 2, 2, 2, 1, 1)` (16x spatial compression)
    /// - `time_down  = (1, 2, 2, 1, 1, 1)` (4x temporal compression)
    /// - `clip_length = 17`, `token_drop = 3`
    pub fn encode_rgb_video(
        vae_path: &Path,
        frames_rgb: &[Vec<u8>],
        width: usize,
        height: usize,
        device: &Device,
    ) -> CandleResult<Tensor> {
        if frames_rgb.is_empty() {
            return Err(candle_core::Error::Msg(
                "encode_rgb_video requires at least 1 frame".to_string(),
            ));
        }
        if frames_rgb.len() == 1 {
            return Self::encode_rgb_image(vae_path, &frames_rgb[0], width, height, device);
        }

        let t0 = Instant::now();
        let sf = SafeTensorsFile::open(vae_path)?;
        let clip_length = 17usize;
        let token_drop = 3usize;
        let space_down = [2usize, 2, 2, 2, 1, 1];
        let time_down = [1usize, 2, 2, 1, 1, 1];
        let dtype = DType::F32;

        // Helper: spatial reflect pad on 4D `[T, C, H, W]`
        let reflect_pad_hw = |x: &Tensor, left: usize, right: usize, top: usize, bottom: usize| -> CandleResult<Tensor> {
            let (_, _, h, w) = x.dims4()?;
            let mut out = x.clone();
            if top > 0 || bottom > 0 {
                let mut parts: Vec<Tensor> = Vec::with_capacity(top + 1 + bottom);
                for i in (0..top).rev() {
                    let idx = (i + 1).min(h.saturating_sub(1));
                    parts.push(out.narrow(2, idx, 1)?);
                }
                parts.push(out.clone());
                for i in 0..bottom {
                    let idx = h.saturating_sub(2 + i).min(h.saturating_sub(1));
                    parts.push(out.narrow(2, idx, 1)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                out = Tensor::cat(&refs, 2)?;
            }
            if left > 0 || right > 0 {
                let mut parts: Vec<Tensor> = Vec::with_capacity(left + 1 + right);
                for i in (0..left).rev() {
                    let idx = (i + 1).min(w.saturating_sub(1));
                    parts.push(out.narrow(3, idx, 1)?);
                }
                parts.push(out.clone());
                for i in 0..right {
                    let idx = w.saturating_sub(2 + i).min(w.saturating_sub(1));
                    parts.push(out.narrow(3, idx, 1)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                out = Tensor::cat(&refs, 3)?;
            }
            Ok(out)
        };

        // Helper: 3D CausalConv3d operating on `[T, C, H, W]` (batch=1 folded into T for fast batched conv2d).
        // Front zero-pads time by `pad_t * 2`, reflect-pads space, then sums across `k_t` temporal taps.
        let causal_conv3d = |x: &Tensor,
                             w_name: &str,
                             b_name: &str,
                             pad_t: usize,
                             spatial_pad: (usize, usize, usize, usize),
                             t_stride: usize,
                             s_stride: usize|
         -> CandleResult<Tensor> {
            let w5 = sf.load_tensor(w_name, device, dtype)?;
            let b = sf.load_tensor(b_name, device, dtype)?;
            let (t_in, c_in, _, _) = x.dims4()?;
            let x_sp = if spatial_pad != (0, 0, 0, 0) {
                reflect_pad_hw(x, spatial_pad.0, spatial_pad.1, spatial_pad.2, spatial_pad.3)?
            } else {
                x.clone()
            };
            let (_, _, h_sp, w_sp) = x_sp.dims4()?;

            if w5.dims().len() == 4 || (w5.dims().len() == 5 && w5.dim(2)? == 1) {
                let w4 = if w5.dims().len() == 5 {
                    w5.squeeze(2)?
                } else {
                    w5
                };
                let out = x_sp.conv2d(&w4, 0, s_stride, 1, 1)?;
                let b4 = b.reshape((1, b.elem_count(), 1, 1))?;
                return out.broadcast_add(&b4);
            }

            let kt = w5.dim(2)?;
            let front = pad_t * 2;
            let x_tpad = if front > 0 {
                let zeros = Tensor::zeros((front, c_in, h_sp, w_sp), dtype, device)?;
                Tensor::cat(&[&zeros, &x_sp], 0)?
            } else {
                x_sp
            };
            let t_padded = t_in + front;
            let t_out = (t_padded - kt) / t_stride + 1;

            let mut acc: Option<Tensor> = None;
            // Chunk along T (<= 4 frames per conv2d call) so no 4D activation buffer exceeds i32::MAX bytes in cuDNN/Candle.
            let t_chunk = 4usize;
            for k in 0..kt {
                let wk = w5.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
                let mut parts: Vec<Tensor> = Vec::new();
                let mut o_start = 0usize;
                while o_start < t_out {
                    let o_len = (t_out - o_start).min(t_chunk);
                    let x_sub = if t_stride == 1 {
                        x_tpad.narrow(0, o_start + k, o_len)?.contiguous()?
                    } else {
                        let mut slices = Vec::with_capacity(o_len);
                        for o in o_start..(o_start + o_len) {
                            slices.push(x_tpad.narrow(0, o * t_stride + k, 1)?);
                        }
                        let refs: Vec<&Tensor> = slices.iter().collect();
                        Tensor::cat(&refs, 0)?
                    };
                    parts.push(x_sub.conv2d(&wk, 0, s_stride, 1, 1)?);
                    o_start += o_len;
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                let term = if parts.len() == 1 {
                    parts.into_iter().next().unwrap()
                } else {
                    Tensor::cat(&refs, 0)?
                };
                acc = Some(match acc {
                    Some(prev) => (prev + term)?,
                    None => term,
                });
            }
            let b4 = b.reshape((1, b.elem_count(), 1, 1))?;
            acc.expect("kt >= 1").broadcast_add(&b4)
        };

        // Helper: TemporalIsolatedGroupNorm (32 groups, eps = 1e-6) matching `group_norm_3d` in
        // `comfy/ldm/minimax/vae.py`: normalizes per-frame over `(C/32, H, W)` isolated across time `T`.
        // Processes <= 4 frames per slice so no intermediate buffer exceeds i32::MAX bytes on CUDA.
        let group_norm_3d = |x: &Tensor, w_name: &str, b_name: &str| -> CandleResult<Tensor> {
            let (t_len, c, h_sp, w_sp) = x.dims4()?;
            let groups = 32usize;
            let w = sf.load_tensor(w_name, device, DType::F32)?.reshape((1, c, 1, 1))?;
            let b = sf.load_tensor(b_name, device, DType::F32)?.reshape((1, c, 1, 1))?;
            let mut parts: Vec<Tensor> = Vec::new();
            let mut t0 = 0usize;
            while t0 < t_len {
                let n = (t_len - t0).min(4);
                let xf = x.narrow(0, t0, n)?.contiguous()?.to_dtype(DType::F32)?;
                let xg = xf.reshape((n, groups, c / groups, h_sp, w_sp))?;
                let mean = xg.mean_keepdim(2)?.mean_keepdim(3)?.mean_keepdim(4)?;
                let centered = xg.broadcast_sub(&mean)?;
                let var = centered
                    .sqr()?
                    .mean_keepdim(2)?
                    .mean_keepdim(3)?
                    .mean_keepdim(4)?;
                let inv_std = (var + 1e-6)?.sqrt()?.recip()?;
                let normed = centered
                    .broadcast_mul(&inv_std)?
                    .reshape((n, c, h_sp, w_sp))?;
                parts.push(normed.broadcast_mul(&w)?.broadcast_add(&b)?.to_dtype(dtype)?);
                t0 += n;
            }
            if parts.len() == 1 {
                Ok(parts.into_iter().next().unwrap())
            } else {
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0)
            }
        };

        let num_frames = frames_rgb.len();
        let num_chunks = (num_frames + clip_length - 1) / clip_length;
        let plane = width * height;
        let mut z_chunks: Vec<Tensor> = Vec::with_capacity(num_chunks);

        for chunk_idx in 0..num_chunks {
            let f_start = chunk_idx * clip_length;
            let mut tchw = vec![0.0f32; clip_length * 3 * plane];
            for fi in 0..clip_length {
                let src_idx = (f_start + fi).min(num_frames - 1);
                let rgb = &frames_rgb[src_idx];
                let base = fi * 3 * plane;
                for p in 0..plane {
                    let idx = p * 3;
                    tchw[base + p] = (rgb[idx] as f32 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
                    tchw[base + plane + p] =
                        (rgb[idx + 1] as f32 / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
                    tchw[base + 2 * plane + p] =
                        (rgb[idx + 2] as f32 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
                }
            }
            let mut h = Tensor::from_vec(tchw, (clip_length, 3, height, width), device)?
                .to_dtype(dtype)?;

            // encoder.conv_in
            h = causal_conv3d(&h, "encoder.conv_in.weight", "encoder.conv_in.bias", 1, (1, 1, 1, 1), 1, 1)?;

            // encoder.down.0..5
            for stage in 0..6 {
                for blk in 0..2 {
                    let p = format!("encoder.down.{stage}.block.{blk}.");
                    let mut r = group_norm_3d(&h, &format!("{p}norm1.weight"), &format!("{p}norm1.bias"))?;
                    r = silu(&r)?.to_dtype(dtype)?;
                    r = causal_conv3d(&r, &format!("{p}conv1.weight"), &format!("{p}conv1.bias"), 1, (1, 1, 1, 1), 1, 1)?;
                    r = group_norm_3d(&r, &format!("{p}norm2.weight"), &format!("{p}norm2.bias"))?;
                    r = silu(&r)?.to_dtype(dtype)?;
                    r = causal_conv3d(&r, &format!("{p}conv2.weight"), &format!("{p}conv2.bias"), 1, (1, 1, 1, 1), 1, 1)?;

                    let sw = format!("{p}nin_shortcut.weight");
                    let sb = format!("{p}nin_shortcut.bias");
                    let residual = if sf.tensor_shape(&sw).is_ok() {
                        causal_conv3d(&h, &sw, &sb, 0, (0, 0, 0, 0), 1, 1)?
                    } else {
                        h
                    };
                    h = (residual + r)?;
                }

                let ds_w = format!("encoder.down.{stage}.downsample.conv.weight");
                let ds_b = format!("encoder.down.{stage}.downsample.conv.bias");
                if sf.tensor_shape(&ds_w).is_ok() {
                    let s_st = space_down[stage];
                    let t_st = time_down[stage];
                    let sp_pad = if s_st == 2 { (0, 1, 0, 1) } else { (1, 1, 1, 1) };
                    h = causal_conv3d(&h, &ds_w, &ds_b, 1, sp_pad, t_st, s_st)?;
                }
            }

            // encoder.norm_out -> SiLU -> encoder.conv_out -> quant_conv
            h = group_norm_3d(&h, "encoder.norm_out.weight", "encoder.norm_out.bias")?;
            h = silu(&h)?.to_dtype(dtype)?;
            h = causal_conv3d(&h, "encoder.conv_out.weight", "encoder.conv_out.bias", 1, (1, 1, 1, 1), 1, 1)?;
            h = causal_conv3d(&h, "quant_conv.weight", "quant_conv.bias", 0, (0, 0, 0, 0), 1, 1)?;

            // [T_chunk_lat, 24, H/16, W/16] -> [1, 24, T_chunk_lat, H/16, W/16]
            let mean_24 = h
                .to_dtype(DType::F32)?
                .narrow(1, 0, 24)?
                .contiguous()?
                .transpose(0, 1)?
                .contiguous()?
                .unsqueeze(0)?;
            z_chunks.push(mean_24.to_device(&Device::Cpu)?);
        }

        let refs: Vec<&Tensor> = z_chunks.iter().collect();
        let mut z_all = Tensor::cat(&refs, 2)?;
        let z_t = z_all.dim(2)?;
        if z_t > token_drop {
            z_all = z_all.narrow(2, 0, z_t - token_drop)?;
        }

        let lat_mean = Tensor::from_slice(&LATENTS_MEAN, (1, 24, 1, 1, 1), &Device::Cpu)?;
        let lat_std = Tensor::from_slice(&LATENTS_STD, (1, 24, 1, 1, 1), &Device::Cpu)?;
        let z_norm = z_all.broadcast_sub(&lat_mean)?.broadcast_div(&lat_std)?;
        let z_rms = z_norm.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;

        println!(
            "[RTI Pure Rust VAE] Encoded {} video frames ({}x{}) -> neural latent {:?} (rms={:.3}) in {:.2?}!",
            num_frames,
            width,
            height,
            z_norm.dims(),
            z_rms,
            t0.elapsed()
        );
        Ok(z_norm)
    }
}
