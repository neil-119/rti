//! Pure Rust implementation of Causal Qwen3-VL 32B Prompt & Vision Encoder for MiniMax H3.
//! Matches upstream `comfy/text_encoders/minimax.py`, `qwen3vl.py`, `qwen35.py`, and `llama.py`:
//! - Registers `MINIMAX_EXTRA_TOKENS` (`<d>` = 151669 .. `<|caption_end|>` = 151675)
//! - Tokenizes raw prompt text without chat templates (`add_special_tokens = false`)
//! - Evaluates the 27-layer `Qwen3VLVisionModel` (`visual.*`) + DeepStack mergers (layers 8, 16, 24)
//!   for `<Picture i>: <|vision_start|> ... <|vision_end|>` conditioning
//! - Uses `rope_theta = 5_000_000.0` with interleaved 3D MRoPE (`rope_dims = [24, 20, 20]`)
//! - Returns `(hidden_states [1, S, 5120], token_tags Vec<usize>)` (`0` for vision blocks, `1` for text)
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use tokenizers::{AddedToken, Tokenizer};

use crate::inference::hadamard::{build_hadamard_matrix, int8_convrot_linear};
use crate::inference::safetensors_loader::SafeTensorsFile;

pub const VISION_START: u32 = 151652;
pub const VISION_END: u32 = 151653;
pub const PAD_TOKEN: u32 = 151643;

pub const MINIMAX_EXTRA_TOKENS: &[(&str, u32)] = &[
    ("<d>", 151669),
    ("</d>", 151670),
    ("<|cutoff|>", 151671),
    ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673),
    ("<|caption_start|>", 151674),
    ("<|caption_end|>", 151675),
];

const QWEN3VL_ROPE_THETA: f64 = 5_000_000.0;
const QWEN3VL_ROPE_DIMS: [usize; 3] = [24, 20, 20];

/// Causal RoPE: half-rotation helper `[-x2, x1]`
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

/// Standard LayerNorm in FP32
fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let mean = x_f32.mean_keepdim(candle_core::D::Minus1)?;
    let centered = x_f32.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv_std = (var + eps)?.sqrt()?.recip()?;
    let normed = centered.broadcast_mul(&inv_std)?;
    let out = normed
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .broadcast_add(&bias.to_dtype(DType::F32)?)?;
    out.to_dtype(orig_dtype)
}

/// SiLU activation function in FP32
fn silu(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sig = candle_nn::ops::sigmoid(&x_f32)?;
    let out = x_f32.mul(&sig)?.to_dtype(orig_dtype)?;
    Ok(out)
}

fn linear_2d_f32(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
    let w_t = weight.to_dtype(DType::F32)?.t()?.contiguous()?;
    let mut out = x.to_dtype(DType::F32)?.matmul(&w_t)?;
    if let Some(b) = bias {
        out = out.broadcast_add(&b.to_dtype(DType::F32)?)?;
    }
    Ok(out)
}

/// Loads the Qwen3-VL tokenizer and ensures all 7 `MINIMAX_EXTRA_TOKENS` (`151669..=151675`) are registered.
pub fn load_minimax_tokenizer(tokenizer_path: &Path) -> CandleResult<Tokenizer> {
    let tok_file = if tokenizer_path.is_file() {
        tokenizer_path.to_path_buf()
    } else {
        tokenizer_path.join("tokenizer.json")
    };
    let mut tokenizer = Tokenizer::from_file(&tok_file)
        .map_err(|e| candle_core::Error::Msg(format!("Failed to load tokenizer from {:?}: {}", tok_file, e)))?;

    let mut missing_tokens: Vec<AddedToken> = Vec::new();
    for &(content, _expected_id) in MINIMAX_EXTRA_TOKENS {
        if tokenizer.token_to_id(content).is_none() {
            missing_tokens.push(AddedToken::from(content, true));
        }
    }
    if !missing_tokens.is_empty() {
        tokenizer.add_special_tokens(&missing_tokens);
    }
    Ok(tokenizer)
}

struct VisionEncodedImage {
    merged: Tensor,              // [N_merged, 5120] in `dtype`
    deepstack: Vec<Tensor>,      // 3 tensors of [N_merged, 5120] in `dtype` (from blocks 8, 16, 24)
    grid_h: usize,
    grid_w: usize,
}

/// Evaluates the 27-layer `Qwen3VLVisionModel` (`visual.*` in `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`)
/// on an RGB24 image `(rgb, width, height)`, returning `(merged, deepstack, grid_h, grid_w)`.
fn encode_vision_image_qwen3vl(
    sf: &SafeTensorsFile,
    rgb: &[u8],
    width: usize,
    height: usize,
    device: &Device,
    dtype: DType,
) -> CandleResult<VisionEncodedImage> {
    // Ensure dimensions are multiples of 32 (patch_size 16 * merge_size 2)
    let w_bar = ((width.max(32) / 32) * 32).max(32);
    let h_bar = ((height.max(32) / 32) * 32).max(32);
    let grid_h = h_bar / 16;
    let grid_w = w_bar / 16;
    let merge_size = 2usize;
    let merged_h = grid_h / merge_size;
    let merged_w = grid_w / merge_size;
    let n_patches = grid_h * grid_w;
    let patch_dim = 3 * 2 * 16 * 16; // 1536

    // 1. Patchify image in `(mh, mw, ih, iw, c, tp, py, px)` order normalized with mean=0.5, std=0.5 (`px / 127.5 - 1.0`)
    let mut patch_data = vec![0.0f32; n_patches * patch_dim];
    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for ih in 0..merge_size {
                for iw in 0..merge_size {
                    let patch_idx = ((mh * merged_w + mw) * merge_size + ih) * merge_size + iw;
                    let patch_base = patch_idx * patch_dim;
                    let mut off = 0usize;
                    for c in 0..3 {
                        for _tp in 0..2 {
                            for py in 0..16 {
                                let y = ((mh * merge_size + ih) * 16 + py).min(height.saturating_sub(1));
                                for px in 0..16 {
                                    let x = ((mw * merge_size + iw) * 16 + px).min(width.saturating_sub(1));
                                    let rgb_idx = (y * width + x) * 3 + c;
                                    let val = (rgb.get(rgb_idx).copied().unwrap_or(0) as f32) / 127.5 - 1.0;
                                    patch_data[patch_base + off] = val;
                                    off += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let patches = Tensor::from_vec(patch_data, (n_patches, patch_dim), device)?;

    // 2. Patch embedding: `visual.patch_embed.proj.{weight,bias}` ([1152, 3, 2, 16, 16] -> [1152, 1536])
    let pe_w = sf
        .load_tensor("visual.patch_embed.proj.weight", device, DType::F32)?
        .reshape((1152, patch_dim))?;
    let pe_b = sf.load_tensor("visual.patch_embed.proj.bias", device, DType::F32)?;
    let mut x = linear_2d_f32(&patches, &pe_w, Some(&pe_b))?; // [n_patches, 1152]

    // 3. Bilinearly interpolated learned 2D position embedding (`visual.pos_embed.weight` [2304, 1152], 48x48 grid)
    let pos_table = sf
        .load_tensor("visual.pos_embed.weight", device, DType::F32)?
        .to_device(&Device::Cpu)?;
    let pos_flat: Vec<f32> = pos_table.flatten_all()?.to_vec1()?;
    let grid_side = 48usize;
    let hidden = 1152usize;
    let mut interp_pos = vec![0.0f32; n_patches * hidden];

    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for ih in 0..merge_size {
                for iw in 0..merge_size {
                    let r = mh * merge_size + ih;
                    let c = mw * merge_size + iw;
                    let h_idx = if grid_h > 1 {
                        (r as f32) * ((grid_side - 1) as f32) / ((grid_h - 1) as f32)
                    } else {
                        0.0
                    };
                    let w_idx = if grid_w > 1 {
                        (c as f32) * ((grid_side - 1) as f32) / ((grid_w - 1) as f32)
                    } else {
                        0.0
                    };
                    let h0 = (h_idx.floor() as usize).min(grid_side - 1);
                    let w0 = (w_idx.floor() as usize).min(grid_side - 1);
                    let h1 = (h0 + 1).min(grid_side - 1);
                    let w1 = (w0 + 1).min(grid_side - 1);
                    let dh = h_idx - h0 as f32;
                    let dw = w_idx - w0 as f32;

                    let w00 = (1.0 - dh) * (1.0 - dw);
                    let w01 = (1.0 - dh) * dw;
                    let w10 = dh * (1.0 - dw);
                    let w11 = dh * dw;

                    let i00 = (h0 * grid_side + w0) * hidden;
                    let i01 = (h0 * grid_side + w1) * hidden;
                    let i10 = (h1 * grid_side + w0) * hidden;
                    let i11 = (h1 * grid_side + w1) * hidden;

                    let patch_idx = ((mh * merged_w + mw) * merge_size + ih) * merge_size + iw;
                    let dst_base = patch_idx * hidden;
                    for d in 0..hidden {
                        interp_pos[dst_base + d] = w00 * pos_flat[i00 + d]
                            + w01 * pos_flat[i01 + d]
                            + w10 * pos_flat[i10 + d]
                            + w11 * pos_flat[i11 + d];
                    }
                }
            }
        }
    }
    let pos_embeds = Tensor::from_vec(interp_pos, (n_patches, hidden), device)?;
    x = (&x + &pos_embeds)?;

    // 4. 2D Rotary Position Embeddings (`dim = 36`, `theta = 10000.0`, head_dim = 72)
    let rot_dim = 36usize;
    let half_rot = rot_dim / 2; // 18
    let mut inv_freq = vec![0.0f32; half_rot];
    for k in 0..half_rot {
        inv_freq[k] = 1.0 / 10000.0f32.powf((2 * k) as f32 / rot_dim as f32);
    }
    let mut cos_vec = Vec::with_capacity(n_patches * 72);
    let mut sin_vec = Vec::with_capacity(n_patches * 72);
    for mh in 0..merged_h {
        for mw in 0..merged_w {
            for ih in 0..merge_size {
                for iw in 0..merge_size {
                    let row_idx = (mh * merge_size + ih) as f32;
                    let col_idx = (mw * merge_size + iw) as f32;
                    let mut angles_36 = [0.0f32; 36];
                    for k in 0..half_rot {
                        angles_36[k] = row_idx * inv_freq[k];
                        angles_36[half_rot + k] = col_idx * inv_freq[k];
                    }
                    // Duplicated to 72: `[angles_36, angles_36]`
                    for rep in 0..2 {
                        let _ = rep;
                        for &ang in &angles_36 {
                            cos_vec.push(ang.cos());
                            sin_vec.push(ang.sin());
                        }
                    }
                }
            }
        }
    }
    // Shape `[1, 1, n_patches, 72]` for broadcasting over `[1, 16, n_patches, 72]`
    let v_cos = Tensor::from_vec(cos_vec, (1, 1, n_patches, 72), device)?;
    let v_sin = Tensor::from_vec(sin_vec, (1, 1, n_patches, 72), device)?;

    // 5. Evaluate 27 Vision Transformer blocks + DeepStack mergers at [8, 16, 24]
    let deepstack_layers = [8usize, 16, 24];
    let mut deepstack_features: Vec<Tensor> = Vec::with_capacity(3);
    let v_heads = 16usize;
    let v_head_dim = 72usize;
    let v_scale = 1.0 / (v_head_dim as f64).sqrt();

    for layer_idx in 0..27 {
        let p = format!("visual.blocks.{}.", layer_idx);
        let n1_w = sf.load_tensor(&format!("{}norm1.weight", p), device, DType::F32)?;
        let n1_b = sf.load_tensor(&format!("{}norm1.bias", p), device, DType::F32)?;
        let qkv_w = sf.load_tensor(&format!("{}attn.qkv.weight", p), device, DType::F32)?;
        let qkv_b = sf.load_tensor(&format!("{}attn.qkv.bias", p), device, DType::F32)?;
        let proj_w = sf.load_tensor(&format!("{}attn.proj.weight", p), device, DType::F32)?;
        let proj_b = sf.load_tensor(&format!("{}attn.proj.bias", p), device, DType::F32)?;

        let h1 = layer_norm(&x, &n1_w, &n1_b, 1e-6)?;
        let qkv = linear_2d_f32(&h1, &qkv_w, Some(&qkv_b))?
            .reshape((n_patches, 3, v_heads, v_head_dim))?;
        let q = qkv
            .get_on_dim(1, 0)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?; // [1, 16, n_patches, 72]
        let k = qkv
            .get_on_dim(1, 1)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?;
        let v = qkv
            .get_on_dim(1, 2)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?;

        let q_rot = apply_rope(&q, &v_cos, &v_sin)?;
        let k_rot = apply_rope(&k, &v_cos, &v_sin)?;
        let scores = (q_rot * v_scale)?.matmul(&k_rot.transpose(2, 3)?.contiguous()?)?;
        let attn_w = candle_nn::ops::softmax_last_dim(&scores)?;
        let attn_out = attn_w
            .matmul(&v)?
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n_patches, hidden))?;
        let attn_proj = linear_2d_f32(&attn_out, &proj_w, Some(&proj_b))?;
        x = (&x + &attn_proj)?;

        let n2_w = sf.load_tensor(&format!("{}norm2.weight", p), device, DType::F32)?;
        let n2_b = sf.load_tensor(&format!("{}norm2.bias", p), device, DType::F32)?;
        let fc1_w = sf.load_tensor(&format!("{}mlp.linear_fc1.weight", p), device, DType::F32)?;
        let fc1_b = sf.load_tensor(&format!("{}mlp.linear_fc1.bias", p), device, DType::F32)?;
        let fc2_w = sf.load_tensor(&format!("{}mlp.linear_fc2.weight", p), device, DType::F32)?;
        let fc2_b = sf.load_tensor(&format!("{}mlp.linear_fc2.bias", p), device, DType::F32)?;

        let h2 = layer_norm(&x, &n2_w, &n2_b, 1e-6)?;
        let fc1 = linear_2d_f32(&h2, &fc1_w, Some(&fc1_b))?.gelu()?;
        let fc2 = linear_2d_f32(&fc1, &fc2_w, Some(&fc2_b))?;
        x = (&x + &fc2)?;

        if let Some(ds_idx) = deepstack_layers.iter().position(|&l| l == layer_idx) {
            let dp = format!("visual.deepstack_merger_list.{}.", ds_idx);
            let dn_w = sf.load_tensor(&format!("{}norm.weight", dp), device, DType::F32)?;
            let dn_b = sf.load_tensor(&format!("{}norm.bias", dp), device, DType::F32)?;
            let dfc1_w = sf.load_tensor(&format!("{}linear_fc1.weight", dp), device, DType::F32)?;
            let dfc1_b = sf.load_tensor(&format!("{}linear_fc1.bias", dp), device, DType::F32)?;
            let dfc2_w = sf.load_tensor(&format!("{}linear_fc2.weight", dp), device, DType::F32)?;
            let dfc2_b = sf.load_tensor(&format!("{}linear_fc2.bias", dp), device, DType::F32)?;

            let x_reshaped = x.reshape((n_patches / 4, 4608))?;
            let x_norm = layer_norm(&x_reshaped, &dn_w, &dn_b, 1e-6)?;
            let d1 = linear_2d_f32(&x_norm, &dfc1_w, Some(&dfc1_b))?.gelu_erf()?;
            let d2 = linear_2d_f32(&d1, &dfc2_w, Some(&dfc2_b))?.to_dtype(dtype)?;
            deepstack_features.push(d2);
        }
    }

    // 6. Final PatchMerger (`visual.merger.*`): LayerNorm(1152) BEFORE `.view(-1, 4608)`
    let mn_w = sf.load_tensor("visual.merger.norm.weight", device, DType::F32)?;
    let mn_b = sf.load_tensor("visual.merger.norm.bias", device, DType::F32)?;
    let mfc1_w = sf.load_tensor("visual.merger.linear_fc1.weight", device, DType::F32)?;
    let mfc1_b = sf.load_tensor("visual.merger.linear_fc1.bias", device, DType::F32)?;
    let mfc2_w = sf.load_tensor("visual.merger.linear_fc2.weight", device, DType::F32)?;
    let mfc2_b = sf.load_tensor("visual.merger.linear_fc2.bias", device, DType::F32)?;

    let x_normed = layer_norm(&x, &mn_w, &mn_b, 1e-6)?.reshape((n_patches / 4, 4608))?;
    let m1 = linear_2d_f32(&x_normed, &mfc1_w, Some(&mfc1_b))?.gelu_erf()?;
    let merged = linear_2d_f32(&m1, &mfc2_w, Some(&mfc2_b))?.to_dtype(dtype)?;

    Ok(VisionEncodedImage {
        merged,
        deepstack: deepstack_features,
        grid_h,
        grid_w,
    })
}

#[derive(Clone, Debug)]
struct ImageSpanInfo {
    start: usize,
    size: usize,
    grid_h: usize,
    grid_w: usize,
}

/// Computes `(cos, sin)` (`[1, 1, seq_len, 128]`) for Qwen3-VL 32B using `rope_theta = 5_000_000.0`
/// and interleaved 3D MRoPE (`rope_dims = [24, 20, 20]`, `interleaved_mrope = true`).
fn build_qwen3vl_mrope_cos_sin(
    seq_len: usize,
    image_spans: &[ImageSpanInfo],
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    let head_dim = 128usize;
    let half_dim = head_dim / 2; // 64
    let mut inv_freq = vec![0.0f32; half_dim];
    for i in 0..half_dim {
        let exponent = (2 * i) as f64 / head_dim as f64;
        inv_freq[i] = (1.0 / QWEN3VL_ROPE_THETA.powf(exponent)) as f32;
    }

    // Build 3-axis position IDs `[3, seq_len]` matching `qwen2vl_mrope_position_ids`
    let mut pos_t: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
    let mut pos_h: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
    let mut pos_w: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();

    if !image_spans.is_empty() {
        let mut offset: isize = 0;
        for span in image_spans {
            let start = span.start;
            let end = span.start + span.size;
            let mh = (span.grid_h / 2).max(1);
            let mw = (span.grid_w / 2).max(1);
            let len_max = mh.max(mw) as isize;
            let start_next = start as isize + len_max;
            for idx in end..seq_len {
                let v = (start_next + offset + (idx - end) as isize) as f32;
                pos_t[idx] = v;
                pos_h[idx] = v;
                pos_w[idx] = v;
            }
            for k in 0..span.size {
                let idx = start + k;
                if idx < seq_len {
                    pos_t[idx] = (start as isize + offset) as f32;
                    pos_h[idx] = (start as isize + offset + ((k / mw) % mh) as isize) as f32;
                    pos_w[idx] = (start as isize + offset + (k % mw) as isize) as f32;
                }
            }
            offset += len_max - (span.size as isize);
        }
    }

    // Interleaved MRoPE: T-freqs by default; H replaces `1, 4, 7, .. < 60`, W replaces `2, 5, 8, .. < 60`
    let h_limit = QWEN3VL_ROPE_DIMS[1] * 3; // 60
    let w_limit = QWEN3VL_ROPE_DIMS[2] * 3; // 60
    let mut cos_vec = Vec::with_capacity(seq_len * head_dim);
    let mut sin_vec = Vec::with_capacity(seq_len * head_dim);

    for s in 0..seq_len {
        let mut freqs_64 = [0.0f32; 64];
        for d in 0..half_dim {
            let p = if !image_spans.is_empty() && d % 3 == 1 && d < h_limit {
                pos_h[s]
            } else if !image_spans.is_empty() && d % 3 == 2 && d < w_limit {
                pos_w[s]
            } else {
                pos_t[s]
            };
            freqs_64[d] = p * inv_freq[d];
        }
        // Duplicate `[freqs_64, freqs_64]` to 128
        for _rep in 0..2 {
            for &f in &freqs_64 {
                cos_vec.push(f.cos());
                sin_vec.push(f.sin());
            }
        }
    }

    let cos = Tensor::from_vec(cos_vec, (1, 1, seq_len, head_dim), device)?;
    let sin = Tensor::from_vec(sin_vec, (1, 1, seq_len, head_dim), device)?;
    Ok((cos, sin))
}

/// Encodes a MiniMax H3 prompt along with optional reference/keyframe images `(rgb, width, height)`
/// and optional reference audio indicator (`has_ref_audio`), returning:
/// `(hidden_states [1, S, 5120], token_tags Vec<usize>)`
/// where `token_tags[i]` is `0` for vision block tokens (`<|vision_start|> ..= <|vision_end|>`) and `1` for text tokens.
pub fn encode_minimax_qwen3vl_with_vision(
    prompt: &str,
    images: &[(Vec<u8>, usize, usize)],
    has_ref_audio: bool,
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
) -> CandleResult<(Tensor, Vec<usize>)> {
    encode_minimax_qwen3vl_with_vision_progress(
        prompt,
        images,
        has_ref_audio,
        safetensor_path,
        tokenizer_path,
        device,
        dtype,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_minimax_qwen3vl_with_vision_progress(
    prompt: &str,
    images: &[(Vec<u8>, usize, usize)],
    has_ref_audio: bool,
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
    on_layer: Option<&dyn Fn(usize, usize)>,
) -> CandleResult<(Tensor, Vec<usize>)> {
    encode_minimax_qwen3vl_with_refs_progress(
        prompt,
        images,
        usize::from(has_ref_audio),
        safetensor_path,
        tokenizer_path,
        device,
        dtype,
        on_layer,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_minimax_qwen3vl_with_refs_progress(
    prompt: &str,
    images: &[(Vec<u8>, usize, usize)],
    ref_audio_count: usize,
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
    on_layer: Option<&dyn Fn(usize, usize)>,
) -> CandleResult<(Tensor, Vec<usize>)> {
    let t0 = Instant::now();
    let tokenizer = load_minimax_tokenizer(tokenizer_path)?;
    let h_256 = build_hadamard_matrix(256, device, dtype)?;
    let sf = SafeTensorsFile::open(safetensor_path)?;

    // 1. If images are provided, encode each through the 27-layer `Qwen3VLVisionModel` (`visual.*`)
    let mut encoded_images: Vec<VisionEncodedImage> = Vec::with_capacity(images.len());
    for (idx, (rgb, w, h)) in images.iter().enumerate() {
        let t_vis = Instant::now();
        let vis = encode_vision_image_qwen3vl(&sf, rgb, *w, *h, device, dtype)?;
        println!(
            "[RTI Pure Rust Qwen3-VL] Encoded <Picture {}> ({}x{} -> {} vision tokens) in {:.2?}",
            idx + 1,
            w,
            h,
            vis.merged.dim(0)?,
            t_vis.elapsed()
        );
        encoded_images.push(vis);
    }

    // 2. Build the presentation sequence matching `comfy/text_encoders/minimax.py`:
    //    `"<Picture i>: " <|vision_start|> [vision_embeds] <|vision_end|>` ... `["<Audio 1>: "]` `<prompt>`
    let embed_w = sf.load_tensor("model.embed_tokens.weight", device, dtype)?;
    let embed_text_tokens = |ids: &[u32]| -> CandleResult<Tensor> {
        let t_ids = Tensor::from_slice(ids, (ids.len(),), device)?;
        embed_w.index_select(&t_ids, 0)
    };

    let mut pieces: Vec<Tensor> = Vec::new();
    let mut token_tags: Vec<usize> = Vec::new();
    let mut image_spans: Vec<ImageSpanInfo> = Vec::new();
    let mut cur_len = 0usize;

    for (idx, vis) in encoded_images.iter().enumerate() {
        let label = format!("<Picture {}>: ", idx + 1);
        let enc = tokenizer
            .encode(label.as_str(), false)
            .map_err(|e| candle_core::Error::Msg(format!("Tokenization failed: {}", e)))?;
        let label_ids = enc.get_ids();
        if !label_ids.is_empty() {
            pieces.push(embed_text_tokens(label_ids)?);
            token_tags.resize(cur_len + label_ids.len(), 1);
            cur_len += label_ids.len();
        }

        // <|vision_start|> (tag 0)
        pieces.push(embed_text_tokens(&[VISION_START])?);
        token_tags.push(0);
        cur_len += 1;

        // Vision merged tokens (tag 0)
        let n_vis = vis.merged.dim(0)?;
        image_spans.push(ImageSpanInfo {
            start: cur_len,
            size: n_vis,
            grid_h: vis.grid_h,
            grid_w: vis.grid_w,
        });
        pieces.push(vis.merged.clone());
        token_tags.resize(cur_len + n_vis, 0);
        cur_len += n_vis;

        // <|vision_end|> (tag 0)
        pieces.push(embed_text_tokens(&[VISION_END])?);
        token_tags.push(0);
        cur_len += 1;
    }

    for audio_idx in 0..ref_audio_count {
        let audio_label = format!("<Audio {}>: ", audio_idx + 1);
        let enc = tokenizer
            .encode(audio_label.as_str(), false)
            .map_err(|e| candle_core::Error::Msg(format!("Tokenization failed: {}", e)))?;
        let a_ids = enc.get_ids();
        if !a_ids.is_empty() {
            pieces.push(embed_text_tokens(a_ids)?);
            token_tags.resize(cur_len + a_ids.len(), 1);
            cur_len += a_ids.len();
        }
    }

    let prompt_enc = tokenizer
        .encode(prompt, false)
        .map_err(|e| candle_core::Error::Msg(format!("Tokenization failed: {}", e)))?;
    let prompt_ids = prompt_enc.get_ids();
    if !prompt_ids.is_empty() {
        pieces.push(embed_text_tokens(prompt_ids)?);
        token_tags.resize(cur_len + prompt_ids.len(), 1);
        cur_len += prompt_ids.len();
    }

    if pieces.is_empty() {
        pieces.push(embed_text_tokens(&[PAD_TOKEN])?);
        token_tags.push(1);
        cur_len = 1;
    }
    drop(embed_w);

    let piece_refs: Vec<&Tensor> = pieces.iter().collect();
    let mut x = Tensor::cat(&piece_refs, 0)?.unsqueeze(0)?; // [1, seq_len, 5120]
    let seq_len = cur_len;

    println!(
        "[RTI Pure Rust Qwen3-VL] Presentation sequence length: {} tokens ({} vision block(s), dialogue_tokens={})",
        seq_len,
        encoded_images.len(),
        prompt_ids.iter().filter(|&&id| id == 151669 || id == 151670).count()
    );

    let (cos, sin) = build_qwen3vl_mrope_cos_sin(seq_len, &image_spans, device)?;

    let mut mask_vec = vec![0.0f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            mask_vec[i * seq_len + j] = -1e9_f32;
        }
    }
    let causal_mask = Tensor::from_slice(&mask_vec, (1, 1, seq_len, seq_len), device)?;
    let head_dim = 128usize;

    // 3. Evaluate 50 Causal Qwen3-VL Decoder Layers + DeepStack injection after layers 0, 1, 2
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

        let h = rms_norm(&x, &ln1_w, 1e-6)?;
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

        q_t = apply_rope(&q_t, &cos, &sin)?;
        k_t = apply_rope(&k_t, &cos, &sin)?;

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
        let scores = scores.broadcast_add(&causal_mask)?;
        let attn_weights = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
        let attn_out = attn_weights
            .matmul(&v_exp)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((1, seq_len, 8192))?;

        let o_proj = int8_convrot_linear(&attn_out, &o_w, &o_s, None, Some(&h_256), 256)?;
        x = (&x + &o_proj)?;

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

        let h2 = rms_norm(&x, &ln2_w, 1e-6)?;
        let gate = int8_convrot_linear(&h2, &gate_w, &gate_s, None, Some(&h_256), 256)?;
        let up = int8_convrot_linear(&h2, &up_w, &up_s, None, Some(&h_256), 256)?;
        let mlp_act = (silu(&gate)? * up)?;
        let mlp_out = int8_convrot_linear(&mlp_act, &down_w, &down_s, None, Some(&h_256), 256)?;
        x = (&x + &mlp_out)?;

        drop(ln2_w);
        drop(gate_w);
        drop(gate_s);
        drop(up_w);
        drop(up_s);
        drop(down_w);
        drop(down_s);

        // DeepStack: add per-layer visual features into the first 3 decoder layers at image positions
        if layer_idx < 3 && !encoded_images.is_empty() {
            let mut x_2d = x.get(0)?; // [seq_len, 5120]
            for (img_idx, span) in image_spans.iter().enumerate() {
                if let Some(ds_feat) = encoded_images[img_idx].deepstack.get(layer_idx) {
                    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
                    if span.start > 0 {
                        parts.push(x_2d.narrow(0, 0, span.start)?);
                    }
                    let mid = (&x_2d.narrow(0, span.start, span.size)? + ds_feat)?;
                    parts.push(mid);
                    let end = span.start + span.size;
                    if end < seq_len {
                        parts.push(x_2d.narrow(0, end, seq_len - end)?);
                    }
                    let refs: Vec<&Tensor> = parts.iter().collect();
                    x_2d = Tensor::cat(&refs, 0)?;
                }
            }
            x = x_2d.unsqueeze(0)?;
        }

        if (layer_idx + 1) % 5 == 0 || layer_idx == 49 {
            if let Some(cb) = on_layer {
                cb(layer_idx + 1, 50);
            }
        }
        if (layer_idx + 1) % 10 == 0 || layer_idx == 49 {
            println!(
                "[RTI Pure Rust Qwen3-VL] Layer {}/50 completed ({:.2?})",
                layer_idx + 1,
                t0.elapsed()
            );
        }
    }

    println!(
        "[RTI Pure Rust Qwen3-VL] Prompt encoded in {:.2?}! Shape: {:?}",
        t0.elapsed(),
        x.dims()
    );
    Ok((x, token_tags))
}

/// Evaluates the 50-layer causal Qwen3-VL 32B model on a batch of text prompts.
pub fn encode_prompts_qwen3vl_batch(
    prompts: &[String],
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
) -> CandleResult<Vec<Tensor>> {
    if prompts.is_empty() {
        return Err(candle_core::Error::Msg(
            "encode_prompts_qwen3vl_batch requires at least 1 prompt".into(),
        ));
    }
    let mut results = Vec::with_capacity(prompts.len());
    for p in prompts {
        let (emb, _tags) = encode_minimax_qwen3vl_with_vision(
            p,
            &[],
            false,
            safetensor_path,
            tokenizer_path,
            device,
            dtype,
        )?;
        results.push(emb);
    }
    Ok(results)
}

/// Evaluates the 50-layer causal Qwen3-VL 32B model to produce a `[1, S, 5120]` prompt embedding.
pub fn encode_prompt_qwen3vl(
    prompt: &str,
    safetensor_path: &Path,
    tokenizer_path: &Path,
    device: &Device,
    dtype: DType,
) -> CandleResult<Tensor> {
    let (emb, _tags) = encode_minimax_qwen3vl_with_vision(
        prompt,
        &[],
        false,
        safetensor_path,
        tokenizer_path,
        device,
        dtype,
    )?;
    Ok(emb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minimax_tokenizer_registers_dialogue_tokens() {
        let Some(tok_dir) = crate::model_store::ModelStore::resolve_model_dir_candidates("minimax-h3")
            .into_iter()
            .map(|d| d.join("tokenizer"))
            .find(|p| p.exists())
        else {
            return;
        };
        let tok = load_minimax_tokenizer(&tok_dir).unwrap();
        assert_eq!(tok.token_to_id("<d>"), Some(151669));
        assert_eq!(tok.token_to_id("</d>"), Some(151670));
        assert_eq!(tok.token_to_id("<|cutoff|>"), Some(151671));
        assert_eq!(tok.token_to_id("<|lyrics_start|>"), Some(151672));
        assert_eq!(tok.token_to_id("<|lyrics_end|>"), Some(151673));
        assert_eq!(tok.token_to_id("<|caption_start|>"), Some(151674));
        assert_eq!(tok.token_to_id("<|caption_end|>"), Some(151675));

        let enc = tok
            .encode("says: <d>[English] I choose you, Pikachu!</d>", false)
            .unwrap();
        let ids = enc.get_ids();
        assert!(ids.contains(&151669), "Missing <d> token 151669 in {:?}", ids);
        assert!(ids.contains(&151670), "Missing </d> token 151670 in {:?}", ids);
    }
}
