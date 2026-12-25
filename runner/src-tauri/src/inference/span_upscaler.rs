//! Pure-Rust Candle Anime Super-Resolution Upscaler (SPAN + RCAN / RCAN-PU).
//!
//! Runs 100% natively in Rust (NO Python) using exclusively `.safetensors` weights:
//! - **SPAN** (`AshtakaOOf/safetensored-upscalers`):
//!   `span/2x_ModernSpanimationV1.safetensors`, `span/2x_AniSD_AC_G6i2b_SPAN_190K.safetensors`,
//!   `span/2x_AniSD_G6i1_SPAN_215K.safetensors`, `span/4x_SPANkendata.safetensors`.
//! - **RCAN / RCAN PixelUnshuffle** (`Kim2091/2x-AnimeSharpV4`):
//!   `2x-AnimeSharpV4_Fast_RCAN_PU.safetensors` (fast, H.264-video-trained),
//!   `2x-AnimeSharpV4_RCAN.safetensors` (full-resolution RCAN).
//!
//! Auto-detects architecture directly from `.safetensors` tensor keys, matching
//! `chaiNNer-org/spandrel` (`SPAN` and `RCAN`) exactly.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{Conv2d, Conv2dConfig};
use serde::{Deserialize, Serialize};

use crate::inference::seedvr2_pipeline::enforce_safetensors_path;
use crate::inference::InferenceError;
use crate::model_store::ModelStore;

const SPAN_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
const SPAN_IMG_RANGE: f32 = 255.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanConfig {
    pub weight_filename: String,
    pub target_resolution: Option<usize>,
    pub aspect_ratio: Option<String>,
    pub batch_frames: usize,
}

impl Default for SpanConfig {
    fn default() -> Self {
        Self {
            weight_filename: "2x_ModernSpanimationV1.safetensors".to_string(),
            target_resolution: None,
            aspect_ratio: None,
            batch_frames: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanUpscaleResult {
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: f64,
    pub is_video: bool,
    pub elapsed_secs: f64,
    pub model_variant: String,
    pub native_scale: usize,
}

/// Resolves a SPAN model_id alias to a canonical filename-only `.safetensors` weight.
/// Rejects path traversal and non-`.safetensors` extensions.
pub fn resolve_span_filename(model_id_or_name: &str) -> Result<String, InferenceError> {
    let raw = model_id_or_name.trim();
    if raw.is_empty() {
        return Ok("2x_ModernSpanimationV1.safetensors".to_string());
    }
    let lower = raw.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "span"
        | "span-anime"
        | "span-modern-spanimation-2x"
        | "span-modern-spanimation-2x.safetensors"
        | "2x_modernspanimationv1"
        | "2x_modernspanimationv1.safetensors"
        | "span/2x_modernspanimationv1.safetensors" => "2x_ModernSpanimationV1.safetensors".to_string(),
        "span-anisd-2x"
        | "2x_anisd_ac_g6i2b_span_190k"
        | "2x_anisd_ac_g6i2b_span_190k.safetensors"
        | "span/2x_anisd_ac_g6i2b_span_190k.safetensors" => {
            "2x_AniSD_AC_G6i2b_SPAN_190K.safetensors".to_string()
        }
        "2x_anisd_g6i1_span_215k"
        | "2x_anisd_g6i1_span_215k.safetensors"
        | "span/2x_anisd_g6i1_span_215k.safetensors" => {
            "2x_AniSD_G6i1_SPAN_215K.safetensors".to_string()
        }
        "span-kendata-4x"
        | "4x_spankendata"
        | "4x_spankendata.safetensors"
        | "span/4x_spankendata.safetensors" => "4x_SPANkendata.safetensors".to_string(),
        "animesharp"
        | "animesharp-v4"
        | "animesharp-v4-fast"
        | "animesharp-v4-fast.safetensors"
        | "2x-animesharpv4_fast_rcan_pu"
        | "2x-animesharpv4_fast_rcan_pu.safetensors"
        | "span/2x-animesharpv4_fast_rcan_pu.safetensors" => {
            "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors".to_string()
        }
        "animesharp-v4-rcan"
        | "animesharp-v4-rcan.safetensors"
        | "2x-animesharpv4_rcan"
        | "2x-animesharpv4_rcan.safetensors"
        | "span/2x-animesharpv4_rcan.safetensors" => {
            "2x-AnimeSharpV4_RCAN.safetensors".to_string()
        }
        _ => {
            let trimmed = raw.strip_prefix("span/").unwrap_or(raw);
            if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
                return Err(InferenceError::Config(format!(
                    "Invalid SPAN weight filename (path traversal rejected): '{raw}'"
                )));
            }
            trimmed.to_string()
        }
    };
    if !mapped.to_ascii_lowercase().ends_with(".safetensors") {
        return Err(InferenceError::Config(format!(
            "SPAN upscaler strictly requires .safetensors weights; got '{mapped}'"
        )));
    }
    Ok(mapped)
}

/// Fuses a `Conv3XC` block (`conv.0` 1x1, `conv.1` 3x3, `conv.2` 1x1, and `sk` 1x1)
/// into a single equivalent `3x3` `Conv2d` kernel (`padding=1, stride=1, bias=true`) in F32.
fn fuse_conv3xc_f32(
    w0: &[f32],
    b0: &[f32],
    m0: usize,
    c_in: usize,
    w1: &[f32],
    b1: &[f32],
    m1: usize,
    w2: &[f32],
    b2: &[f32],
    c_out: usize,
    w_sk: &[f32],
    b_sk: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    // Step 1: fuse conv.0 (1x1 [m0, c_in]) followed by conv.1 (3x3 [m1, m0, 3, 3]) -> w01 [m1, c_in, 3, 3]
    let mut w01 = vec![0.0f32; m1 * c_in * 9];
    for o in 0..m1 {
        let w1_o = &w1[o * m0 * 9..(o + 1) * m0 * 9];
        let w01_o = &mut w01[o * c_in * 9..(o + 1) * c_in * 9];
        for i in 0..c_in {
            for k in 0..9 {
                let mut acc = 0.0f32;
                for m in 0..m0 {
                    acc += w1_o[m * 9 + k] * w0[m * c_in + i];
                }
                w01_o[i * 9 + k] = acc;
            }
        }
    }

    // Step 2: bias after conv.1: b01[m1] = b1[m1] + sum_{m0, k} w1[m1, m0, k] * b0[m0]
    let mut b01 = vec![0.0f32; m1];
    for o in 0..m1 {
        let w1_o = &w1[o * m0 * 9..(o + 1) * m0 * 9];
        let mut acc = b1[o];
        for m in 0..m0 {
            let mut ksum = 0.0f32;
            for k in 0..9 {
                ksum += w1_o[m * 9 + k];
            }
            acc += ksum * b0[m];
        }
        b01[o] = acc;
    }

    // Step 3: fuse w01 ([m1, c_in, 3, 3]) with conv.2 (1x1 [c_out, m1]) + skip (1x1 [c_out, c_in] at center k=4)
    let mut w_fused = vec![0.0f32; c_out * c_in * 9];
    let mut b_fused = vec![0.0f32; c_out];
    for o in 0..c_out {
        let w2_o = &w2[o * m1..(o + 1) * m1];
        let wf_o = &mut w_fused[o * c_in * 9..(o + 1) * c_in * 9];
        for m in 0..m1 {
            let w2_om = w2_o[m];
            let w01_m = &w01[m * c_in * 9..(m + 1) * c_in * 9];
            for idx in 0..(c_in * 9) {
                wf_o[idx] += w2_om * w01_m[idx];
            }
        }
        for i in 0..c_in {
            wf_o[i * 9 + 4] += w_sk[o * c_in + i];
        }
        let mut b_acc = b2[o] + b_sk[o];
        for m in 0..m1 {
            b_acc += w2_o[m] * b01[m];
        }
        b_fused[o] = b_acc;
    }
    (w_fused, b_fused)
}

fn load_conv3xc(
    tensors: &std::collections::HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d, InferenceError> {
    let get = |suffix: &str| -> Result<&Tensor, InferenceError> {
        let key = format!("{prefix}.{suffix}");
        tensors
            .get(&key)
            .ok_or_else(|| InferenceError::Config(format!("SPAN weight missing tensor '{key}'")))
    };

    let t_w0 = get("conv.0.weight")?.to_dtype(DType::F32)?;
    let t_b0 = get("conv.0.bias")?.to_dtype(DType::F32)?;
    let t_w1 = get("conv.1.weight")?.to_dtype(DType::F32)?;
    let t_b1 = get("conv.1.bias")?.to_dtype(DType::F32)?;
    let t_w2 = get("conv.2.weight")?.to_dtype(DType::F32)?;
    let t_b2 = get("conv.2.bias")?.to_dtype(DType::F32)?;
    let t_sk_w = get("sk.weight")?.to_dtype(DType::F32)?;
    let t_sk_b = get("sk.bias")?.to_dtype(DType::F32)?;

    let (m0, c_in, _, _) = t_w0.dims4()?;
    let (m1, _, _, _) = t_w1.dims4()?;
    let (c_out, _, _, _) = t_w2.dims4()?;

    let (wf, bf) = fuse_conv3xc_f32(
        &t_w0.flatten_all()?.to_vec1()?,
        &t_b0.flatten_all()?.to_vec1()?,
        m0,
        c_in,
        &t_w1.flatten_all()?.to_vec1()?,
        &t_b1.flatten_all()?.to_vec1()?,
        m1,
        &t_w2.flatten_all()?.to_vec1()?,
        &t_b2.flatten_all()?.to_vec1()?,
        c_out,
        &t_sk_w.flatten_all()?.to_vec1()?,
        &t_sk_b.flatten_all()?.to_vec1()?,
    );

    let weight = Tensor::from_vec(wf, (c_out, c_in, 3, 3), device)?.to_dtype(dtype)?;
    let bias = Tensor::from_vec(bf, (c_out,), device)?.to_dtype(dtype)?;
    Ok(Conv2d::new(
        weight,
        Some(bias),
        Conv2dConfig {
            padding: 1,
            stride: 1,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        },
    ))
}

fn load_plain_conv2d(
    tensors: &std::collections::HashMap<String, Tensor>,
    prefix: &str,
    padding: usize,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d, InferenceError> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let weight = tensors
        .get(&w_key)
        .ok_or_else(|| InferenceError::Config(format!("SPAN weight missing tensor '{w_key}'")))?
        .to_dtype(dtype)?
        .to_device(device)?;
    let bias = tensors
        .get(&b_key)
        .ok_or_else(|| InferenceError::Config(format!("SPAN weight missing tensor '{b_key}'")))?
        .to_dtype(dtype)?
        .to_device(device)?;
    Ok(Conv2d::new(
        weight,
        Some(bias),
        Conv2dConfig {
            padding,
            stride: 1,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        },
    ))
}

struct Spab {
    c1_r: Conv2d,
    c2_r: Conv2d,
    c3_r: Conv2d,
}

impl Spab {
    fn load(
        tensors: &std::collections::HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            c1_r: load_conv3xc(tensors, &format!("{prefix}.c1_r"), device, dtype)?,
            c2_r: load_conv3xc(tensors, &format!("{prefix}.c2_r"), device, dtype)?,
            c3_r: load_conv3xc(tensors, &format!("{prefix}.c3_r"), device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor), InferenceError> {
        let out1 = self.c1_r.forward(x)?;
        let out1_act = candle_nn::ops::silu(&out1)?;
        let out2 = self.c2_r.forward(&out1_act)?;
        let out2_act = candle_nn::ops::silu(&out2)?;
        let out3 = self.c3_r.forward(&out2_act)?;
        let sim_att = (candle_nn::ops::sigmoid(&out3)? - 0.5)?;
        let out = ((&out3 + x)? * sim_att)?;
        Ok((out, out1))
    }
}

pub fn pixel_shuffle(x: &Tensor, scale: usize) -> Result<Tensor, InferenceError> {
    let (b, c, h, w) = x.dims4()?;
    let rr = scale * scale;
    if c % rr != 0 {
        return Err(InferenceError::Config(format!(
            "pixel_shuffle channels ({c}) not divisible by scale^2 ({rr})"
        )));
    }
    let out_c = c / rr;
    Ok(x.reshape((b, out_c, scale, scale, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .contiguous()?
        .reshape((b, out_c, h * scale, w * scale))?)
}

pub fn pixel_unshuffle(x: &Tensor, r: usize) -> Result<Tensor, InferenceError> {
    if r == 1 {
        return Ok(x.clone());
    }
    let (b, c, h, w) = x.dims4()?;
    if h % r != 0 || w % r != 0 {
        return Err(InferenceError::Config(format!(
            "pixel_unshuffle dims ({h}x{w}) not divisible by r={r}"
        )));
    }
    Ok(x.reshape((b, c, h / r, r, w / r, r))?
        .permute((0, 1, 3, 5, 2, 4))?
        .contiguous()?
        .reshape((b, c * r * r, h / r, w / r))?)
}

fn pad_to_multiple_reflect(x: &Tensor, multiple: usize) -> Result<Tensor, InferenceError> {
    if multiple <= 1 {
        return Ok(x.clone());
    }
    let (_, _, h, w) = x.dims4()?;
    let pad_h = (multiple - (h % multiple)) % multiple;
    let pad_w = (multiple - (w % multiple)) % multiple;
    let mut out = x.clone();
    if pad_h > 0 {
        let mut rows = vec![out.clone()];
        for i in 0..pad_h {
            let src_idx = if h > 1 { h - 2 - (i % (h - 1)) } else { 0 };
            rows.push(out.narrow(2, src_idx, 1)?);
        }
        let refs: Vec<&Tensor> = rows.iter().collect();
        out = Tensor::cat(&refs, 2)?;
    }
    if pad_w > 0 {
        let mut cols = vec![out.clone()];
        for i in 0..pad_w {
            let src_idx = if w > 1 { w - 2 - (i % (w - 1)) } else { 0 };
            cols.push(out.narrow(3, src_idx, 1)?);
        }
        let refs: Vec<&Tensor> = cols.iter().collect();
        out = Tensor::cat(&refs, 3)?;
    }
    Ok(out)
}

struct CaLayer {
    conv_du_0: Conv2d,
    conv_du_2: Conv2d,
}

impl CaLayer {
    fn load(
        tensors: &std::collections::HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            conv_du_0: load_plain_conv2d(tensors, &format!("{prefix}.conv_du.0"), 0, device, dtype)?,
            conv_du_2: load_plain_conv2d(tensors, &format!("{prefix}.conv_du.2"), 0, device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, InferenceError> {
        let y = x.mean_keepdim(2)?.mean_keepdim(3)?;
        let y = self.conv_du_0.forward(&y)?.relu()?;
        let y = self.conv_du_2.forward(&y)?;
        let y = candle_nn::ops::sigmoid(&y)?;
        Ok(x.broadcast_mul(&y)?)
    }
}

struct Rcab {
    conv0: Conv2d,
    conv2: Conv2d,
    ca: CaLayer,
}

impl Rcab {
    fn load(
        tensors: &std::collections::HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, InferenceError> {
        Ok(Self {
            conv0: load_plain_conv2d(tensors, &format!("{prefix}.body.0"), 1, device, dtype)?,
            conv2: load_plain_conv2d(tensors, &format!("{prefix}.body.2"), 1, device, dtype)?,
            ca: CaLayer::load(tensors, &format!("{prefix}.body.3"), device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, InferenceError> {
        let res = self.conv0.forward(x)?.relu()?;
        let res = self.conv2.forward(&res)?;
        let res = self.ca.forward(&res)?;
        Ok((res + x)?)
    }
}

struct ResidualGroup {
    blocks: Vec<Rcab>,
    tail_conv: Conv2d,
}

impl ResidualGroup {
    fn load(
        tensors: &std::collections::HashMap<String, Tensor>,
        prefix: &str,
        n_resblocks: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, InferenceError> {
        let mut blocks = Vec::with_capacity(n_resblocks);
        for b in 0..n_resblocks {
            blocks.push(Rcab::load(tensors, &format!("{prefix}.body.{b}"), device, dtype)?);
        }
        let tail_conv = load_plain_conv2d(
            tensors,
            &format!("{prefix}.body.{n_resblocks}"),
            1,
            device,
            dtype,
        )?;
        Ok(Self { blocks, tail_conv })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, InferenceError> {
        let mut h = x.clone();
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        let res = self.tail_conv.forward(&h)?;
        Ok((res + x)?)
    }
}

pub struct RcanModel {
    sub_mean: Option<Conv2d>,
    add_mean: Option<Conv2d>,
    head_conv: Conv2d,
    groups: Vec<ResidualGroup>,
    body_tail: Conv2d,
    upsample_convs: Vec<Conv2d>,
    tail_conv: Conv2d,
    pub upscale: usize,
    pub downscale_factor: usize,
    pub n_colors: usize,
    pub n_feats: usize,
    pub n_resgroups: usize,
    pub n_resblocks: usize,
    pub rgb_range: f64,
    device: Device,
    dtype: DType,
}

impl RcanModel {
    pub fn load_from_tensors(
        tensors: &std::collections::HashMap<String, Tensor>,
        source_label: &str,
        device: &Device,
    ) -> Result<Self, InferenceError> {
        // Spandrel explicitly flags RCAN supports_half=False, supports_bfloat16=True.
        // Use BF16 on CUDA and F32 on CPU to avoid F16 overflow/NaN inside 200 deep residual blocks.
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };

        let unshuffle_mod = tensors.contains_key("head.1.weight");
        let head_idx = if unshuffle_mod { 1 } else { 0 };
        let head_key = format!("head.{head_idx}");
        let tail_w = tensors
            .get("tail.1.weight")
            .ok_or_else(|| InferenceError::Config("RCAN weight missing 'tail.1.weight'".to_string()))?;
        let head_w = tensors
            .get(&format!("{head_key}.weight"))
            .ok_or_else(|| InferenceError::Config(format!("RCAN weight missing '{head_key}.weight'")))?;

        let (n_colors, _, _, _) = tail_w.dims4()?;
        let (n_feats, head_in_ch, head_kh, _) = head_w.dims4()?;
        let head_pad = head_kh / 2;

        let downscale_factor = if unshuffle_mod {
            let ratio = head_in_ch / n_colors.max(1);
            let ds = (ratio as f64).sqrt().round() as usize;
            if ds == 0 || ds * ds * n_colors != head_in_ch {
                return Err(InferenceError::Config(format!(
                    "Invalid RCAN PixelUnshuffle head shape: in_ch={head_in_ch}, n_colors={n_colors}"
                )));
            }
            ds
        } else {
            1
        };

        let mut upsample_convs = Vec::new();
        let mut up_idx = 0usize;
        while tensors.contains_key(&format!("tail.0.{}.weight", up_idx * 2)) {
            upsample_convs.push(load_plain_conv2d(
                tensors,
                &format!("tail.0.{}", up_idx * 2),
                1,
                device,
                dtype,
            )?);
            up_idx += 1;
        }
        if upsample_convs.is_empty() {
            return Err(InferenceError::Config(
                "RCAN weight missing upsampler convs under 'tail.0.*'".to_string(),
            ));
        }
        let raw_scale = 1usize << upsample_convs.len();
        let upscale = raw_scale / downscale_factor.max(1);
        if upscale == 0 {
            return Err(InferenceError::Config(format!(
                "Invalid RCAN scale: raw_scale={raw_scale}, downscale_factor={downscale_factor}"
            )));
        }

        let mut n_resgroups = 0usize;
        while tensors.contains_key(&format!("body.{n_resgroups}.body.0.body.0.weight")) {
            n_resgroups += 1;
        }
        let mut n_resblocks = 0usize;
        while tensors.contains_key(&format!("body.0.body.{n_resblocks}.body.0.weight")) {
            n_resblocks += 1;
        }
        if n_resgroups == 0 || n_resblocks == 0 {
            return Err(InferenceError::Config(format!(
                "Invalid RCAN structure: n_resgroups={n_resgroups}, n_resblocks={n_resblocks}"
            )));
        }

        let norm = tensors.contains_key("sub_mean.weight");
        let (sub_mean, add_mean, rgb_range) = if norm {
            (
                Some(load_plain_conv2d(tensors, "sub_mean", 0, device, dtype)?),
                Some(load_plain_conv2d(tensors, "add_mean", 0, device, dtype)?),
                255.0,
            )
        } else {
            (None, None, 1.0)
        };

        let head_conv = load_plain_conv2d(tensors, &head_key, head_pad, device, dtype)?;
        let mut groups = Vec::with_capacity(n_resgroups);
        for g in 0..n_resgroups {
            groups.push(ResidualGroup::load(
                tensors,
                &format!("body.{g}"),
                n_resblocks,
                device,
                dtype,
            )?);
        }
        let body_tail = load_plain_conv2d(tensors, &format!("body.{n_resgroups}"), 1, device, dtype)?;
        let tail_conv = load_plain_conv2d(tensors, "tail.1", 1, device, dtype)?;

        println!(
            "[RCAN] Loaded {} (n_colors={}, n_feats={}, {}nrg x {}nrb, unshuffle={}, scale={}x, norm={}, dtype={:?})",
            source_label, n_colors, n_feats, n_resgroups, n_resblocks, unshuffle_mod, upscale, norm, dtype
        );

        Ok(Self {
            sub_mean,
            add_mean,
            head_conv,
            groups,
            body_tail,
            upsample_convs,
            tail_conv,
            upscale,
            downscale_factor,
            n_colors,
            n_feats,
            n_resgroups,
            n_resblocks,
            rgb_range,
            device: device.clone(),
            dtype,
        })
    }

    pub fn forward(&self, x_rgb_01: &Tensor) -> Result<Tensor, InferenceError> {
        let (_, _, h, w) = x_rgb_01.dims4()?;
        let mut x = x_rgb_01.to_dtype(self.dtype)?.to_device(&self.device)?;
        x = pad_to_multiple_reflect(&x, self.downscale_factor)?;
        if (self.rgb_range - 1.0).abs() > 1e-6 {
            x = (x * self.rgb_range)?;
        }
        if let Some(sub) = &self.sub_mean {
            x = sub.forward(&x)?;
        }
        if self.downscale_factor > 1 {
            x = pixel_unshuffle(&x, self.downscale_factor)?;
        }
        let head = self.head_conv.forward(&x)?;
        let mut body = head.clone();
        for g in &self.groups {
            body = g.forward(&body)?;
        }
        let body = self.body_tail.forward(&body)?;
        let res = (body + head)?;

        let mut out = res;
        for up in &self.upsample_convs {
            out = up.forward(&out)?;
            out = pixel_shuffle(&out, 2)?;
        }
        out = self.tail_conv.forward(&out)?;
        if let Some(add) = &self.add_mean {
            out = add.forward(&out)?;
        }
        if (self.rgb_range - 1.0).abs() > 1e-6 {
            out = (out / self.rgb_range)?;
        }
        let out = out
            .narrow(2, 0, h * self.upscale)?
            .narrow(3, 0, w * self.upscale)?;
        Ok(out.to_dtype(DType::F32)?.clamp(0.0f64, 1.0f64)?)
    }
}

pub enum AnimeSrModel {
    Span(SpanModel),
    Rcan(RcanModel),
}

impl AnimeSrModel {
    pub fn load(path: &Path, device: &Device) -> Result<Self, InferenceError> {
        enforce_safetensors_path(path)?;
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        let label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown.safetensors");
        let is_rcan = tensors.contains_key("body.0.body.0.body.0.weight")
            && tensors.contains_key("tail.1.weight")
            && (tensors.contains_key("head.0.weight") || tensors.contains_key("head.1.weight"));
        if is_rcan {
            Ok(Self::Rcan(RcanModel::load_from_tensors(&tensors, label, device)?))
        } else {
            Ok(Self::Span(SpanModel::load(path, device, DType::F32)?))
        }
    }

    pub fn upscale(&self) -> usize {
        match self {
            Self::Span(m) => m.upscale,
            Self::Rcan(m) => m.upscale,
        }
    }

    pub fn arch_name(&self) -> &'static str {
        match self {
            Self::Span(_) => "SPAN",
            Self::Rcan(m) if m.downscale_factor > 1 => "RCAN-PU",
            Self::Rcan(_) => "RCAN",
        }
    }

    pub fn forward(&self, x_rgb_01: &Tensor) -> Result<Tensor, InferenceError> {
        match self {
            Self::Span(m) => m.forward(x_rgb_01),
            Self::Rcan(m) => m.forward(x_rgb_01),
        }
    }
}

pub struct SpanModel {
    conv_1: Conv2d,
    blocks: [Spab; 6],
    conv_2: Conv2d,
    conv_cat: Conv2d,
    upsampler: Conv2d,
    pub upscale: usize,
    pub in_channels: usize,
    pub feature_channels: usize,
    pub is_norm: bool,
    mean_tensor: Tensor,
    device: Device,
    dtype: DType,
}

impl SpanModel {
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self, InferenceError> {
        enforce_safetensors_path(path)?;
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;

        let conv1_sk = tensors
            .get("conv_1.sk.weight")
            .ok_or_else(|| InferenceError::Config("SPAN weight missing 'conv_1.sk.weight'".to_string()))?;
        let (feature_channels, in_channels, _, _) = conv1_sk.dims4()?;

        let up_w = tensors
            .get("upsampler.0.weight")
            .ok_or_else(|| InferenceError::Config("SPAN weight missing 'upsampler.0.weight'".to_string()))?;
        let (up_out, _, _, _) = up_w.dims4()?;
        let rr = up_out / in_channels;
        let upscale = (rr as f64).sqrt().round() as usize;
        if upscale == 0 || upscale * upscale * in_channels != up_out {
            return Err(InferenceError::Config(format!(
                "Invalid SPAN upsampler shape: out={up_out}, in_ch={in_channels}"
            )));
        }
        let is_norm = !tensors.contains_key("no_norm");

        let conv_1 = load_conv3xc(&tensors, "conv_1", device, dtype)?;
        let blocks = [
            Spab::load(&tensors, "block_1", device, dtype)?,
            Spab::load(&tensors, "block_2", device, dtype)?,
            Spab::load(&tensors, "block_3", device, dtype)?,
            Spab::load(&tensors, "block_4", device, dtype)?,
            Spab::load(&tensors, "block_5", device, dtype)?,
            Spab::load(&tensors, "block_6", device, dtype)?,
        ];
        let conv_2 = load_conv3xc(&tensors, "conv_2", device, dtype)?;
        let conv_cat = load_plain_conv2d(&tensors, "conv_cat", 0, device, dtype)?;
        let upsampler = load_plain_conv2d(&tensors, "upsampler.0", 1, device, dtype)?;
        let mean_tensor = Tensor::from_slice(&SPAN_RGB_MEAN, (1, 3, 1, 1), device)?.to_dtype(dtype)?;

        println!(
            "[SPAN] Loaded {:?} (in_ch={}, feat_ch={}, scale={}x, norm={}, dtype={:?})",
            path.file_name().unwrap_or_default(),
            in_channels,
            feature_channels,
            upscale,
            is_norm,
            dtype
        );

        Ok(Self {
            conv_1,
            blocks,
            conv_2,
            conv_cat,
            upsampler,
            upscale,
            in_channels,
            feature_channels,
            is_norm,
            mean_tensor,
            device: device.clone(),
            dtype,
        })
    }

    pub fn forward(&self, x_rgb_01: &Tensor) -> Result<Tensor, InferenceError> {
        let mut x = x_rgb_01.to_dtype(self.dtype)?.to_device(&self.device)?;
        if self.is_norm {
            x = (x.broadcast_sub(&self.mean_tensor)? * (SPAN_IMG_RANGE as f64))?;
        }
        let out_feature = self.conv_1.forward(&x)?;
        let (out_b1, _) = self.blocks[0].forward(&out_feature)?;
        let (out_b2, _) = self.blocks[1].forward(&out_b1)?;
        let (out_b3, _) = self.blocks[2].forward(&out_b2)?;
        let (out_b4, _) = self.blocks[3].forward(&out_b3)?;
        let (out_b5, _) = self.blocks[4].forward(&out_b4)?;
        let (out_b6_raw, out_b5_2) = self.blocks[5].forward(&out_b5)?;
        let out_b6 = self.conv_2.forward(&out_b6_raw)?;
        let cat = Tensor::cat(&[&out_feature, &out_b6, &out_b1, &out_b5_2], 1)?;
        let out = self.conv_cat.forward(&cat)?;
        let up = self.upsampler.forward(&out)?;
        let shuffled = pixel_shuffle(&up, self.upscale)?;
        Ok(shuffled.clamp(0.0f64, 1.0f64)?)
    }
}

struct ResidentSpan {
    path: PathBuf,
    model: AnimeSrModel,
}

static RESIDENT_SPAN: OnceLock<Mutex<Option<ResidentSpan>>> = OnceLock::new();

fn resident_cache() -> &'static Mutex<Option<ResidentSpan>> {
    RESIDENT_SPAN.get_or_init(|| Mutex::new(None))
}

pub fn clear_resident_span_cache() {
    if let Ok(mut guard) = resident_cache().lock() {
        if guard.is_some() {
            println!("[SPAN] Clearing resident GPU cache to free VRAM");
            *guard = None;
        }
    }
}

fn probe_media_info(path: &Path) -> Result<(usize, usize, f64, usize, bool), InferenceError> {
    let out = super::ffmpeg::ffprobe_command()
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
        ])
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffprobe failed on {:?}: {}",
            path,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| InferenceError::Config(format!("ffprobe JSON parse error: {e}")))?;
    let streams = val
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();
    let vstream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|c| c.as_str()) == Some("video"))
        .ok_or_else(|| InferenceError::Config(format!("No video stream found in {:?}", path)))?;
    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(|c| c.as_str()) == Some("audio"));
    let w = vstream.get("width").and_then(|v| v.as_u64()).unwrap_or(1280) as usize;
    let h = vstream.get("height").and_then(|v| v.as_u64()).unwrap_or(704) as usize;
    let nb_frames = vstream
        .get("nb_frames")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let fps = vstream
        .get("r_frame_rate")
        .and_then(|v| v.as_str())
        .map(|s| {
            if let Some((n, d)) = s.split_once('/') {
                let nf: f64 = n.parse().unwrap_or(24.0);
                let df: f64 = d.parse().unwrap_or(1.0);
                if df > 0.0 { nf / df } else { 24.0 }
            } else {
                s.parse().unwrap_or(24.0)
            }
        })
        .unwrap_or(24.0);
    Ok((w, h, fps, nb_frames, has_audio))
}

fn parse_aspect_ratio(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Some((a, b)) = s.split_once(':') {
        let af: f64 = a.trim().parse().ok()?;
        let bf: f64 = b.trim().parse().ok()?;
        if af > 0.0 && bf > 0.0 {
            return Some(af / bf);
        }
    }
    let val: f64 = s.parse().ok()?;
    if val > 0.1 && val < 10.0 { Some(val) } else { None }
}

fn compute_crop_and_target(
    src_w: usize,
    src_h: usize,
    native_scale: usize,
    target_resolution: Option<usize>,
    aspect_ratio: Option<&str>,
) -> ((usize, usize), (usize, usize)) {
    let (crop_w, crop_h) = if let Some(ar) = parse_aspect_ratio(aspect_ratio) {
        let src_ar = src_w as f64 / src_h.max(1) as f64;
        if src_ar > ar {
            let cw = (((src_h as f64) * ar).round() as usize / 2 * 2).clamp(16, src_w);
            (cw, src_h / 2 * 2)
        } else {
            let ch = (((src_w as f64) / ar).round() as usize / 2 * 2).clamp(16, src_h);
            (src_w / 2 * 2, ch)
        }
    } else {
        (src_w / 2 * 2, src_h / 2 * 2)
    };

    let (tgt_w, tgt_h) = if let Some(res_h) = target_resolution {
        let th = (res_h / 2 * 2).max(64);
        let ar = parse_aspect_ratio(aspect_ratio).unwrap_or(crop_w as f64 / crop_h.max(1) as f64);
        let tw = (((th as f64) * ar).round() as usize / 2 * 2).max(64);
        (tw, th)
    } else {
        (crop_w * native_scale, crop_h * native_scale)
    };
    ((crop_w, crop_h), (tgt_w, tgt_h))
}

fn rgb_hwc_to_nchw_f32(frames_rgb: &[Vec<u8>], w: usize, h: usize) -> Vec<f32> {
    let hw = w * h;
    let mut out = vec![0.0f32; frames_rgb.len() * 3 * hw];
    for (b, frame) in frames_rgb.iter().enumerate() {
        let base = b * 3 * hw;
        for p in 0..hw {
            out[base + p] = frame[p * 3] as f32 / 255.0;
            out[base + hw + p] = frame[p * 3 + 1] as f32 / 255.0;
            out[base + 2 * hw + p] = frame[p * 3 + 2] as f32 / 255.0;
        }
    }
    out
}

fn nchw_f32_to_rgb_hwc(data: &[f32], batch: usize, w: usize, h: usize) -> Vec<u8> {
    let hw = w * h;
    let mut out = vec![0u8; batch * hw * 3];
    for b in 0..batch {
        let sbase = b * 3 * hw;
        let dbase = b * hw * 3;
        for p in 0..hw {
            out[dbase + p * 3] = (data[sbase + p].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[dbase + p * 3 + 1] = (data[sbase + hw + p].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[dbase + p * 3 + 2] = (data[sbase + 2 * hw + p].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

pub struct SpanUpscalerPipeline {
    pub config: SpanConfig,
    locked: bool,
}

impl SpanUpscalerPipeline {
    pub fn new(config: SpanConfig, locked: bool) -> Result<Self, InferenceError> {
        Ok(Self { config, locked })
    }

    fn resolve_weight_path(filename: &str) -> Result<PathBuf, InferenceError> {
        let safe_name = resolve_span_filename(filename)?;
        let store_dir = ModelStore::default_dir();
        let mut candidates = vec![
            store_dir.join("span").join(&safe_name),
            store_dir.join(&safe_name),
        ];
        for dir in ModelStore::resolve_model_dir_candidates("span") {
            let p = dir.join(&safe_name);
            if !candidates.contains(&p) {
                candidates.push(p);
            }
        }
        for cand in &candidates {
            if cand.exists() {
                enforce_safetensors_path(cand)?;
                return Ok(cand.clone());
            }
        }
        Err(InferenceError::Config(format!(
            "SPAN anime upscaler weight '{}' not found. Download from AshtakaOOf/safetensored-upscalers (span/{}) into {}/span/",
            safe_name,
            safe_name,
            store_dir.display()
        )))
    }

    pub fn upscale_media<F>(
        &self,
        input_path: &Path,
        output_path: &Path,
        mut on_progress: F,
    ) -> Result<SpanUpscaleResult, InferenceError>
    where
        F: FnMut(f32, &str),
    {
        if self.locked {
            return Err(InferenceError::ExecutionLocked);
        }
        let t0 = Instant::now();
        on_progress(0.02, "Validating SPAN .safetensors weights");
        let weight_path = Self::resolve_weight_path(&self.config.weight_filename)?;

        super::vram_manager::vram_manager().prepare_for("span");
        let mut guard = resident_cache()
            .lock()
            .map_err(|_| InferenceError::Config("SPAN cache lock poisoned".to_string()))?;
        let needs_load = match guard.as_ref() {
            Some(r) => r.path != weight_path,
            None => true,
        };
        if needs_load {
            *guard = None;
            let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
            let model = AnimeSrModel::load(&weight_path, &device)?;
            *guard = Some(ResidentSpan {
                path: weight_path.clone(),
                model,
            });
        }
        let model = &guard.as_ref().expect("Anime SR model loaded").model;

        let ext = input_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_video = matches!(ext.as_str(), "mp4" | "mov" | "mkv" | "webm" | "avi");

        let (src_w, src_h, fps, nb_frames, has_audio) = probe_media_info(input_path)?;
        let ((crop_w, crop_h), (tgt_w, tgt_h)) = compute_crop_and_target(
            src_w,
            src_h,
            model.upscale(),
            self.config.target_resolution,
            self.config.aspect_ratio.as_deref(),
        );
        let up_w = crop_w * model.upscale();
        let up_h = crop_h * model.upscale();
        let arch = model.arch_name();

        println!(
            "[{arch}] Upscaling {}x{} (crop {}x{}) -> {}x{} -> final {}x{} (scale={}x, is_video={}, frames={}, fps={:.2})",
            src_w, src_h, crop_w, crop_h, up_w, up_h, tgt_w, tgt_h, model.upscale(), is_video, nb_frames, fps
        );

        let decode_vf = format!("crop={crop_w}:{crop_h},setsar=1");
        let mut dec = super::ffmpeg::ffmpeg_command()
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(input_path)
            .args(["-vf", &decode_vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let mut enc_cmd = super::ffmpeg::ffmpeg_command();
        enc_cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{up_w}x{up_h}"),
        ]);
        if is_video {
            enc_cmd.args(["-r", &format!("{fps:.6}")]);
        }
        enc_cmd.args(["-i", "pipe:0"]);
        if is_video && has_audio {
            enc_cmd.arg("-i").arg(input_path);
        }
        if up_w != tgt_w || up_h != tgt_h {
            enc_cmd.args(["-vf", &format!("scale={tgt_w}:{tgt_h}:flags=lanczos,setsar=1")]);
        }
        if is_video {
            enc_cmd.args(["-map", "0:v:0"]);
            if has_audio {
                enc_cmd.args(["-map", "1:a:0", "-c:a", "copy"]);
            }
            enc_cmd.args([
                "-fps_mode",
                "cfr",
                "-r",
                &format!("{fps:.6}"),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]);
        } else {
            enc_cmd.args(["-frames:v", "1"]);
        }
        enc_cmd.arg(output_path);
        let mut enc = enc_cmd
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let frame_bytes = crop_w * crop_h * 3;
        let batch_max = self.config.batch_frames.clamp(1, 8);
        let mut dec_out = dec.stdout.take().expect("decoder stdout");
        let mut enc_in = enc.stdin.take().expect("encoder stdin");
        let mut total_done = 0usize;
        let mut logged_stats = false;

        loop {
            let mut batch: Vec<Vec<u8>> = Vec::with_capacity(batch_max);
            for _ in 0..batch_max {
                let mut buf = vec![0u8; frame_bytes];
                let mut filled = 0usize;
                while filled < frame_bytes {
                    let n = dec_out.read(&mut buf[filled..])?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled < frame_bytes {
                    break;
                }
                batch.push(buf);
            }
            if batch.is_empty() {
                break;
            }
            let b_len = batch.len();
            let in_vec = rgb_hwc_to_nchw_f32(&batch, crop_w, crop_h);
            let in_tensor = Tensor::from_vec(in_vec, (b_len, 3, crop_h, crop_w), &Device::Cpu)?;
            let out_tensor = model.forward(&in_tensor)?.to_device(&Device::Cpu)?;
            let out_vec: Vec<f32> = out_tensor.flatten_all()?.to_vec1()?;

            if !logged_stats {
                logged_stats = true;
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                let mut sum_v = 0.0f64;
                for &v in &out_vec {
                    if v < min_v { min_v = v; }
                    if v > max_v { max_v = v; }
                    sum_v += v as f64;
                }
                let mean_v = sum_v / out_vec.len().max(1) as f64;
                println!(
                    "[SPAN Diagnostics] batch0 output stats: min={min_v:.4}, max={max_v:.4}, mean={mean_v:.4}, shape=[{b_len}, 3, {up_h}, {up_w}]"
                );
            }

            let out_u8 = nchw_f32_to_rgb_hwc(&out_vec, b_len, up_w, up_h);
            enc_in.write_all(&out_u8)?;
            total_done += b_len;
            let frac = if nb_frames > 0 {
                (total_done as f32 / nb_frames as f32).clamp(0.0, 0.99)
            } else {
                0.5
            };
            on_progress(frac, &format!("SPAN anime upscale frame {total_done}"));
        }

        drop(enc_in);
        let dec_status = dec.wait()?;
        let enc_status = enc.wait()?;
        if !dec_status.success() {
            return Err(InferenceError::Config("SPAN ffmpeg decoder failed".to_string()));
        }
        if !enc_status.success() {
            return Err(InferenceError::Config("SPAN ffmpeg encoder failed".to_string()));
        }

        on_progress(1.0, "Complete");
        Ok(SpanUpscaleResult {
            output_path: output_path.to_path_buf(),
            width: tgt_w,
            height: tgt_h,
            num_frames: total_done,
            fps,
            is_video,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            model_variant: self.config.weight_filename.clone(),
            native_scale: model.upscale(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv3xc_fusion_matches_sequential() {
        let (c_in, m0, m1, c_out, h, w) = (3, 6, 8, 4, 7, 9);
        let mk = |len: usize, seed: f32| -> Vec<f32> {
            (0..len)
                .map(|i| ((i as f32 * 0.73 + seed).sin()) * 0.25)
                .collect()
        };
        let w0 = mk(m0 * c_in, 1.0);
        let b0 = mk(m0, 2.0);
        let w1 = mk(m1 * m0 * 9, 3.0);
        let b1 = mk(m1, 4.0);
        let w2 = mk(c_out * m1, 5.0);
        let b2 = mk(c_out, 6.0);
        let wsk = mk(c_out * c_in, 7.0);
        let bsk = mk(c_out, 8.0);
        let x_vec = mk(c_in * h * w, 9.0);

        let dev = Device::Cpu;
        let x = Tensor::from_vec(x_vec, (1, c_in, h, w), &dev).unwrap();

        // Sequential: conv0(pad1(x)) -> conv1 -> conv2 + sk(x)
        let c0 = Conv2d::new(
            Tensor::from_vec(w0.clone(), (m0, c_in, 1, 1), &dev).unwrap(),
            Some(Tensor::from_vec(b0.clone(), (m0,), &dev).unwrap()),
            Conv2dConfig { padding: 0, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let c1 = Conv2d::new(
            Tensor::from_vec(w1.clone(), (m1, m0, 3, 3), &dev).unwrap(),
            Some(Tensor::from_vec(b1.clone(), (m1,), &dev).unwrap()),
            Conv2dConfig { padding: 0, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let c2 = Conv2d::new(
            Tensor::from_vec(w2.clone(), (c_out, m1, 1, 1), &dev).unwrap(),
            Some(Tensor::from_vec(b2.clone(), (c_out,), &dev).unwrap()),
            Conv2dConfig { padding: 0, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let sk = Conv2d::new(
            Tensor::from_vec(wsk.clone(), (c_out, c_in, 1, 1), &dev).unwrap(),
            Some(Tensor::from_vec(bsk.clone(), (c_out,), &dev).unwrap()),
            Conv2dConfig { padding: 0, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let x_pad = x
            .pad_with_zeros(2, 1, 1)
            .unwrap()
            .pad_with_zeros(3, 1, 1)
            .unwrap();
        let seq_out = (c2.forward(&c1.forward(&c0.forward(&x_pad).unwrap()).unwrap()).unwrap()
            + sk.forward(&x).unwrap())
        .unwrap();

        let (wf, bf) = fuse_conv3xc_f32(&w0, &b0, m0, c_in, &w1, &b1, m1, &w2, &b2, c_out, &wsk, &bsk);
        let fused = Conv2d::new(
            Tensor::from_vec(wf, (c_out, c_in, 3, 3), &dev).unwrap(),
            Some(Tensor::from_vec(bf, (c_out,), &dev).unwrap()),
            Conv2dConfig { padding: 1, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let fused_out = fused.forward(&x).unwrap();

        let a: Vec<f32> = seq_out.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = fused_out.flatten_all().unwrap().to_vec1().unwrap();
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Conv3XC fusion max_diff={max_diff} >= 1e-4");
    }

    #[test]
    fn test_pixel_shuffle_2x_and_4x() {
        let dev = Device::Cpu;
        let x2 = Tensor::arange(0f32, 12.0, &dev)
            .unwrap()
            .reshape((1, 12, 1, 1))
            .unwrap();
        let y2 = pixel_shuffle(&x2, 2).unwrap();
        assert_eq!(y2.dims(), &[1, 3, 2, 2]);
        let v2: Vec<f32> = y2.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v2, (0..12).map(|i| i as f32).collect::<Vec<_>>());

        let x4 = Tensor::zeros((2, 48, 4, 5), DType::F32, &dev).unwrap();
        let y4 = pixel_shuffle(&x4, 4).unwrap();
        assert_eq!(y4.dims(), &[2, 3, 16, 20]);
    }

    #[test]
    fn test_pixel_unshuffle_inverts_pixel_shuffle() {
        let dev = Device::Cpu;
        let x = Tensor::arange(0f32, 96.0, &dev)
            .unwrap()
            .reshape((2, 3, 4, 4))
            .unwrap();
        let u = pixel_unshuffle(&x, 2).unwrap();
        assert_eq!(u.dims(), &[2, 12, 2, 2]);
        let r = pixel_shuffle(&u, 2).unwrap();
        assert_eq!(r.dims(), &[2, 3, 4, 4]);
        let a: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = r.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn test_rcan_pu_synthetic_forward_shape_and_range() {
        let dev = Device::Cpu;
        let mut tensors = std::collections::HashMap::new();
        let fill = |shape: &[usize], val: f32| -> Tensor {
            let n: usize = shape.iter().product();
            Tensor::from_vec(vec![val; n], shape, &dev).unwrap()
        };

        for unshuffle in [true, false] {
            tensors.clear();
            let (n_colors, n_feats, red) = (3, 8, 2);
            let head_key = if unshuffle { "head.1" } else { "head.0" };
            let head_in = if unshuffle { n_colors * 4 } else { n_colors };
            tensors.insert(format!("{head_key}.weight"), fill(&[n_feats, head_in, 3, 3], 0.01));
            tensors.insert(format!("{head_key}.bias"), fill(&[n_feats], 0.0));

            tensors.insert("body.0.body.0.body.0.weight".to_string(), fill(&[n_feats, n_feats, 3, 3], 0.005));
            tensors.insert("body.0.body.0.body.0.bias".to_string(), fill(&[n_feats], 0.0));
            tensors.insert("body.0.body.0.body.2.weight".to_string(), fill(&[n_feats, n_feats, 3, 3], 0.005));
            tensors.insert("body.0.body.0.body.2.bias".to_string(), fill(&[n_feats], 0.0));
            tensors.insert("body.0.body.0.body.3.conv_du.0.weight".to_string(), fill(&[n_feats / red, n_feats, 1, 1], 0.01));
            tensors.insert("body.0.body.0.body.3.conv_du.0.bias".to_string(), fill(&[n_feats / red], 0.0));
            tensors.insert("body.0.body.0.body.3.conv_du.2.weight".to_string(), fill(&[n_feats, n_feats / red, 1, 1], 0.01));
            tensors.insert("body.0.body.0.body.3.conv_du.2.bias".to_string(), fill(&[n_feats], 0.0));
            tensors.insert("body.0.body.1.weight".to_string(), fill(&[n_feats, n_feats, 3, 3], 0.005));
            tensors.insert("body.0.body.1.bias".to_string(), fill(&[n_feats], 0.0));
            tensors.insert("body.1.weight".to_string(), fill(&[n_feats, n_feats, 3, 3], 0.005));
            tensors.insert("body.1.bias".to_string(), fill(&[n_feats], 0.0));

            tensors.insert("tail.0.0.weight".to_string(), fill(&[n_feats * 4, n_feats, 3, 3], 0.01));
            tensors.insert("tail.0.0.bias".to_string(), fill(&[n_feats * 4], 0.0));
            if unshuffle {
                tensors.insert("tail.0.2.weight".to_string(), fill(&[n_feats * 4, n_feats, 3, 3], 0.01));
                tensors.insert("tail.0.2.bias".to_string(), fill(&[n_feats * 4], 0.0));
            }
            tensors.insert("tail.1.weight".to_string(), fill(&[n_colors, n_feats, 3, 3], 0.01));
            tensors.insert("tail.1.bias".to_string(), fill(&[n_colors], 0.5));

            let model = RcanModel::load_from_tensors(&tensors, "synth", &dev).unwrap();
            assert_eq!(model.upscale, 2);
            assert_eq!(model.downscale_factor, if unshuffle { 2 } else { 1 });

            // Odd input height/width tests reflect pad-to-multiple when unshuffle=true.
            let x = Tensor::full(0.5f32, (1, 3, 9, 11), &dev).unwrap();
            let y = model.forward(&x).unwrap();
            assert_eq!(y.dims(), &[1, 3, 18, 22]);
            let vals: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
            assert!(vals.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        }
    }

    #[test]
    fn test_resolve_span_filename_aliases() {
        assert_eq!(resolve_span_filename("span").unwrap(), "2x_ModernSpanimationV1.safetensors");
        assert_eq!(
            resolve_span_filename("span-modern-spanimation-2x.safetensors").unwrap(),
            "2x_ModernSpanimationV1.safetensors"
        );
        assert_eq!(
            resolve_span_filename("span/2x_AniSD_AC_G6i2b_SPAN_190K.safetensors").unwrap(),
            "2x_AniSD_AC_G6i2b_SPAN_190K.safetensors"
        );
        assert_eq!(
            resolve_span_filename("4x_SPANkendata.safetensors").unwrap(),
            "4x_SPANkendata.safetensors"
        );
        assert_eq!(
            resolve_span_filename("animesharp-v4-fast").unwrap(),
            "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors"
        );
        assert_eq!(
            resolve_span_filename("animesharp-v4-rcan").unwrap(),
            "2x-AnimeSharpV4_RCAN.safetensors"
        );
        assert!(resolve_span_filename("../evil.safetensors").is_err());
        assert!(resolve_span_filename("model.pth").is_err());
    }
}
