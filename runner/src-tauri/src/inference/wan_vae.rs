//! Pure Rust Candle implementation of Wan 2.1 3D Causal Video VAE Decoder.
//! Strictly loads weights from .safetensors files. Zero Python dependencies.

use candle_core::{Device, Result as CandleResult, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module};
use std::collections::HashMap;
use std::path::Path;

pub const LATENTS_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
pub const LATENTS_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

pub fn silu(x: &Tensor) -> CandleResult<Tensor> {
    candle_nn::ops::silu(x)
}

pub fn rms_norm_5d(x: &Tensor, gamma: &Tensor) -> CandleResult<Tensor> {
    let var = x.sqr()?.mean_keepdim(1)?;
    let eps = 1e-6f64;
    let norm = x.broadcast_div(&(var + eps)?.sqrt()?)?;
    norm.broadcast_mul(gamma)
}

pub fn rms_norm_4d(x: &Tensor, gamma: &Tensor) -> CandleResult<Tensor> {
    let var = x.sqr()?.mean_keepdim(1)?;
    let eps = 1e-6f64;
    let norm = x.broadcast_div(&(var + eps)?.sqrt()?)?;
    norm.broadcast_mul(gamma)
}

/// 3D Causal Convolution implemented via temporal slicing & sum of 2D spatial convolutions
pub fn causal_conv3d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    pad_t: usize,
    pad_spatial: usize,
) -> CandleResult<Tensor> {
    let (b, c_in, t, h, w) = x.dims5()?;
    let (c_out, _c_in2, k_t, _k_h, _k_w) = weight.dims5()?;

    // Causal temporal padding: prepend 2 * pad_t zero frames to the front
    let x_padded = if pad_t > 0 {
        let front_zeros = Tensor::zeros((b, c_in, 2 * pad_t, h, w), x.dtype(), x.device())?;
        Tensor::cat(&[&front_zeros, x], 2)?
    } else {
        x.clone()
    };

    let cfg = Conv2dConfig {
        padding: pad_spatial,
        stride: 1,
        dilation: 1,
        groups: 1,
        ..Default::default()
    };

    let mut acc: Option<Tensor> = None;
    for dt in 0..k_t {
        let x_slice = x_padded.narrow(2, dt, t)?;
        let x_2d = x_slice.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, c_in, h, w))?;
        let w_2d = weight.narrow(2, dt, 1)?.squeeze(2)?;
        let conv = Conv2d::new(w_2d, None, cfg);
        let out_2d = conv.forward(&x_2d)?;
        let (_, _, out_h, out_w) = out_2d.dims4()?;
        let out_5d = out_2d.reshape((b, t, c_out, out_h, out_w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;

        acc = match acc {
            None => Some(out_5d),
            Some(cur) => Some((cur + out_5d)?),
        };
    }

    let mut res = acc.unwrap_or_else(|| x.clone());
    if let Some(b_vec) = bias {
        let b_5d = b_vec.reshape((1, c_out, 1, 1, 1))?;
        res = res.broadcast_add(&b_5d)?;
    }
    Ok(res)
}

/// 1x1x1 Convolution across latent channels via matrix multiplication
pub fn conv_1x1x1(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> CandleResult<Tensor> {
    let (b, _c_in, t, h, w) = x.dims5()?;
    let (c_out, _c_in2, _, _, _) = weight.dims5()?;
    let w_2d = weight.squeeze(4)?.squeeze(3)?.squeeze(2)?;
    let w_t = w_2d.t()?;

    let x_flat = x.permute((0, 2, 3, 4, 1))?.contiguous()?.reshape((b * t * h * w, _c_in))?;
    let mut out_flat = x_flat.matmul(&w_t)?;
    if let Some(b_vec) = bias {
        out_flat = out_flat.broadcast_add(b_vec)?;
    }
    out_flat.reshape((b, t, h, w, c_out))?.permute((0, 4, 1, 2, 3))?.contiguous()
}

/// Nearest-neighbor exact 2D spatial upsampling by 2x
pub fn upsample_nearest_2d(x: &Tensor) -> CandleResult<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let x = x.unsqueeze(3)?
        .broadcast_as((b, c, h, 2, w))?
        .contiguous()?
        .reshape((b, c, h * 2, w))?;
    let x = x.unsqueeze(4)?
        .broadcast_as((b, c, h * 2, w, 2))?
        .contiguous()?
        .reshape((b, c, h * 2, w * 2))?;
    Ok(x)
}

pub fn forward_residual_block(
    x: &Tensor,
    prefix: &str,
    weights: &HashMap<String, Tensor>,
    has_shortcut: bool,
) -> CandleResult<Tensor> {
    let shortcut = if has_shortcut {
        let sw = &weights[&format!("{}.shortcut.weight", prefix)];
        let sb = weights.get(&format!("{}.shortcut.bias", prefix));
        conv_1x1x1(x, sw, sb)?
    } else {
        x.clone()
    };

    let g1 = &weights[&format!("{}.residual.0.gamma", prefix)];
    let w1 = &weights[&format!("{}.residual.2.weight", prefix)];
    let b1 = &weights[&format!("{}.residual.2.bias", prefix)];
    let g2 = &weights[&format!("{}.residual.3.gamma", prefix)];
    let w2 = &weights[&format!("{}.residual.6.weight", prefix)];
    let b2 = &weights[&format!("{}.residual.6.bias", prefix)];

    let h = rms_norm_5d(x, g1)?;
    let h = silu(&h)?;
    let h = causal_conv3d(&h, w1, Some(b1), 1, 1)?;
    let h = rms_norm_5d(&h, g2)?;
    let h = silu(&h)?;
    let h = causal_conv3d(&h, w2, Some(b2), 1, 1)?;

    h + shortcut
}

pub fn forward_attention_block(
    x: &Tensor,
    prefix: &str,
    weights: &HashMap<String, Tensor>,
) -> CandleResult<Tensor> {
    let identity = x.clone();
    let (b, c, t, h, w) = x.dims5()?;

    let g = &weights[&format!("{}.norm.gamma", prefix)];
    let to_qkv_w = &weights[&format!("{}.to_qkv.weight", prefix)];
    let to_qkv_b = &weights[&format!("{}.to_qkv.bias", prefix)];
    let proj_w = &weights[&format!("{}.proj.weight", prefix)];
    let proj_b = &weights[&format!("{}.proj.bias", prefix)];

    let x_2d = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, c, h, w))?;
    let x_norm = rms_norm_4d(&x_2d, g)?;

    let qkv_conv = Conv2d::new(
        to_qkv_w.clone(),
        Some(to_qkv_b.clone()),
        Conv2dConfig { padding: 0, stride: 1, ..Default::default() },
    );
    let qkv = qkv_conv.forward(&x_norm)?;
    let qkv = qkv.reshape((b * t, 3 * c, h * w))?.transpose(1, 2)?;

    let q = qkv.narrow(2, 0, c)?;
    let k = qkv.narrow(2, c, c)?;
    let v = qkv.narrow(2, 2 * c, c)?;

    let scale = 1.0 / (c as f64).sqrt();
    let attn_scores = (q.matmul(&k.transpose(1, 2)?)? * scale)?;
    let attn_weights = candle_nn::ops::softmax(&attn_scores, candle_core::D::Minus1)?;
    let attn_out = attn_weights.matmul(&v)?;

    let attn_out = attn_out.transpose(1, 2)?.reshape((b * t, c, h, w))?;
    let proj_conv = Conv2d::new(
        proj_w.clone(),
        Some(proj_b.clone()),
        Conv2dConfig { padding: 0, stride: 1, ..Default::default() },
    );
    let out_2d = proj_conv.forward(&attn_out)?;
    let out_5d = out_2d.reshape((b, t, c, h, w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;

    out_5d + identity
}

pub struct WanVaeDecoder {
    weights: HashMap<String, Tensor>,
}

impl WanVaeDecoder {
    /// Loads Wan 2.1 3D Causal VAE weights strictly from a .safetensors file
    pub fn load_from_safetensors(path: &Path, device: &Device) -> CandleResult<Self> {
        crate::model_store::ModelStore::validate_safetensors_extension(path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        crate::model_store::ModelStore::validate_safetensors_binary_header(path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let raw = candle_core::safetensors::load(path, device)?;
        let mut weights = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if k.starts_with("decoder") || k.starts_with("conv2") {
                weights.insert(k, v.to_dtype(candle_core::DType::F32)?);
            }
        }
        Ok(Self { weights })
    }

    /// Decodes a 16-channel video latent tensor [B, 16, T, H, W] into RGB video frames [B, 3, 4T, 8H, 8W]
    pub fn decode(&self, latents: &Tensor) -> CandleResult<Tensor> {
        let (b, _c, _t, _h, _w) = latents.dims5()?;
        let dev = latents.device();

        // 1. Latent denormalization: z = latents * LATENTS_STD + LATENTS_MEAN
        let mean_t = Tensor::from_vec(LATENTS_MEAN.to_vec(), (1, 16, 1, 1, 1), dev)?;
        let std_t = Tensor::from_vec(LATENTS_STD.to_vec(), (1, 16, 1, 1, 1), dev)?;
        let z = latents.broadcast_mul(&std_t)?.broadcast_add(&mean_t)?;

        // 2. Post-quant conv2 (1x1x1 projection)
        let conv2_w = &self.weights["conv2.weight"];
        let conv2_b = self.weights.get("conv2.bias");
        let mut x = conv_1x1x1(&z, conv2_w, conv2_b)?;

        // 3. Initial Causal Conv3D (16 -> 384)
        let conv1_w = &self.weights["decoder.conv1.weight"];
        let conv1_b = &self.weights["decoder.conv1.bias"];
        x = causal_conv3d(&x, conv1_w, Some(conv1_b), 1, 1)?;

        // 4. Middle blocks
        x = forward_residual_block(&x, "decoder.middle.0", &self.weights, false)?;
        x = forward_attention_block(&x, "decoder.middle.1", &self.weights)?;
        x = forward_residual_block(&x, "decoder.middle.2", &self.weights, false)?;

        // 5. Upsample stage 0 (blocks 0, 1, 2, 3)
        x = forward_residual_block(&x, "decoder.upsamples.0", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.1", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.2", &self.weights, false)?;
        // Block 3: mode = upsample3d (2x temporal pixel-shuffle + 2x spatial nearest-neighbor)
        {
            let time_w = &self.weights["decoder.upsamples.3.time_conv.weight"];
            let time_b = &self.weights["decoder.upsamples.3.time_conv.bias"];
            let t_out = causal_conv3d(&x, time_w, Some(time_b), 1, 0)?;
            let c0 = t_out.narrow(1, 0, 384)?;
            let c1 = t_out.narrow(1, 384, 384)?;
            let c0_u = c0.unsqueeze(3)?;
            let c1_u = c1.unsqueeze(3)?;
            let paired = Tensor::cat(&[&c0_u, &c1_u], 3)?;
            let cur_t = t_out.dim(2)?;
            let cur_h = t_out.dim(3)?;
            let cur_w = t_out.dim(4)?;
            let t_doubled = paired.reshape((b, 384, cur_t * 2, cur_h, cur_w))?;

            let (b_d, c_d, t_d, h_d, w_d) = t_doubled.dims5()?;
            let x_2d = t_doubled.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b_d * t_d, c_d, h_d, w_d))?;
            let up = upsample_nearest_2d(&x_2d)?;
            let res_w = &self.weights["decoder.upsamples.3.resample.1.weight"];
            let res_b = &self.weights["decoder.upsamples.3.resample.1.bias"];
            let conv = Conv2d::new(
                res_w.clone(),
                Some(res_b.clone()),
                Conv2dConfig { padding: 1, stride: 1, ..Default::default() },
            );
            let out_2d = conv.forward(&up)?;
            let (_, out_c, out_h, out_w) = out_2d.dims4()?;
            x = out_2d.reshape((b_d, t_d, out_c, out_h, out_w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
        }

        // 6. Upsample stage 1 (blocks 4, 5, 6, 7)
        x = forward_residual_block(&x, "decoder.upsamples.4", &self.weights, true)?;
        x = forward_residual_block(&x, "decoder.upsamples.5", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.6", &self.weights, false)?;
        // Block 7: mode = upsample3d (2x temporal pixel-shuffle + 2x spatial nearest-neighbor)
        {
            let time_w = &self.weights["decoder.upsamples.7.time_conv.weight"];
            let time_b = &self.weights["decoder.upsamples.7.time_conv.bias"];
            let t_out = causal_conv3d(&x, time_w, Some(time_b), 1, 0)?;
            let c0 = t_out.narrow(1, 0, 384)?;
            let c1 = t_out.narrow(1, 384, 384)?;
            let c0_u = c0.unsqueeze(3)?;
            let c1_u = c1.unsqueeze(3)?;
            let paired = Tensor::cat(&[&c0_u, &c1_u], 3)?;
            let cur_t = t_out.dim(2)?;
            let cur_h = t_out.dim(3)?;
            let cur_w = t_out.dim(4)?;
            let t_doubled = paired.reshape((b, 384, cur_t * 2, cur_h, cur_w))?;

            let (b_d, c_d, t_d, h_d, w_d) = t_doubled.dims5()?;
            let x_2d = t_doubled.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b_d * t_d, c_d, h_d, w_d))?;
            let up = upsample_nearest_2d(&x_2d)?;
            let res_w = &self.weights["decoder.upsamples.7.resample.1.weight"];
            let res_b = &self.weights["decoder.upsamples.7.resample.1.bias"];
            let conv = Conv2d::new(
                res_w.clone(),
                Some(res_b.clone()),
                Conv2dConfig { padding: 1, stride: 1, ..Default::default() },
            );
            let out_2d = conv.forward(&up)?;
            let (_, out_c, out_h, out_w) = out_2d.dims4()?;
            x = out_2d.reshape((b_d, t_d, out_c, out_h, out_w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
        }

        // 7. Upsample stage 2 (blocks 8, 9, 10, 11)
        x = forward_residual_block(&x, "decoder.upsamples.8", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.9", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.10", &self.weights, false)?;
        // Block 11: mode = upsample2d (2x spatial nearest-neighbor, no time conv)
        {
            let (b_d, c_d, t_d, h_d, w_d) = x.dims5()?;
            let x_2d = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b_d * t_d, c_d, h_d, w_d))?;
            let up = upsample_nearest_2d(&x_2d)?;
            let res_w = &self.weights["decoder.upsamples.11.resample.1.weight"];
            let res_b = &self.weights["decoder.upsamples.11.resample.1.bias"];
            let conv = Conv2d::new(
                res_w.clone(),
                Some(res_b.clone()),
                Conv2dConfig { padding: 1, stride: 1, ..Default::default() },
            );
            let out_2d = conv.forward(&up)?;
            let (_, out_c, out_h, out_w) = out_2d.dims4()?;
            x = out_2d.reshape((b_d, t_d, out_c, out_h, out_w))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
        }

        // 8. Final residual blocks (12, 13, 14)
        x = forward_residual_block(&x, "decoder.upsamples.12", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.13", &self.weights, false)?;
        x = forward_residual_block(&x, "decoder.upsamples.14", &self.weights, false)?;

        // 9. Output head (RMS norm + SiLU + Conv3D 96 -> 3)
        let head_g = &self.weights["decoder.head.0.gamma"];
        let head_w = &self.weights["decoder.head.2.weight"];
        let head_b = &self.weights["decoder.head.2.bias"];
        x = rms_norm_5d(&x, head_g)?;
        x = silu(&x)?;
        x = causal_conv3d(&x, head_w, Some(head_b), 1, 1)?;

        Ok(x)
    }

    /// Converts decoded tensor [B, 3, T, H, W] in [-1, 1] into RGB24 bytes for FFmpeg streaming
    pub fn tensor_to_rgb24_bytes(video: &Tensor) -> CandleResult<Vec<u8>> {
        let (b, c, _t, _h, _w) = video.dims5()?;
        if b != 1 || c != 3 {
            return Err(candle_core::Error::Msg(format!(
                "Expected shape [1, 3, T, H, W], got {:?}",
                video.shape()
            )));
        }
        // Normalize [-1, 1] -> [0, 255]
        let scaled = (((video + 1.0)? * 0.5)? * 255.0)?;
        let clamped = scaled.clamp(0.0f32, 255.0f32)?;
        // Permute to (T, H, W, 3) for standard RGB24 raw stream
        let permuted = clamped.squeeze(0)?.permute((1, 2, 3, 0))?.contiguous()?;
        let floats = permuted.flatten_all()?.to_vec1::<f32>()?;
        let mut bytes = Vec::with_capacity(floats.len());
        for f in floats {
            bytes.push(f.round() as u8);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn test_wan_vae_ops_and_rgb24_bounds() {
        let dev = Device::Cpu;
        let t = Tensor::from_vec(vec![-2.0f32, 0.0, 2.0, -1.0, 0.5, 1.0], (1, 3, 1, 1, 2), &dev).unwrap();
        let bytes = WanVaeDecoder::tensor_to_rgb24_bytes(&t).unwrap();
        assert_eq!(bytes.len(), 6);
        assert_eq!(bytes[0], 0);
        assert_eq!(bytes[1], 255);
        assert_eq!(bytes[2], 191);

        let wrong = Tensor::zeros((1, 4, 1, 2, 2), DType::F32, &dev).unwrap();
        assert!(WanVaeDecoder::tensor_to_rgb24_bytes(&wrong).is_err());

        let feat = Tensor::ones((1, 4, 2, 2), DType::F32, &dev).unwrap();
        let up = upsample_nearest_2d(&feat).unwrap();
        assert_eq!(up.dims4().unwrap(), (1, 4, 4, 4));
    }
}
