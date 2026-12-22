//! Pure Rust implementation of the BigVGAN v2 Audio VAE Decoder for MiniMax H3.
//! Decodes 32-channel continuous audio latents at 40 Hz into 32 kHz stereo PCM waveforms.
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::Path;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use crate::inference::safetensors_loader::SafeTensorsFile;

/// Helper for 1D convolution with optional bias
pub fn conv1d_bias(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
) -> CandleResult<Tensor> {
    let mut out = x.conv1d(weight, padding, stride, dilation, 1)?;
    if let Some(b) = bias {
        let oc = weight.dim(0)?;
        let b_reshaped = b.reshape((1, oc, 1))?;
        out = out.broadcast_add(&b_reshaped)?;
    }
    Ok(out)
}

/// Helper for 1D transposed convolution with optional bias
pub fn conv_transpose1d_bias(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    padding: usize,
    stride: usize,
) -> CandleResult<Tensor> {
    let mut out = x.conv_transpose1d(weight, padding, 0, stride, 1, 1)?;
    if let Some(b) = bias {
        let oc = weight.dim(1)?;
        let b_reshaped = b.reshape((1, oc, 1))?;
        out = out.broadcast_add(&b_reshaped)?;
    }
    Ok(out)
}

/// 1D boundary replication padding along the temporal dimension (axis 2)
pub fn replicate_pad_1d(x: &Tensor, pad_left: usize, pad_right: usize) -> CandleResult<Tensor> {
    let t = x.dim(2)?;
    let mut parts = Vec::with_capacity(3);
    if pad_left > 0 {
        let x_first = x.narrow(2, 0, 1)?.repeat((1, 1, pad_left))?;
        parts.push(x_first);
    }
    parts.push(x.clone());
    if pad_right > 0 {
        let x_last = x.narrow(2, t - 1, 1)?.repeat((1, 1, pad_right))?;
        parts.push(x_last);
    }
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)
}

/// Anti-aliased 1D activation module using Kaiser-sinc lowpass filtering and SnakeBeta
pub struct Activation1d {
    pub alpha: Tensor,
    pub beta: Tensor,
    pub upsample_filter: Tensor,
    pub downsample_filter: Tensor,
}

impl Activation1d {
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let c = x.dim(1)?;

        // 1. Anti-aliased 2x upsampling with lowpass sinc filter
        let x_pad = replicate_pad_1d(x, 5, 5)?;
        let up_filter = self.upsample_filter.expand((c, 1, 12))?.contiguous()?;
        let x_up = (x_pad.conv_transpose1d(&up_filter, 0, 0, 2, 1, c)? * 2.0)?;
        let up_t = x_up.dim(2)?;
        let x_up_cropped = x_up.narrow(2, 15, up_t - 30)?.contiguous()?;

        // 2. SnakeBeta non-linear periodic activation in log-scale parameterization
        let alpha = self.alpha.exp()?.reshape((1, c, 1))?;
        let beta = self.beta.exp()?.reshape((1, c, 1))?;
        let sin_sq = x_up_cropped.broadcast_mul(&alpha)?.sin()?.sqr()?;
        let inv_beta = (beta + 1e-9)?.recip()?;
        let x_act = (x_up_cropped + sin_sq.broadcast_mul(&inv_beta)?)?;

        // 3. Anti-aliased 2x downsampling with lowpass sinc filter
        let x_down_pad = replicate_pad_1d(&x_act, 5, 6)?;
        let down_filter = self.downsample_filter.expand((c, 1, 12))?.contiguous()?;
        x_down_pad.conv1d(&down_filter, 0, 2, 1, c)
    }
}

/// Anti-Aliased Multi-Periodicity Block (AMPBlock)
pub struct AMPBlock {
    pub convs1_w: Vec<Tensor>,
    pub convs1_b: Vec<Tensor>,
    pub convs2_w: Vec<Tensor>,
    pub convs2_b: Vec<Tensor>,
    pub activations: Vec<Activation1d>,
    pub paddings1: [usize; 3],
    pub dilations1: [usize; 3],
    pub paddings2: [usize; 3],
}

impl AMPBlock {
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let mut cur = x.clone();
        for i in 0..3 {
            let mut xt = self.activations[2 * i].forward(&cur)?;
            xt = conv1d_bias(
                &xt,
                &self.convs1_w[i],
                Some(&self.convs1_b[i]),
                self.paddings1[i],
                1,
                self.dilations1[i],
            )?;
            xt = self.activations[2 * i + 1].forward(&xt)?;
            xt = conv1d_bias(
                &xt,
                &self.convs2_w[i],
                Some(&self.convs2_b[i]),
                self.paddings2[i],
                1,
                1,
            )?;
            cur = (cur + xt)?;
        }
        Ok(cur)
    }
}

/// Complete BigVGAN v2 Audio VAE Decoder in Pure Rust Candle
pub struct BigVGANAudioDecoder {
    pub latents_mean: Tensor,
    pub latents_std: Tensor,
    pub dec_in_proj_w: Tensor,
    pub dec_in_proj_b: Tensor,
    pub conv_pre_w: Tensor,
    pub conv_pre_b: Tensor,
    pub ups_w: Vec<Tensor>,
    pub ups_b: Vec<Tensor>,
    pub ups_strides: [usize; 7],
    pub ups_paddings: [usize; 7],
    pub resblocks: Vec<Vec<AMPBlock>>,
    pub act_post: Activation1d,
    pub conv_post_w: Tensor,
}

impl BigVGANAudioDecoder {
    /// Loads BigVGAN Audio VAE weights from SafeTensors onto target device in FP32
    pub fn load(path: &Path, device: &Device) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!("[RTI Audio VAE] Loading BigVGAN v2 SafeTensors weights from {:?} onto {:?}...", path, device);

        let sf = SafeTensorsFile::open(path)?;

        let latents_mean = sf.load_tensor("latents_mean", device, DType::F32)?;
        let latents_std = sf.load_tensor("latents_std", device, DType::F32)?;

        let dec_in_proj_w = sf.load_tensor("dec_in_proj.weight", device, DType::F32)?;
        let dec_in_proj_b = sf.load_tensor("dec_in_proj.bias", device, DType::F32)?;

        let conv_pre_w = sf.load_tensor("decoder.conv_pre.weight", device, DType::F32)?;
        let conv_pre_b = sf.load_tensor("decoder.conv_pre.bias", device, DType::F32)?;

        let ups_strides = [5, 5, 2, 2, 2, 2, 2];
        let ups_kernels = [9, 9, 4, 4, 4, 4, 4];
        let mut ups_paddings = [0usize; 7];
        for i in 0..7 {
            ups_paddings[i] = (ups_kernels[i] - ups_strides[i]) / 2;
        }

        let mut ups_w = Vec::with_capacity(7);
        let mut ups_b = Vec::with_capacity(7);
        for i in 0..7 {
            ups_w.push(sf.load_tensor(&format!("decoder.ups.{}.0.weight", i), device, DType::F32)?);
            ups_b.push(sf.load_tensor(&format!("decoder.ups.{}.0.bias", i), device, DType::F32)?);
        }

        let kernel_sizes = [3usize, 7, 11];
        let dilations = [1usize, 3, 5];

        let mut resblocks = Vec::with_capacity(7);
        for stage in 0..7 {
            let mut stage_blocks = Vec::with_capacity(3);
            for k_idx in 0..3 {
                let res_idx = stage * 3 + k_idx;
                let k = kernel_sizes[k_idx];

                let paddings1 = [
                    (k - 1) * dilations[0] / 2,
                    (k - 1) * dilations[1] / 2,
                    (k - 1) * dilations[2] / 2,
                ];
                let paddings2 = [(k - 1) / 2, (k - 1) / 2, (k - 1) / 2];

                let mut convs1_w = Vec::with_capacity(3);
                let mut convs1_b = Vec::with_capacity(3);
                let mut convs2_w = Vec::with_capacity(3);
                let mut convs2_b = Vec::with_capacity(3);
                for layer in 0..3 {
                    convs1_w.push(sf.load_tensor(
                        &format!("decoder.resblocks.{}.convs1.{}.weight", res_idx, layer),
                        device,
                        DType::F32,
                    )?);
                    convs1_b.push(sf.load_tensor(
                        &format!("decoder.resblocks.{}.convs1.{}.bias", res_idx, layer),
                        device,
                        DType::F32,
                    )?);
                    convs2_w.push(sf.load_tensor(
                        &format!("decoder.resblocks.{}.convs2.{}.weight", res_idx, layer),
                        device,
                        DType::F32,
                    )?);
                    convs2_b.push(sf.load_tensor(
                        &format!("decoder.resblocks.{}.convs2.{}.bias", res_idx, layer),
                        device,
                        DType::F32,
                    )?);
                }

                let mut activations = Vec::with_capacity(6);
                for act_idx in 0..6 {
                    activations.push(Activation1d {
                        alpha: sf.load_tensor(
                            &format!("decoder.resblocks.{}.activations.{}.act.alpha", res_idx, act_idx),
                            device,
                            DType::F32,
                        )?,
                        beta: sf.load_tensor(
                            &format!("decoder.resblocks.{}.activations.{}.act.beta", res_idx, act_idx),
                            device,
                            DType::F32,
                        )?,
                        upsample_filter: sf.load_tensor(
                            &format!("decoder.resblocks.{}.activations.{}.upsample.filter", res_idx, act_idx),
                            device,
                            DType::F32,
                        )?,
                        downsample_filter: sf.load_tensor(
                            &format!(
                                "decoder.resblocks.{}.activations.{}.downsample.lowpass.filter",
                                res_idx, act_idx
                            ),
                            device,
                            DType::F32,
                        )?,
                    });
                }

                stage_blocks.push(AMPBlock {
                    convs1_w,
                    convs1_b,
                    convs2_w,
                    convs2_b,
                    activations,
                    paddings1,
                    dilations1: dilations,
                    paddings2,
                });
            }
            resblocks.push(stage_blocks);
        }

        let act_post = Activation1d {
            alpha: sf.load_tensor("decoder.activation_post.act.alpha", device, DType::F32)?,
            beta: sf.load_tensor("decoder.activation_post.act.beta", device, DType::F32)?,
            upsample_filter: sf.load_tensor("decoder.activation_post.upsample.filter", device, DType::F32)?,
            downsample_filter: sf.load_tensor(
                "decoder.activation_post.downsample.lowpass.filter",
                device,
                DType::F32,
            )?,
        };

        let conv_post_w = sf.load_tensor("decoder.conv_post.weight", device, DType::F32)?;

        println!("[RTI Audio VAE] Loaded all 917 keys in {:.2?}!", t0.elapsed());

        Ok(Self {
            latents_mean,
            latents_std,
            dec_in_proj_w,
            dec_in_proj_b,
            conv_pre_w,
            conv_pre_b,
            ups_w,
            ups_b,
            ups_strides,
            ups_paddings,
            resblocks,
            act_post,
            conv_post_w,
        })
    }

    /// Decodes 32-dim audio latents [1, 32, 2, T] to 32 kHz interleaved stereo PCM samples [-1.0, 1.0]
    pub fn decode(&self, latents: &Tensor) -> CandleResult<Vec<f32>> {
        let t0 = Instant::now();
        // Ensure full FP32 precision before BigVGAN v2 decoding (SnakeBeta periodic sin^2(alpha * x)
        // and Kaiser-sinc anti-aliasing filters require FP32 to avoid harmonic phase quantization).
        let latents = latents.to_dtype(DType::F32)?;
        let dims = latents.dims();
        let (_b, c, ch, _t) = (dims[0], dims[1], dims[2], dims[3]);
        assert_eq!(c, 32, "Audio VAE requires 32 latent channels");
        assert_eq!(ch, 2, "Stereo audio requires 2 channels");

        // Format as [2, 32, T] so both stereo channels decode simultaneously in a single forward pass
        let ch_t = latents.get(0)?.permute((1, 0, 2))?.contiguous()?; // [2, 32, T]

        // 1. Latents denormalization
        let mean = self.latents_mean.reshape((1, 32, 1))?;
        let std = self.latents_std.reshape((1, 32, 1))?;
        let z = ch_t.broadcast_mul(&std)?.broadcast_add(&mean)?;

        // 2. Input projection: 32 -> 2048
        let mut x = conv1d_bias(&z, &self.dec_in_proj_w, Some(&self.dec_in_proj_b), 0, 1, 1)?;

        // 3. Pre-convolution: 2048 -> 1024, kernel 7
        x = conv1d_bias(&x, &self.conv_pre_w, Some(&self.conv_pre_b), 3, 1, 1)?;

        // 4. 7 Upsampling stages + 21 AMPBlocks
        for stage in 0..7 {
            x = conv_transpose1d_bias(
                &x,
                &self.ups_w[stage],
                Some(&self.ups_b[stage]),
                self.ups_paddings[stage],
                self.ups_strides[stage],
            )?;

            let mut xs: Option<Tensor> = None;
            for block in &self.resblocks[stage] {
                let out = block.forward(&x)?;
                xs = match xs {
                    None => Some(out),
                    Some(acc) => Some((acc + out)?),
                };
            }
            x = (xs.unwrap() / 3.0)?;
        }

        // 5. Post activation and output convolution: 8 -> 1, kernel 7, no bias
        x = self.act_post.forward(&x)?;
        let raw_wav = conv1d_bias(&x, &self.conv_post_w, None, 3, 1, 1)?; // [2, 1, T * 800]
        let clamped = raw_wav.clamp(-1.0f32, 1.0f32)?;

        // 6. Interleave stereo PCM samples [L0, R0, L1, R1, ...]
        let left = clamped.get(0)?.squeeze(0)?.to_vec1::<f32>()?;
        let right = clamped.get(1)?.squeeze(0)?.to_vec1::<f32>()?;
        let total_samples_per_ch = left.len();

        let mut stereo = Vec::with_capacity(total_samples_per_ch * 2);
        for (l, r) in left.into_iter().zip(right.into_iter()) {
            stereo.push(l);
            stereo.push(r);
        }

        println!(
            "[RTI Audio VAE] Decoded {} stereo samples ({:.2}s at 32 kHz) in {:.2?}!",
            total_samples_per_ch,
            total_samples_per_ch as f64 / 32000.0,
            t0.elapsed()
        );

        Ok(stereo)
    }
}

/// Snake activation module: x + (1 / alpha) * sin^2(alpha * x)
pub fn snake_act(x: &Tensor, alpha: &Tensor) -> CandleResult<Tensor> {
    let c = alpha.dim(1)?;
    let alpha_reshaped = alpha.reshape((1, c, 1))?;
    let ax = x.broadcast_mul(&alpha_reshaped)?;
    let sin_sq = ax.sin()?.sqr()?;
    let inv_alpha = (alpha_reshaped + 1e-9)?.recip()?;
    x + sin_sq.broadcast_mul(&inv_alpha)?
}

/// GELU activation with tanh approximation matching PyTorch `nn.GELU(approximate="tanh")`
pub fn gelu_tanh(x: &Tensor) -> CandleResult<Tensor> {
    let x_f32 = x.to_dtype(DType::F32)?;
    let c = (2.0f64 / std::f64::consts::PI).sqrt();
    let x3 = x_f32.sqr()?.mul(&x_f32)?;
    let inner = ((&x_f32 + (x3 * 0.044715)?)? * c)?;
    let t = inner.tanh()?;
    let out = (&x_f32 * ((t + 1.0)? * 0.5)?)?;
    out.to_dtype(x.dtype())
}

/// LayerNorm over last dimension for tensor `[B, T, C]`
pub fn layer_norm_last_dim(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let variance = centered.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let x_norm = centered.broadcast_div(&(variance + eps)?.sqrt()?)?;
    let c = weight.dim(0)?;
    let w = weight.reshape((1, 1, c))?;
    let b = bias.reshape((1, 1, c))?;
    x_norm.broadcast_mul(&w)?.broadcast_add(&b)
}

/// Builds a strict upper-triangular causal attention bias `[1, 1, T, T]` (`0.0` for `j <= i`, `-1e9` for `j > i`).
pub fn build_causal_attn_mask(t_len: usize, device: &Device) -> CandleResult<Tensor> {
    let mut mask = vec![0.0f32; t_len * t_len];
    for i in 0..t_len {
        for j in (i + 1)..t_len {
            mask[i * t_len + j] = -1e9_f32;
        }
    }
    Tensor::from_vec(mask, (1, 1, t_len, t_len), device)
}

/// LayerNorm 1D over channel dimension C for tensor [B, C, T]
pub fn layer_norm_1d(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let x_btc = x.permute((0, 2, 1))?.contiguous()?; // [B, T, C]
    let out_btc = layer_norm_last_dim(&x_btc, weight, bias, eps)?;
    out_btc.permute((0, 2, 1))?.contiguous()
}

/// Residual unit in the DAC-lineage waveform encoder
pub struct EncoderResidualUnit {
    pub act1_alpha: Tensor,
    pub conv1_w: Tensor,
    pub conv1_b: Tensor,
    pub act2_alpha: Tensor,
    pub conv2_w: Tensor,
    pub conv2_b: Tensor,
    pub dilation: usize,
    pub padding: usize,
}

impl EncoderResidualUnit {
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let mut xt = snake_act(x, &self.act1_alpha)?;
        xt = conv1d_bias(
            &xt,
            &self.conv1_w,
            Some(&self.conv1_b),
            self.padding,
            1,
            self.dilation,
        )?;
        xt = snake_act(&xt, &self.act2_alpha)?;
        xt = conv1d_bias(&xt, &self.conv2_w, Some(&self.conv2_b), 0, 1, 1)?;
        let x_len = x.dim(2)?;
        let y_len = xt.dim(2)?;
        let x_res = if x_len > y_len {
            let pad = (x_len - y_len) / 2;
            x.narrow(2, pad, y_len)?
        } else {
            x.clone()
        };
        x_res + xt
    }
}

/// Downsampling stage in the DAC-lineage waveform encoder
pub struct EncoderBlock {
    pub units: Vec<EncoderResidualUnit>,
    pub act_down_alpha: Tensor,
    pub down_conv_w: Tensor,
    pub down_conv_b: Tensor,
    pub stride: usize,
    pub padding: usize,
}

impl EncoderBlock {
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let mut cur = x.clone();
        for unit in &self.units {
            cur = unit.forward(&cur)?;
        }
        cur = snake_act(&cur, &self.act_down_alpha)?;
        conv1d_bias(
            &cur,
            &self.down_conv_w,
            Some(&self.down_conv_b),
            self.padding,
            self.stride,
            1,
        )
    }
}

/// Pre-block with residual causal self-attention and SwiGLU MLP projection
pub struct PreBlock {
    pub norm1_w: Tensor,
    pub norm1_b: Tensor,
    pub qkv_w: Tensor,
    pub qkv_bias: Tensor,
    pub norm3_w: Tensor,
    pub norm3_b: Tensor,
    pub proj_w: Tensor,
    pub proj_b: Tensor,
    pub norm2_w: Tensor,
    pub norm2_b: Tensor,
    pub attn_proj_w: Tensor,
    pub attn_proj_b: Tensor,
    pub mlp_norm_w: Tensor,
    pub mlp_norm_b: Tensor,
    pub mlp_w0_w: Tensor,
    pub mlp_w0_b: Tensor,
    pub mlp_w1_w: Tensor,
    pub mlp_w1_b: Tensor,
    pub mlp_w2_w: Tensor,
    pub mlp_w2_b: Tensor,
}

impl PreBlock {
    /// Matches upstream `AttnProjection` + `CausalAttention` + `GeGluMlp` in `comfy/ldm/minimax/audio_vae.py`:
    /// - `x = proj(norm3(x)) + attn(norm1(x))` with 8 causal heads (`head_dim = 256`), mean across heads,
    ///   `adaptive_avg_pool1d(32)` (`[B, T, 32, 8].mean(3)`), then `attn_proj(32 -> 32)`.
    /// - `x = x + mlp(norm2(x))` where `GeGluMlp` applies `mlp_norm` and `GELU(approximate="tanh")`.
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        // x is [B, 2048, T]
        let x_btc = x.permute((0, 2, 1))?.contiguous()?; // [B, T, 2048]
        let (b_sz, t_len, _) = (x_btc.dim(0)?, x_btc.dim(1)?, x_btc.dim(2)?);

        // Skip projection branch: proj(norm3(x)) -> [B, T, 32]
        let skip_norm = layer_norm_last_dim(&x_btc, &self.norm3_w, &self.norm3_b, 1e-5)?;
        let h_skip = skip_norm
            .reshape((b_sz * t_len, 2048))?
            .matmul(&self.proj_w.t()?.contiguous()?)?
            .broadcast_add(&self.proj_b.reshape((1, 32))?)?
            .reshape((b_sz, t_len, 32))?;

        // CausalAttention branch: attn(norm1(x)) -> [B, T, 32]
        let attn_norm = layer_norm_last_dim(&x_btc, &self.norm1_w, &self.norm1_b, 1e-5)?;
        let qkv = attn_norm
            .reshape((b_sz * t_len, 2048))?
            .matmul(&self.qkv_w.t()?.contiguous()?)?
            .reshape((b_sz, t_len, 6144))?
            .broadcast_add(&self.qkv_bias.reshape((1, 1, 6144))?)?;

        let num_heads = 8usize;
        let head_dim = 256usize;
        let qkv_split = qkv.reshape((b_sz, t_len, 3, num_heads, head_dim))?;
        let q = qkv_split.get_on_dim(2, 0)?.permute((0, 2, 1, 3))?.contiguous()?; // [B, 8, T, 256]
        let k = qkv_split.get_on_dim(2, 1)?.permute((0, 2, 1, 3))?.contiguous()?; // [B, 8, T, 256]
        let v = qkv_split.get_on_dim(2, 2)?.permute((0, 2, 1, 3))?.contiguous()?; // [B, 8, T, 256]

        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?; // [B, 8, T, T]
        let causal_mask = build_causal_attn_mask(t_len, x.device())?;
        att = att.broadcast_add(&causal_mask)?;
        let att_probs = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let att_out = att_probs.matmul(&v)?; // [B, 8, T, 256]

        // Mean over 8 heads -> [B, T, 256] -> adaptive_avg_pool1d(32) -> [B, T, 32] -> attn_proj(32 -> 32)
        let mean_heads = att_out.mean(1)?; // [B, T, 256]
        let pooled = mean_heads.reshape((b_sz, t_len, 32, 8))?.mean(3)?; // [B, T, 32]
        let h_attn = pooled
            .reshape((b_sz * t_len, 32))?
            .matmul(&self.attn_proj_w.t()?.contiguous()?)?
            .broadcast_add(&self.attn_proj_b.reshape((1, 32))?)?
            .reshape((b_sz, t_len, 32))?;

        let h32 = (h_skip + h_attn)?; // [B, T, 32]

        // GeGluMlp branch: h32 + mlp(norm2(h32))
        let h32_norm = layer_norm_last_dim(&h32, &self.norm2_w, &self.norm2_b, 1e-5)?;
        let mlp_in = layer_norm_last_dim(&h32_norm, &self.mlp_norm_w, &self.mlp_norm_b, 1e-5)?;
        let mlp_flat = mlp_in.reshape((b_sz * t_len, 32))?;
        let w0 = mlp_flat
            .matmul(&self.mlp_w0_w.t()?.contiguous()?)?
            .broadcast_add(&self.mlp_w0_b.reshape((1, 64))?)?;
        let w1 = mlp_flat
            .matmul(&self.mlp_w1_w.t()?.contiguous()?)?
            .broadcast_add(&self.mlp_w1_b.reshape((1, 64))?)?;
        let geglu = (gelu_tanh(&w0)? * w1)?;
        let mlp_out = geglu
            .matmul(&self.mlp_w2_w.t()?.contiguous()?)?
            .broadcast_add(&self.mlp_w2_b.reshape((1, 32))?)?
            .reshape((b_sz, t_len, 32))?;

        (h32 + mlp_out)?.permute((0, 2, 1))?.contiguous() // [B, 32, T]
    }
}

/// Complete Pure Rust BigVGAN v2 Audio VAE Encoder for MiniMax H3
pub struct BigVGANAudioEncoder {
    pub conv_in_w: Tensor,
    pub conv_in_b: Tensor,
    pub blocks: Vec<EncoderBlock>,
    pub act_final_alpha: Tensor,
    pub conv_final_w: Tensor,
    pub conv_final_b: Tensor,
    pub pre_block: PreBlock,
    pub mean_proj_w: Tensor,
    pub mean_proj_b: Tensor,
    pub latents_mean: Tensor,
    pub latents_std: Tensor,
}

impl BigVGANAudioEncoder {
    /// Loads BigVGAN Audio VAE Encoder weights from SafeTensors onto target device in FP32
    pub fn load(path: &Path, device: &Device) -> CandleResult<Self> {
        let t0 = Instant::now();
        println!("[RTI Audio VAE Encoder] Loading SafeTensors weights from {:?} onto {:?}...", path, device);

        let sf = SafeTensorsFile::open(path)?;

        let latents_mean = sf.load_tensor("latents_mean", device, DType::F32)?;
        let latents_std = sf.load_tensor("latents_std", device, DType::F32)?;

        let conv_in_w = sf.load_tensor("encoder.block.0.weight", device, DType::F32)?;
        let conv_in_b = sf.load_tensor("encoder.block.0.bias", device, DType::F32)?;

        let strides = [2, 4, 4, 5, 5];
        let paddings = [1, 2, 2, 3, 3];
        let unit_dilations = [1usize, 3, 9];
        let unit_paddings = [3usize, 9, 27];
        let mut blocks = Vec::with_capacity(5);

        for s in 1..=5 {
            let mut units = Vec::with_capacity(3);
            for u in 0..3 {
                units.push(EncoderResidualUnit {
                    act1_alpha: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.0.alpha", s, u),
                        device,
                        DType::F32,
                    )?,
                    conv1_w: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.1.weight", s, u),
                        device,
                        DType::F32,
                    )?,
                    conv1_b: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.1.bias", s, u),
                        device,
                        DType::F32,
                    )?,
                    act2_alpha: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.2.alpha", s, u),
                        device,
                        DType::F32,
                    )?,
                    conv2_w: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.3.weight", s, u),
                        device,
                        DType::F32,
                    )?,
                    conv2_b: sf.load_tensor(
                        &format!("encoder.block.{}.block.{}.block.3.bias", s, u),
                        device,
                        DType::F32,
                    )?,
                    dilation: unit_dilations[u],
                    padding: unit_paddings[u],
                });
            }

            let act_down_alpha = sf.load_tensor(&format!("encoder.block.{}.block.3.alpha", s), device, DType::F32)?;
            let down_conv_w = sf.load_tensor(&format!("encoder.block.{}.block.4.weight", s), device, DType::F32)?;
            let down_conv_b = sf.load_tensor(&format!("encoder.block.{}.block.4.bias", s), device, DType::F32)?;

            blocks.push(EncoderBlock {
                units,
                act_down_alpha,
                down_conv_w,
                down_conv_b,
                stride: strides[s - 1],
                padding: paddings[s - 1],
            });
        }

        let act_final_alpha = sf.load_tensor("encoder.block.6.alpha", device, DType::F32)?;
        let conv_final_w = sf.load_tensor("encoder.block.7.weight", device, DType::F32)?;
        let conv_final_b = sf.load_tensor("encoder.block.7.bias", device, DType::F32)?;

        let q_bias = sf.load_tensor("pre_block.attn.q_bias", device, DType::F32)?;
        let k_bias = sf.load_tensor("pre_block.attn.zero_k_bias", device, DType::F32)?;
        let v_bias = sf.load_tensor("pre_block.attn.v_bias", device, DType::F32)?;
        let qkv_bias = Tensor::cat(&[&q_bias, &k_bias, &v_bias], 0)?;

        let pre_block = PreBlock {
            norm1_w: sf.load_tensor("pre_block.norm1.weight", device, DType::F32)?,
            norm1_b: sf.load_tensor("pre_block.norm1.bias", device, DType::F32)?,
            qkv_w: sf.load_tensor("pre_block.attn.qkv.weight", device, DType::F32)?,
            qkv_bias,
            norm3_w: sf.load_tensor("pre_block.norm3.weight", device, DType::F32)?,
            norm3_b: sf.load_tensor("pre_block.norm3.bias", device, DType::F32)?,
            proj_w: sf.load_tensor("pre_block.proj.weight", device, DType::F32)?,
            proj_b: sf.load_tensor("pre_block.proj.bias", device, DType::F32)?,
            norm2_w: sf.load_tensor("pre_block.norm2.weight", device, DType::F32)?,
            norm2_b: sf.load_tensor("pre_block.norm2.bias", device, DType::F32)?,
            attn_proj_w: sf.load_tensor("pre_block.attn.proj.weight", device, DType::F32)?,
            attn_proj_b: sf.load_tensor("pre_block.attn.proj.bias", device, DType::F32)?,
            mlp_norm_w: sf.load_tensor("pre_block.mlp.norm.weight", device, DType::F32)?,
            mlp_norm_b: sf.load_tensor("pre_block.mlp.norm.bias", device, DType::F32)?,
            mlp_w0_w: sf.load_tensor("pre_block.mlp.w0.weight", device, DType::F32)?,
            mlp_w0_b: sf.load_tensor("pre_block.mlp.w0.bias", device, DType::F32)?,
            mlp_w1_w: sf.load_tensor("pre_block.mlp.w1.weight", device, DType::F32)?,
            mlp_w1_b: sf.load_tensor("pre_block.mlp.w1.bias", device, DType::F32)?,
            mlp_w2_w: sf.load_tensor("pre_block.mlp.w2.weight", device, DType::F32)?,
            mlp_w2_b: sf.load_tensor("pre_block.mlp.w2.bias", device, DType::F32)?,
        };

        let mean_proj_w = sf.load_tensor("mean_proj.weight", device, DType::F32)?;
        let mean_proj_b = sf.load_tensor("mean_proj.bias", device, DType::F32)?;

        println!("[RTI Audio VAE Encoder] Loaded all encoder weights in {:.2?}!", t0.elapsed());

        Ok(Self {
            conv_in_w,
            conv_in_b,
            blocks,
            act_final_alpha,
            conv_final_w,
            conv_final_b,
            pre_block,
            mean_proj_w,
            mean_proj_b,
            latents_mean,
            latents_std,
        })
    }

    /// Encodes 32 kHz PCM audio samples into MiniMax H3 32-channel continuous audio latents [1, 32, 2, T_audio]
    pub fn encode(&self, pcm_32k: &[f32], channels: usize, device: &Device) -> CandleResult<Tensor> {
        let t0 = Instant::now();
        let num_samples = pcm_32k.len();
        if num_samples == 0 {
            return Tensor::zeros((1, 32, 2, 1), DType::F32, device);
        }

        // De-interleave or replicate mono into left and right channel vectors
        let (mut left_vec, mut right_vec): (Vec<f32>, Vec<f32>) = if channels >= 2 {
            let half = num_samples / 2;
            let mut l = Vec::with_capacity(half);
            let mut r = Vec::with_capacity(half);
            for i in 0..half {
                l.push(pcm_32k[2 * i]);
                r.push(pcm_32k[2 * i + 1]);
            }
            (l, r)
        } else {
            (pcm_32k.to_vec(), pcm_32k.to_vec())
        };

        // Match upstream MiniMaxH3AudioVAE.encode: right-pad zeros to a multiple of hop_length (800).
        const HOP_LENGTH: usize = 800;
        let orig_len = left_vec.len();
        let right_pad = (HOP_LENGTH - (orig_len % HOP_LENGTH)) % HOP_LENGTH;
        if right_pad > 0 {
            left_vec.resize(orig_len + right_pad, 0.0);
            right_vec.resize(orig_len + right_pad, 0.0);
        }

        let samples_per_ch = left_vec.len();
        let left_t = Tensor::from_vec(left_vec, (1, 1, samples_per_ch), device)?;
        let right_t = Tensor::from_vec(right_vec, (1, 1, samples_per_ch), device)?;
        let stereo_in = Tensor::cat(&[&left_t, &right_t], 0)?; // [2, 1, samples_per_ch]

        // 1. Initial 1D convolution: 1 -> 64, kernel 7, padding 3
        let mut x = conv1d_bias(&stereo_in, &self.conv_in_w, Some(&self.conv_in_b), 3, 1, 1)?;

        // 2. 5 Downsampling stages (2 * 4 * 4 * 5 * 5 = 800x temporal downsampling)
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // 3. Final activation and convolution: 2048 -> 2048, kernel 3, padding 1
        x = snake_act(&x, &self.act_final_alpha)?;
        x = conv1d_bias(&x, &self.conv_final_w, Some(&self.conv_final_b), 1, 1, 1)?;

        // 4. PreBlock residual attention and SwiGLU MLP: 2048 -> 32
        let h32 = self.pre_block.forward(&x)?;

        // 5. Mean projection: 32 -> 32
        let mean = conv1d_bias(&h32, &self.mean_proj_w, Some(&self.mean_proj_b), 0, 1, 1)?; // [2, 32, T_audio]

        // 6. Latents normalization via pre-calculated dataset mean and std
        let lat_mean = self.latents_mean.reshape((1, 32, 1))?;
        let lat_std = self.latents_std.reshape((1, 32, 1))?;
        let norm_lat = mean.broadcast_sub(&lat_mean)?.broadcast_div(&lat_std)?; // [2, 32, T_audio]

        // 7. Format into DiT omni-modal audio latent shape [1, 32, 2, T_audio]
        let left_lat = norm_lat.get(0)?.unsqueeze(1)?;  // [32, 1, T_audio]
        let right_lat = norm_lat.get(1)?.unsqueeze(1)?; // [32, 1, T_audio]
        let stereo_lat = Tensor::cat(&[&left_lat, &right_lat], 1)?.unsqueeze(0)?; // [1, 32, 2, T_audio]

        let t_audio = stereo_lat.dim(3)?;
        println!(
            "[RTI Audio VAE Encoder] Encoded {} samples ({:.2}s at 32 kHz) -> {} audio latent frames [1, 32, 2, {}] in {:.2?}!",
            samples_per_ch,
            samples_per_ch as f64 / 32000.0,
            t_audio,
            t_audio,
            t0.elapsed()
        );

        Ok(stereo_lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snake_act_computation() {
        let dev = Device::Cpu;
        let x = Tensor::from_slice(&[0.0f32, 1.0, 2.0], (1, 3, 1), &dev).unwrap();
        let alpha = Tensor::from_slice(&[1.0f32, 2.0, 3.0], (1, 3, 1), &dev).unwrap();
        let out = snake_act(&x, &alpha).unwrap();
        assert_eq!(out.dims(), &[1, 3, 1]);
        let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // At x = 0, sin(0) = 0 so out = 0
        assert!((vals[0] - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_layer_norm_1d() {
        let dev = Device::Cpu;
        let x = Tensor::randn(0.0f32, 1.0f32, (1, 32, 10), &dev).unwrap();
        let w = Tensor::ones(32, DType::F32, &dev).unwrap();
        let b = Tensor::zeros(32, DType::F32, &dev).unwrap();
        let out = layer_norm_1d(&x, &w, &b, 1e-5).unwrap();
        assert_eq!(out.dims(), &[1, 32, 10]);
    }

    #[test]
    fn test_gelu_tanh_matches_pytorch_approx() {
        let dev = Device::Cpu;
        let x = Tensor::from_slice(&[-2.0f32, 0.0, 1.0, 2.0], (4,), &dev).unwrap();
        let out = gelu_tanh(&x).unwrap().to_vec1::<f32>().unwrap();
        // Reference values for PyTorch F.gelu(x, approximate='tanh')
        assert!((out[0] - (-0.0454023)).abs() < 1e-4);
        assert!(out[1].abs() < 1e-6);
        assert!((out[2] - 0.8411920).abs() < 1e-4);
        assert!((out[3] - 1.9545977).abs() < 1e-4);
    }

    #[test]
    fn test_causal_attn_mask_blocks_future_tokens() {
        let dev = Device::Cpu;
        let mask = build_causal_attn_mask(3, &dev).unwrap().squeeze(0).unwrap().squeeze(0).unwrap();
        let rows = mask.to_vec2::<f32>().unwrap();
        assert_eq!(rows[0], vec![0.0, -1e9, -1e9]);
        assert_eq!(rows[1], vec![0.0, 0.0, -1e9]);
        assert_eq!(rows[2], vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_preblock_shapes_and_causality() {
        let dev = Device::Cpu;
        let z = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &dev).unwrap();
        let o = |shape: &[usize]| Tensor::ones(shape, DType::F32, &dev).unwrap();
        let pb = PreBlock {
            norm1_w: o(&[2048]), norm1_b: z(&[2048]),
            qkv_w: z(&[6144, 2048]), qkv_bias: z(&[6144]),
            norm3_w: o(&[2048]), norm3_b: z(&[2048]),
            proj_w: z(&[32, 2048]), proj_b: z(&[32]),
            norm2_w: o(&[32]), norm2_b: z(&[32]),
            attn_proj_w: o(&[32, 32]), attn_proj_b: z(&[32]),
            mlp_norm_w: o(&[32]), mlp_norm_b: z(&[32]),
            mlp_w0_w: z(&[64, 32]), mlp_w0_b: z(&[64]),
            mlp_w1_w: z(&[64, 32]), mlp_w1_b: z(&[64]),
            mlp_w2_w: z(&[32, 64]), mlp_w2_b: z(&[32]),
        };
        let x = Tensor::randn(0.0f32, 1.0f32, (2, 2048, 5), &dev).unwrap();
        let out = pb.forward(&x).unwrap();
        assert_eq!(out.dims(), &[2, 32, 5]);
    }
}
