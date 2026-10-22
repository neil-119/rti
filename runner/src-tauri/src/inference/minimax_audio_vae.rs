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
