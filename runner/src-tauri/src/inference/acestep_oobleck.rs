//! Pure-Rust Candle implementation of `AutoencoderOobleck` (48 kHz Stereo 1D Waveform VAE)
//! for ACE-Step 1.5 (`ACE-Step/Ace-Step1.5/vae/diffusion_pytorch_model.safetensors`).
//!
//! Zero Python dependencies. Strictly loads weights from `.safetensors` files.
//! Computes `silence_latent` directly via the pure-Rust `OobleckEncoder` (eliminating
//! any dependency on upstream's legacy `silence_latent.pt` pickle file).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use candle_nn::VarBuilder;
use serde::{Deserialize, Serialize};

use crate::inference::minimax_audio_vae::{conv1d_bias, conv_transpose1d_bias};

/// Configuration for `AutoencoderOobleck` (parsed from `vae/config.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OobleckConfig {
    #[serde(default = "default_encoder_hidden_size")]
    pub encoder_hidden_size: usize,
    #[serde(default = "default_downsampling_ratios")]
    pub downsampling_ratios: Vec<usize>,
    #[serde(default = "default_channel_multiples")]
    pub channel_multiples: Vec<usize>,
    #[serde(default = "default_decoder_channels")]
    pub decoder_channels: usize,
    #[serde(default = "default_decoder_input_channels")]
    pub decoder_input_channels: usize,
    #[serde(default = "default_audio_channels")]
    pub audio_channels: usize,
    #[serde(default = "default_sampling_rate")]
    pub sampling_rate: u32,
}

fn default_encoder_hidden_size() -> usize {
    128
}
fn default_downsampling_ratios() -> Vec<usize> {
    vec![2, 4, 4, 6, 10]
}
fn default_channel_multiples() -> Vec<usize> {
    vec![1, 2, 4, 8, 16]
}
fn default_decoder_channels() -> usize {
    128
}
fn default_decoder_input_channels() -> usize {
    64
}
fn default_audio_channels() -> usize {
    2
}
fn default_sampling_rate() -> u32 {
    48_000
}

impl Default for OobleckConfig {
    fn default() -> Self {
        Self {
            encoder_hidden_size: default_encoder_hidden_size(),
            downsampling_ratios: default_downsampling_ratios(),
            channel_multiples: default_channel_multiples(),
            decoder_channels: default_decoder_channels(),
            decoder_input_channels: default_decoder_input_channels(),
            audio_channels: default_audio_channels(),
            sampling_rate: default_sampling_rate(),
        }
    }
}

impl OobleckConfig {
    /// Total waveform samples per latent frame (default: `2 * 4 * 4 * 6 * 10 = 1920`, i.e. 25 Hz at 48 kHz).
    pub fn hop_length(&self) -> usize {
        self.downsampling_ratios.iter().copied().product()
    }

    /// Latent frame rate in Hz (default: `48000 / 1920 = 25.0`).
    pub fn latent_hz(&self) -> f64 {
        self.sampling_rate as f64 / self.hop_length().max(1) as f64
    }

    /// Tiny configuration for fast CPU unit tests.
    #[cfg(test)]
    pub fn test_config() -> Self {
        Self {
            encoder_hidden_size: 8,
            downsampling_ratios: vec![2, 4],
            channel_multiples: vec![1, 2],
            decoder_channels: 8,
            decoder_input_channels: 4,
            audio_channels: 2,
            sampling_rate: 48_000,
        }
    }
}

/// Fuses PyTorch `torch.nn.utils.weight_norm` parameters `(weight_g, weight_v)` along `dim=0`:
/// `W = weight_g * weight_v / (||weight_v||_2(dim=(1,2)) + 1e-12)`.
///
/// Works identically for both `Conv1d` (`[out_c, in_c, k]`, `weight_g: [out_c, 1, 1]`)
/// and `ConvTranspose1d` (`[in_c, out_c, k]`, `weight_g: [in_c, 1, 1]`).
pub fn fuse_weight_norm(weight_g: &Tensor, weight_v: &Tensor) -> CandleResult<Tensor> {
    let target_dtype = weight_v.dtype();
    let g_f32 = weight_g.to_dtype(DType::F32)?;
    let v_f32 = weight_v.to_dtype(DType::F32)?;
    let norm_v = v_f32.sqr()?.sum_keepdim(2)?.sum_keepdim(1)?.sqrt()?;
    let denom = (norm_v + 1e-12f64)?;
    let fused = g_f32.broadcast_mul(&v_f32.broadcast_div(&denom)?)?;
    if target_dtype != DType::F32 {
        fused.to_dtype(target_dtype)
    } else {
        Ok(fused)
    }
}

/// Loads a weight-normed 1D convolution weight (and optional bias) from `VarBuilder`,
/// falling back to a plain `weight` tensor if `weight_g`/`weight_v` are absent.
fn load_wn_conv1d(
    shape: (usize, usize, usize),
    with_bias: bool,
    vb: VarBuilder,
) -> CandleResult<(Tensor, Option<Tensor>)> {
    let weight = if vb.contains_tensor("weight_g") && vb.contains_tensor("weight_v") {
        let wg = vb.get((shape.0, 1, 1), "weight_g")?;
        let wv = vb.get(shape, "weight_v")?;
        fuse_weight_norm(&wg, &wv)?
    } else {
        vb.get(shape, "weight")?
    };
    let bias = if with_bias {
        Some(vb.get(shape.0, "bias")?)
    } else {
        None
    };
    Ok((weight, bias))
}

/// Loads a weight-normed `ConvTranspose1d` weight (`[in_c, out_c, k]`) and optional bias (`[out_c]`).
fn load_wn_conv_transpose1d(
    in_c: usize,
    out_c: usize,
    k: usize,
    with_bias: bool,
    vb: VarBuilder,
) -> CandleResult<(Tensor, Option<Tensor>)> {
    let weight = if vb.contains_tensor("weight_g") && vb.contains_tensor("weight_v") {
        let wg = vb.get((in_c, 1, 1), "weight_g")?;
        let wv = vb.get((in_c, out_c, k), "weight_v")?;
        fuse_weight_norm(&wg, &wv)?
    } else {
        vb.get((in_c, out_c, k), "weight")?
    };
    let bias = if with_bias {
        Some(vb.get(out_c, "bias")?)
    } else {
        None
    };
    Ok((weight, bias))
}

/// Log-scale 1D Snake activation (`y = x + (1 / (exp(beta) + 1e-9)) * sin(exp(alpha) * x)^2`).
/// Precomputes `exp(alpha)` and `(exp(beta) + 1e-9).recip()` at load time for fast inference.
pub struct Snake1d {
    pub alpha_exp: Tensor,
    pub inv_beta_exp: Tensor,
}

impl Snake1d {
    pub fn load(channels: usize, vb: VarBuilder) -> CandleResult<Self> {
        let alpha_raw = vb.get((1, channels, 1), "alpha")?.to_dtype(DType::F32)?;
        let beta_raw = vb.get((1, channels, 1), "beta")?.to_dtype(DType::F32)?;
        let alpha_exp = alpha_raw.exp()?;
        let inv_beta_exp = (beta_raw.exp()? + 1e-9f64)?.recip()?;
        Ok(Self {
            alpha_exp,
            inv_beta_exp,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let in_dtype = x.dtype();
        let x_f32 = if in_dtype != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let sin_sq = x_f32.broadcast_mul(&self.alpha_exp)?.sin()?.sqr()?;
        let out = (x_f32 + sin_sq.broadcast_mul(&self.inv_beta_exp)?)?;
        if in_dtype != DType::F32 {
            out.to_dtype(in_dtype)
        } else {
            Ok(out)
        }
    }
}

/// Oobleck residual unit (`Snake1d -> Conv1d(k=7, dilation=d) -> Snake1d -> Conv1d(k=1)`).
pub struct OobleckResidualUnit {
    pub snake1: Snake1d,
    pub conv1_w: Tensor,
    pub conv1_b: Option<Tensor>,
    pub snake2: Snake1d,
    pub conv2_w: Tensor,
    pub conv2_b: Option<Tensor>,
    pub dilation: usize,
    pub pad: usize,
}

impl OobleckResidualUnit {
    pub fn load(dim: usize, dilation: usize, vb: VarBuilder) -> CandleResult<Self> {
        let pad = ((7 - 1) * dilation) / 2;
        let snake1 = Snake1d::load(dim, vb.pp("snake1"))?;
        let (conv1_w, conv1_b) = load_wn_conv1d((dim, dim, 7), true, vb.pp("conv1"))?;
        let snake2 = Snake1d::load(dim, vb.pp("snake2"))?;
        let (conv2_w, conv2_b) = load_wn_conv1d((dim, dim, 1), true, vb.pp("conv2"))?;
        Ok(Self {
            snake1,
            conv1_w,
            conv1_b,
            snake2,
            conv2_w,
            conv2_b,
            dilation,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.snake1.forward(x)?;
        let h = conv1d_bias(&h, &self.conv1_w, self.conv1_b.as_ref(), self.pad, 1, self.dilation)?;
        let h = self.snake2.forward(&h)?;
        let h = conv1d_bias(&h, &self.conv2_w, self.conv2_b.as_ref(), 0, 1, 1)?;
        let x_len = x.dim(2)?;
        let h_len = h.dim(2)?;
        if x_len > h_len {
            let crop = (x_len - h_len) / 2;
            let x_cropped = x.narrow(2, crop, h_len)?;
            x_cropped + h
        } else {
            x + h
        }
    }
}

/// Downsampling encoder block (`res_unit1(d=1) -> res_unit2(d=3) -> res_unit3(d=9) -> snake1 -> conv1`).
pub struct OobleckEncoderBlock {
    pub res_unit1: OobleckResidualUnit,
    pub res_unit2: OobleckResidualUnit,
    pub res_unit3: OobleckResidualUnit,
    pub snake1: Snake1d,
    pub conv1_w: Tensor,
    pub conv1_b: Option<Tensor>,
    pub stride: usize,
    pub pad: usize,
}

impl OobleckEncoderBlock {
    pub fn load(in_dim: usize, out_dim: usize, stride: usize, vb: VarBuilder) -> CandleResult<Self> {
        let res_unit1 = OobleckResidualUnit::load(in_dim, 1, vb.pp("res_unit1"))?;
        let res_unit2 = OobleckResidualUnit::load(in_dim, 3, vb.pp("res_unit2"))?;
        let res_unit3 = OobleckResidualUnit::load(in_dim, 9, vb.pp("res_unit3"))?;
        let snake1 = Snake1d::load(in_dim, vb.pp("snake1"))?;
        let pad = stride.div_ceil(2);
        let (conv1_w, conv1_b) = load_wn_conv1d((out_dim, in_dim, 2 * stride), true, vb.pp("conv1"))?;
        Ok(Self {
            res_unit1,
            res_unit2,
            res_unit3,
            snake1,
            conv1_w,
            conv1_b,
            stride,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.res_unit1.forward(x)?;
        let h = self.res_unit2.forward(&h)?;
        let h = self.res_unit3.forward(&h)?;
        let h = self.snake1.forward(&h)?;
        conv1d_bias(&h, &self.conv1_w, self.conv1_b.as_ref(), self.pad, self.stride, 1)
    }
}

/// Upsampling decoder block (`snake1 -> conv_t1 -> res_unit1(d=1) -> res_unit2(d=3) -> res_unit3(d=9)`).
pub struct OobleckDecoderBlock {
    pub snake1: Snake1d,
    pub conv_t1_w: Tensor,
    pub conv_t1_b: Option<Tensor>,
    pub res_unit1: OobleckResidualUnit,
    pub res_unit2: OobleckResidualUnit,
    pub res_unit3: OobleckResidualUnit,
    pub stride: usize,
    pub pad: usize,
}

impl OobleckDecoderBlock {
    pub fn load(in_dim: usize, out_dim: usize, stride: usize, vb: VarBuilder) -> CandleResult<Self> {
        let snake1 = Snake1d::load(in_dim, vb.pp("snake1"))?;
        let pad = stride.div_ceil(2);
        let (conv_t1_w, conv_t1_b) =
            load_wn_conv_transpose1d(in_dim, out_dim, 2 * stride, true, vb.pp("conv_t1"))?;
        let res_unit1 = OobleckResidualUnit::load(out_dim, 1, vb.pp("res_unit1"))?;
        let res_unit2 = OobleckResidualUnit::load(out_dim, 3, vb.pp("res_unit2"))?;
        let res_unit3 = OobleckResidualUnit::load(out_dim, 9, vb.pp("res_unit3"))?;
        Ok(Self {
            snake1,
            conv_t1_w,
            conv_t1_b,
            res_unit1,
            res_unit2,
            res_unit3,
            stride,
            pad,
        })
    }

    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = self.snake1.forward(x)?;
        let h = conv_transpose1d_bias(&h, &self.conv_t1_w, self.conv_t1_b.as_ref(), self.pad, self.stride)?;
        let h = self.res_unit1.forward(&h)?;
        let h = self.res_unit2.forward(&h)?;
        self.res_unit3.forward(&h)
    }
}

/// Full `OobleckEncoder` mapping `[B, 2, S]` stereo waveform -> `[B, 128, T]` Gaussian params (`mean || scale`).
pub struct OobleckEncoder {
    pub conv1_w: Tensor,
    pub conv1_b: Option<Tensor>,
    pub blocks: Vec<OobleckEncoderBlock>,
    pub snake1: Snake1d,
    pub conv2_w: Tensor,
    pub conv2_b: Option<Tensor>,
    pub hop_length: usize,
    pub sampling_rate: u32,
}

impl OobleckEncoder {
    pub fn load(cfg: &OobleckConfig, vb: VarBuilder) -> CandleResult<Self> {
        let mut mults = Vec::with_capacity(cfg.channel_multiples.len() + 1);
        mults.push(1usize);
        mults.extend_from_slice(&cfg.channel_multiples);

        let (conv1_w, conv1_b) = load_wn_conv1d(
            (cfg.encoder_hidden_size, cfg.audio_channels, 7),
            true,
            vb.pp("conv1"),
        )?;

        let mut blocks = Vec::with_capacity(cfg.downsampling_ratios.len());
        let block_vb = vb.pp("block");
        for (idx, &stride) in cfg.downsampling_ratios.iter().enumerate() {
            let in_dim = cfg.encoder_hidden_size * mults[idx];
            let out_dim = cfg.encoder_hidden_size * mults[idx + 1];
            blocks.push(OobleckEncoderBlock::load(in_dim, out_dim, stride, block_vb.pp(idx))?);
        }

        let d_model = cfg.encoder_hidden_size * *mults.last().unwrap_or(&1);
        let snake1 = Snake1d::load(d_model, vb.pp("snake1"))?;
        let (conv2_w, conv2_b) =
            load_wn_conv1d((cfg.encoder_hidden_size, d_model, 3), true, vb.pp("conv2"))?;

        Ok(Self {
            conv1_w,
            conv1_b,
            blocks,
            snake1,
            conv2_w,
            conv2_b,
            hop_length: cfg.hop_length(),
            sampling_rate: cfg.sampling_rate,
        })
    }

    /// Raw encoder forward: `[B, audio_channels, S]` -> `[B, encoder_hidden_size, T]`.
    pub fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let mut h = conv1d_bias(x, &self.conv1_w, self.conv1_b.as_ref(), 3, 1, 1)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = self.snake1.forward(&h)?;
        conv1d_bias(&h, &self.conv2_w, self.conv2_b.as_ref(), 1, 1, 1)
    }

    /// Encodes `[B, 2, S]` waveform to deterministic posterior mode (`mean`, `[B, C/2, T]`),
    /// using overlap-discard tiling when `S > chunk_samples`.
    pub fn tiled_encode_mode(
        &self,
        wav: &Tensor,
        chunk_samples: usize,
        overlap_samples: usize,
    ) -> CandleResult<Tensor> {
        let total_samples = wav.dim(2)?;
        let encode_params = if total_samples <= chunk_samples {
            self.forward(wav)?
        } else {
            let stride = chunk_samples
                .checked_sub(2 * overlap_samples)
                .filter(|&s| s > 0)
                .ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "Oobleck tiled_encode: chunk_samples ({}) must exceed 2 * overlap ({})",
                        chunk_samples, overlap_samples
                    ))
                })?;
            let num_steps = total_samples.div_ceil(stride);
            let mut tiles = Vec::with_capacity(num_steps);
            let mut hop_est: Option<f64> = None;

            for i in 0..num_steps {
                let core_start = i * stride;
                let core_end = (core_start + stride).min(total_samples);
                let win_start = core_start.saturating_sub(overlap_samples);
                let win_end = (core_end + overlap_samples).min(total_samples);

                let chunk = wav.narrow(2, win_start, win_end - win_start)?.contiguous()?;
                let tile = self.forward(&chunk)?;
                let tile_t = tile.dim(2)?;

                let hop = *hop_est.get_or_insert_with(|| (win_end - win_start) as f64 / tile_t.max(1) as f64);
                let trim_l = (((core_start - win_start) as f64) / hop).round() as usize;
                let trim_r = (((win_end - core_end) as f64) / hop).round() as usize;
                let keep_end = tile_t.saturating_sub(trim_r);
                let keep_len = keep_end.saturating_sub(trim_l);
                if keep_len > 0 {
                    tiles.push(tile.narrow(2, trim_l, keep_len)?.contiguous()?);
                }
            }
            let refs: Vec<&Tensor> = tiles.iter().collect();
            Tensor::cat(&refs, 2)?
        };

        let half_c = encode_params.dim(1)? / 2;
        encode_params.narrow(1, 0, half_c)?.contiguous()
    }
}

/// Full `OobleckDecoder` mapping `[B, 64, T]` acoustic latents -> `[B, 2, T * 1920]` stereo waveform.
pub struct OobleckDecoder {
    pub conv1_w: Tensor,
    pub conv1_b: Option<Tensor>,
    pub blocks: Vec<OobleckDecoderBlock>,
    pub snake1: Snake1d,
    pub conv2_w: Tensor,
    pub hop_length: usize,
    pub sampling_rate: u32,
}

impl OobleckDecoder {
    pub fn load(cfg: &OobleckConfig, vb: VarBuilder) -> CandleResult<Self> {
        let mut mults = Vec::with_capacity(cfg.channel_multiples.len() + 1);
        mults.push(1usize);
        mults.extend_from_slice(&cfg.channel_multiples);

        let upsampling_ratios: Vec<usize> = cfg.downsampling_ratios.iter().copied().rev().collect();
        let top_dim = cfg.decoder_channels * *mults.last().unwrap_or(&1);

        let (conv1_w, conv1_b) =
            load_wn_conv1d((top_dim, cfg.decoder_input_channels, 7), true, vb.pp("conv1"))?;

        let n_strides = upsampling_ratios.len();
        let mut blocks = Vec::with_capacity(n_strides);
        let block_vb = vb.pp("block");
        for (idx, &stride) in upsampling_ratios.iter().enumerate() {
            let in_dim = cfg.decoder_channels * mults[n_strides - idx];
            let out_dim = cfg.decoder_channels * mults[n_strides - idx - 1];
            blocks.push(OobleckDecoderBlock::load(in_dim, out_dim, stride, block_vb.pp(idx))?);
        }

        let snake1 = Snake1d::load(cfg.decoder_channels, vb.pp("snake1"))?;
        // Upstream `OobleckDecoder.conv2` has `bias=False`
        let (conv2_w, _) =
            load_wn_conv1d((cfg.audio_channels, cfg.decoder_channels, 7), false, vb.pp("conv2"))?;

        Ok(Self {
            conv1_w,
            conv1_b,
            blocks,
            snake1,
            conv2_w,
            hop_length: cfg.hop_length(),
            sampling_rate: cfg.sampling_rate,
        })
    }

    /// Raw decoder forward: `[B, 64, T]` -> `[B, 2, T * hop_length]`.
    pub fn forward(&self, z: &Tensor) -> CandleResult<Tensor> {
        let mut h = conv1d_bias(z, &self.conv1_w, self.conv1_b.as_ref(), 3, 1, 1)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = self.snake1.forward(&h)?;
        conv1d_bias(&h, &self.conv2_w, None, 3, 1, 1)
    }

    /// Tiled overlap-discard decode returning planar stereo CPU f32 channels `(left, right)`
    /// to keep peak VRAM small even for 4–10 minute tracks.
    pub fn tiled_decode_to_stereo_pcm<F>(
        &self,
        latents_bct: &Tensor,
        chunk_frames: usize,
        overlap_frames: usize,
        mut on_chunk: F,
    ) -> CandleResult<(Vec<f32>, Vec<f32>)>
    where
        F: FnMut(usize, usize),
    {
        let (b, _c, total_frames) = latents_bct.dims3()?;
        if b != 1 {
            return Err(candle_core::Error::Msg(format!(
                "Oobleck tiled_decode_to_stereo_pcm expects batch=1, got {}",
                b
            )));
        }

        let mut left = Vec::with_capacity(total_frames * self.hop_length);
        let mut right = Vec::with_capacity(total_frames * self.hop_length);

        if total_frames <= chunk_frames {
            on_chunk(1, 1);
            let wav = self.forward(latents_bct)?.to_dtype(DType::F32)?;
            append_stereo_tensor(&wav, &mut left, &mut right)?;
            return Ok((left, right));
        }

        let mut eff_overlap = overlap_frames;
        while chunk_frames <= 2 * eff_overlap && eff_overlap > 4 {
            eff_overlap /= 2;
        }
        let stride = chunk_frames
            .checked_sub(2 * eff_overlap)
            .filter(|&s| s > 0)
            .ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "Oobleck tiled_decode: chunk_frames ({}) must exceed 2 * overlap ({})",
                    chunk_frames, eff_overlap
                ))
            })?;

        let num_steps = total_frames.div_ceil(stride);
        let mut upsample_factor: Option<f64> = None;

        for i in 0..num_steps {
            on_chunk(i + 1, num_steps);
            let core_start = i * stride;
            let core_end = (core_start + stride).min(total_frames);
            let win_start = core_start.saturating_sub(eff_overlap);
            let win_end = (core_end + eff_overlap).min(total_frames);

            let chunk = latents_bct.narrow(2, win_start, win_end - win_start)?.contiguous()?;
            let audio_chunk = self.forward(&chunk)?.to_dtype(DType::F32)?;
            let audio_len = audio_chunk.dim(2)?;

            let upsample = *upsample_factor
                .get_or_insert_with(|| audio_len as f64 / (win_end - win_start).max(1) as f64);
            let trim_start = (((core_start - win_start) as f64) * upsample).round() as usize;
            let trim_end = (((win_end - core_end) as f64) * upsample).round() as usize;
            let keep_end = audio_len.saturating_sub(trim_end);
            let keep_len = keep_end.saturating_sub(trim_start);
            if keep_len > 0 {
                let core = audio_chunk.narrow(2, trim_start, keep_len)?.contiguous()?;
                append_stereo_tensor(&core, &mut left, &mut right)?;
            }
        }

        Ok((left, right))
    }
}

fn append_stereo_tensor(wav_1_2_s: &Tensor, left: &mut Vec<f32>, right: &mut Vec<f32>) -> CandleResult<()> {
    let wav_2_s = wav_1_2_s.squeeze(0)?;
    let ch = wav_2_s.dim(0)?;
    let l = wav_2_s.get(0)?.to_vec1::<f32>()?;
    let r = if ch >= 2 {
        wav_2_s.get(1)?.to_vec1::<f32>()?
    } else {
        l.clone()
    };
    left.extend_from_slice(&l);
    right.extend_from_slice(&r);
    Ok(())
}

/// Complete Pure-Rust `AutoencoderOobleck` wrapper holding both Encoder and Decoder.
pub struct AutoencoderOobleck {
    pub config: OobleckConfig,
    pub encoder: OobleckEncoder,
    pub decoder: OobleckDecoder,
    pub device: Device,
    pub dtype: DType,
}

impl AutoencoderOobleck {
    pub fn load(config: OobleckConfig, vb: VarBuilder) -> CandleResult<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let encoder = OobleckEncoder::load(&config, vb.pp("encoder"))?;
        let decoder = OobleckDecoder::load(&config, vb.pp("decoder"))?;
        Ok(Self {
            config,
            encoder,
            decoder,
            device,
            dtype,
        })
    }

    /// Loads `AutoencoderOobleck` from a `.safetensors` file in F32 (recommended for crisp Snake1d audio).
    pub fn from_safetensors(
        path: &Path,
        config: OobleckConfig,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        crate::model_store::ModelStore::validate_safetensors_extension(path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        // SAFETY: Validated read-only `.safetensors` file mmap'd for immutable tensor reads.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        Self::load(config, vb)
    }

    /// Pure-Rust zero-`.pt` synthesis of `silence_latent` shaped `[1, num_frames, C_lat]`.
    ///
    /// Encodes a clean stereo zero waveform through `OobleckEncoder`, takes the deterministic
    /// posterior mode (`mean`), extracts the steady-state frames (avoiding boundary pad bias),
    /// and tiles/slices to `num_frames` frames in `[1, T, C_lat]` layout.
    pub fn compute_silence_latent(&self, num_frames: usize, out_dtype: DType) -> CandleResult<Tensor> {
        let hop = self.config.hop_length();
        // Encode 6 seconds (150 frames at 25 Hz) so interior frames [25..125] are 100% steady-state
        // and completely free of Conv1d edge-padding transients, then tile to any requested length.
        let probe_frames = 150usize.max(num_frames.min(150));
        let margin = 25usize.min(probe_frames / 4);
        let probe_samples = probe_frames * hop;
        let zeros = Tensor::zeros(
            (1, self.config.audio_channels, probe_samples),
            self.dtype,
            &self.device,
        )?;
        let chunk_samples = (self.config.sampling_rate as usize) * 8;
        let overlap_samples = (self.config.sampling_rate as usize) * 2;
        let encoded_bct = self
            .encoder
            .tiled_encode_mode(&zeros, chunk_samples, overlap_samples)?; // [1, 64, probe_frames]
        let encoded_btc = encoded_bct.transpose(1, 2)?.contiguous()?; // [1, probe_frames, 64]

        let t_enc = encoded_btc.dim(1)?;
        let base_slice = if t_enc > 2 * margin + 4 {
            encoded_btc.narrow(1, margin, t_enc - 2 * margin)?.contiguous()?
        } else {
            encoded_btc
        };

        let avail = base_slice.dim(1)?;
        let tiled = if num_frames <= avail {
            base_slice.narrow(1, 0, num_frames)?.contiguous()?
        } else {
            let reps = num_frames.div_ceil(avail);
            let repeated = base_slice.repeat((1, reps, 1))?;
            repeated.narrow(1, 0, num_frames)?.contiguous()?
        };

        if tiled.dtype() != out_dtype {
            tiled.to_dtype(out_dtype)
        } else {
            Ok(tiled)
        }
    }

    /// Encodes a stereo waveform `[1, 2, S]` into `[1, T, 64]` acoustic latents for timbre conditioning.
    pub fn encode_reference_audio(&self, wav_1_2_s: &Tensor, out_dtype: DType) -> CandleResult<Tensor> {
        let wav = if wav_1_2_s.dtype() != self.dtype {
            wav_1_2_s.to_dtype(self.dtype)?
        } else {
            wav_1_2_s.clone()
        };
        let chunk_samples = (self.config.sampling_rate as usize) * 15;
        let overlap_samples = (self.config.sampling_rate as usize) * 2;
        let lat_bct = self.encoder.tiled_encode_mode(&wav, chunk_samples, overlap_samples)?;
        let lat_btc = lat_bct.transpose(1, 2)?.contiguous()?;
        if lat_btc.dtype() != out_dtype {
            lat_btc.to_dtype(out_dtype)
        } else {
            Ok(lat_btc)
        }
    }
}

/// Writes planar stereo f32 PCM `(left, right)` to a standard 16-bit PCM stereo WAV file at `sample_rate`.
/// Applies soft peak normalization ONLY if peaks exceed `0.98` (avoiding hard digital clipping
/// while preserving authentic dynamic range when peaks are already below full scale).
pub fn write_stereo_wav_file(
    path: &Path,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> std::io::Result<()> {
    let frames = left.len().min(right.len());
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;

    let mut peak = 0.0f32;
    for i in 0..frames {
        let l = if left[i].is_finite() { left[i].abs() } else { 0.0 };
        let r = if right[i].is_finite() { right[i].abs() } else { 0.0 };
        if l > peak {
            peak = l;
        }
        if r > peak {
            peak = r;
        }
    }
    let gain = if peak > 0.98 { 0.98 / peak } else { 1.0 };

    let total_samples = u32::try_from(frames.saturating_mul(channels as usize))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let byte_rate = sample_rate
        .checked_mul(channels as u32)
        .and_then(|v| v.checked_mul(bits_per_sample as u32 / 8))
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV byte_rate overflow"))?;
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = total_samples
        .checked_mul(bits_per_sample as u32 / 8)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV data_bytes overflow"))?;
    let file_len = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "WAV file_len overflow"))?;

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);

    w.write_all(b"RIFF")?;
    w.write_all(&file_len.to_le_bytes())?;
    w.write_all(b"WAVE")?;

    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;

    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    for i in 0..frames {
        let ls = if left[i].is_finite() {
            (left[i] * gain).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let rs = if right[i].is_finite() {
            (right[i] * gain).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let lpcm = (ls * 32767.0).round() as i16;
        let rpcm = (rs * 32767.0).round() as i16;
        w.write_all(&lpcm.to_le_bytes())?;
        w.write_all(&rpcm.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn add_wn_conv(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        shape: (usize, usize, usize),
        with_bias: bool,
        dev: &Device,
    ) {
        let g = Tensor::ones((shape.0, 1, 1), DType::F32, dev).unwrap();
        let v = (Tensor::ones(shape, DType::F32, dev).unwrap() * 0.05).unwrap();
        map.insert(format!("{}.weight_g", prefix), g);
        map.insert(format!("{}.weight_v", prefix), v);
        if with_bias {
            let b = Tensor::zeros(shape.0, DType::F32, dev).unwrap();
            map.insert(format!("{}.bias", prefix), b);
        }
    }

    fn add_wn_conv_t(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        dev: &Device,
    ) {
        let g = Tensor::ones((in_c, 1, 1), DType::F32, dev).unwrap();
        let v = (Tensor::ones((in_c, out_c, k), DType::F32, dev).unwrap() * 0.05).unwrap();
        let b = Tensor::zeros(out_c, DType::F32, dev).unwrap();
        map.insert(format!("{}.weight_g", prefix), g);
        map.insert(format!("{}.weight_v", prefix), v);
        map.insert(format!("{}.bias", prefix), b);
    }

    fn add_snake(map: &mut HashMap<String, Tensor>, prefix: &str, ch: usize, dev: &Device) {
        map.insert(
            format!("{}.alpha", prefix),
            Tensor::zeros((1, ch, 1), DType::F32, dev).unwrap(),
        );
        map.insert(
            format!("{}.beta", prefix),
            Tensor::zeros((1, ch, 1), DType::F32, dev).unwrap(),
        );
    }

    fn add_res_unit(map: &mut HashMap<String, Tensor>, prefix: &str, dim: usize, dev: &Device) {
        add_snake(map, &format!("{}.snake1", prefix), dim, dev);
        add_wn_conv(map, &format!("{}.conv1", prefix), (dim, dim, 7), true, dev);
        add_snake(map, &format!("{}.snake2", prefix), dim, dev);
        add_wn_conv(map, &format!("{}.conv2", prefix), (dim, dim, 1), true, dev);
    }

    fn build_tiny_oobleck(dev: &Device) -> AutoencoderOobleck {
        let cfg = OobleckConfig::test_config();
        let mut map = HashMap::new();
        let mults = [1usize, 1, 2];

        // Encoder
        add_wn_conv(&mut map, "encoder.conv1", (8, 2, 7), true, dev);
        for (i, &stride) in cfg.downsampling_ratios.iter().enumerate() {
            let in_d = 8 * mults[i];
            let out_d = 8 * mults[i + 1];
            let bp = format!("encoder.block.{}", i);
            add_res_unit(&mut map, &format!("{}.res_unit1", bp), in_d, dev);
            add_res_unit(&mut map, &format!("{}.res_unit2", bp), in_d, dev);
            add_res_unit(&mut map, &format!("{}.res_unit3", bp), in_d, dev);
            add_snake(&mut map, &format!("{}.snake1", bp), in_d, dev);
            add_wn_conv(&mut map, &format!("{}.conv1", bp), (out_d, in_d, 2 * stride), true, dev);
        }
        add_snake(&mut map, "encoder.snake1", 16, dev);
        add_wn_conv(&mut map, "encoder.conv2", (8, 16, 3), true, dev);

        // Decoder
        add_wn_conv(&mut map, "decoder.conv1", (16, 4, 7), true, dev);
        let up_ratios: Vec<usize> = cfg.downsampling_ratios.iter().copied().rev().collect();
        for (i, &stride) in up_ratios.iter().enumerate() {
            let in_d = 8 * mults[up_ratios.len() - i];
            let out_d = 8 * mults[up_ratios.len() - i - 1];
            let bp = format!("decoder.block.{}", i);
            add_snake(&mut map, &format!("{}.snake1", bp), in_d, dev);
            add_wn_conv_t(&mut map, &format!("{}.conv_t1", bp), in_d, out_d, 2 * stride, dev);
            add_res_unit(&mut map, &format!("{}.res_unit1", bp), out_d, dev);
            add_res_unit(&mut map, &format!("{}.res_unit2", bp), out_d, dev);
            add_res_unit(&mut map, &format!("{}.res_unit3", bp), out_d, dev);
        }
        add_snake(&mut map, "decoder.snake1", 8, dev);
        add_wn_conv(&mut map, "decoder.conv2", (2, 8, 7), false, dev);

        let vb = VarBuilder::from_tensors(map, DType::F32, dev);
        AutoencoderOobleck::load(cfg, vb).unwrap()
    }

    #[test]
    fn test_snake1d_logscale_exact_math() {
        let dev = Device::Cpu;
        let mut map = HashMap::new();
        map.insert("alpha".to_string(), Tensor::from_vec(vec![0.0f32], (1, 1, 1), &dev).unwrap());
        map.insert("beta".to_string(), Tensor::from_vec(vec![0.0f32], (1, 1, 1), &dev).unwrap());
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let snake = Snake1d::load(1, vb).unwrap();

        let x_val = std::f32::consts::FRAC_PI_2;
        let x = Tensor::from_vec(vec![0.0f32, x_val], (1, 1, 2), &dev).unwrap();
        let y = snake.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // At x=0: 0 + 1*sin(0)^2 = 0. At x=pi/2: pi/2 + 1*sin(pi/2)^2 = pi/2 + 1.
        assert!((y[0] - 0.0).abs() < 1e-6);
        assert!((y[1] - (x_val + 1.0)).abs() < 1e-5);
    }

    #[test]
    fn test_weight_norm_fusion_matches_l2_formula() {
        let dev = Device::Cpu;
        let wg = Tensor::from_vec(vec![2.0f32, 3.0f32], (2, 1, 1), &dev).unwrap();
        // Row 0: [3, 4] -> norm = 5 -> normalized [0.6, 0.8] * 2 = [1.2, 1.6]
        // Row 1: [0, 5] -> norm = 5 -> normalized [0.0, 1.0] * 3 = [0.0, 3.0]
        let wv = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 5.0], (2, 1, 2), &dev).unwrap();
        let fused = fuse_weight_norm(&wg, &wv).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!((fused[0] - 1.2).abs() < 1e-6);
        assert!((fused[1] - 1.6).abs() < 1e-6);
        assert!((fused[2] - 0.0).abs() < 1e-6);
        assert!((fused[3] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_oobleck_shapes_tiling_and_silence_latent() {
        let dev = Device::Cpu;
        let vae = build_tiny_oobleck(&dev);
        assert_eq!(vae.config.hop_length(), 8);

        // Encode 64 frames -> 64 * 8 = 512 samples
        let wav = Tensor::zeros((1, 2, 512), DType::F32, &dev).unwrap();
        let lat = vae.encoder.tiled_encode_mode(&wav, 256, 32).unwrap();
        assert_eq!(lat.dims3().unwrap(), (1, 4, 64));

        // Direct decode vs tiled decode length match
        let dec_direct = vae.decoder.forward(&lat).unwrap();
        assert_eq!(dec_direct.dims3().unwrap(), (1, 2, 512));

        let mut chunks_seen = 0usize;
        let (left, right) = vae
            .decoder
            .tiled_decode_to_stereo_pcm(&lat, 24, 4, |_cur, _tot| {
                chunks_seen += 1;
            })
            .unwrap();
        assert!(chunks_seen > 1);
        assert_eq!(left.len(), 512);
        assert_eq!(right.len(), 512);
        assert!(left.iter().all(|v| v.is_finite()));

        // Zero-.pt silence_latent computation
        let sil = vae.compute_silence_latent(200, DType::F32).unwrap();
        assert_eq!(sil.dims3().unwrap(), (1, 200, 4));
    }

    #[test]
    fn test_stereo_wav_writer_roundtrip_header() {
        let tmp = std::env::temp_dir().join(format!("rti_acestep_wav_{}.wav", uuid::Uuid::new_v4()));
        let left = vec![0.0f32, 0.5, -0.5, 0.25];
        let right = vec![0.0f32, -0.5, 0.5, -0.25];
        write_stereo_wav_file(&tmp, &left, &right, 48_000).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 2); // stereo
        assert_eq!(u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]), 48_000);
        assert_eq!(bytes.len(), 44 + 4 * 2 * 2);
        let _ = std::fs::remove_file(&tmp);
    }
}
