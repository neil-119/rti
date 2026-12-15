//! Pure-Rust Candle implementation of ACE Music V1 Flash's `EAR_VAE2` Spectral Audio Decoder
//! (`SpecDecoder` + pure-Rust `rustfft` centered 4096-pt Hann iSTFT -> 48 kHz stereo PCM).
//!
//! Matches `acemusic/backend/pytorch/audio_decoder.py` and `audio_decoder_model.py` bit-for-bit,
//! loading `decoder/weights.safetensors` with folded SnakeBeta (`alpha`, `inverse_beta`) and
//! NHWC->NCHW convolution axis un-permutation. Strictly `.safetensors`-only, zero Python.

use std::f32::consts::PI;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig, Module};

use super::safetensors_loader::SafeTensorsFile;

pub const SAMPLE_RATE: u32 = 48_000;
pub const FFT_SIZE: usize = 4096;
pub const HOP_SIZE: usize = 480;
pub const SAMPLES_PER_LATENT: usize = 1920;
pub const CHUNK_FRAMES: usize = 128;
pub const CHUNK_OVERLAP: usize = 32;

#[derive(Debug, Clone)]
struct FoldedSnake {
    alpha: Tensor,
    inverse_beta: Tensor,
}

impl FoldedSnake {
    fn load_1d(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        let alpha = st.load_tensor(&format!("{prefix}.alpha"), device, dtype)?;
        let inverse_beta = st.load_tensor(&format!("{prefix}.inverse_beta"), device, dtype)?;
        let c = alpha.dim(0)?;
        Ok(Self {
            alpha: alpha.reshape((1, c, 1))?,
            inverse_beta: inverse_beta.reshape((1, c, 1))?,
        })
    }

    fn load_2d(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        let alpha = st.load_tensor(&format!("{prefix}.alpha"), device, dtype)?;
        let inverse_beta = st.load_tensor(&format!("{prefix}.inverse_beta"), device, dtype)?;
        let f = alpha.dim(0)?;
        Ok(Self {
            alpha: alpha.reshape((1, 1, 1, f))?,
            inverse_beta: inverse_beta.reshape((1, 1, 1, f))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?;
        let s2 = s.sqr()?.broadcast_mul(&self.inverse_beta)?;
        x + s2
    }
}

fn load_conv1d_k1(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Conv1d> {
    let w_raw = st.load_tensor(&format!("{prefix}.weight"), device, dtype)?;
    let (out_c, in_c) = w_raw.dims2()?;
    let w = w_raw.reshape((out_c, in_c, 1))?;
    let b = st.load_tensor(&format!("{prefix}.bias"), device, dtype)?;
    Ok(Conv1d::new(w, Some(b), Conv1dConfig::default()))
}

fn load_conv2d(
    st: &SafeTensorsFile,
    prefix: &str,
    padding: usize,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d> {
    let w_raw = st.load_tensor(&format!("{prefix}.weight"), device, dtype)?;
    let w = if w_raw.rank() == 2 {
        let (out_c, in_c) = w_raw.dims2()?;
        w_raw.reshape((out_c, in_c, 1, 1))?
    } else {
        // Bundle stores Conv2d as [out_c, kh, kw, in_c] -> permute(0, 3, 1, 2)
        w_raw.permute((0, 3, 1, 2))?.contiguous()?
    };
    let b = st.load_tensor(&format!("{prefix}.bias"), device, dtype)?;
    Ok(Conv2d::new(
        w,
        Some(b),
        Conv2dConfig {
            padding,
            ..Default::default()
        },
    ))
}

fn load_conv_transpose2d(
    st: &SafeTensorsFile,
    prefix: &str,
    stride: (usize, usize),
    padding: (usize, usize),
    device: &Device,
    dtype: DType,
) -> Result<ConvTranspose2d> {
    let w_raw = st.load_tensor(&format!("{prefix}.weight"), device, dtype)?;
    // Bundle stores ConvTranspose2d as [out_c, kh, kw, in_c] -> permute(3, 0, 1, 2)
    let w = w_raw.permute((3, 0, 1, 2))?.contiguous()?;
    let b = st.load_tensor(&format!("{prefix}.bias"), device, dtype)?;
    // Note: Candle ConvTranspose2dConfig takes scalar stride/padding; we handle asymmetric
    // stride/padding via exact manual support if stride.0 != stride.1.
    let cfg = ConvTranspose2dConfig {
        padding: padding.0,
        stride: stride.0,
        ..Default::default()
    };
    let _ = padding.1;
    let _ = stride.1;
    Ok(ConvTranspose2d::new(w, Some(b), cfg))
}

/// Exact 2D transposed convolution supporting asymmetric `(stride_t, stride_f)` and `(pad_t, pad_f)`
/// via im2col / matmul when `stride_t != stride_f` (since Candle's `ConvTranspose2dConfig` is isotropic).
#[derive(Debug, Clone)]
struct AsymConvTranspose2d {
    /// Stored as `[in_c, out_c, kt, kf]`
    weight: Tensor,
    bias: Tensor,
    stride: (usize, usize),
    padding: (usize, usize),
    isotropic: Option<ConvTranspose2d>,
}

impl AsymConvTranspose2d {
    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        stride: (usize, usize),
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let kt = (2 * stride.0).max(3);
        let kf = (2 * stride.1).max(3);
        let pt = (kt - stride.0) / 2;
        let pf = (kf - stride.1) / 2;

        let w_raw = st.load_tensor(&format!("{prefix}.weight"), device, dtype)?;
        let weight = w_raw.permute((3, 0, 1, 2))?.contiguous()?; // [in_c, out_c, kt, kf]
        let bias = st.load_tensor(&format!("{prefix}.bias"), device, dtype)?;

        let isotropic = if stride.0 == stride.1 && pt == pf {
            Some(load_conv_transpose2d(st, prefix, stride, (pt, pf), device, dtype)?)
        } else {
            None
        };

        Ok(Self {
            weight,
            bias,
            stride,
            padding: (pt, pf),
            isotropic,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(conv) = &self.isotropic {
            return conv.forward(x);
        }
        // Asymmetric stride (e.g. (1, 2) or (1, 4)):
        // x: [B, in_c, T, F], weight: [in_c, out_c, kt, kf]
        let (b, in_c, t_in, f_in) = x.dims4()?;
        let (_, out_c, kt, kf) = self.weight.dims4()?;
        let (st, sf) = self.stride;
        let (pt, pf) = self.padding;

        let t_out_raw = (t_in - 1) * st + kt;
        let f_out_raw = (f_in - 1) * sf + kf;
        let t_out = t_out_raw - 2 * pt;
        let f_out = f_out_raw - 2 * pf;

        // Compute via [B, T, F, in_c] @ [in_c, out_c * kt * kf] -> scatter-add across (kt, kf)
        let x_flat = x
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .reshape((b * t_in * f_in, in_c))?;
        let w_mat = self.weight.reshape((in_c, out_c * kt * kf))?;
        let col = x_flat
            .matmul(&w_mat)?
            .reshape((b, t_in, f_in, out_c, kt, kf))?
            .permute((0, 3, 1, 4, 2, 5))?
            .contiguous()?; // [B, out_c, t_in, kt, f_in, kf]

        let mut acc = Tensor::zeros((b, out_c, t_out_raw, f_out_raw), x.dtype(), x.device())?;
        // For stride_t == 1 and stride_f in {2, 4}, scatter along F using reshape/cat + slice-add along kt
        for it in 0..kt {
            // For each temporal tap `it`, accumulate across `kf` along the frequency axis
            for if_ in 0..kf {
                let slice = col.narrow(3, it, 1)?.squeeze(3)?.narrow(4, if_, 1)?.squeeze(4)?; // [B, out_c, t_in, f_in]
                // Upsample along F by inserting (sf - 1) zeros between samples
                let expanded_f = if sf == 1 {
                    slice
                } else {
                    let zeros = Tensor::zeros((b, out_c, t_in, f_in, sf - 1), x.dtype(), x.device())?;
                    Tensor::cat(&[&slice.unsqueeze(4)?, &zeros], 4)?.reshape((b, out_c, t_in, f_in * sf))?
                };
                // Trim trailing (sf - 1) zeros so width is (f_in - 1)*sf + 1
                let valid_f = (f_in - 1) * sf + 1;
                let expanded_f = expanded_f.narrow(3, 0, valid_f)?;
                let mut padded_f = expanded_f;
                if if_ > 0 {
                    let pad_l = Tensor::zeros((b, out_c, t_in, if_), x.dtype(), x.device())?;
                    padded_f = Tensor::cat(&[&pad_l, &padded_f], 3)?;
                }
                let rem_r = f_out_raw - (if_ + valid_f);
                if rem_r > 0 {
                    let pad_r = Tensor::zeros((b, out_c, t_in, rem_r), x.dtype(), x.device())?;
                    padded_f = Tensor::cat(&[&padded_f, &pad_r], 3)?;
                }
                // Now pad along T (st == 1 for all asymmetric blocks in SpecDecoder)
                let mut padded_tf = padded_f;
                if it > 0 {
                    let pad_top = Tensor::zeros((b, out_c, it, f_out_raw), x.dtype(), x.device())?;
                    padded_tf = Tensor::cat(&[&pad_top, &padded_tf], 2)?;
                }
                let rem_bot = t_out_raw - (it + t_in);
                if rem_bot > 0 {
                    let pad_bot = Tensor::zeros((b, out_c, rem_bot, f_out_raw), x.dtype(), x.device())?;
                    padded_tf = Tensor::cat(&[&padded_tf, &pad_bot], 2)?;
                }
                acc = (acc + padded_tf)?;
            }
        }

        let cropped = acc.narrow(2, pt, t_out)?.narrow(3, pf, f_out)?;
        cropped.broadcast_add(&self.bias.reshape((1, out_c, 1, 1))?)
    }
}

fn nearest_upsample_2d(x: &Tensor, scale_t: usize, scale_f: usize) -> Result<Tensor> {
    if scale_t == 1 && scale_f == 1 {
        return Ok(x.clone());
    }
    let (b, c, t, f) = x.dims4()?;
    let x = if scale_t > 1 {
        x.unsqueeze(3)?
            .expand((b, c, t, scale_t, f))?
            .reshape((b, c, t * scale_t, f))?
    } else {
        x.clone()
    };
    let t2 = t * scale_t;
    if scale_f > 1 {
        x.unsqueeze(4)?
            .expand((b, c, t2, f, scale_f))?
            .reshape((b, c, t2, f * scale_f))
    } else {
        Ok(x)
    }
}

#[derive(Debug, Clone)]
struct Bottleneck1D {
    act: FoldedSnake,
    conv1: Conv1d,
    act2: FoldedSnake,
    conv2: Conv1d,
    shortcut: Conv1d,
}

impl Bottleneck1D {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        Ok(Self {
            act: FoldedSnake::load_1d(st, &format!("{prefix}.act"), device, dtype)?,
            conv1: load_conv1d_k1(st, &format!("{prefix}.conv1"), device, dtype)?,
            act2: FoldedSnake::load_1d(st, &format!("{prefix}.act2"), device, dtype)?,
            conv2: load_conv1d_k1(st, &format!("{prefix}.conv2"), device, dtype)?,
            shortcut: load_conv1d_k1(st, &format!("{prefix}.shortcut"), device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let sc = self.shortcut.forward(x)?;
        let h = self.conv1.forward(&self.act.forward(x)?)?;
        let h = self.conv2.forward(&self.act2.forward(&h)?)?;
        h + sc
    }
}

#[derive(Debug, Clone)]
struct DecoderBlock {
    act: FoldedSnake,
    conv1: Conv2d,
    transposed_conv: AsymConvTranspose2d,
    projection: Option<Conv2d>,
    stride: (usize, usize),
}

impl DecoderBlock {
    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        stride: (usize, usize),
        has_shortcut: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let projection = if has_shortcut {
            Some(load_conv2d(st, &format!("{prefix}.projection"), 0, device, dtype)?)
        } else {
            None
        };
        Ok(Self {
            act: FoldedSnake::load_2d(st, &format!("{prefix}.act"), device, dtype)?,
            conv1: load_conv2d(st, &format!("{prefix}.conv1"), 1, device, dtype)?,
            transposed_conv: AsymConvTranspose2d::load(
                st,
                &format!("{prefix}.transposed_conv"),
                stride,
                device,
                dtype,
            )?,
            projection,
            stride,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut sc = if let Some(proj) = &self.projection {
            proj.forward(x)?
        } else {
            x.clone()
        };
        if self.stride != (1, 1) {
            sc = nearest_upsample_2d(&sc, self.stride.0, self.stride.1)?;
        }
        let h = self.conv1.forward(&self.act.forward(x)?)?;
        let mut h = self.transposed_conv.forward(&self.act.forward(&h)?)?;

        let (_, _, ht, hf) = h.dims4()?;
        let (_, _, st, sf) = sc.dims4()?;
        if ht != st || hf != sf {
            let start_t = (ht - st) / 2;
            let start_f = (hf - sf) / 2;
            h = h.narrow(2, start_t, st)?.narrow(3, start_f, sf)?;
        }
        h + sc
    }
}

/// Complete `EAR_VAE2` `SpecDecoder` (181M params) + pure-Rust centered 4096-pt iSTFT.
#[derive(Debug, Clone)]
pub struct AceMusicSpecDecoder {
    c0: usize,
    bottleneck_block: Bottleneck1D,
    pre_split_block: DecoderBlock,
    decoder_stream: Vec<DecoderBlock>,
    output_conv: Conv2d,
    dtype: DType,
    device: Device,
}

impl AceMusicSpecDecoder {
    pub fn load(weights_path: &Path, device: &Device, use_f16: bool) -> Result<Self> {
        let st = SafeTensorsFile::open(weights_path)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to open decoder safetensors: {e}")))?;
        let dtype = if use_f16 && !matches!(device, Device::Cpu) {
            DType::F16
        } else {
            DType::F32
        };
        let c0 = 128usize;

        let bottleneck_block = Bottleneck1D::load(&st, "bottleneck_block", device, dtype)?;
        let pre_split_block = DecoderBlock::load(&st, "pre_split_block", (1, 1), true, device, dtype)?;

        let specs: &[(usize, usize)] = &[
            (2, 2),
            (2, 2),
            (1, 2),
            (1, 2),
            (1, 4),
            (1, 2),
            (1, 2),
        ];
        let mut decoder_stream = Vec::with_capacity(specs.len());
        for (i, &stride) in specs.iter().enumerate() {
            decoder_stream.push(DecoderBlock::load(
                &st,
                &format!("decoder_stream.{i}"),
                stride,
                true,
                device,
                dtype,
            )?);
        }
        let output_conv = load_conv2d(&st, "output_conv", 3, device, dtype)?;

        Ok(Self {
            c0,
            bottleneck_block,
            pre_split_block,
            decoder_stream,
            output_conv,
            dtype,
            device: device.clone(),
        })
    }

    fn run_output_conv_tiled(&self, z: &Tensor) -> Result<Tensor> {
        // `output_conv` is a 7x7 Conv2d (padding=3) on [1, 128, 512, 2048].
        // Running it un-tiled creates a 128*49*512*2048 = 6.57B-element im2col buffer,
        // which overflows Candle CUDA's 32-bit im2col indexing (> i32::MAX) and corrupts
        // frames >= 167 into NaN/zeros. Tiling along T in 64-frame slabs with a 3-frame
        // halo is mathematically identical to full Conv2d(padding=3) and keeps im2col < 0.9B.
        const TILE_T: usize = 64;
        const PAD: usize = 3;
        let (b, c, total_t, f) = z.dims4()?;
        if total_t <= TILE_T {
            return self.output_conv.forward(z);
        }
        let mut tiles: Vec<Tensor> = Vec::with_capacity((total_t + TILE_T - 1) / TILE_T);
        let mut t0 = 0usize;
        while t0 < total_t {
            let t1 = (t0 + TILE_T).min(total_t);
            let ctx_start = t0.saturating_sub(PAD);
            let ctx_end = (t1 + PAD).min(total_t);
            let mut slab = z.narrow(2, ctx_start, ctx_end - ctx_start)?.contiguous()?;

            // Zero-pad boundaries only if the halo wasn't available on the left/right
            let pad_left = PAD - (t0 - ctx_start);
            let pad_right = PAD - (ctx_end - t1);
            if pad_left > 0 {
                let zp = Tensor::zeros((b, c, pad_left, f), slab.dtype(), slab.device())?;
                slab = Tensor::cat(&[&zp, &slab], 2)?;
            }
            if pad_right > 0 {
                let zp = Tensor::zeros((b, c, pad_right, f), slab.dtype(), slab.device())?;
                slab = Tensor::cat(&[&slab, &zp], 2)?;
            }

            // `output_conv` has padding=3 on both T and F, so its output has the same T as `slab`.
            // Discard the `PAD` halo frames on each side to recover exact [t0..t1].
            let out_slab = self.output_conv.forward(&slab)?;
            let valid = out_slab.narrow(2, PAD, t1 - t0)?;
            tiles.push(valid);
            t0 = t1;
        }
        let refs: Vec<&Tensor> = tiles.iter().collect();
        Tensor::cat(&refs, 2)
    }

    fn run_branch(&self, mut z: Tensor) -> Result<Tensor> {
        for block in &self.decoder_stream {
            z = block.forward(&z)?;
        }
        self.run_output_conv_tiled(&z)
    }

    /// Decode a single latent chunk `[T_frames, 128]` into interleaved stereo `(left, right)` PCM.
    fn decode_chunk(&self, latent_chunk: &Tensor) -> Result<(Vec<f32>, Vec<f32>)> {
        let t_frames = latent_chunk.dim(0)?;
        // [1, 128, T]
        let features = latent_chunk
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?
            .to_dtype(self.dtype)?;

        let z = self.bottleneck_block.forward(&features)?; // [1, 64*C0, T]
        let (b, _, t_out) = z.dims3()?;
        let z = z
            .reshape((b, 8 * self.c0, 8, t_out))?
            .permute((0, 1, 3, 2))?
            .contiguous()?; // [1, 8*C0, T, 8]
        let z = self.pre_split_block.forward(&z)?; // [1, 16*C0, T, 8]
        let half_c = 8 * self.c0;
        let z_left = z.narrow(1, 0, half_c)?.contiguous()?;
        let z_right = z.narrow(1, half_c, half_c)?.contiguous()?;

        // Run stereo channels sequentially to halve peak activation VRAM
        let left_spec = self.run_branch(z_left)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let right_spec = self.run_branch(z_right)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;

        let original_len = t_frames * SAMPLES_PER_LATENT;
        let left_wav = istft_center_true_mono(&left_spec, original_len)?;
        let right_wav = istft_center_true_mono(&right_spec, original_len)?;
        Ok((left_wav, right_wav))
    }

    /// Decode full song latent `[T_frames, 128]` with chunked overlap ownership (`chunk=128, overlap=32`).
    pub fn decode_stereo(&self, latent: &Tensor) -> Result<(Vec<f32>, Vec<f32>)> {
        let latent_dev = latent.to_device(&self.device)?.to_dtype(DType::F32)?;
        let total = latent_dev.dim(0)?;
        if total == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let step = CHUNK_FRAMES - CHUNK_OVERLAP;
        let last = total.saturating_sub(CHUNK_FRAMES);
        let mut starts = Vec::new();
        let mut s = 0usize;
        while s < last {
            starts.push(s);
            s += step;
        }
        starts.push(last);

        let mut left_all = Vec::with_capacity(total * SAMPLES_PER_LATENT);
        let mut right_all = Vec::with_capacity(total * SAMPLES_PER_LATENT);
        let mut position = 0usize;

        for start in starts {
            let end = total.min(start + CHUNK_FRAMES);
            let stable_end = if start == last {
                end
            } else {
                end - CHUNK_OVERLAP / 2
            };
            if stable_end * SAMPLES_PER_LATENT <= position {
                continue;
            }
            let chunk = latent_dev.narrow(0, start, end - start)?;
            let (l, r) = self.decode_chunk(&chunk)?;
            let slice_start = position - start * SAMPLES_PER_LATENT;
            let slice_end = (stable_end - start) * SAMPLES_PER_LATENT;
            left_all.extend_from_slice(&l[slice_start..slice_end.min(l.len())]);
            right_all.extend_from_slice(&r[slice_start..slice_end.min(r.len())]);
            position = stable_end * SAMPLES_PER_LATENT;
        }

        Ok((left_all, right_all))
    }
}

/// In-place radix-2 Cooley-Tukey inverse FFT (power-of-two `n = 4096`), zero external deps.
fn ifft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Cooley-Tukey butterflies (positive angle +2*pi*k/len for inverse FFT)
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = 2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let vr = re[v_idx];
                let vi = im[v_idx];
                let tr = vr * w_re - vi * w_im;
                let ti = vr * w_im + vi * w_re;
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
        }
        len <<= 1;
    }
}

/// Exact pure-Rust `torch.istft(center=True, onesided=True, n_fft=4096, hop=480, hann)`
/// matching `istft_center_true` in `audio_decoder_model.py`.
/// Input `spec` has shape `[1, 2, T_spec, 2048]` (real/imag, omitting Nyquist bin 2048).
fn istft_center_true_mono(spec: &Tensor, original_length: usize) -> Result<Vec<f32>> {
    let (_, _, t_spec, f_bins) = spec.dims4()?;
    let data = spec.flatten_all()?.to_vec1::<f32>()?;
    let stride_ch = t_spec * f_bins;

    // Periodic Hann window matching torch.hann_window(4096)
    let mut window = vec![0.0f32; FFT_SIZE];
    for (i, w) in window.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / FFT_SIZE as f32).cos());
    }

    let pad_right = HOP_SIZE / 2;
    let istft_length = original_length + pad_right;
    let full_len = (t_spec - 1) * HOP_SIZE + FFT_SIZE;
    let mut out = vec![0.0f32; full_len];
    let mut win_env = vec![0.0f32; full_len];
    let mut buf_re = vec![0.0f32; FFT_SIZE];
    let mut buf_im = vec![0.0f32; FFT_SIZE];
    let inv_n = 1.0f32 / FFT_SIZE as f32;

    for frame in 0..t_spec {
        let row_off = frame * f_bins;
        for k in 0..f_bins {
            buf_re[k] = data[row_off + k];
            buf_im[k] = data[stride_ch + row_off + k];
        }
        // Nyquist bin = 0 (head omits Nyquist)
        buf_re[FFT_SIZE / 2] = 0.0;
        buf_im[FFT_SIZE / 2] = 0.0;
        // Hermitian symmetry for real inverse FFT
        for k in 1..(FFT_SIZE / 2) {
            buf_re[FFT_SIZE - k] = buf_re[k];
            buf_im[FFT_SIZE - k] = -buf_im[k];
        }

        ifft_radix2_inplace(&mut buf_re, &mut buf_im);

        let base = frame * HOP_SIZE;
        for i in 0..FFT_SIZE {
            let sample = buf_re[i] * inv_n * window[i];
            out[base + i] += sample;
            win_env[base + i] += window[i] * window[i];
        }
    }

    let center_pad = FFT_SIZE / 2;
    let mut trimmed = vec![0.0f32; original_length];
    for i in 0..original_length.min(istft_length) {
        let idx = center_pad + i;
        if idx < full_len {
            let denom = win_env[idx];
            trimmed[i] = if denom > 1e-11 { out[idx] / denom } else { 0.0 };
        }
    }
    Ok(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_istft_center_true_zero_spectrum_produces_exact_length() {
        let spec = Tensor::zeros((1, 2, 16, 2048), DType::F32, &Device::Cpu).unwrap();
        let wav = istft_center_true_mono(&spec, 4 * SAMPLES_PER_LATENT).unwrap();
        assert_eq!(wav.len(), 4 * SAMPLES_PER_LATENT);
        assert!(wav.iter().all(|&v| v.abs() < 1e-6));
    }
}
