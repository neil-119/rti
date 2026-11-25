//! Pure-Rust Candle implementation of the SeedVR2 3D Causal EMA Video VAE.
//!
//! Architecture matches `Comfy-Org/SeedVR2` (`vae/seedvr2_ema_vae_fp16.safetensors`):
//! - Spatial compression: 8x (`down_blocks.0,1,2` each stride 2 spatially)
//! - Temporal compression: 4x (`down_blocks.1,2` each stride 2 temporally; `T_lat = (T - 1) / 4 + 1`)
//! - Latent channels: 16 (encoder outputs 32 = 16 mean + 16 logvar)
//! - Scaling factor: `0.9152`
//! - On CUDA BF16 (when built with `--features cuda`), runs an end-to-end channel-last `NTHWC`
//!   custom CUDA PTX + cuBLAS accelerator (L2-resident 3D-fused Winograd `F(2x2, 3x3)` causal
//!   convolutions, coalesced FP64-reduced `GroupNorm3D + SiLU`, direct `1x1x1` cuBLAS GEMMs,
//!   and coalesced 3D pixel-shuffle). Falls back cleanly to pure-Candle `NCTHW` on CPU/non-BF16.
//!
//! Strictly `.safetensors`-only (zero Python, zero pickle, zero cuDNN).

use std::path::Path;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use candle_core::{DType, Device, IndexOp, Result as CandleResult, Tensor, D};

use crate::inference::safetensors_loader::SafeTensorsFile;
#[cfg(feature = "cuda")]
use crate::inference::seedvr2_cuda::{self, SeedVR2CudaWorkspace};

/// Official SeedVR2 EMA VAE latent scaling factor (`configs_3b/main.yaml` & `configs_7b/main.yaml`).
pub const SEEDVR2_VAE_SCALING_FACTOR: f64 = 0.9152;
const GROUP_NORM_GROUPS: usize = 32;
const GROUP_NORM_EPS: f64 = 1e-6;
const MID_ATTN_Q_CHUNK: usize = 2048;

// ---------------------------------------------------------------------------
// Core 3D Primitives (GroupNorm, SiLU, CausalConv3d, Spatial Self-Attention)
// ---------------------------------------------------------------------------

struct GroupNorm3D {
    weight: Tensor,
    bias: Tensor,
    num_groups: usize,
    eps: f64,
}

impl GroupNorm3D {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        let weight = st.load_tensor(&format!("{}.weight", prefix), device, dtype)?;
        let bias = st.load_tensor(&format!("{}.bias", prefix), device, dtype)?;
        Ok(Self {
            weight,
            bias,
            num_groups: GROUP_NORM_GROUPS,
            eps: GROUP_NORM_EPS,
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_nthwc_cuda(&self, x: &Tensor, apply_silu: bool) -> CandleResult<Tensor> {
        seedvr2_cuda::group_norm_silu_nthwc(
            x,
            &self.weight,
            &self.bias,
            self.eps as f32,
            apply_silu,
        )
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let orig_dtype = x.dtype();
        let g = self.num_groups.min(c);
        let c_per_g = c / g;
        let hw = h * w;
        let w_view = self.weight.reshape((1, c, 1, 1))?;
        let b_view = self.bias.reshape((1, c, 1, 1))?;
        if t == 1 {
            let x_f32 = x.to_dtype(DType::F32)?.reshape((b, g, c_per_g * hw))?;
            let mean = x_f32.mean_keepdim(D::Minus1)?;
            let centered = x_f32.broadcast_sub(&mean)?;
            let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
            let inv_std = (var + self.eps)?.sqrt()?.recip()?;
            let normed = centered
                .broadcast_mul(&inv_std)?
                .reshape((b, c, h, w))?
                .to_dtype(orig_dtype)?;
            return normed.broadcast_mul(&w_view)?.broadcast_add(&b_view)?.unsqueeze(2);
        }

        let x_5d = x.reshape((b, g, c_per_g, t, hw))?;
        let x_f32 = x_5d.to_dtype(DType::F32)?;
        let mean = x_f32.mean_keepdim(4)?.mean_keepdim(2)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(4)?.mean_keepdim(2)?;
        let var = (mean_sq - mean.sqr()?)?.clamp(0.0, f32::MAX)?;
        let inv_std = (var + self.eps)?.sqrt()?.recip()?.to_dtype(orig_dtype)?;
        let mean_cast = mean.to_dtype(orig_dtype)?;
        let normed = x_5d
            .broadcast_sub(&mean_cast)?
            .broadcast_mul(&inv_std)?
            .reshape((b, c, t, h, w))?;
        let w5 = self.weight.reshape((1, c, 1, 1, 1))?;
        let b5 = self.bias.reshape((1, c, 1, 1, 1))?;
        normed.broadcast_mul(&w5)?.broadcast_add(&b5)
    }
}

fn silu(x: &Tensor) -> CandleResult<Tensor> {
    candle_nn::ops::silu(x)
}

#[cfg(feature = "cuda")]
enum CudaConvKernel {
    Pointwise1x1 {
        w_t: Tensor, // [in_c, out_c]
    },
    Winograd3x3 {
        u_3d: Tensor,          // [16, kt * in_c, out_c]
        u_sum: Option<Tensor>, // [16, in_c, out_c]
    },
    Im2Col {
        w_im2col: Tensor,             // [kt * kh * kw * in_c, out_c]
        w_im2col_sum: Option<Tensor>, // [kh * kw * in_c, out_c]
    },
}

/// Causal 3D convolution supporting both custom NTHWC CUDA PTX+cuBLAS kernels
/// (Winograd `F(2x2, 3x3)`, `1x1x1` direct GEMM, strip-chunked 3D `im2col`)
/// and portable pure-Candle `NCTHW` temporal-slice `conv2d`.
struct CausalConv3d {
    kernels_2d: Vec<Tensor>,
    kernel_sum_all: Option<Tensor>,
    bias_1d: Tensor,
    bias_2d: Tensor,
    #[cfg(feature = "cuda")]
    cuda_kernel: Option<CudaConvKernel>,
    out_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    stride_t: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    asymmetric_spatial_pad: bool,
}

impl CausalConv3d {
    fn from_tensors(
        weight: Tensor,
        bias: Tensor,
        stride: (usize, usize, usize),
        asymmetric_spatial_pad: bool,
        use_cuda_nthwc: bool,
    ) -> CandleResult<Self> {
        let (out_c, in_c, kt, kh, kw) = weight.dims5()?;
        let bias_1d = bias.contiguous()?;
        let bias_2d = bias_1d.reshape((1, out_c, 1, 1))?;

        #[cfg(feature = "cuda")]
        let cuda_kernel = if use_cuda_nthwc
            && weight.device().is_cuda()
            && weight.dtype() == DType::BF16
        {
            if kt == 1 && kh == 1 && kw == 1 && stride == (1, 1, 1) && !asymmetric_spatial_pad {
                let w_t = weight.reshape((out_c, in_c))?.t()?.contiguous()?;
                Some(CudaConvKernel::Pointwise1x1 { w_t })
            } else if kh == 3
                && kw == 3
                && stride == (1, 1, 1)
                && !asymmetric_spatial_pad
                && in_c % 4 == 0
                && out_c % 4 == 0
            {
                let (u_3d, u_sum) = seedvr2_cuda::wino_pretransform_filters(&weight)?;
                Some(CudaConvKernel::Winograd3x3 { u_3d, u_sum })
            } else {
                // Pack [C_out, C_in, kt, kh, kw] -> [kt * kh * kw * C_in, C_out]
                let w_im2col = weight
                    .permute((2, 3, 4, 1, 0))?
                    .contiguous()?
                    .reshape((kt * kh * kw * in_c, out_c))?;
                let w_im2col_sum = if kt > 1 {
                    let w_sum_4d = weight.to_dtype(DType::F32)?.sum(2)?.to_dtype(DType::BF16)?;
                    Some(
                        w_sum_4d
                            .permute((2, 3, 1, 0))?
                            .contiguous()?
                            .reshape((kh * kw * in_c, out_c))?,
                    )
                } else {
                    None
                };
                Some(CudaConvKernel::Im2Col {
                    w_im2col,
                    w_im2col_sum,
                })
            }
        } else {
            None
        };

        #[cfg(not(feature = "cuda"))]
        let _ = (use_cuda_nthwc, in_c);

        // Only retain NCTHW 2D kernel slices when NOT using custom CUDA NTHWC (saves ~500MB VRAM!)
        #[cfg(feature = "cuda")]
        let build_ncthw_slices = cuda_kernel.is_none();
        #[cfg(not(feature = "cuda"))]
        let build_ncthw_slices = true;

        let (kernels_2d, kernel_sum_all) = if build_ncthw_slices {
            let mut k2d = Vec::with_capacity(kt);
            for k in 0..kt {
                k2d.push(weight.i((.., .., k, .., ..))?.contiguous()?);
            }
            let k_sum = if kt > 1 {
                let mut sum = k2d[0].clone();
                for k in 1..kt {
                    sum = (sum + &k2d[k])?;
                }
                Some(sum.contiguous()?)
            } else {
                None
            };
            (k2d, k_sum)
        } else {
            (Vec::new(), None)
        };

        Ok(Self {
            kernels_2d,
            kernel_sum_all,
            bias_1d,
            bias_2d,
            #[cfg(feature = "cuda")]
            cuda_kernel,
            out_c,
            kt,
            kh,
            kw,
            stride_t: stride.0,
            stride_h: stride.1,
            stride_w: stride.2,
            pad_h: if asymmetric_spatial_pad { 0 } else { kh / 2 },
            pad_w: if asymmetric_spatial_pad { 0 } else { kw / 2 },
            asymmetric_spatial_pad,
        })
    }

    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        stride: (usize, usize, usize),
        asymmetric_spatial_pad: bool,
        use_cuda_nthwc: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let weight = st.load_tensor(&format!("{}.weight", prefix), device, dtype)?;
        let bias = st.load_tensor(&format!("{}.bias", prefix), device, dtype)?;
        Self::from_tensors(weight, bias, stride, asymmetric_spatial_pad, use_cuda_nthwc)
    }

    #[cfg(feature = "cuda")]
    fn forward_nthwc_cuda(
        &self,
        x: &Tensor,
        residual: Option<&Tensor>,
        ws: &Mutex<SeedVR2CudaWorkspace>,
    ) -> CandleResult<Tensor> {
        match self.cuda_kernel.as_ref() {
            Some(CudaConvKernel::Pointwise1x1 { w_t }) => {
                seedvr2_cuda::pointwise_1x1x1_nthwc(x, w_t, Some(&self.bias_1d), residual)
            }
            Some(CudaConvKernel::Winograd3x3 { u_3d, u_sum }) => {
                seedvr2_cuda::wino_causal_conv3d_nthwc(
                    x,
                    u_3d,
                    u_sum.as_ref(),
                    &self.bias_1d,
                    residual,
                    self.kt,
                    self.out_c,
                    ws,
                )
            }
            Some(CudaConvKernel::Im2Col {
                w_im2col,
                w_im2col_sum,
            }) => seedvr2_cuda::im2col_causal_conv3d_nthwc(
                x,
                w_im2col,
                w_im2col_sum.as_ref(),
                &self.bias_1d,
                residual,
                self.kt,
                self.kh,
                self.kw,
                (self.stride_t, self.stride_h, self.stride_w),
                self.asymmetric_spatial_pad,
                ws,
            ),
            None => Err(candle_core::Error::Msg(
                "forward_nthwc_cuda called without initialized CudaConvKernel".into(),
            )),
        }
    }

    /// Runs `1x1x1` GEMM without applying bias (used when bias is fused into downstream `pixel_shuffle_3d`).
    #[cfg(feature = "cuda")]
    fn forward_pointwise_no_bias_cuda(&self, x: &Tensor) -> CandleResult<Tensor> {
        match self.cuda_kernel.as_ref() {
            Some(CudaConvKernel::Pointwise1x1 { w_t }) => {
                seedvr2_cuda::pointwise_1x1x1_nthwc(x, w_t, None, None)
            }
            _ => Err(candle_core::Error::Msg(
                "forward_pointwise_no_bias_cuda requires Pointwise1x1 kernel".into(),
            )),
        }
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (_b, _in_c, t, _h, _w) = x.dims5()?;
        let kt = self.kt;
        let pad_t = kt.saturating_sub(1);

        let mut raw_frames = Vec::with_capacity(t);
        for ti in 0..t {
            let mut f = if t == 1 {
                x.squeeze(2)?.contiguous()?
            } else {
                x.i((.., .., ti, .., ..))?.contiguous()?
            };
            if self.asymmetric_spatial_pad {
                f = f.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
            }
            raw_frames.push(f);
        }

        let t_pad = t + pad_t;
        let t_out = if self.stride_t == 1 {
            t
        } else {
            (t_pad - kt) / self.stride_t + 1
        };

        let _ = (self.out_c, self.kh, self.kw, self.stride_w, self.pad_w, &self.bias_1d);
        let mut out_frames = Vec::with_capacity(t_out);
        for ti in 0..t_out {
            let t_start = ti * self.stride_t;
            let y_sum = if t_start == 0 {
                if let Some(k_all) = &self.kernel_sum_all {
                    raw_frames[0].conv2d(k_all, self.pad_h, self.stride_h, 1, 1)?
                } else {
                    raw_frames[0].conv2d(&self.kernels_2d[0], self.pad_h, self.stride_h, 1, 1)?
                }
            } else {
                let mut acc: Option<Tensor> = None;
                for k in 0..kt {
                    let src_t = (t_start + k).saturating_sub(pad_t);
                    let y = raw_frames[src_t].conv2d(
                        &self.kernels_2d[k],
                        self.pad_h,
                        self.stride_h,
                        1,
                        1,
                    )?;
                    acc = Some(match acc {
                        Some(prev) => (prev + y)?,
                        None => y,
                    });
                }
                acc.expect("kt >= 1")
            };
            let frame_out = y_sum.broadcast_add(&self.bias_2d)?.unsqueeze(2)?;
            out_frames.push(frame_out);
        }

        if out_frames.len() == 1 {
            Ok(out_frames.pop().unwrap())
        } else {
            Tensor::cat(&out_frames, 2)
        }
    }
}

struct ResnetBlock3D {
    norm1: GroupNorm3D,
    conv1: CausalConv3d,
    norm2: GroupNorm3D,
    conv2: CausalConv3d,
    conv_shortcut: Option<CausalConv3d>,
}

impl ResnetBlock3D {
    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        use_cuda_nthwc: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let norm1 = GroupNorm3D::load(st, &format!("{}.norm1", prefix), device, dtype)?;
        let conv1 = CausalConv3d::load(
            st,
            &format!("{}.conv1", prefix),
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let norm2 = GroupNorm3D::load(st, &format!("{}.norm2", prefix), device, dtype)?;
        let conv2 = CausalConv3d::load(
            st,
            &format!("{}.conv2", prefix),
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let shortcut_prefix = format!("{}.conv_shortcut", prefix);
        let conv_shortcut = if st.contains(&format!("{}.weight", shortcut_prefix)) {
            Some(CausalConv3d::load(
                st,
                &shortcut_prefix,
                (1, 1, 1),
                false,
                use_cuda_nthwc,
                device,
                dtype,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_nthwc_cuda(
        &self,
        x: &Tensor,
        ws: &Mutex<SeedVR2CudaWorkspace>,
    ) -> CandleResult<Tensor> {
        let h = self.norm1.forward_nthwc_cuda(x, true)?;
        let h = self.conv1.forward_nthwc_cuda(&h, None, ws)?;
        let h = self.norm2.forward_nthwc_cuda(&h, true)?;
        let residual = match &self.conv_shortcut {
            Some(sc) => sc.forward_nthwc_cuda(x, None, ws)?,
            None => x.clone(),
        };
        // Fused Winograd/conv2 + bias + residual addition in a single pass!
        self.conv2.forward_nthwc_cuda(&h, Some(&residual), ws)
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let h = silu(&self.norm1.forward(x)?)?;
        let h = self.conv1.forward(&h)?;
        let h = silu(&self.norm2.forward(&h)?)?;
        let h = self.conv2.forward(&h)?;
        let residual = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        residual + h
    }
}

struct MidAttention3D {
    group_norm: GroupNorm3D,
    to_q_wt: Tensor,
    to_q_b: Tensor,
    to_k_wt: Tensor,
    to_k_b: Tensor,
    to_v_wt: Tensor,
    to_v_b: Tensor,
    to_out_wt: Tensor,
    to_out_b: Tensor,
}

impl MidAttention3D {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        let load_wt = |name: &str| -> CandleResult<Tensor> {
            st.load_tensor(name, device, dtype)?.t()?.contiguous()
        };
        Ok(Self {
            group_norm: GroupNorm3D::load(st, &format!("{}.group_norm", prefix), device, dtype)?,
            to_q_wt: load_wt(&format!("{}.to_q.weight", prefix))?,
            to_q_b: st.load_tensor(&format!("{}.to_q.bias", prefix), device, dtype)?,
            to_k_wt: load_wt(&format!("{}.to_k.weight", prefix))?,
            to_k_b: st.load_tensor(&format!("{}.to_k.bias", prefix), device, dtype)?,
            to_v_wt: load_wt(&format!("{}.to_v.weight", prefix))?,
            to_v_b: st.load_tensor(&format!("{}.to_v.bias", prefix), device, dtype)?,
            to_out_wt: load_wt(&format!("{}.to_out.0.weight", prefix))?,
            to_out_b: st.load_tensor(&format!("{}.to_out.0.bias", prefix), device, dtype)?,
        })
    }

    fn linear(x: &Tensor, wt: &Tensor, b: &Tensor) -> CandleResult<Tensor> {
        let (n, seq, c) = x.dims3()?;
        let out_c = wt.dim(1)?;
        let y = x
            .contiguous()?
            .reshape((n * seq, c))?
            .matmul(wt)?
            .broadcast_add(b)?
            .reshape((n, seq, out_c))?;
        Ok(y)
    }

    fn attn_core(&self, seq: &Tensor, c: usize, orig_dtype: DType) -> CandleResult<Tensor> {
        let q = Self::linear(seq, &self.to_q_wt, &self.to_q_b)?.contiguous()?;
        let k = Self::linear(seq, &self.to_k_wt, &self.to_k_b)?.contiguous()?;
        let v = Self::linear(seq, &self.to_v_wt, &self.to_v_b)?.contiguous()?;

        let kt = k.transpose(1, 2)?.contiguous()?;
        let seq_len = q.dim(1)?;
        let scale = (c as f64).sqrt().recip();

        let out = if seq_len <= MID_ATTN_Q_CHUNK {
            let attn = (q.matmul(&kt)?.to_dtype(DType::F32)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&attn)?.to_dtype(orig_dtype)?;
            probs.matmul(&v)?
        } else {
            // Chunked-Q attention prevents multi-GB softmax buffers and CUDA softmax NaN at high res.
            let mut chunks = Vec::with_capacity((seq_len + MID_ATTN_Q_CHUNK - 1) / MID_ATTN_Q_CHUNK);
            let mut q_start = 0;
            while q_start < seq_len {
                let q_len = (seq_len - q_start).min(MID_ATTN_Q_CHUNK);
                let q_c = q.narrow(1, q_start, q_len)?.contiguous()?;
                let attn = (q_c.matmul(&kt)?.to_dtype(DType::F32)? * scale)?;
                let probs = candle_nn::ops::softmax_last_dim(&attn)?.to_dtype(orig_dtype)?;
                chunks.push(probs.matmul(&v)?);
                q_start += q_len;
            }
            Tensor::cat(&chunks, 1)?
        };
        Self::linear(&out, &self.to_out_wt, &self.to_out_b)
    }

    #[cfg(feature = "cuda")]
    fn forward_nthwc_cuda(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b, t, h, w, c) = x.dims5()?;
        let orig_dtype = x.dtype();
        let normed = self.group_norm.forward_nthwc_cuda(x, false)?;
        // Already in [B, T, H, W, C] — zero 5D permute!
        let seq = normed.reshape((b * t, h * w, c))?;
        let proj = self.attn_core(&seq, c, orig_dtype)?.reshape((b, t, h, w, c))?;
        x + proj
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let orig_dtype = x.dtype();
        let normed = self.group_norm.forward(x)?;
        let seq = normed
            .permute((0, 2, 3, 4, 1))?
            .contiguous()?
            .reshape((b * t, h * w, c))?;
        let proj = self.attn_core(&seq, c, orig_dtype)?;
        let proj_5d = proj
            .reshape((b, t, h, w, c))?
            .permute((0, 4, 1, 2, 3))?
            .contiguous()?;
        x + proj_5d
    }
}

/// 3D pixel-shuffle upsampler matching SeedVR2's `Upsample3D` (`upscale_conv` + `conv`).
struct Upsample3D {
    upscale_conv: CausalConv3d,
    conv: CausalConv3d,
    temporal_upsample: bool,
}

impl Upsample3D {
    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        temporal_upsample: bool,
        use_cuda_nthwc: bool,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let upscale_conv = CausalConv3d::load(
            st,
            &format!("{}.upscale_conv", prefix),
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let conv = CausalConv3d::load(
            st,
            &format!("{}.conv", prefix),
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        Ok(Self {
            upscale_conv,
            conv,
            temporal_upsample,
        })
    }

    #[cfg(feature = "cuda")]
    fn forward_nthwc_cuda(
        &self,
        x: &Tensor,
        ws: &Mutex<SeedVR2CudaWorkspace>,
    ) -> CandleResult<Tensor> {
        let (_b, _t, _h, _w, c) = x.dims5()?;
        // Fuse upscale_conv bias directly into pixel_shuffle_3d (saves 12 GB DRAM roundtrip per tile!)
        let up = self.upscale_conv.forward_pointwise_no_bias_cuda(x)?;
        let shuffled = seedvr2_cuda::pixel_shuffle_3d_nthwc(
            &up,
            &self.upscale_conv.bias_1d,
            c,
            self.temporal_upsample,
        )?;
        self.conv.forward_nthwc_cuda(&shuffled, None, ws)
    }

    fn forward(&self, x: &Tensor) -> CandleResult<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let up = self.upscale_conv.forward(x)?;
        let shuffled = if self.temporal_upsample {
            let y = up
                .reshape(&[b, 2, 2, 2, c, t, h, w][..])?
                .permute(&[0, 4, 5, 3, 6, 1, 7, 2][..])?
                .contiguous()?
                .reshape((b, c, t * 2, h * 2, w * 2))?;
            if t * 2 > 2 {
                let head = y.narrow(2, 0, 1)?;
                let tail = y.narrow(2, 2, t * 2 - 2)?;
                Tensor::cat(&[head, tail], 2)?
            } else {
                y.narrow(2, 0, 1)?.contiguous()?
            }
        } else {
            up.reshape(&[b, 2, 2, c, t, h, w][..])?
                .permute(&[0, 3, 4, 5, 1, 6, 2][..])?
                .contiguous()?
                .reshape((b, c, t, h * 2, w * 2))?
        };
        self.conv.forward(&shuffled)
    }
}

struct DownBlock3D {
    resnets: Vec<ResnetBlock3D>,
    downsampler: Option<CausalConv3d>,
}

struct UpBlock3D {
    resnets: Vec<ResnetBlock3D>,
    upsampler: Option<Upsample3D>,
}

/// Complete SeedVR2 3D Causal EMA Video VAE (Encoder + Decoder).
pub struct SeedVR2Vae {
    // Encoder
    enc_conv_in: CausalConv3d,
    enc_down_blocks: Vec<DownBlock3D>,
    enc_mid_res0: ResnetBlock3D,
    enc_mid_attn: MidAttention3D,
    enc_mid_res1: ResnetBlock3D,
    enc_norm_out: GroupNorm3D,
    enc_conv_out: CausalConv3d,

    // Decoder
    dec_conv_in: CausalConv3d,
    dec_mid_res0: ResnetBlock3D,
    dec_mid_attn: MidAttention3D,
    dec_mid_res1: ResnetBlock3D,
    dec_up_blocks: Vec<UpBlock3D>,
    dec_norm_out: GroupNorm3D,
    dec_conv_out: CausalConv3d,

    #[cfg(feature = "cuda")]
    use_cuda_nthwc: bool,
    #[cfg(feature = "cuda")]
    cuda_ws: Mutex<SeedVR2CudaWorkspace>,

    pub scaling_factor: f64,
    pub device: Device,
    pub dtype: DType,
}

impl SeedVR2Vae {
    pub fn load<P: AsRef<Path>>(path: P, device: &Device, dtype: DType) -> CandleResult<Self> {
        let path_ref = path.as_ref();
        if path_ref.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            return Err(candle_core::Error::Msg(format!(
                "SeedVR2 VAE weight policy violation: only .safetensors files are permitted (got {:?})",
                path_ref
            )));
        }
        let st = SafeTensorsFile::open(path_ref)?;

        #[cfg(feature = "cuda")]
        let use_cuda_nthwc = device.is_cuda()
            && dtype == DType::BF16
            && std::env::var("SEEDVR2_VAE_NO_CUSTOM_CUDA").as_deref() != Ok("1");
        #[cfg(not(feature = "cuda"))]
        let use_cuda_nthwc = false;

        if use_cuda_nthwc {
            eprintln!("[SeedVR2 VAE] Custom CUDA NTHWC Winograd+GroupNorm+PixelShuffle kernels ENABLED");
        }

        // --- Encoder ---
        let enc_conv_in = CausalConv3d::load(
            &st,
            "encoder.conv_in",
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let mut enc_down_blocks = Vec::with_capacity(4);
        for i in 0..4 {
            let mut resnets = Vec::with_capacity(2);
            for r in 0..2 {
                let p = format!("encoder.down_blocks.{}.resnets.{}", i, r);
                resnets.push(ResnetBlock3D::load(&st, &p, use_cuda_nthwc, device, dtype)?);
            }
            let ds_prefix = format!("encoder.down_blocks.{}.downsamplers.0.conv", i);
            let downsampler = if st.contains(&format!("{}.weight", ds_prefix)) {
                let stride = if i == 0 { (1, 2, 2) } else { (2, 2, 2) };
                Some(CausalConv3d::load(
                    &st,
                    &ds_prefix,
                    stride,
                    true,
                    use_cuda_nthwc,
                    device,
                    dtype,
                )?)
            } else {
                None
            };
            enc_down_blocks.push(DownBlock3D { resnets, downsampler });
        }
        let enc_mid_res0 = ResnetBlock3D::load(
            &st,
            "encoder.mid_block.resnets.0",
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let enc_mid_attn =
            MidAttention3D::load(&st, "encoder.mid_block.attentions.0", device, dtype)?;
        let enc_mid_res1 = ResnetBlock3D::load(
            &st,
            "encoder.mid_block.resnets.1",
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let enc_norm_out = GroupNorm3D::load(&st, "encoder.conv_norm_out", device, dtype)?;
        let enc_conv_out = CausalConv3d::load(
            &st,
            "encoder.conv_out",
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;

        // --- Decoder ---
        let dec_conv_in = CausalConv3d::load(
            &st,
            "decoder.conv_in",
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let dec_mid_res0 = ResnetBlock3D::load(
            &st,
            "decoder.mid_block.resnets.0",
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let dec_mid_attn =
            MidAttention3D::load(&st, "decoder.mid_block.attentions.0", device, dtype)?;
        let dec_mid_res1 = ResnetBlock3D::load(
            &st,
            "decoder.mid_block.resnets.1",
            use_cuda_nthwc,
            device,
            dtype,
        )?;
        let mut dec_up_blocks = Vec::with_capacity(4);
        for i in 0..4 {
            let mut resnets = Vec::with_capacity(3);
            for r in 0..3 {
                let p = format!("decoder.up_blocks.{}.resnets.{}", i, r);
                resnets.push(ResnetBlock3D::load(&st, &p, use_cuda_nthwc, device, dtype)?);
            }
            let up_prefix = format!("decoder.up_blocks.{}.upsamplers.0", i);
            let upsampler = if st.contains(&format!("{}.upscale_conv.weight", up_prefix)) {
                let temporal_upsample = i < 2;
                Some(Upsample3D::load(
                    &st,
                    &up_prefix,
                    temporal_upsample,
                    use_cuda_nthwc,
                    device,
                    dtype,
                )?)
            } else {
                None
            };
            dec_up_blocks.push(UpBlock3D { resnets, upsampler });
        }
        let dec_norm_out = GroupNorm3D::load(&st, "decoder.conv_norm_out", device, dtype)?;
        let dec_conv_out = CausalConv3d::load(
            &st,
            "decoder.conv_out",
            (1, 1, 1),
            false,
            use_cuda_nthwc,
            device,
            dtype,
        )?;

        Ok(Self {
            enc_conv_in,
            enc_down_blocks,
            enc_mid_res0,
            enc_mid_attn,
            enc_mid_res1,
            enc_norm_out,
            enc_conv_out,
            dec_conv_in,
            dec_mid_res0,
            dec_mid_attn,
            dec_mid_res1,
            dec_up_blocks,
            dec_norm_out,
            dec_conv_out,
            #[cfg(feature = "cuda")]
            use_cuda_nthwc,
            #[cfg(feature = "cuda")]
            cuda_ws: Mutex::new(SeedVR2CudaWorkspace::new()),
            scaling_factor: SEEDVR2_VAE_SCALING_FACTOR,
            device: device.clone(),
            dtype,
        })
    }

    /// Encode video/image tensor `[B, 3, T, H, W]` in `[-1, 1]` to scaled latents `[B, 16, T_lat, H/8, W/8]`.
    pub fn encode(&self, x: &Tensor) -> CandleResult<Tensor> {
        #[cfg(feature = "cuda")]
        if self.use_cuda_nthwc && x.device().is_cuda() {
            let mut h = seedvr2_cuda::ncthw_to_nthwc(&x.to_dtype(self.dtype)?)?;
            h = self.enc_conv_in.forward_nthwc_cuda(&h, None, &self.cuda_ws)?;
            for blk in &self.enc_down_blocks {
                for res in &blk.resnets {
                    h = res.forward_nthwc_cuda(&h, &self.cuda_ws)?;
                }
                if let Some(ds) = &blk.downsampler {
                    h = ds.forward_nthwc_cuda(&h, None, &self.cuda_ws)?;
                }
            }
            h = self.enc_mid_res0.forward_nthwc_cuda(&h, &self.cuda_ws)?;
            h = self.enc_mid_attn.forward_nthwc_cuda(&h)?;
            h = self.enc_mid_res1.forward_nthwc_cuda(&h, &self.cuda_ws)?;
            h = self.enc_norm_out.forward_nthwc_cuda(&h, true)?;
            let moments_nthwc = self.enc_conv_out.forward_nthwc_cuda(&h, None, &self.cuda_ws)?;
            let moments = seedvr2_cuda::nthwc_to_ncthw(&moments_nthwc)?;
            let mean = moments.narrow(1, 0, 16)?.contiguous()?;
            return mean
                .to_dtype(DType::F32)?
                .affine(self.scaling_factor, 0.0)?
                .to_dtype(self.dtype);
        }

        let mut h = self.enc_conv_in.forward(&x.to_dtype(self.dtype)?)?;
        for blk in &self.enc_down_blocks {
            for res in &blk.resnets {
                h = res.forward(&h)?;
            }
            if let Some(ds) = &blk.downsampler {
                h = ds.forward(&h)?;
            }
        }
        h = self.enc_mid_res0.forward(&h)?;
        h = self.enc_mid_attn.forward(&h)?;
        h = self.enc_mid_res1.forward(&h)?;
        h = silu(&self.enc_norm_out.forward(&h)?)?;
        let moments = self.enc_conv_out.forward(&h)?;
        let mean = moments.narrow(1, 0, 16)?.contiguous()?;
        mean.to_dtype(DType::F32)?
            .affine(self.scaling_factor, 0.0)?
            .to_dtype(self.dtype)
    }

    /// Decode scaled latents `[B, 16, T_lat, H/8, W/8]` back to `[B, 3, T, H, W]` in `[-1, 1]`.
    pub fn decode(&self, latents: &Tensor) -> CandleResult<Tensor> {
        let unscaled = latents
            .to_dtype(DType::F32)?
            .affine(1.0 / self.scaling_factor, 0.0)?
            .to_dtype(self.dtype)?;

        #[cfg(feature = "cuda")]
        if self.use_cuda_nthwc && unscaled.device().is_cuda() {
            let mut h = seedvr2_cuda::ncthw_to_nthwc(&unscaled)?;
            h = self.dec_conv_in.forward_nthwc_cuda(&h, None, &self.cuda_ws)?;
            h = self.dec_mid_res0.forward_nthwc_cuda(&h, &self.cuda_ws)?;
            h = self.dec_mid_attn.forward_nthwc_cuda(&h)?;
            h = self.dec_mid_res1.forward_nthwc_cuda(&h, &self.cuda_ws)?;
            for blk in &self.dec_up_blocks {
                for res in &blk.resnets {
                    h = res.forward_nthwc_cuda(&h, &self.cuda_ws)?;
                }
                if let Some(up) = &blk.upsampler {
                    h = up.forward_nthwc_cuda(&h, &self.cuda_ws)?;
                }
            }
            h = self.dec_norm_out.forward_nthwc_cuda(&h, true)?;
            let rgb_nthwc = self.dec_conv_out.forward_nthwc_cuda(&h, None, &self.cuda_ws)?;
            let rgb = seedvr2_cuda::nthwc_to_ncthw(&rgb_nthwc)?;
            return rgb.to_dtype(DType::F32)?.clamp(-1.0, 1.0);
        }

        let mut h = self.dec_conv_in.forward(&unscaled)?;
        h = self.dec_mid_res0.forward(&h)?;
        h = self.dec_mid_attn.forward(&h)?;
        h = self.dec_mid_res1.forward(&h)?;
        for blk in &self.dec_up_blocks {
            for res in &blk.resnets {
                h = res.forward(&h)?;
            }
            if let Some(up) = &blk.upsampler {
                h = up.forward(&h)?;
            }
        }
        h = silu(&self.dec_norm_out.forward(&h)?)?;
        let rgb = self.dec_conv_out.forward(&h)?;
        rgb.to_dtype(DType::F32)?.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seedvr2_vae_rejects_non_safetensors() {
        let err = SeedVR2Vae::load("ema_vae.pth", &Device::Cpu, DType::F32).err();
        assert!(err.is_some());
        assert!(err.unwrap().to_string().contains("safetensors"));
    }

    #[test]
    fn test_causal_conv3d_shapes_and_temporal_stride() -> CandleResult<()> {
        let dev = Device::Cpu;
        let conv = CausalConv3d::from_tensors(
            Tensor::zeros((8, 4, 3, 3, 3), DType::F32, &dev)?,
            Tensor::zeros((8,), DType::F32, &dev)?,
            (2, 2, 2),
            true,
            false,
        )?;
        let x5 = Tensor::zeros((1, 4, 5, 16, 16), DType::F32, &dev)?;
        let y5 = conv.forward(&x5)?;
        assert_eq!(y5.dims5()?, (1, 8, 3, 8, 8));

        let x1 = Tensor::zeros((1, 4, 1, 16, 16), DType::F32, &dev)?;
        let y1 = conv.forward(&x1)?;
        assert_eq!(y1.dims5()?, (1, 8, 1, 8, 8));
        Ok(())
    }

    #[test]
    fn test_upsample3d_temporal_and_spatial_shapes() -> CandleResult<()> {
        let dev = Device::Cpu;
        let up_t = Upsample3D {
            upscale_conv: CausalConv3d::from_tensors(
                Tensor::zeros((32, 4, 1, 1, 1), DType::F32, &dev)?,
                Tensor::zeros((32,), DType::F32, &dev)?,
                (1, 1, 1),
                false,
                false,
            )?,
            conv: CausalConv3d::from_tensors(
                Tensor::zeros((4, 4, 3, 3, 3), DType::F32, &dev)?,
                Tensor::zeros((4,), DType::F32, &dev)?,
                (1, 1, 1),
                false,
                false,
            )?,
            temporal_upsample: true,
        };
        let x = Tensor::zeros((1, 4, 2, 8, 8), DType::F32, &dev)?;
        let y = up_t.forward(&x)?;
        assert_eq!(y.dims5()?, (1, 4, 3, 16, 16));
        Ok(())
    }
}
