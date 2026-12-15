//! Pure-Rust Candle + Custom CUDA PTX + cuBLAS accelerator for the SeedVR2 3D Causal EMA VAE.
//!
//! Operates end-to-end in channel-last `NTHWC` (`[B, T, H, W, C]`, BF16) layout on CUDA devices:
//! - L2-resident 3D-fused Winograd `F(2x2, 3x3)` `CausalConv3d` with pre-transformed filter banks
//!   and direct `cublasGemmStridedBatchedEx` (BF16 TensorCore, FP32 accumulate), plus fused bias
//!   and optional fused residual addition.
//! - Coalesced 1-warp-per-pixel FP64-accumulated per-frame `GroupNorm3D` + optional fused `SiLU`.
//! - Direct cuBLAS GEMM for `1x1x1` pointwise convolutions (`conv_shortcut`, `upscale_conv`).
//! - Strip-chunked causal 3D `im2col` + cuBLAS GEMM for strided downsamplers and `C=3` RGB boundary convs.
//! - Coalesced 3D pixel-shuffle + `remove_head(times=1)` kernel for `Upsample3D`.
//!
//! Zero cuDNN, zero Python, strictly `.safetensors` weights.

use std::sync::Mutex;

use candle_core::cuda_backend::cudarc::cublas::sys::{
    cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType_t,
};
use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::{CudaDevice, CudaStorage, CudaStorageSlice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{DType, Result as CandleResult, Shape, Storage, Tensor};
use half::bf16;

const SEEDVR2_VAE_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/seedvr2_vae.ptx"));
const MODULE_NAME: &str = "seedvr2_vae_kernels";

/// Reusable GPU scratch workspace to avoid per-layer `cudaMalloc`/`cudaFree` overhead.
#[derive(Default)]
pub struct SeedVR2CudaWorkspace {
    v_buf: Option<CudaSlice<bf16>>,
    m_buf: Option<CudaSlice<bf16>>,
    col_buf: Option<CudaSlice<bf16>>,
}

impl SeedVR2CudaWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_v<'a>(&'a mut self, dev: &CudaDevice, elems: usize) -> CandleResult<&'a mut CudaSlice<bf16>> {
        let need_alloc = self.v_buf.as_ref().map(|b| b.len() < elems).unwrap_or(true);
        if need_alloc {
            // SAFETY: Allocates uninitialized device buffer immediately overwritten before read on the active CUDA stream.
            self.v_buf = Some(unsafe { dev.alloc::<bf16>(elems)? });
        }
        Ok(self.v_buf.as_mut().unwrap())
    }

    fn ensure_m<'a>(&'a mut self, dev: &CudaDevice, elems: usize) -> CandleResult<&'a mut CudaSlice<bf16>> {
        let need_alloc = self.m_buf.as_ref().map(|b| b.len() < elems).unwrap_or(true);
        if need_alloc {
            // SAFETY: Allocates uninitialized device buffer immediately overwritten before read on the active CUDA stream.
            self.m_buf = Some(unsafe { dev.alloc::<bf16>(elems)? });
        }
        Ok(self.m_buf.as_mut().unwrap())
    }

    fn ensure_col<'a>(&'a mut self, dev: &CudaDevice, elems: usize) -> CandleResult<&'a mut CudaSlice<bf16>> {
        let need_alloc = self.col_buf.as_ref().map(|b| b.len() < elems).unwrap_or(true);
        if need_alloc {
            // SAFETY: Allocates uninitialized device buffer immediately overwritten before read on the active CUDA stream.
            self.col_buf = Some(unsafe { dev.alloc::<bf16>(elems)? });
        }
        Ok(self.col_buf.as_mut().unwrap())
    }
}

fn ensure_contig_cuda_bf16(t: &Tensor) -> CandleResult<Tensor> {
    if t.dtype() != DType::BF16 {
        return Err(candle_core::Error::Msg(format!(
            "seedvr2_cuda expects BF16 tensor, got {:?}",
            t.dtype()
        )));
    }
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

fn as_bf16_view<'a>(
    guard: &'a Storage,
    start_offset: usize,
    elem_count: usize,
) -> CandleResult<(CudaView<'a, bf16>, &'a CudaDevice)> {
    match guard {
        Storage::Cuda(cs) => match &cs.slice {
            CudaStorageSlice::BF16(slice) => {
                Ok((slice.slice(start_offset..start_offset + elem_count), &cs.device))
            }
            _ => Err(candle_core::Error::Msg("Expected BF16 CudaStorageSlice".into())),
        },
        _ => Err(candle_core::Error::Msg("Expected CUDA Storage".into())),
    }
}

fn wrap_bf16_tensor<S: Into<Shape>>(slice: CudaSlice<bf16>, dev: &CudaDevice, shape: S) -> Tensor {
    let storage = Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone()));
    Tensor::from_storage(storage, shape, BackpropOp::none(), false)
}

/// Row-major `C[b, M, N] = A[b, M, K] @ B[b, K, N]` via cuBLAS BF16 TensorCore (FP32 accumulate).
/// `beta` is 0.0 for overwrite or 1.0 for accumulate.
#[allow(clippy::too_many_arguments)]
unsafe fn cublas_bf16_strided_batched_gemm(
    dev: &CudaDevice,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    a_ptr: u64,
    stride_a: i64,
    b_ptr: u64,
    stride_b: i64,
    c_ptr: u64,
    stride_c: i64,
    beta: f32,
) -> CandleResult<()> {
    let cublas = dev.cublas_handle();
    let alpha: f32 = 1.0;
    // Row-major C[M,N] = A[M,K] * B[K,N]  <=>  Col-major C^T[N,M] = B^T[N,K] * A^T[K,M]
    candle_core::cuda_backend::cudarc::cublas::result::gemm_strided_batched_ex(
        *cublas.handle(),
        cublasOperation_t::CUBLAS_OP_N,
        cublasOperation_t::CUBLAS_OP_N,
        n as i32,
        m as i32,
        k as i32,
        (&alpha) as *const f32 as *const _,
        b_ptr as *const _,
        cudaDataType_t::CUDA_R_16BF,
        n as i32,
        stride_b as std::os::raw::c_longlong,
        a_ptr as *const _,
        cudaDataType_t::CUDA_R_16BF,
        k as i32,
        stride_a as std::os::raw::c_longlong,
        (&beta) as *const f32 as *const _,
        c_ptr as *mut _,
        cudaDataType_t::CUDA_R_16BF,
        n as i32,
        stride_c as std::os::raw::c_longlong,
        batch as i32,
        cublasComputeType_t::CUBLAS_COMPUTE_32F,
        cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    .w()
    .map_err(candle_core::Error::from)
}

// ---------------------------------------------------------------------------
// 1. Layout Conversions: [B, C, T, H, W] <-> [B, T, H, W, C]
// ---------------------------------------------------------------------------

pub fn ncthw_to_nthwc(x: &Tensor) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let (b, c, t, h, w) = x.dims5()?;
    let elem_count = b * c * t * h * w;
    let (storage, layout) = x.storage_and_layout();
    let (src_v, dev) = as_bf16_view(&storage, layout.start_offset(), elem_count)?;
    // SAFETY: Buffer sized for exact element count and written completely by the launched kernel below.
    let out = unsafe { dev.alloc::<bf16>(elem_count)? };
    let func = dev.get_or_load_custom_func("ncthw_to_nthwc_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let grid_x = ((elem_count + 255) / 256).min(65535) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (bi, ci, ti, hi, wi) = (b as i32, c as i32, t as i32, h as i32, w as i32);
    let mut builder = func.builder();
    builder.arg(&src_v);
    builder.arg(&out);
    builder.arg(&bi);
    builder.arg(&ci);
    builder.arg(&ti);
    builder.arg(&hi);
    builder.arg(&wi);
    // SAFETY: All device pointers belong to `dev` with matching element bounds and scalar grid dimensions.
    unsafe { builder.launch(cfg) }.w()?;
    Ok(wrap_bf16_tensor(out, dev, (b, t, h, w, c)))
}

pub fn nthwc_to_ncthw(x: &Tensor) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let (b, t, h, w, c) = x.dims5()?;
    let elem_count = b * t * h * w * c;
    let (storage, layout) = x.storage_and_layout();
    let (src_v, dev) = as_bf16_view(&storage, layout.start_offset(), elem_count)?;
    // SAFETY: Buffer sized for exact element count and written completely by the launched kernel below.
    let out = unsafe { dev.alloc::<bf16>(elem_count)? };
    let func = dev.get_or_load_custom_func("nthwc_to_ncthw_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let grid_x = ((elem_count + 255) / 256).min(65535) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (bi, ci, ti, hi, wi) = (b as i32, c as i32, t as i32, h as i32, w as i32);
    let mut builder = func.builder();
    builder.arg(&src_v);
    builder.arg(&out);
    builder.arg(&bi);
    builder.arg(&ci);
    builder.arg(&ti);
    builder.arg(&hi);
    builder.arg(&wi);
    // SAFETY: All device pointers belong to `dev` with matching element bounds and scalar grid dimensions.
    unsafe { builder.launch(cfg) }.w()?;
    Ok(wrap_bf16_tensor(out, dev, (b, c, t, h, w)))
}

// ---------------------------------------------------------------------------
// 2. Coalesced Per-Frame 2D GroupNorm3D (+ Optional Fused SiLU) on NTHWC
// ---------------------------------------------------------------------------

pub fn group_norm_silu_nthwc(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
    apply_silu: bool,
) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let weight = ensure_contig_cuda_bf16(weight)?;
    let bias = ensure_contig_cuda_bf16(bias)?;
    let (b, t, h, w, c) = x.dims5()?;
    if c % 32 != 0 {
        return Err(candle_core::Error::Msg(format!(
            "group_norm_silu_nthwc requires C % 32 == 0, got C={}",
            c
        )));
    }
    let hw = h * w;
    let batch_elems = t * hw * c;
    let total_elems = b * batch_elems;

    let (x_st, x_l) = x.storage_and_layout();
    let (w_st, w_l) = weight.storage_and_layout();
    let (b_st, b_l) = bias.storage_and_layout();
    let (x_v, dev) = as_bf16_view(&x_st, x_l.start_offset(), total_elems)?;
    let (w_v, _) = as_bf16_view(&w_st, w_l.start_offset(), c)?;
    let (b_v, _) = as_bf16_view(&b_st, b_l.start_offset(), c)?;

    // SAFETY: Buffer sized for `total_elems` and overwritten by `gn_nthwc_apply_g32_bf16`.
    let out = unsafe { dev.alloc::<bf16>(total_elems)? };
    let stats_fn =
        dev.get_or_load_custom_func("gn_nthwc_stats_g32_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let apply_fn =
        dev.get_or_load_custom_func("gn_nthwc_apply_g32_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;

    let ti = t as i32;
    let hwi = hw as i32;
    let ci = c as i32;
    let silu_flag: i32 = if apply_silu { 1 } else { 0 };
    let stats_blocks_x = ((hw + 7) / 8).clamp(1, 96) as u32;
    let apply_blocks_x = if c % 4 == 0 && c <= 1024 {
        ((hw * (c / 4) + 255) / 256).clamp(1, 512) as u32
    } else {
        ((hw * c + 255) / 256).clamp(1, 512) as u32
    };

    for bi in 0..b {
        let off = bi * batch_elems;
        let x_b = x_v.slice(off..off + batch_elems);
        let out_b = out.slice(off..off + batch_elems);
        let stats = dev.alloc_zeros::<f64>(t * 32 * 2)?;

        let cfg_stats = LaunchConfig {
            grid_dim: (stats_blocks_x, t as u32, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut b1 = stats_fn.builder();
        b1.arg(&x_b);
        b1.arg(&stats);
        b1.arg(&ti);
        b1.arg(&hwi);
        b1.arg(&ci);
        // SAFETY: Validated device views & stats workspace on active CUDA stream.
        unsafe { b1.launch(cfg_stats) }.w()?;

        let cfg_apply = LaunchConfig {
            grid_dim: (apply_blocks_x, t as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b2 = apply_fn.builder();
        b2.arg(&x_b);
        b2.arg(&stats);
        b2.arg(&w_v);
        b2.arg(&b_v);
        b2.arg(&out_b);
        b2.arg(&ti);
        b2.arg(&hwi);
        b2.arg(&ci);
        b2.arg(&eps);
        b2.arg(&silu_flag);
        // SAFETY: Validated device views & output slice on active CUDA stream.
        unsafe { b2.launch(cfg_apply) }.w()?;
    }

    Ok(wrap_bf16_tensor(out, dev, (b, t, h, w, c)))
}

// ---------------------------------------------------------------------------
// 3. Winograd F(2x2, 3x3) 3D-Fused CausalConv3d on NTHWC
// ---------------------------------------------------------------------------

/// Pre-transforms `[C_out, C_in, kt, 3, 3]` BF16 weights into Winograd domain:
/// - `u_3d`: `[16, kt * C_in, C_out]`
/// - `u_sum`: `Some([16, C_in, C_out])` when `kt > 1` (for fast causal frame-0 evaluation)
pub fn wino_pretransform_filters(weight: &Tensor) -> CandleResult<(Tensor, Option<Tensor>)> {
    let weight = ensure_contig_cuda_bf16(weight)?;
    let (c_out, c_in, kt, kh, kw) = weight.dims5()?;
    if kh != 3 || kw != 3 {
        return Err(candle_core::Error::Msg(format!(
            "Winograd F(2x2, 3x3) requires 3x3 spatial kernel, got {}x{}",
            kh, kw
        )));
    }
    let w_elems = c_out * c_in * kt * 9;
    let (w_st, w_l) = weight.storage_and_layout();
    let (w_v, dev) = as_bf16_view(&w_st, w_l.start_offset(), w_elems)?;

    let u3d_elems = 16 * kt * c_in * c_out;
    // SAFETY: Buffer sized for Winograd filter domain elements and fully written by `wino_filter_3d_bf16`.
    let u_3d = unsafe { dev.alloc::<bf16>(u3d_elems)? };
    let fn_3d = dev.get_or_load_custom_func("wino_filter_3d_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let tot_3d = (c_out * c_in * kt) as u32;
    let cfg_3d = LaunchConfig {
        grid_dim: ((tot_3d + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (co_i, ci_i, kt_i) = (c_out as i32, c_in as i32, kt as i32);
    let mut b1 = fn_3d.builder();
    b1.arg(&w_v);
    b1.arg(&u_3d);
    b1.arg(&co_i);
    b1.arg(&ci_i);
    b1.arg(&kt_i);
    // SAFETY: Device buffers match `c_out * c_in * kt` and Winograd output dimensions.
    unsafe { b1.launch(cfg_3d) }.w()?;
    let u_3d_tensor = wrap_bf16_tensor(u_3d, dev, (16, kt * c_in, c_out));

    let u_sum_tensor = if kt > 1 {
        let usum_elems = 16 * c_in * c_out;
        // SAFETY: Buffer sized for Winograd frame-0 sum filter and fully written by `wino_filter_sum_bf16`.
        let u_sum = unsafe { dev.alloc::<bf16>(usum_elems)? };
        let fn_sum =
            dev.get_or_load_custom_func("wino_filter_sum_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
        let tot_sum = (c_out * c_in) as u32;
        let cfg_sum = LaunchConfig {
            grid_dim: ((tot_sum + 255) / 256, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b2 = fn_sum.builder();
        b2.arg(&w_v);
        b2.arg(&u_sum);
        b2.arg(&co_i);
        b2.arg(&ci_i);
        b2.arg(&kt_i);
        // SAFETY: Device buffers match `c_out * c_in` and `u_sum` dimensions.
        unsafe { b2.launch(cfg_sum) }.w()?;
        Some(wrap_bf16_tensor(u_sum, dev, (16, c_in, c_out)))
    } else {
        None
    };

    Ok((u_3d_tensor, u_sum_tensor))
}

#[allow(clippy::too_many_arguments)]
pub fn wino_causal_conv3d_nthwc(
    x: &Tensor,
    u_3d: &Tensor,
    u_sum: Option<&Tensor>,
    bias: &Tensor,
    residual: Option<&Tensor>,
    kt: usize,
    c_out: usize,
    causal_pad_head: bool,
    ws: &Mutex<SeedVR2CudaWorkspace>,
) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let bias = ensure_contig_cuda_bf16(bias)?;
    let residual_c = match residual {
        Some(r) => Some(ensure_contig_cuda_bf16(r)?),
        None => None,
    };
    let (b, t, h, w, c_in) = x.dims5()?;
    if c_in % 4 != 0 || c_out % 4 != 0 {
        return Err(candle_core::Error::Msg(format!(
            "wino_causal_conv3d_nthwc requires C_in,C_out % 4 == 0, got {}->{}",
            c_in, c_out
        )));
    }

    let pad_t = if causal_pad_head { kt.saturating_sub(1) } else { 0 };
    let t_out = if causal_pad_head { t } else { t + 1 - kt };

    let h_tiles = (h + 1) / 2;
    let w_tiles = (w + 1) / 2;
    let total_tiles = h_tiles * w_tiles;
    // Dynamically choose 1D tile chunk size so V + M <= ~18 MB (100% L2-resident on GB10 even at 1920/4K!).
    let elems_per_tile = 16 * (kt * c_in + c_out);
    let max_strip_tiles = (9_000_000 / elems_per_tile.max(1))
        .max(256)
        .min(total_tiles.max(1));

    let x_batch_elems = t * h * w * c_in;
    let y_batch_elems = t_out * h * w * c_out;

    let (x_st, x_l) = x.storage_and_layout();
    let (u3_st, u3_l) = u_3d.storage_and_layout();
    let (b_st, b_l) = bias.storage_and_layout();
    let (x_v, dev) = as_bf16_view(&x_st, x_l.start_offset(), b * x_batch_elems)?;
    let (u3_v, _) = as_bf16_view(&u3_st, u3_l.start_offset(), 16 * kt * c_in * c_out)?;
    let (b_v, _) = as_bf16_view(&b_st, b_l.start_offset(), c_out)?;

    let usum_guard = u_sum.map(|u| u.storage_and_layout());
    let usum_v = match &usum_guard {
        Some((st, l)) => Some(as_bf16_view(st, l.start_offset(), 16 * c_in * c_out)?.0),
        None => None,
    };

    let res_guard = residual_c.as_ref().map(|r| r.storage_and_layout());
    let res_v = match &res_guard {
        Some((st, l)) => Some(as_bf16_view(st, l.start_offset(), b * y_batch_elems)?.0),
        None => None,
    };

    let out = unsafe { dev.alloc::<bf16>(b * y_batch_elems)? };
    let in_fn =
        dev.get_or_load_custom_func("wino_input_3d_vec4_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let out_fn =
        dev.get_or_load_custom_func("wino_output_3d_vec4_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;

    let mut ws_lock = ws
        .lock()
        .map_err(|_| candle_core::Error::Msg("SeedVR2CudaWorkspace lock poisoned".into()))?;
    let ws_ref = &mut *ws_lock;
    let v_needed = 16 * max_strip_tiles * kt * c_in;
    let m_needed = 16 * max_strip_tiles * c_out;
    let _ = ws_ref.ensure_v(dev, v_needed)?;
    let _ = ws_ref.ensure_m(dev, m_needed)?;
    let v_buf = ws_ref.v_buf.as_mut().unwrap();
    let m_buf = ws_ref.m_buf.as_mut().unwrap();

    let stream = dev.cuda_stream();
    let (ti, hi, wi, ci_i, co_i, pad_t_i, w_tiles_i) = (
        t as i32,
        h as i32,
        w as i32,
        c_in as i32,
        c_out as i32,
        pad_t as i32,
        w_tiles as i32,
    );
    let thr_in = ((c_in / 4).min(128).max(1)) as u32;
    let thr_out = ((c_out / 4).min(128).max(1)) as u32;
    let has_res_i: i32 = if res_v.is_some() { 1 } else { 0 };

    for bi in 0..b {
        let x_b = x_v.slice(bi * x_batch_elems..(bi + 1) * x_batch_elems);
        let y_b = out.slice(bi * y_batch_elems..(bi + 1) * y_batch_elems);
        let r_b = match &res_v {
            Some(rv) => rv.slice(bi * y_batch_elems..(bi + 1) * y_batch_elems),
            None => out.slice(bi * y_batch_elems..(bi + 1) * y_batch_elems),
        };

        for to in 0..t_out {
            let use_sum = causal_pad_head && to == 0 && usum_v.is_some();
            let kt_eff = if use_sum { 1 } else { kt };
            let kt_eff_i = kt_eff as i32;
            let k_dim = kt_eff * c_in;
            let u_active = if use_sum { usum_v.as_ref().unwrap() } else { &u3_v };
            let to_i = to as i32;

            let mut tile_start = 0usize;
            while tile_start < total_tiles {
                let strip_tiles = (total_tiles - tile_start).min(max_strip_tiles);
                let tile_start_i = tile_start as i32;
                let strip_tiles_i = strip_tiles as i32;

                // 1. Input transform -> V[16, strip_tiles, kt_eff * C_in]
                let cfg_in = LaunchConfig {
                    grid_dim: (strip_tiles as u32, kt_eff as u32, 1),
                    block_dim: (thr_in, 1, 1),
                    shared_mem_bytes: 0,
                };
                {
                    let mut b_in = in_fn.builder();
                    b_in.arg(&x_b);
                    b_in.arg(&*v_buf);
                    b_in.arg(&ti);
                    b_in.arg(&hi);
                    b_in.arg(&wi);
                    b_in.arg(&ci_i);
                    b_in.arg(&pad_t_i);
                    b_in.arg(&kt_eff_i);
                    b_in.arg(&to_i);
                    b_in.arg(&tile_start_i);
                    b_in.arg(&strip_tiles_i);
                    b_in.arg(&w_tiles_i);
                    // SAFETY: Workspace buffers `v_buf` and `x_b` are bounds-checked for `strip_tiles * k_dim`.
                    unsafe { b_in.launch(cfg_in) }.w()?;
                }

                // 2. 16-batched cuBLAS BF16 TensorCore GEMM: M[16, strip_tiles, C_out] = V @ U
                {
                    let (v_ptr, _gv) = v_buf.device_ptr(&stream);
                    let (u_ptr, _gu) = u_active.device_ptr(&stream);
                    let (m_ptr, _gm) = m_buf.device_ptr_mut(&stream);
                    // SAFETY: `v_ptr`, `u_ptr`, `m_ptr` stay pinned by sync guards on `stream` for the 16-batched GEMM.
                    unsafe {
                        cublas_bf16_strided_batched_gemm(
                            dev,
                            16,
                            strip_tiles,
                            c_out,
                            k_dim,
                            v_ptr,
                            (strip_tiles * k_dim) as i64,
                            u_ptr,
                            (k_dim * c_out) as i64,
                            m_ptr,
                            (strip_tiles * c_out) as i64,
                            0.0,
                        )?;
                    }
                }

                // 3. Output transform + bias (+ optional residual) -> Y
                let cfg_out = LaunchConfig {
                    grid_dim: (strip_tiles as u32, 1, 1),
                    block_dim: (thr_out, 1, 1),
                    shared_mem_bytes: 0,
                };
                {
                    let mut b_out = out_fn.builder();
                    b_out.arg(&*m_buf);
                    b_out.arg(&b_v);
                    b_out.arg(&r_b);
                    b_out.arg(&has_res_i);
                    b_out.arg(&y_b);
                    b_out.arg(&hi);
                    b_out.arg(&wi);
                    b_out.arg(&co_i);
                    b_out.arg(&to_i);
                    b_out.arg(&tile_start_i);
                    b_out.arg(&strip_tiles_i);
                    b_out.arg(&w_tiles_i);
                    // SAFETY: `m_buf`, `b_v`, `r_b`, and `y_b` satisfy tile strip dimensions on `dev`.
                    unsafe { b_out.launch(cfg_out) }.w()?;
                }

                tile_start += strip_tiles;
            }
        }
    }

    Ok(wrap_bf16_tensor(out, dev, (b, t_out, h, w, c_out)))
}

// ---------------------------------------------------------------------------
// 4. Direct 1x1x1 Pointwise Conv on NTHWC (Single cuBLAS GEMM + Fused Bias/Residual)
// ---------------------------------------------------------------------------

pub fn pointwise_1x1x1_nthwc(
    x: &Tensor,
    w_t: &Tensor, // [C_in, C_out] BF16
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let w_t = ensure_contig_cuda_bf16(w_t)?;
    let bias_c = match bias {
        Some(b) => Some(ensure_contig_cuda_bf16(b)?),
        None => None,
    };
    let residual_c = match residual {
        Some(r) => Some(ensure_contig_cuda_bf16(r)?),
        None => None,
    };

    let (b, t, h, w, c_in) = x.dims5()?;
    let (w_ci, c_out) = w_t.dims2()?;
    if w_ci != c_in {
        return Err(candle_core::Error::Msg(format!(
            "pointwise_1x1x1 C_in mismatch: x={} vs w={}",
            c_in, w_ci
        )));
    }
    let total_pixels = b * t * h * w;
    let (x_st, x_l) = x.storage_and_layout();
    let (w_st, w_l) = w_t.storage_and_layout();
    let (x_v, dev) = as_bf16_view(&x_st, x_l.start_offset(), total_pixels * c_in)?;
    let (w_v, _) = as_bf16_view(&w_st, w_l.start_offset(), c_in * c_out)?;

    // SAFETY: Buffer sized for exact `total_pixels * c_out` elements written by cuBLAS GEMM below.
    let mut out = unsafe { dev.alloc::<bf16>(total_pixels * c_out)? };
    let stream = dev.cuda_stream();
    {
        let (x_ptr, _gx) = x_v.device_ptr(&stream);
        let (w_ptr, _gw) = w_v.device_ptr(&stream);
        let (o_ptr, _go) = out.device_ptr_mut(&stream);
        // SAFETY: Device pointers are guarded on `stream` and sized for `(total_pixels, c_in) x (c_in, c_out)`.
        unsafe {
            cublas_bf16_strided_batched_gemm(
                dev,
                1,
                total_pixels,
                c_out,
                c_in,
                x_ptr,
                0,
                w_ptr,
                0,
                o_ptr,
                0,
                0.0,
            )?;
        }
    }

    if let Some(bias_t) = &bias_c {
        let (b_st, b_l) = bias_t.storage_and_layout();
        let (b_v, _) = as_bf16_view(&b_st, b_l.start_offset(), c_out)?;
        let res_guard = residual_c.as_ref().map(|r| r.storage_and_layout());
        let res_v = match &res_guard {
            Some((st, l)) => Some(as_bf16_view(st, l.start_offset(), total_pixels * c_out)?.0),
            None => None,
        };
        let bias_fn =
            dev.get_or_load_custom_func("add_bias_residual_nthwc_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
        let work_items = if c_out % 4 == 0 {
            total_pixels * (c_out / 4)
        } else {
            total_pixels * c_out
        };
        let grid_x = ((work_items + 255) / 256).min(65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let has_res_i: i32 = if res_v.is_some() { 1 } else { 0 };
        let out_view = out.slice(..);
        let r_view = match &res_v {
            Some(rv) => rv.slice(..),
            None => out.slice(..),
        };
        let tot_pix_u64 = total_pixels as u64;
        let co_i = c_out as i32;
        let mut bld = bias_fn.builder();
        bld.arg(&out_view);
        bld.arg(&b_v);
        bld.arg(&r_view);
        bld.arg(&has_res_i);
        bld.arg(&out);
        bld.arg(&tot_pix_u64);
        bld.arg(&co_i);
        // SAFETY: Output view and bias/residual tensors match `total_pixels * c_out`.
        unsafe { bld.launch(cfg) }.w()?;
    }

    Ok(wrap_bf16_tensor(out, dev, (b, t, h, w, c_out)))
}

// ---------------------------------------------------------------------------
// 5. General Strip-Chunked Causal 3D Im2Col + cuBLAS GEMM on NTHWC
//    Handles downsamplers (stride > 1, asymmetric pad) & RGB boundary convs (C=3).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn im2col_causal_conv3d_nthwc(
    x: &Tensor,
    w_im2col: &Tensor,             // [kt * kh * kw * C_in, C_out]
    w_im2col_sum: Option<&Tensor>, // [kh * kw * C_in, C_out]
    bias: &Tensor,
    residual: Option<&Tensor>,
    kt: usize,
    kh: usize,
    kw: usize,
    stride: (usize, usize, usize),
    asymmetric_spatial_pad: bool,
    causal_pad_head: bool,
    ws: &Mutex<SeedVR2CudaWorkspace>,
) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let w_im2col = ensure_contig_cuda_bf16(w_im2col)?;
    let bias = ensure_contig_cuda_bf16(bias)?;
    let residual_c = match residual {
        Some(r) => Some(ensure_contig_cuda_bf16(r)?),
        None => None,
    };

    let (b, t, h, w, c_in) = x.dims5()?;
    let (k_full, c_out) = w_im2col.dims2()?;
    let expected_k = kt * kh * kw * c_in;
    if k_full != expected_k {
        return Err(candle_core::Error::Msg(format!(
            "im2col_causal_conv3d K mismatch: got {}, expected {}",
            k_full, expected_k
        )));
    }

    let (stride_t, stride_h, stride_w) = stride;
    let pad_t = if causal_pad_head { kt.saturating_sub(1) } else { 0 };
    let t_out = if stride_t == 1 {
        if causal_pad_head { t } else { t + 1 - kt }
    } else {
        (t + pad_t - kt) / stride_t + 1
    };
    let (pad_h_top, pad_w_left, h_out, w_out) = if asymmetric_spatial_pad {
        (0usize, 0usize, (h + 1 - kh) / stride_h + 1, (w + 1 - kw) / stride_w + 1)
    } else {
        let ph = kh / 2;
        let pw = kw / 2;
        (
            ph,
            pw,
            (h + 2 * ph - kh) / stride_h + 1,
            (w + 2 * pw - kw) / stride_w + 1,
        )
    };

    // Strip size target ~16 MB (8M bf16 elements) for L2 residency!
    let elems_per_row = (w_out * expected_k).max(1);
    let strip_h = (8_000_000 / elems_per_row).clamp(1, h_out);
    let max_col_elems = strip_h * w_out * expected_k;

    let x_batch_elems = t * h * w * c_in;
    let y_batch_elems = t_out * h_out * w_out * c_out;

    let (x_st, x_l) = x.storage_and_layout();
    let (w_st, w_l) = w_im2col.storage_and_layout();
    let (b_st, b_l) = bias.storage_and_layout();
    let (x_v, dev) = as_bf16_view(&x_st, x_l.start_offset(), b * x_batch_elems)?;
    let (w_v, _) = as_bf16_view(&w_st, w_l.start_offset(), expected_k * c_out)?;
    let (b_v, _) = as_bf16_view(&b_st, b_l.start_offset(), c_out)?;

    let wsum_guard = w_im2col_sum.map(|ws_t| ws_t.storage_and_layout());
    let wsum_v = match &wsum_guard {
        Some((st, l)) => Some(as_bf16_view(st, l.start_offset(), kh * kw * c_in * c_out)?.0),
        None => None,
    };

    let res_guard = residual_c.as_ref().map(|r| r.storage_and_layout());
    let res_v = match &res_guard {
        Some((st, l)) => Some(as_bf16_view(st, l.start_offset(), b * y_batch_elems)?.0),
        None => None,
    };

    // SAFETY: Caller verified `b * y_batch_elems` matches output shape on `dev`; kernel writes all elements before returning.
    let mut out = unsafe { dev.alloc::<bf16>(b * y_batch_elems)? };
    let im2col_fn =
        dev.get_or_load_custom_func("im2col_causal3d_nthwc_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;
    let bias_fn =
        dev.get_or_load_custom_func("add_bias_residual_nthwc_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;

    let mut ws_lock = ws
        .lock()
        .map_err(|_| candle_core::Error::Msg("SeedVR2CudaWorkspace lock poisoned".into()))?;
    let col_buf = ws_lock.ensure_col(dev, max_col_elems)?;

    let stream = dev.cuda_stream();
    let (ti, hi, wi, ci_i) = (t as i32, h as i32, w as i32, c_in as i32);
    let (pad_t_i, kh_i, kw_i) = (pad_t as i32, kh as i32, kw as i32);
    let (st_i, sh_i, sw_i) = (stride_t as i32, stride_h as i32, stride_w as i32);
    let (pht_i, pwl_i, w_out_i) = (pad_h_top as i32, pad_w_left as i32, w_out as i32);

    for bi in 0..b {
        let x_b = x_v.slice(bi * x_batch_elems..(bi + 1) * x_batch_elems);
        for to in 0..t_out {
            let t_start = to * stride_t;
            let use_sum = causal_pad_head && t_start == 0 && wsum_v.is_some();
            let kt_eff = if use_sum { 1 } else { kt };
            let kt_eff_i = kt_eff as i32;
            let k_dim = kt_eff * kh * kw * c_in;
            let w_active = if use_sum { wsum_v.as_ref().unwrap() } else { &w_v };
            let to_i = to as i32;

            let mut ho_start = 0usize;
            while ho_start < h_out {
                let sh_cur = (h_out - ho_start).min(strip_h);
                let strip_pix = sh_cur * w_out;
                let col_elems = strip_pix * k_dim;
                let ho_start_i = ho_start as i32;
                let sh_cur_i = sh_cur as i32;

                let grid_x = ((col_elems + 255) / 256).min(65535) as u32;
                let cfg = LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                {
                    let mut bld = im2col_fn.builder();
                    bld.arg(&x_b);
                    bld.arg(&*col_buf);
                    bld.arg(&ti);
                    bld.arg(&hi);
                    bld.arg(&wi);
                    bld.arg(&ci_i);
                    bld.arg(&pad_t_i);
                    bld.arg(&kt_eff_i);
                    bld.arg(&kh_i);
                    bld.arg(&kw_i);
                    bld.arg(&st_i);
                    bld.arg(&sh_i);
                    bld.arg(&sw_i);
                    bld.arg(&pht_i);
                    bld.arg(&pwl_i);
                    bld.arg(&to_i);
                    bld.arg(&ho_start_i);
                    bld.arg(&sh_cur_i);
                    bld.arg(&w_out_i);
                    // SAFETY: `col_buf` holds `strip_pix * k_dim` elements and `x_b` holds input frame strip.
                    unsafe { bld.launch(cfg) }.w()?;
                }

                let y_off = bi * y_batch_elems + ((to * h_out + ho_start) * w_out) * c_out;
                let mut y_strip = out.slice_mut(y_off..y_off + strip_pix * c_out);
                {
                    let (col_ptr, _gc) = col_buf.device_ptr(&stream);
                    let (w_ptr, _gw) = w_active.device_ptr(&stream);
                    let (y_ptr, _gy) = y_strip.device_ptr_mut(&stream);
                    // SAFETY: Pointers remain valid across the cuBLAS call and match `strip_pix x k_dim x c_out`.
                    unsafe {
                        cublas_bf16_strided_batched_gemm(
                            dev,
                            1,
                            strip_pix,
                            c_out,
                            k_dim,
                            col_ptr,
                            0,
                            w_ptr,
                            0,
                            y_ptr,
                            0,
                            0.0,
                        )?;
                    }
                }

                ho_start += sh_cur;
            }
        }
    }

    // Apply bias (+ optional residual) in-place across entire output tensor
    let total_pixels = b * t_out * h_out * w_out;
    let work_items = if c_out % 4 == 0 {
        total_pixels * (c_out / 4)
    } else {
        total_pixels * c_out
    };
    let grid_x = ((work_items + 255) / 256).min(65535) as u32;
    let cfg_b = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let has_res_i: i32 = if res_v.is_some() { 1 } else { 0 };
    let out_view = out.slice(..);
    let r_view = match &res_v {
        Some(rv) => rv.slice(..),
        None => out.slice(..),
    };
    let tot_pix_u64 = total_pixels as u64;
    let co_i = c_out as i32;
    let mut bld = bias_fn.builder();
    bld.arg(&out_view);
    bld.arg(&b_v);
    bld.arg(&r_view);
    bld.arg(&has_res_i);
    bld.arg(&out);
    bld.arg(&tot_pix_u64);
    bld.arg(&co_i);
    // SAFETY: `out_view` and bias/residual views share identical element count.
    unsafe { bld.launch(cfg_b) }.w()?;

    Ok(wrap_bf16_tensor(out, dev, (b, t_out, h_out, w_out, c_out)))
}

// ---------------------------------------------------------------------------
// 6. 3D Pixel-Shuffle + remove_head(times=1) on NTHWC
// ---------------------------------------------------------------------------

pub fn pixel_shuffle_3d_nthwc(
    x: &Tensor,
    bias: &Tensor,
    c_out: usize,
    temporal_upsample: bool,
    remove_head: bool,
) -> CandleResult<Tensor> {
    let x = ensure_contig_cuda_bf16(x)?;
    let bias = ensure_contig_cuda_bf16(bias)?;
    let (b, t_in, h_in, w_in, c_in) = x.dims5()?;
    let expected_c_in = if temporal_upsample { 8 * c_out } else { 4 * c_out };
    if c_in != expected_c_in {
        return Err(candle_core::Error::Msg(format!(
            "pixel_shuffle_3d_nthwc expected C_in={}, got {}",
            expected_c_in, c_in
        )));
    }
    let t_out = if temporal_upsample {
        if remove_head {
            if t_in * 2 > 2 {
                t_in * 2 - 1
            } else {
                1
            }
        } else {
            t_in * 2
        }
    } else {
        t_in
    };
    let h_out = h_in * 2;
    let w_out = w_in * 2;
    let in_batch_elems = t_in * h_in * w_in * c_in;
    let out_batch_elems = t_out * h_out * w_out * c_out;

    let (x_st, x_l) = x.storage_and_layout();
    let (b_st, b_l) = bias.storage_and_layout();
    let (x_v, dev) = as_bf16_view(&x_st, x_l.start_offset(), b * in_batch_elems)?;
    let (b_v, _) = as_bf16_view(&b_st, b_l.start_offset(), c_in)?;
    // SAFETY: Allocates exact `b * out_batch_elems` elements overwritten by pixel_shuffle kernel.
    let out = unsafe { dev.alloc::<bf16>(b * out_batch_elems)? };
    let func =
        dev.get_or_load_custom_func("pixel_shuffle_3d_nthwc_bf16", MODULE_NAME, SEEDVR2_VAE_PTX)?;

    let work_items = if c_out % 4 == 0 {
        out_batch_elems / 4
    } else {
        out_batch_elems
    };
    let grid_x = ((work_items + 255) / 256).min(65535) as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (ti_i, hi_i, wi_i, co_i, temp_i, rem_i) = (
        t_in as i32,
        h_in as i32,
        w_in as i32,
        c_out as i32,
        if temporal_upsample { 1 } else { 0 },
        if remove_head { 1 } else { 0 },
    );

    for bi in 0..b {
        let x_b = x_v.slice(bi * in_batch_elems..(bi + 1) * in_batch_elems);
        let y_b = out.slice(bi * out_batch_elems..(bi + 1) * out_batch_elems);
        let mut bld = func.builder();
        bld.arg(&x_b);
        bld.arg(&b_v);
        bld.arg(&y_b);
        bld.arg(&ti_i);
        bld.arg(&hi_i);
        bld.arg(&wi_i);
        bld.arg(&co_i);
        bld.arg(&temp_i);
        bld.arg(&rem_i);
        // SAFETY: Input/output views match batch slices `in_batch_elems` / `out_batch_elems`.
        unsafe { bld.launch(cfg) }.w()?;
    }

    Ok(wrap_bf16_tensor(out, dev, (b, t_out, h_out, w_out, c_out)))
}
