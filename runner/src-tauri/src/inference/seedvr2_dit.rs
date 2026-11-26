//! Pure-Rust Candle implementation of the SeedVR2 Native Diffusion Transformer (NaDiT).
//!
//! Supports all official `Comfy-Org/SeedVR2` `.safetensors` variants natively without Python:
//! - **SeedVR2-3B** (`vid_dim=2560`, `heads=20`, `head_dim=128`, `32` layers = `10` dual-stream MMDiT + `22` single-stream, SwiGLU MLP, `rope_freqs=21`)
//! - **SeedVR2-7B / 7B-sharp** (`vid_dim=3072`, `heads=24`, `head_dim=128`, `36` dual-stream MMDiT layers, GELU MLP, `rope_freqs=10`)
//! - Precisions: `FP16`, `BF16`, `FP8 (F8_E4M3)`, and `INT8 ConvRot` (`comfy_quant` + `weight` I8 + `weight_scale` F32 with Walsh-Hadamard activation rotation via `crate::inference::hadamard`).
//! - Uses the bundled `positive_conditioning` (`[58, 5120]`) tensor directly inside the `.safetensors` checkpoint (zero external text encoder required).

use std::path::Path;

use candle_core::{DType, Device, IndexOp, Result as CandleResult, Tensor, D};

use crate::inference::hadamard::{build_hadamard_matrix, rotate_activation};
use crate::inference::safetensors_loader::SafeTensorsFile;

const CONVROT_GROUP_SIZE: usize = 256;
const NORM_EPS: f64 = 1e-5;

// ---------------------------------------------------------------------------
// Quantization-Aware Linear Layer (FP16 / BF16 / FP8 / INT8 ConvRot)
// ---------------------------------------------------------------------------

struct NaDiTLinear {
    weight_t: Tensor,
    out_dim: usize,
    bias: Option<Tensor>,
    use_convrot: bool,
}

impl NaDiTLinear {
    fn load(
        st: &SafeTensorsFile,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let w_name = format!("{}.weight", prefix);
        let b_name = format!("{}.bias", prefix);
        let scale_name = format!("{}.weight_scale", prefix);
        let comfy_quant_name = format!("{}.comfy_quant", prefix);

        let mut weight = st.load_tensor(&w_name, device, dtype)?;
        let use_convrot = st.contains(&comfy_quant_name);

        if st.contains(&scale_name) {
            let scale = st.load_tensor(&scale_name, device, dtype)?;
            weight = weight.broadcast_mul(&scale)?;
        }

        let out_dim = weight.dim(0)?;
        let weight_t = weight.t()?.contiguous()?;

        let bias = if st.contains(&b_name) {
            Some(st.load_tensor(&b_name, device, dtype)?)
        } else {
            None
        };

        Ok(Self {
            weight_t,
            out_dim,
            bias,
            use_convrot,
        })
    }

    fn forward(&self, x: &Tensor, hadamard_h: Option<&Tensor>) -> CandleResult<Tensor> {
        let x_in = if self.use_convrot {
            if let Some(h) = hadamard_h {
                let in_dim = x.dim(D::Minus1)?;
                if in_dim % CONVROT_GROUP_SIZE == 0 {
                    rotate_activation(x, h, CONVROT_GROUP_SIZE)?
                } else {
                    x.clone()
                }
            } else {
                x.clone()
            }
        } else {
            x.clone()
        };

        let dims = x_in.dims();
        let last_dim = dims[dims.len() - 1];
        let prefix_len: usize = dims[..dims.len() - 1].iter().product();
        let flat = x_in.contiguous()?.reshape((prefix_len, last_dim))?;
        let mut out = flat.matmul(&self.weight_t)?;
        if let Some(b) = &self.bias {
            out = out.broadcast_add(b)?;
        }
        let mut out_shape = dims[..dims.len() - 1].to_vec();
        out_shape.push(self.out_dim);
        out.reshape(out_shape)
    }
}

// ---------------------------------------------------------------------------
// Normalization & Activations
// ---------------------------------------------------------------------------

fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let var = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps)?.sqrt()?.recip()?;
    let y = x_f32.broadcast_mul(&inv)?.to_dtype(orig_dtype)?;
    if let Some(w) = weight {
        y.broadcast_mul(w)
    } else {
        Ok(y)
    }
}

fn silu(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sig = candle_nn::ops::sigmoid(&x_f32)?;
    x_f32.mul(&sig)?.to_dtype(orig_dtype)
}

fn gelu_tanh(x: &Tensor) -> CandleResult<Tensor> {
    let orig_dtype = x.dtype();
    x.to_dtype(DType::F32)?.gelu()?.to_dtype(orig_dtype)
}

// ---------------------------------------------------------------------------
// Sinusoidal Time Embedding (`emb_in`)
// ---------------------------------------------------------------------------

struct TimeEmbedding {
    proj_in: NaDiTLinear,
    proj_hid: NaDiTLinear,
    proj_out: NaDiTLinear,
}

impl TimeEmbedding {
    fn load(st: &SafeTensorsFile, device: &Device, dtype: DType) -> CandleResult<Self> {
        Ok(Self {
            proj_in: NaDiTLinear::load(st, "emb_in.proj_in", device, dtype)?,
            proj_hid: NaDiTLinear::load(st, "emb_in.proj_hid", device, dtype)?,
            proj_out: NaDiTLinear::load(st, "emb_in.proj_out", device, dtype)?,
        })
    }

    /// Matches `diffusers.models.embeddings.get_timestep_embedding(flip_sin_to_cos=False, downscale_freq_shift=0)`.
    fn sinusoidal_256(timestep: f64, device: &Device, dtype: DType) -> CandleResult<Tensor> {
        let half = 128usize;
        let max_period = 10000.0f64;
        let mut emb = vec![0.0f32; 256];
        for i in 0..half {
            let freq = (-max_period.ln() * (i as f64) / (half as f64)).exp();
            let arg = timestep * freq;
            emb[i] = arg.sin() as f32;
            emb[i + half] = arg.cos() as f32;
        }
        Tensor::from_vec(emb, (1, 256), device)?.to_dtype(dtype)
    }

    fn forward(&self, timestep: f64, device: &Device, dtype: DType, h: Option<&Tensor>) -> CandleResult<Tensor> {
        let sin_emb = Self::sinusoidal_256(timestep, device, dtype)?;
        let x = silu(&self.proj_in.forward(&sin_emb, h)?)?;
        let x = silu(&self.proj_hid.forward(&x, h)?)?;
        self.proj_out.forward(&x, h)
    }
}

// ---------------------------------------------------------------------------
// AdaSingle Modulation (exact SeedVR2 `models/dit_v2/modulation.py`)
// ---------------------------------------------------------------------------

struct AdaBranch {
    attn_shift: Tensor,
    attn_scale: Tensor,
    attn_gate: Tensor,
    mlp_shift: Tensor,
    mlp_scale: Tensor,
    mlp_gate: Tensor,
}

impl AdaBranch {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        Ok(Self {
            attn_shift: st.load_tensor(&format!("{}.attn_shift", prefix), device, dtype)?,
            attn_scale: st.load_tensor(&format!("{}.attn_scale", prefix), device, dtype)?,
            attn_gate: st.load_tensor(&format!("{}.attn_gate", prefix), device, dtype)?,
            mlp_shift: st.load_tensor(&format!("{}.mlp_shift", prefix), device, dtype)?,
            mlp_scale: st.load_tensor(&format!("{}.mlp_scale", prefix), device, dtype)?,
            mlp_gate: st.load_tensor(&format!("{}.mlp_gate", prefix), device, dtype)?,
        })
    }

    /// Splits shared `emb` `[1, 6*D]` -> `[1, D, 2, 3]` where dim 2 is `(attn=0, mlp=1)`
    /// and dim 3 is `(shift=0, scale=1, gate=2)`.
    fn modulate_in(&self, hid: &Tensor, emb_2x3: &Tensor, is_mlp: bool) -> CandleResult<Tensor> {
        let idx = if is_mlp { 1 } else { 0 };
        let shift_a = emb_2x3.i((.., .., idx, 0))?; // [1, D]
        let scale_a = emb_2x3.i((.., .., idx, 1))?; // [1, D]
        let (shift_b, scale_b) = if is_mlp {
            (&self.mlp_shift, &self.mlp_scale)
        } else {
            (&self.attn_shift, &self.attn_scale)
        };
        let scale = scale_a.broadcast_add(scale_b)?;
        let shift = shift_a.broadcast_add(shift_b)?;
        hid.broadcast_mul(&scale)?.broadcast_add(&shift)
    }

    fn modulate_out(&self, hid: &Tensor, emb_2x3: &Tensor, is_mlp: bool) -> CandleResult<Tensor> {
        let idx = if is_mlp { 1 } else { 0 };
        let gate_a = emb_2x3.i((.., .., idx, 2))?; // [1, D]
        let gate_b = if is_mlp { &self.mlp_gate } else { &self.attn_gate };
        let gate = gate_a.broadcast_add(gate_b)?;
        hid.broadcast_mul(&gate)
    }
}

// ---------------------------------------------------------------------------
// 3D Axial Multimodal RoPE (`NaMMRotaryEmbedding3d`)
// ---------------------------------------------------------------------------

fn apply_rotary_1d(x: &Tensor, freqs_cos: &Tensor, freqs_sin: &Tensor) -> CandleResult<Tensor> {
    // x: [B, H, L, D_head], freqs_cos/sin: [1, 1, L, D_rot] where D_rot <= D_head (even)
    let d_head = x.dim(3)?;
    let d_rot = freqs_cos.dim(3)?;
    let orig_dtype = x.dtype();

    let x_rot = x.narrow(3, 0, d_rot)?.to_dtype(DType::F32)?;
    let x_pass = if d_rot < d_head {
        Some(x.narrow(3, d_rot, d_head - d_rot)?)
    } else {
        None
    };

    // Pairwise rotation: (x0, x1) -> (x0*cos - x1*sin, x1*cos + x0*sin)
    let (b, h, l, _) = x_rot.dims4()?;
    let pairs = x_rot.reshape((b, h, l, d_rot / 2, 2))?;
    let x0 = pairs.i((.., .., .., .., 0))?;
    let x1 = pairs.i((.., .., .., .., 1))?;

    let c_half = freqs_cos.reshape((1, 1, l, d_rot / 2, 2))?.i((.., .., .., .., 0))?;
    let s_half = freqs_sin.reshape((1, 1, l, d_rot / 2, 2))?.i((.., .., .., .., 0))?;

    let r0 = (x0.broadcast_mul(&c_half)? - x1.broadcast_mul(&s_half)?)?;
    let r1 = (x1.broadcast_mul(&c_half)? + x0.broadcast_mul(&s_half)?)?;
    let rotated = Tensor::stack(&[r0, r1], 4)?
        .reshape((b, h, l, d_rot))?
        .to_dtype(orig_dtype)?;

    match x_pass {
        Some(pass) => Tensor::cat(&[rotated, pass], 3),
        None => Ok(rotated),
    }
}

/// Builds `(cos, sin)` tables for video tokens `[1, 1, F*H*W, 6*F_len]` and text tokens `[1, 1, L_txt, 6*F_len]`
/// matching `NaMMRotaryEmbedding3d.get_freqs`.
fn build_mmrope_3d(
    freqs_1d: &[f32],
    f_len: usize,
    h_len: usize,
    w_len: usize,
    txt_len: usize,
    device: &Device,
) -> CandleResult<(Tensor, Tensor, Tensor, Tensor)> {
    let nf = freqs_1d.len();
    let d_axis = nf * 2;
    let d_rot = d_axis * 3;
    let vid_len = f_len * h_len * w_len;

    let mut vid_cos = vec![0.0f32; vid_len * d_rot];
    let mut vid_sin = vec![0.0f32; vid_len * d_rot];

    let mut idx = 0usize;
    for ft in 0..f_len {
        let t_pos = (txt_len + ft) as f32;
        for fh in 0..h_len {
            let h_pos = fh as f32;
            for fw in 0..w_len {
                let w_pos = fw as f32;
                let base = idx * d_rot;
                for (k, &fr) in freqs_1d.iter().enumerate() {
                    let at = t_pos * fr;
                    let ah = h_pos * fr;
                    let aw = w_pos * fr;
                    // Axis 0 (t)
                    vid_cos[base + 2 * k] = at.cos();
                    vid_cos[base + 2 * k + 1] = at.cos();
                    vid_sin[base + 2 * k] = at.sin();
                    vid_sin[base + 2 * k + 1] = at.sin();
                    // Axis 1 (h)
                    vid_cos[base + d_axis + 2 * k] = ah.cos();
                    vid_cos[base + d_axis + 2 * k + 1] = ah.cos();
                    vid_sin[base + d_axis + 2 * k] = ah.sin();
                    vid_sin[base + d_axis + 2 * k + 1] = ah.sin();
                    // Axis 2 (w)
                    vid_cos[base + 2 * d_axis + 2 * k] = aw.cos();
                    vid_cos[base + 2 * d_axis + 2 * k + 1] = aw.cos();
                    vid_sin[base + 2 * d_axis + 2 * k] = aw.sin();
                    vid_sin[base + 2 * d_axis + 2 * k + 1] = aw.sin();
                }
                idx += 1;
            }
        }
    }

    let mut txt_cos = vec![0.0f32; txt_len * d_rot];
    let mut txt_sin = vec![0.0f32; txt_len * d_rot];
    for tl in 0..txt_len {
        let pos = tl as f32;
        let base = tl * d_rot;
        for (k, &fr) in freqs_1d.iter().enumerate() {
            let a = pos * fr;
            let c = a.cos();
            let s = a.sin();
            for axis in 0..3 {
                let off = base + axis * d_axis + 2 * k;
                txt_cos[off] = c;
                txt_cos[off + 1] = c;
                txt_sin[off] = s;
                txt_sin[off + 1] = s;
            }
        }
    }

    Ok((
        Tensor::from_vec(vid_cos, (1, 1, vid_len, d_rot), device)?,
        Tensor::from_vec(vid_sin, (1, 1, vid_len, d_rot), device)?,
        Tensor::from_vec(txt_cos, (1, 1, txt_len, d_rot), device)?,
        Tensor::from_vec(txt_sin, (1, 1, txt_len, d_rot), device)?,
    ))
}

// ---------------------------------------------------------------------------
// Official SeedVR2 (4, 3, 3) 720p Shifted-Window Attention Partitioning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window3D {
    t0: usize,
    t1: usize,
    h0: usize,
    h1: usize,
    w0: usize,
    w1: usize,
}

/// Exact Rust port of `models/dit_v2/window.py`:
/// `make_720Pwindows_bysize` (`shifted = false`, even layers) and
/// `make_shifted_720Pwindows_bysize` (`shifted = true`, odd layers) with `(4, 3, 3)`.
fn make_720p_windows(t: usize, h: usize, w: usize, shifted: bool) -> Vec<Window3D> {
    let (resized_nt, resized_nh, resized_nw) = (4usize, 3usize, 3usize);
    let scale = ((45.0 * 80.0) / ((h * w).max(1) as f64)).sqrt();
    let resized_h = ((h as f64) * scale).round().max(1.0) as usize;
    let resized_w = ((w as f64) * scale).round().max(1.0) as usize;
    let wh = ((resized_h + resized_nh - 1) / resized_nh).max(1);
    let ww = ((resized_w + resized_nw - 1) / resized_nw).max(1);
    // Guarantee full temporal attention across chunked batches (t <= 8, i.e., batch_size <= 29)
    // while matching official SeedVR2's wt = ceil(30 / 4) = 8 for long videos. Without this,
    // batch_size <= 13 (t <= 4) collapses to wt = 1 (zero temporal attention across all 32 layers!).
    let wt = ((t.min(30) + resized_nt - 1) / resized_nt).max(t.min(8)).max(1);

    let mut out = Vec::new();
    if !shifted {
        let nt = (t + wt - 1) / wt;
        let nh = (h + wh - 1) / wh;
        let nw = (w + ww - 1) / ww;
        for iw in 0..nw {
            let w0 = iw * ww;
            let w1 = ((iw + 1) * ww).min(w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = ih * wh;
                let h1 = ((ih + 1) * wh).min(h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = it * wt;
                    let t1 = ((it + 1) * wt).min(t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push(Window3D { t0, t1, h0, h1, w0, w1 });
                }
            }
        }
    } else {
        let st = if wt < t { 0.5f64 } else { 0.0 };
        let sh = if wh < h { 0.5f64 } else { 0.0 };
        let sw = if ww < w { 0.5f64 } else { 0.0 };
        let nt = if st > 0.0 {
            (((t as f64) - st) / (wt as f64)).ceil() as usize + 1
        } else {
            1
        };
        let nh = if sh > 0.0 {
            (((h as f64) - sh) / (wh as f64)).ceil() as usize + 1
        } else {
            1
        };
        let nw = if sw > 0.0 {
            (((w as f64) - sw) / (ww as f64)).ceil() as usize + 1
        } else {
            1
        };
        for iw in 0..nw {
            let w0 = (((iw as f64) - sw) * (ww as f64)).max(0.0) as usize;
            let w1 = ((((iw as f64) - sw + 1.0) * (ww as f64)).max(0.0) as usize).min(w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = (((ih as f64) - sh) * (wh as f64)).max(0.0) as usize;
                let h1 = ((((ih as f64) - sh + 1.0) * (wh as f64)).max(0.0) as usize).min(h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = (((it as f64) - st) * (wt as f64)).max(0.0) as usize;
                    let t1 = ((((it as f64) - st + 1.0) * (wt as f64)).max(0.0) as usize).min(t);
                    if t1 <= t0 {
                        continue;
                    }
                    out.push(Window3D { t0, t1, h0, h1, w0, w1 });
                }
            }
        }
    }
    out
}

struct PreparedWindow {
    spec: Window3D,
    vid_cos: Tensor,
    vid_sin: Tensor,
}

struct WindowPlan {
    t: usize,
    h: usize,
    w: usize,
    windows: Vec<PreparedWindow>,
    inv_order: Tensor,
}

impl WindowPlan {
    fn build(
        freqs_1d: &[f32],
        t: usize,
        h: usize,
        w: usize,
        txt_len: usize,
        shifted: bool,
        device: &Device,
    ) -> CandleResult<Self> {
        let win_specs = make_720p_windows(t, h, w, shifted);
        let total = t * h * w;
        let mut inv_map = vec![0u32; total];
        let mut cat_cursor = 0usize;
        let mut windows = Vec::with_capacity(win_specs.len());

        for spec in win_specs {
            let wf = spec.t1 - spec.t0;
            let wh = spec.h1 - spec.h0;
            let ww = spec.w1 - spec.w0;
            for ft in spec.t0..spec.t1 {
                for fh in spec.h0..spec.h1 {
                    for fw in spec.w0..spec.w1 {
                        let flat = (ft * h + fh) * w + fw;
                        inv_map[flat] = cat_cursor as u32;
                        cat_cursor += 1;
                    }
                }
            }
            let (vid_cos, vid_sin, _, _) =
                build_mmrope_3d(freqs_1d, wf, wh, ww, txt_len, device)?;
            windows.push(PreparedWindow {
                spec,
                vid_cos,
                vid_sin,
            });
        }
        let inv_order = Tensor::from_vec(inv_map, (total,), device)?;
        Ok(Self {
            t,
            h,
            w,
            windows,
            inv_order,
        })
    }
}

// ---------------------------------------------------------------------------
// MLP Branch (SwiGLU for 3B, GELU for 7B)
// ---------------------------------------------------------------------------

enum MlpBranch {
    SwiGlu {
        proj_in: NaDiTLinear,
        proj_in_gate: NaDiTLinear,
        proj_out: NaDiTLinear,
    },
    Gelu {
        proj_in: NaDiTLinear,
        proj_out: NaDiTLinear,
    },
}

impl MlpBranch {
    fn load(st: &SafeTensorsFile, prefix: &str, device: &Device, dtype: DType) -> CandleResult<Self> {
        let gate_key = format!("{}.proj_in_gate.weight", prefix);
        if st.contains(&gate_key) {
            Ok(Self::SwiGlu {
                proj_in: NaDiTLinear::load(st, &format!("{}.proj_in", prefix), device, dtype)?,
                proj_in_gate: NaDiTLinear::load(st, &format!("{}.proj_in_gate", prefix), device, dtype)?,
                proj_out: NaDiTLinear::load(st, &format!("{}.proj_out", prefix), device, dtype)?,
            })
        } else {
            Ok(Self::Gelu {
                proj_in: NaDiTLinear::load(st, &format!("{}.proj_in", prefix), device, dtype)?,
                proj_out: NaDiTLinear::load(st, &format!("{}.proj_out", prefix), device, dtype)?,
            })
        }
    }

    fn forward(&self, x: &Tensor, h: Option<&Tensor>) -> CandleResult<Tensor> {
        match self {
            Self::SwiGlu {
                proj_in,
                proj_in_gate,
                proj_out,
            } => {
                let val = proj_in.forward(x, h)?;
                let gate = silu(&proj_in_gate.forward(x, h)?)?;
                proj_out.forward(&val.mul(&gate)?, h)
            }
            Self::Gelu { proj_in, proj_out } => {
                let y = gelu_tanh(&proj_in.forward(x, h)?)?;
                proj_out.forward(&y, h)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NaDiT Transformer Block (Dual-Stream MMDiT or Single-Stream Vid-Only)
// ---------------------------------------------------------------------------

struct TxtStream {
    ada: AdaBranch,
    norm_q: Tensor,
    norm_k: Tensor,
    proj_qkv: NaDiTLinear,
    proj_out: NaDiTLinear,
    mlp: MlpBranch,
}

struct NaDiTBlock {
    ada_vid: AdaBranch,
    norm_q_vid: Tensor,
    norm_k_vid: Tensor,
    proj_qkv_vid: NaDiTLinear,
    proj_out_vid: NaDiTLinear,
    mlp_vid: MlpBranch,
    txt: Option<TxtStream>,
    shared_all: bool,
    heads: usize,
    head_dim: usize,
}

impl NaDiTBlock {
    fn load(
        st: &SafeTensorsFile,
        idx: usize,
        heads: usize,
        head_dim: usize,
        device: &Device,
        dtype: DType,
    ) -> CandleResult<Self> {
        let p = format!("blocks.{}", idx);
        let shared_all = !st.contains(&format!("{}.attn.proj_qkv.vid.weight", p))
            && st.contains(&format!("{}.attn.proj_qkv.all.weight", p));
        let branch = if shared_all { "all" } else { "vid" };

        let ada_vid = AdaBranch::load(st, &format!("{}.ada.{}", p, branch), device, dtype)?;
        let norm_q_vid = st.load_tensor(&format!("{}.attn.norm_q.{}.weight", p, branch), device, dtype)?;
        let norm_k_vid = st.load_tensor(&format!("{}.attn.norm_k.{}.weight", p, branch), device, dtype)?;
        let proj_qkv_vid = NaDiTLinear::load(st, &format!("{}.attn.proj_qkv.{}", p, branch), device, dtype)?;
        let proj_out_vid = NaDiTLinear::load(st, &format!("{}.attn.proj_out.{}", p, branch), device, dtype)?;
        let mlp_vid = MlpBranch::load(st, &format!("{}.mlp.{}", p, branch), device, dtype)?;

        let has_txt = !shared_all && st.contains(&format!("{}.attn.proj_qkv.txt.weight", p));
        let txt = if has_txt {
            Some(TxtStream {
                ada: AdaBranch::load(st, &format!("{}.ada.txt", p), device, dtype)?,
                norm_q: st.load_tensor(&format!("{}.attn.norm_q.txt.weight", p), device, dtype)?,
                norm_k: st.load_tensor(&format!("{}.attn.norm_k.txt.weight", p), device, dtype)?,
                proj_qkv: NaDiTLinear::load(st, &format!("{}.attn.proj_qkv.txt", p), device, dtype)?,
                proj_out: NaDiTLinear::load(st, &format!("{}.attn.proj_out.txt", p), device, dtype)?,
                mlp: MlpBranch::load(st, &format!("{}.mlp.txt", p), device, dtype)?,
            })
        } else {
            None
        };

        Ok(Self {
            ada_vid,
            norm_q_vid,
            norm_k_vid,
            proj_qkv_vid,
            proj_out_vid,
            mlp_vid,
            txt,
            shared_all,
            heads,
            head_dim,
        })
    }

    fn split_qkv(&self, qkv: &Tensor) -> CandleResult<(Tensor, Tensor, Tensor)> {
        let (b, l, _) = qkv.dims3()?;
        let t = qkv.reshape((b, l, 3, self.heads, self.head_dim))?;
        let q = t.i((.., .., 0, .., ..))?.permute((0, 2, 1, 3))?.contiguous()?; // [B, H, L, D]
        let k = t.i((.., .., 1, .., ..))?.permute((0, 2, 1, 3))?.contiguous()?;
        let v = t.i((.., .., 2, .., ..))?.permute((0, 2, 1, 3))?.contiguous()?;
        Ok((q, k, v))
    }

    fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor) -> CandleResult<Tensor> {
        let orig_dtype = q.dtype();
        let d = q.dim(3)? as f64;
        let scale = d.sqrt().recip();
        let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k_f32 = k.to_dtype(DType::F32)?.transpose(2, 3)?.contiguous()?;
        let v_f32 = v.to_dtype(DType::F32)?.contiguous()?;
        let scores = (q_f32.matmul(&k_f32)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        probs.matmul(&v_f32)?.to_dtype(orig_dtype)
    }

    fn slice_window_4d(x_6d: &Tensor, spec: Window3D, b: usize, heads: usize, d_head: usize) -> CandleResult<Tensor> {
        let wf = spec.t1 - spec.t0;
        let wh = spec.h1 - spec.h0;
        let ww = spec.w1 - spec.w0;
        x_6d.narrow(2, spec.t0, wf)?
            .narrow(3, spec.h0, wh)?
            .narrow(4, spec.w0, ww)?
            .contiguous()?
            .reshape((b, heads, wf * wh * ww, d_head))
    }

    /// Runs SeedVR2 `NaSwinAttention` over all `(4, 3, 3)` 3D windows with per-window local MMRoPE,
    /// returning `(vid_attn [B, L_vid, D], txt_attn_avg [B, L_txt, D])`.
    #[allow(clippy::too_many_arguments)]
    fn windowed_mm_sdpa(
        q_v: &Tensor,
        k_v: &Tensor,
        v_v: &Tensor,
        q_t_rot: &Tensor,
        k_t_rot: &Tensor,
        v_t: &Tensor,
        plan: &WindowPlan,
        b: usize,
        l_txt: usize,
        d_model: usize,
    ) -> CandleResult<(Tensor, Tensor)> {
        let (_, heads, l_vid, d_head) = q_v.dims4()?;
        let q_6d = q_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
        let k_6d = k_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
        let v_6d = v_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
        let mut win_vid_outs = Vec::with_capacity(plan.windows.len());
        let mut txt_acc: Option<Tensor> = None;

        for win in &plan.windows {
            let qv_w = apply_rotary_1d(
                &Self::slice_window_4d(&q_6d, win.spec, b, heads, d_head)?,
                &win.vid_cos,
                &win.vid_sin,
            )?;
            let kv_w = apply_rotary_1d(
                &Self::slice_window_4d(&k_6d, win.spec, b, heads, d_head)?,
                &win.vid_cos,
                &win.vid_sin,
            )?;
            let vv_w = Self::slice_window_4d(&v_6d, win.spec, b, heads, d_head)?;
            let l_win = qv_w.dim(2)?;

            let q_cat = Tensor::cat(&[q_t_rot, &qv_w], 2)?;
            let k_cat = Tensor::cat(&[k_t_rot, &kv_w], 2)?;
            let v_cat = Tensor::cat(&[v_t, &vv_w], 2)?;

            let attn_w = Self::sdpa(&q_cat, &k_cat, &v_cat)?
                .permute((0, 2, 1, 3))?
                .contiguous()?
                .reshape((b, l_txt + l_win, d_model))?;

            let a_t = attn_w.narrow(1, 0, l_txt)?.contiguous()?;
            let a_v = attn_w.narrow(1, l_txt, l_win)?.contiguous()?;
            win_vid_outs.push(a_v);
            txt_acc = Some(match txt_acc {
                Some(prev) => (prev + a_t)?,
                None => a_t,
            });
        }

        // Scatter back via battle-tested 2D dim-0 index_select (batch b == 1)
        let vid_cat = Tensor::cat(&win_vid_outs, 1)?.contiguous()?.reshape((b * l_vid, d_model))?;
        let vid_out = vid_cat.index_select(&plan.inv_order, 0)?.reshape((b, l_vid, d_model))?;
        let n_win = plan.windows.len().max(1) as f64;
        let txt_out = txt_acc
            .expect("at least one window")
            .to_dtype(DType::F32)?
            .affine(1.0 / n_win, 0.0)?
            .to_dtype(vid_out.dtype())?;
        Ok((vid_out, txt_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        vid: &Tensor,
        txt: Option<&Tensor>,
        emb_2x3: &Tensor,
        plan: &WindowPlan,
        txt_cos: &Tensor,
        txt_sin: &Tensor,
        hadamard_h: Option<&Tensor>,
    ) -> CandleResult<(Tensor, Option<Tensor>)> {
        let (b, l_vid, d_model) = vid.dims3()?;

        // Shared single-stream MMDiT block (`blocks.10..31` in SeedVR2-3B using `.all.` weights)
        if self.shared_all {
            if let Some(t_in) = txt {
                let l_txt = t_in.dim(1)?;
                let all_in = Tensor::cat(&[t_in, vid], 1)?;
                let all_norm = rms_norm(&all_in, None, NORM_EPS)?;
                let all_mod = self.ada_vid.modulate_in(&all_norm, emb_2x3, false)?;
                let qkv_all = self.proj_qkv_vid.forward(&all_mod, hadamard_h)?;
                let (mut q_all, mut k_all, v_all) = self.split_qkv(&qkv_all)?;
                q_all = rms_norm(&q_all, Some(&self.norm_q_vid), NORM_EPS)?;
                k_all = rms_norm(&k_all, Some(&self.norm_k_vid), NORM_EPS)?;

                let q_t = apply_rotary_1d(&q_all.narrow(2, 0, l_txt)?, txt_cos, txt_sin)?;
                let k_t = apply_rotary_1d(&k_all.narrow(2, 0, l_txt)?, txt_cos, txt_sin)?;
                let v_t = v_all.narrow(2, 0, l_txt)?;
                let q_v = q_all.narrow(2, l_txt, l_vid)?;
                let k_v = k_all.narrow(2, l_txt, l_vid)?;
                let v_v = v_all.narrow(2, l_txt, l_vid)?;

                let (a_v, a_t) = Self::windowed_mm_sdpa(
                    &q_v, &k_v, &v_v, &q_t, &k_t, &v_t, plan, b, l_txt, d_model,
                )?;
                let attn_all = Tensor::cat(&[a_t, a_v], 1)?;
                let proj_all = self.proj_out_vid.forward(&attn_all, hadamard_h)?;
                let all_res = (all_in + self.ada_vid.modulate_out(&proj_all, emb_2x3, false)?)?;

                let mlp_in = self.ada_vid.modulate_in(&rms_norm(&all_res, None, NORM_EPS)?, emb_2x3, true)?;
                let mlp_out = self.mlp_vid.forward(&mlp_in, hadamard_h)?;
                let all_final = (all_res + self.ada_vid.modulate_out(&mlp_out, emb_2x3, true)?)?;

                let next_txt = all_final.narrow(1, 0, l_txt)?;
                let next_vid = all_final.narrow(1, l_txt, l_vid)?;
                return Ok((next_vid, Some(next_txt)));
            }
        }

        // 1. Attention Pre-Norm + AdaSingle
        let vid_norm = rms_norm(vid, None, NORM_EPS)?;
        let vid_mod = self.ada_vid.modulate_in(&vid_norm, emb_2x3, false)?;
        let qkv_v = self.proj_qkv_vid.forward(&vid_mod, hadamard_h)?;
        let (mut q_v, mut k_v, v_v) = self.split_qkv(&qkv_v)?;
        q_v = rms_norm(&q_v, Some(&self.norm_q_vid), NORM_EPS)?;
        k_v = rms_norm(&k_v, Some(&self.norm_k_vid), NORM_EPS)?;

        let (vid_attn_out, txt_out_opt) = if let (Some(ts), Some(t_in)) = (&self.txt, txt) {
            let l_txt = t_in.dim(1)?;
            let txt_norm = rms_norm(t_in, None, NORM_EPS)?;
            let txt_mod = ts.ada.modulate_in(&txt_norm, emb_2x3, false)?;
            let qkv_t = ts.proj_qkv.forward(&txt_mod, hadamard_h)?;
            let (mut q_t, mut k_t, v_t) = self.split_qkv(&qkv_t)?;
            q_t = rms_norm(&q_t, Some(&ts.norm_q), NORM_EPS)?;
            k_t = rms_norm(&k_t, Some(&ts.norm_k), NORM_EPS)?;
            q_t = apply_rotary_1d(&q_t, txt_cos, txt_sin)?;
            k_t = apply_rotary_1d(&k_t, txt_cos, txt_sin)?;

            let (a_v, a_t) = Self::windowed_mm_sdpa(
                &q_v, &k_v, &v_v, &q_t, &k_t, &v_t, plan, b, l_txt, d_model,
            )?;

            let out_t = ts.proj_out.forward(&a_t, hadamard_h)?;
            let t_res = (t_in + ts.ada.modulate_out(&out_t, emb_2x3, false)?)?;
            // Txt MLP
            let t_mlp_in = ts.ada.modulate_in(&rms_norm(&t_res, None, NORM_EPS)?, emb_2x3, true)?;
            let t_mlp = ts.mlp.forward(&t_mlp_in, hadamard_h)?;
            let t_final = (t_res + ts.ada.modulate_out(&t_mlp, emb_2x3, true)?)?;

            (a_v, Some(t_final))
        } else {
            let (_, heads, _, d_head) = q_v.dims4()?;
            let q_6d = q_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
            let k_6d = k_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
            let v_6d = v_v.contiguous()?.reshape(&[b, heads, plan.t, plan.h, plan.w, d_head][..])?;
            let mut win_vid_outs = Vec::with_capacity(plan.windows.len());
            for win in &plan.windows {
                let qv_w = apply_rotary_1d(
                    &Self::slice_window_4d(&q_6d, win.spec, b, heads, d_head)?,
                    &win.vid_cos,
                    &win.vid_sin,
                )?;
                let kv_w = apply_rotary_1d(
                    &Self::slice_window_4d(&k_6d, win.spec, b, heads, d_head)?,
                    &win.vid_cos,
                    &win.vid_sin,
                )?;
                let vv_w = Self::slice_window_4d(&v_6d, win.spec, b, heads, d_head)?;
                let l_win = qv_w.dim(2)?;
                let a_v = Self::sdpa(&qv_w, &kv_w, &vv_w)?
                    .permute((0, 2, 1, 3))?
                    .contiguous()?
                    .reshape((b, l_win, d_model))?;
                win_vid_outs.push(a_v);
            }
            let attn_v = Tensor::cat(&win_vid_outs, 1)?
                .contiguous()?
                .reshape((b * l_vid, d_model))?
                .index_select(&plan.inv_order, 0)?
                .reshape((b, l_vid, d_model))?;
            (attn_v, txt.cloned())
        };

        // 2. Vid Attention Out + Residual
        let v_proj = self.proj_out_vid.forward(&vid_attn_out, hadamard_h)?;
        let v_res = (vid + self.ada_vid.modulate_out(&v_proj, emb_2x3, false)?)?;

        // 3. Vid MLP + Residual
        let v_mlp_in = self.ada_vid.modulate_in(&rms_norm(&v_res, None, NORM_EPS)?, emb_2x3, true)?;
        let v_mlp = self.mlp_vid.forward(&v_mlp_in, hadamard_h)?;
        let v_final = (v_res + self.ada_vid.modulate_out(&v_mlp, emb_2x3, true)?)?;

        Ok((v_final, txt_out_opt))
    }
}

// ---------------------------------------------------------------------------
// Complete SeedVR2 NaDiT Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SeedVR2DitConfig {
    pub vid_dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub mm_layers: usize,
    pub is_7b: bool,
    pub is_convrot: bool,
}

pub struct SeedVR2NaDiT {
    pub config: SeedVR2DitConfig,
    vid_in: NaDiTLinear,
    txt_in: NaDiTLinear,
    emb_in: TimeEmbedding,
    blocks: Vec<NaDiTBlock>,
    vid_out_norm: Tensor,
    vid_out_scale: Tensor,
    vid_out_shift: Tensor,
    vid_out_proj: NaDiTLinear,
    positive_conditioning: Tensor,
    rope_freqs_1d: Vec<f32>,
    hadamard_h: Option<Tensor>,
    pub device: Device,
    pub dtype: DType,
}

impl SeedVR2NaDiT {
    pub fn load<P: AsRef<Path>>(path: P, device: &Device, dtype: DType) -> CandleResult<Self> {
        let path_ref = path.as_ref();
        if path_ref.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            return Err(candle_core::Error::Msg(format!(
                "SeedVR2 NaDiT weight policy violation: only .safetensors files are permitted (got {:?})",
                path_ref
            )));
        }

        let st = SafeTensorsFile::open(path_ref)?;

        // Auto-detect 3B vs 7B directly from safetensors header shapes
        let vid_in_shape = st.tensor_shape("vid_in.proj.weight")?;
        let vid_dim = vid_in_shape[0];
        let head_dim = st.tensor_shape("blocks.0.attn.norm_q.vid.weight")?[0];
        let heads = vid_dim / head_dim;

        let mut num_layers = 0usize;
        while st.contains(&format!("blocks.{}.attn.proj_qkv.vid.weight", num_layers))
            || st.contains(&format!("blocks.{}.attn.proj_qkv.all.weight", num_layers))
        {
            num_layers += 1;
        }
        let mut mm_layers = 0usize;
        while st.contains(&format!("blocks.{}.attn.proj_qkv.txt.weight", mm_layers)) {
            mm_layers += 1;
        }
        let is_7b = vid_dim >= 3072;
        let is_convrot = st.contains("blocks.0.attn.proj_qkv.vid.comfy_quant");
        println!(
            "[SeedVR2 NaDiT] Detected {} layers ({} dual-stream + {} shared-stream), vid_dim={}, heads={}, convrot={}",
            num_layers,
            mm_layers,
            num_layers.saturating_sub(mm_layers),
            vid_dim,
            heads,
            is_convrot
        );

        let config = SeedVR2DitConfig {
            vid_dim,
            heads,
            head_dim,
            num_layers,
            mm_layers,
            is_7b,
            is_convrot,
        };

        let hadamard_h = if is_convrot {
            Some(build_hadamard_matrix(CONVROT_GROUP_SIZE, device, dtype)?)
        } else {
            None
        };

        let vid_in = NaDiTLinear::load(&st, "vid_in.proj", device, dtype)?;
        let txt_in = NaDiTLinear::load(&st, "txt_in", device, dtype)?;
        let emb_in = TimeEmbedding::load(&st, device, dtype)?;

        let mut blocks = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            blocks.push(NaDiTBlock::load(&st, i, heads, head_dim, device, dtype)?);
        }

        let vid_out_norm = st.load_tensor("vid_out_norm.weight", device, dtype)?;
        let vid_out_scale = st.load_tensor("vid_out_ada.out_scale", device, dtype)?;
        let vid_out_shift = st.load_tensor("vid_out_ada.out_shift", device, dtype)?;
        let vid_out_proj = NaDiTLinear::load(&st, "vid_out.proj", device, dtype)?;

        let positive_conditioning = if st.contains("positive_conditioning") {
            st.load_tensor("positive_conditioning", device, dtype)?.unsqueeze(0)?
        } else {
            Tensor::zeros((1, 58, 5120), dtype, device)?
        };

        let rope_freqs_1d = if st.contains("blocks.0.attn.rope.rope.freqs") {
            st.load_tensor("blocks.0.attn.rope.rope.freqs", &Device::Cpu, DType::F32)?
                .to_vec1::<f32>()?
        } else {
            // Default lang RoPE theta=10000 for 3B (21 freqs) or 7B (10 freqs)
            let nf = if is_7b { 10 } else { 21 };
            (0..nf)
                .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / (nf * 2) as f32))
                .collect()
        };

        Ok(Self {
            config,
            vid_in,
            txt_in,
            emb_in,
            blocks,
            vid_out_norm,
            vid_out_scale,
            vid_out_shift,
            vid_out_proj,
            positive_conditioning,
            rope_freqs_1d,
            hadamard_h,
            device: device.clone(),
            dtype,
        })
    }

    /// Forward pass of SeedVR2 NaDiT.
    /// - `noisy_latents`: `[B, 16, T, H, W]` (even H and W)
    /// - `cond_latents`: `[B, 16, T, H, W]` (low-res upscaled latent condition)
    /// - `timestep`: diffusion timestep in `[0.0, 1000.0]` (`1000.0` for 1-step SeedVR2 distillation)
    /// Returns predicted velocity `v_pred` of shape `[B, 16, T, H, W]`.
    pub fn forward(
        &self,
        noisy_latents: &Tensor,
        cond_latents: &Tensor,
        timestep: f64,
    ) -> CandleResult<Tensor> {
        let (b, c, t, h, w) = noisy_latents.dims5()?;
        if c != 16 || h % 2 != 0 || w % 2 != 0 {
            return Err(candle_core::Error::Msg(format!(
                "SeedVR2 NaDiT expects [B, 16, T, even_H, even_W], got [{}, {}, {}, {}, {}]",
                b, c, t, h, w
            )));
        }

        // 1. Concatenate [noisy(16), cond(16), mask(1)] -> [B, 33, T, H, W]
        let mask = Tensor::ones((b, 1, t, h, w), self.dtype, &self.device)?;
        let x_cat = Tensor::cat(
            &[
                noisy_latents.to_dtype(self.dtype)?,
                cond_latents.to_dtype(self.dtype)?,
                mask,
            ],
            1,
        )?;

        // 2. Patchify (1, 2, 2): [B, 33, T, H/2, 2, W/2, 2] -> [B, T*(H/2)*(W/2), 2*2*33]
        // Exact SeedVR2 `PatchIn` einops order: "b c (T pt) (H ph) (W pw) -> b T H W (pt ph pw c)"
        let ph = h / 2;
        let pw = w / 2;
        let vid_tokens = x_cat
            .reshape(&[b, 33, t, ph, 2, pw, 2][..])?
            .permute(&[0, 2, 3, 5, 4, 6, 1][..])?
            .contiguous()?
            .reshape((b, t * ph * pw, 4 * 33))?;

        let mut vid = self.vid_in.forward(&vid_tokens, self.hadamard_h.as_ref())?;
        let mut txt = Some(self.txt_in.forward(&self.positive_conditioning, self.hadamard_h.as_ref())?);
        let txt_len = self.positive_conditioning.dim(1)?;

        // 3. Time embedding -> [1, D, 2, 3]
        let emb_raw = self.emb_in.forward(timestep, &self.device, self.dtype, self.hadamard_h.as_ref())?;
        let emb_2x3 = emb_raw.reshape((1, self.config.vid_dim, 2, 3))?;

        // 4. Precompute (4, 3, 3) 720p window plans (even = unshifted, odd = shifted) & txt RoPE
        let (_, _, txt_cos, txt_sin) =
            build_mmrope_3d(&self.rope_freqs_1d, 1, 1, 1, txt_len, &self.device)?;
        let even_plan = WindowPlan::build(&self.rope_freqs_1d, t, ph, pw, txt_len, false, &self.device)?;
        let odd_plan = WindowPlan::build(&self.rope_freqs_1d, t, ph, pw, txt_len, true, &self.device)?;

        // 5. Transformer blocks (alternating 720pwin / 720pswin per SeedVR2 config)
        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            let plan = if layer_idx % 2 == 0 { &even_plan } else { &odd_plan };
            let (next_vid, next_txt) = blk.forward(
                &vid,
                txt.as_ref(),
                &emb_2x3,
                plan,
                &txt_cos,
                &txt_sin,
                self.hadamard_h.as_ref(),
            )?;
            vid = next_vid;
            txt = next_txt;
        }

        // 6. Final output norm + AdaSingle + projection -> [B, T*ph*pw, 64]
        let out_normed = rms_norm(&vid, Some(&self.vid_out_norm), NORM_EPS)?;
        let out_shift = emb_2x3.i((.., .., 0, 0))?.broadcast_add(&self.vid_out_shift)?;
        let out_scale = emb_2x3.i((.., .., 0, 1))?.broadcast_add(&self.vid_out_scale)?;
        let out_mod = out_normed.broadcast_mul(&out_scale)?.broadcast_add(&out_shift)?;
        let patched = self.vid_out_proj.forward(&out_mod, self.hadamard_h.as_ref())?;

        // 7. Unpatchify (1, 2, 2): [B, T, ph, pw, 2, 2, 16] -> [B, 16, T, H, W]
        // Exact SeedVR2 `PatchOut` inverse of "(pt ph pw c)"
        patched
            .reshape(&[b, t, ph, pw, 2, 2, 16][..])?
            .permute(&[0, 6, 1, 2, 4, 3, 5][..])?
            .contiguous()?
            .reshape((b, 16, t, h, w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seedvr2_dit_rejects_non_safetensors() {
        let err = SeedVR2NaDiT::load("seedvr2_3b.pth", &Device::Cpu, DType::F32).err();
        assert!(err.is_some());
        assert!(err.unwrap().to_string().contains("safetensors"));
    }

    #[test]
    fn test_mmrope_3d_shapes_and_rotation() -> CandleResult<()> {
        let dev = Device::Cpu;
        let freqs: Vec<f32> = (0..21).map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / 42.0)).collect();
        let (vc, vs, tc, ts) = build_mmrope_3d(&freqs, 2, 4, 4, 8, &dev)?;
        assert_eq!(vc.dims4()?, (1, 1, 32, 126));
        assert_eq!(tc.dims4()?, (1, 1, 8, 126));

        let q = Tensor::ones((1, 4, 32, 128), DType::F32, &dev)?;
        let q_rot = apply_rotary_1d(&q, &vc, &vs)?;
        assert_eq!(q_rot.dims4()?, (1, 4, 32, 128));
        let _ = ts;
        Ok(())
    }

    #[test]
    fn test_time_embedding_sinusoidal_256() -> CandleResult<()> {
        let emb = TimeEmbedding::sinusoidal_256(1000.0, &Device::Cpu, DType::F32)?;
        assert_eq!(emb.dims2()?, (1, 256));
        Ok(())
    }

    #[test]
    fn test_720p_windows_exact_partition() {
        for &shifted in &[false, true] {
            for &(t, h, w) in &[(1, 68, 68), (2, 68, 120), (3, 45, 80)] {
                let wins = make_720p_windows(t, h, w, shifted);
                let mut seen = vec![0usize; t * h * w];
                for win in &wins {
                    for ft in win.t0..win.t1 {
                        for fh in win.h0..win.h1 {
                            for fw in win.w0..win.w1 {
                                seen[(ft * h + fh) * w + fw] += 1;
                            }
                        }
                    }
                }
                assert!(
                    seen.iter().all(|&c| c == 1),
                    "shifted={} shape=({},{},{}) did not partition every voxel exactly once",
                    shifted, t, h, w
                );
            }
        }
    }
}
