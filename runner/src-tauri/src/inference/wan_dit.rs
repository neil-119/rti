//! Pure Rust Candle implementation of Wan 2.1 1.3B Diffusion Transformer (DiT).
//! Loads weights strictly from `wan2.1_t2v_1.3B_fp16.safetensors`.

use std::path::Path;
use candle_core::{DType, Device, Result as CandleResult, Tensor};
use super::safetensors_loader::SafeTensorsFile;

pub struct WanDiTConfig {
    pub hidden_size: usize,         // 1536
    pub ffn_dim: usize,             // 8960
    pub num_heads: usize,           // 12
    pub head_dim: usize,            // 128
    pub num_layers: usize,          // 30
    pub in_channels: usize,         // 16
    pub patch_size: (usize, usize, usize), // (1, 2, 2)
}

impl Default for WanDiTConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1536,
            ffn_dim: 8960,
            num_heads: 12,
            head_dim: 128,
            num_layers: 30,
            in_channels: 16,
            patch_size: (1, 2, 2),
        }
    }
}

pub fn gelu_tanh(x: &Tensor) -> CandleResult<Tensor> {
    let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
    let x3 = (x.sqr()?.broadcast_mul(x)? * 0.044715)?;
    let inner = ((x + x3)? * sqrt_2_over_pi)?;
    let tanh = inner.tanh()?;
    let factor = ((tanh + 1.0)? * 0.5)?;
    x.broadcast_mul(&factor)
}

pub fn rms_norm_1d(x: &Tensor, weight: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let variance = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let x_norm = x.broadcast_div(&(variance + eps)?.sqrt()?)?;
    x_norm.broadcast_mul(weight)
}

pub fn layer_norm(x: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let diff = x.broadcast_sub(&mean)?;
    let var = diff.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    diff.broadcast_div(&(var + eps)?.sqrt()?)
}

pub fn affine_layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> CandleResult<Tensor> {
    let norm = layer_norm(x, eps)?;
    norm.broadcast_mul(weight)?.broadcast_add(bias)
}

/// Computes sinusoidal timestep embeddings [B, 256] with official [cos, sin] ordering
pub fn sinusoidal_embedding(timesteps: &Tensor, dim: usize, device: &Device) -> CandleResult<Tensor> {
    let half_dim = dim / 2;
    let mut freqs = Vec::with_capacity(half_dim);
    let log_10000 = (10000.0f64).ln();
    for i in 0..half_dim {
        let f = (-log_10000 * (i as f64) / (half_dim as f64)).exp();
        freqs.push(f as f32);
    }
    let freqs_t = Tensor::from_vec(freqs, (1, half_dim), device)?;
    let t_f32 = timesteps.to_dtype(DType::F32)?;
    let args = t_f32.matmul(&freqs_t)?;
    let sin = args.sin()?;
    let cos = args.cos()?;
    Tensor::cat(&[&cos, &sin], candle_core::D::Minus1)
}

/// Applies 3D RoPE on Q or K tensor [1, num_heads, num_tokens, 128]
pub fn apply_3d_rope(
    x: &Tensor,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    device: &Device,
) -> CandleResult<Tensor> {
    let (_b, _num_heads, num_tokens, head_dim) = x.dims4()?;
    if num_tokens != grid_t * grid_h * grid_w || head_dim != 128 {
        return Ok(x.clone());
    }

    // Official Wan 2.1 3D RoPE split for head_dim = 128 (64 complex pairs):
    // Official Wan 2.1 3D RoPE frequencies:
    // head_dim = 128
    // dim_t = 128 - 4 * (128 // 6) = 128 - 84 = 44 (22 pairs, divisor 44.0)
    // dim_h = 2 * (128 // 6) = 42 (21 pairs, divisor 42.0)
    // dim_w = 2 * (128 // 6) = 42 (21 pairs, divisor 42.0)
    let mut freqs_t = Vec::with_capacity(22);
    for k in 0..22 {
        freqs_t.push(1.0f32 / (10000.0f32).powf((2.0 * k as f32) / 44.0f32));
    }
    let mut freqs_h = Vec::with_capacity(21);
    for k in 0..21 {
        freqs_h.push(1.0f32 / (10000.0f32).powf((2.0 * k as f32) / 42.0f32));
    }
    let mut freqs_w = Vec::with_capacity(21);
    for k in 0..21 {
        freqs_w.push(1.0f32 / (10000.0f32).powf((2.0 * k as f32) / 42.0f32));
    }

    let mut cos_all = Vec::with_capacity(num_tokens * 64);
    let mut sin_all = Vec::with_capacity(num_tokens * 64);

    for t in 0..grid_t {
        let t_f = t as f32;
        for h in 0..grid_h {
            let h_f = h as f32;
            for w in 0..grid_w {
                let w_f = w as f32;

                // 22 temporal pairs
                for &f in &freqs_t {
                    let theta = t_f * f;
                    cos_all.push(theta.cos());
                    sin_all.push(theta.sin());
                }
                // 21 height pairs
                for &f in &freqs_h {
                    let theta = h_f * f;
                    cos_all.push(theta.cos());
                    sin_all.push(theta.sin());
                }
                // 21 width pairs
                for &f in &freqs_w {
                    let theta = w_f * f;
                    cos_all.push(theta.cos());
                    sin_all.push(theta.sin());
                }
            }
        }
    }

    // cos_all & sin_all: [1, 1, num_tokens, 64]
    let cos_t = Tensor::from_vec(cos_all, (1, 1, num_tokens, 64), device)?.to_dtype(x.dtype())?;
    let sin_t = Tensor::from_vec(sin_all, (1, 1, num_tokens, 64), device)?.to_dtype(x.dtype())?;

    // x shape is [1, num_heads, num_tokens, 128]
    // Reshape adjacent pairs: [1, num_heads, num_tokens, 64, 2]
    let x_pairs = x.reshape((1, _num_heads, num_tokens, 64, 2))?;
    let x_r = x_pairs.narrow(4, 0, 1)?.squeeze(4)?; // [1, num_heads, num_tokens, 64]
    let x_i = x_pairs.narrow(4, 1, 1)?.squeeze(4)?; // [1, num_heads, num_tokens, 64]

    // Complex rotation:
    // real = x_r * cos - x_i * sin
    // imag = x_r * sin + x_i * cos
    let rot_r = (x_r.broadcast_mul(&cos_t)? - x_i.broadcast_mul(&sin_t)?)?.unsqueeze(4)?;
    let rot_i = (x_r.broadcast_mul(&sin_t)? + x_i.broadcast_mul(&cos_t)?)?.unsqueeze(4)?;

    Tensor::cat(&[&rot_r, &rot_i], 4)?.reshape((1, _num_heads, num_tokens, 128))
}

pub struct WanDiT {
    config: WanDiTConfig,
    weights: SafeTensorsFile,
    device: Device,
    dtype: DType,
}

impl WanDiT {
    pub fn new<P: AsRef<Path>>(path: P, device: &Device, dtype: DType) -> CandleResult<Self> {
        let weights = SafeTensorsFile::open(path)?;
        Ok(Self {
            config: WanDiTConfig::default(),
            weights,
            device: device.clone(),
            dtype,
        })
    }

    /// Executes single flow-matching denoising step $v_\theta(x_t, t, c)$
    pub fn forward(
        &self,
        latents: &Tensor,           // [1, 16, T, H, W]
        t: &Tensor,                 // [1, 1] in [0, 1]
        text_context: &Tensor,      // [1, seq_len, 4096]
    ) -> CandleResult<Tensor> {
        let (_b, _c, grid_t, grid_h_raw, grid_w_raw) = latents.dims5()?;
        let grid_h = grid_h_raw / 2;
        let grid_w = grid_w_raw / 2;
        let num_tokens = grid_t * grid_h * grid_w;

        let sf = &self.weights;

        // 1. Patchify latents [1, 16, T, H, W] -> [1, num_tokens, 64]
        // Patch size = 1x2x2
        let lat_perm = latents
            .reshape(&[1, 16, grid_t, grid_h, 2, grid_w, 2][..])?
            .permute(&[0, 2, 3, 5, 1, 4, 6][..])? // [1, T, H/2, W/2, 16, 2, 2]
            .contiguous()?
            .reshape((1, num_tokens, 64))?;

        let patch_w = sf.load_tensor("model.diffusion_model.patch_embedding.weight", &self.device, self.dtype)?;
        let patch_b = sf.load_tensor("model.diffusion_model.patch_embedding.bias", &self.device, self.dtype)?;
        let patch_w_2d = patch_w.reshape((self.config.hidden_size, 64))?;

        let mut x = (lat_perm.broadcast_matmul(&patch_w_2d.t()?)?.broadcast_add(&patch_b))?; // [1, num_tokens, 1536]

        // 2. Timestep Modulation
        let t_scaled = (t * 1000.0)?;
        let t_sin = sinusoidal_embedding(&t_scaled, 256, &self.device)?.to_dtype(self.dtype)?;
        let te0_w = sf.load_tensor("model.diffusion_model.time_embedding.0.weight", &self.device, self.dtype)?;
        let te0_b = sf.load_tensor("model.diffusion_model.time_embedding.0.bias", &self.device, self.dtype)?;
        let te2_w = sf.load_tensor("model.diffusion_model.time_embedding.2.weight", &self.device, self.dtype)?;
        let te2_b = sf.load_tensor("model.diffusion_model.time_embedding.2.bias", &self.device, self.dtype)?;

        let t_h1 = candle_nn::ops::silu(&(t_sin.broadcast_matmul(&te0_w.t()?)?.broadcast_add(&te0_b))?)?;
        let t_emb = (t_h1.broadcast_matmul(&te2_w.t()?)?.broadcast_add(&te2_b))?; // [1, 1536] (Linear without SiLU, passed to head)

        let time_proj_w = sf.load_tensor("model.diffusion_model.time_projection.1.weight", &self.device, self.dtype)?;
        let time_proj_b = sf.load_tensor("model.diffusion_model.time_projection.1.bias", &self.device, self.dtype)?;
        let t_emb_silu = candle_nn::ops::silu(&t_emb)?; // time_projection.0 is SiLU
        let t_proj = t_emb_silu.broadcast_matmul(&time_proj_w.t()?)?.broadcast_add(&time_proj_b)?.reshape((1, 6, 1536))?;

        // 3. Text Context Projection [1, seq_len, 4096] -> [1, seq_len, 1536]
        let txt0_w = sf.load_tensor("model.diffusion_model.text_embedding.0.weight", &self.device, self.dtype)?;
        let txt0_b = sf.load_tensor("model.diffusion_model.text_embedding.0.bias", &self.device, self.dtype)?;
        let txt2_w = sf.load_tensor("model.diffusion_model.text_embedding.2.weight", &self.device, self.dtype)?;
        let txt2_b = sf.load_tensor("model.diffusion_model.text_embedding.2.bias", &self.device, self.dtype)?;

        let txt_h1 = gelu_tanh(&(text_context.broadcast_matmul(&txt0_w.t()?)?.broadcast_add(&txt0_b))?)?;
        let context = (txt_h1.broadcast_matmul(&txt2_w.t()?)?.broadcast_add(&txt2_b))?; // [1, seq_len, 1536]

        let num_heads = self.config.num_heads; // 12
        let head_dim = self.config.head_dim;   // 128
        let scale = 1.0 / (head_dim as f64).sqrt();

        // 4. Forward through 30 DiT Transformer Blocks
        for layer_idx in 0..self.config.num_layers {
            let prefix = format!("model.diffusion_model.blocks.{}", layer_idx);

            // Modulation parameters for this block
            let mod_table = sf.load_tensor(&format!("{}.modulation", prefix), &self.device, self.dtype)?; // [1, 6, 1536]
            let mod_params = mod_table.broadcast_add(&t_proj)?;

            let shift_msa = mod_params.narrow(1, 0, 1)?;
            let scale_msa = mod_params.narrow(1, 1, 1)?;
            let gate_msa  = mod_params.narrow(1, 2, 1)?;
            let shift_mlp = mod_params.narrow(1, 3, 1)?;
            let scale_mlp = mod_params.narrow(1, 4, 1)?;
            let gate_mlp  = mod_params.narrow(1, 5, 1)?;

            // === A. Self-Attention with 3D RoPE ===
            let x_norm1 = layer_norm(&x, 1e-6)?;
            let x_mod = (x_norm1.broadcast_mul(&(&scale_msa + 1.0)?)?.broadcast_add(&shift_msa))?;

            let sa_qw = sf.load_tensor(&format!("{}.self_attn.q.weight", prefix), &self.device, self.dtype)?;
            let sa_qb = sf.load_tensor(&format!("{}.self_attn.q.bias", prefix), &self.device, self.dtype)?;
            let sa_kw = sf.load_tensor(&format!("{}.self_attn.k.weight", prefix), &self.device, self.dtype)?;
            let sa_kb = sf.load_tensor(&format!("{}.self_attn.k.bias", prefix), &self.device, self.dtype)?;
            let sa_vw = sf.load_tensor(&format!("{}.self_attn.v.weight", prefix), &self.device, self.dtype)?;
            let sa_vb = sf.load_tensor(&format!("{}.self_attn.v.bias", prefix), &self.device, self.dtype)?;
            let sa_ow = sf.load_tensor(&format!("{}.self_attn.o.weight", prefix), &self.device, self.dtype)?;
            let sa_ob = sf.load_tensor(&format!("{}.self_attn.o.bias", prefix), &self.device, self.dtype)?;

            let sa_norm_q = sf.load_tensor(&format!("{}.self_attn.norm_q.weight", prefix), &self.device, self.dtype)?;
            let sa_norm_k = sf.load_tensor(&format!("{}.self_attn.norm_k.weight", prefix), &self.device, self.dtype)?;

            let q = (x_mod.broadcast_matmul(&sa_qw.t()?)?.broadcast_add(&sa_qb))?;
            let k = (x_mod.broadcast_matmul(&sa_kw.t()?)?.broadcast_add(&sa_kb))?;
            let v = (x_mod.broadcast_matmul(&sa_vw.t()?)?.broadcast_add(&sa_vb))?;

            // Q/K RMSNorm
            let q = rms_norm_1d(&q, &sa_norm_q, 1e-5)?;
            let k = rms_norm_1d(&k, &sa_norm_k, 1e-5)?;

            let q_h = q.reshape((1, num_tokens, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
            let k_h = k.reshape((1, num_tokens, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
            let v_h = v.reshape((1, num_tokens, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;

            // Apply 3D RoPE on Q & K
            let q_rot = apply_3d_rope(&q_h, grid_t, grid_h, grid_w, &self.device)?.contiguous()?;
            let k_rot = apply_3d_rope(&k_h, grid_t, grid_h, grid_w, &self.device)?.contiguous()?;

            let k_rot_t = k_rot.transpose(2, 3)?.contiguous()?;
            let attn_scores = (q_rot.matmul(&k_rot_t)? * scale)?;
            let attn_weights = candle_nn::ops::softmax(&attn_scores, candle_core::D::Minus1)?;
            let attn_out = attn_weights.matmul(&v_h)?;
            let attn_flat = attn_out.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, num_tokens, self.config.hidden_size))?;
            let sa_proj = (attn_flat.broadcast_matmul(&sa_ow.t()?)?.broadcast_add(&sa_ob))?;

            x = (x + sa_proj.broadcast_mul(&gate_msa)?)?;

            // === B. Cross-Attention with Text ===
            let norm3_w = sf.load_tensor(&format!("{}.norm3.weight", prefix), &self.device, self.dtype)?;
            let norm3_b = sf.load_tensor(&format!("{}.norm3.bias", prefix), &self.device, self.dtype)?;
            let x_ca_norm = affine_layer_norm(&x, &norm3_w, &norm3_b, 1e-6)?;

            let ca_qw = sf.load_tensor(&format!("{}.cross_attn.q.weight", prefix), &self.device, self.dtype)?;
            let ca_qb = sf.load_tensor(&format!("{}.cross_attn.q.bias", prefix), &self.device, self.dtype)?;
            let ca_kw = sf.load_tensor(&format!("{}.cross_attn.k.weight", prefix), &self.device, self.dtype)?;
            let ca_kb = sf.load_tensor(&format!("{}.cross_attn.k.bias", prefix), &self.device, self.dtype)?;
            let ca_vw = sf.load_tensor(&format!("{}.cross_attn.v.weight", prefix), &self.device, self.dtype)?;
            let ca_vb = sf.load_tensor(&format!("{}.cross_attn.v.bias", prefix), &self.device, self.dtype)?;
            let ca_ow = sf.load_tensor(&format!("{}.cross_attn.o.weight", prefix), &self.device, self.dtype)?;
            let ca_ob = sf.load_tensor(&format!("{}.cross_attn.o.bias", prefix), &self.device, self.dtype)?;

            let ca_norm_q = sf.load_tensor(&format!("{}.cross_attn.norm_q.weight", prefix), &self.device, self.dtype)?;
            let ca_norm_k = sf.load_tensor(&format!("{}.cross_attn.norm_k.weight", prefix), &self.device, self.dtype)?;

            let cq = (x_ca_norm.broadcast_matmul(&ca_qw.t()?)?.broadcast_add(&ca_qb))?;
            let ck = (context.broadcast_matmul(&ca_kw.t()?)?.broadcast_add(&ca_kb))?;
            let cv = (context.broadcast_matmul(&ca_vw.t()?)?.broadcast_add(&ca_vb))?;

            let cq = rms_norm_1d(&cq, &ca_norm_q, 1e-5)?;
            let ck = rms_norm_1d(&ck, &ca_norm_k, 1e-5)?;

            let cq_h = cq.reshape((1, num_tokens, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
            let (_b, text_len, _, _) = ck.dims4().unwrap_or((1, context.dim(1)?, 1, 1536));
            let ck_h = ck.reshape((1, text_len, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
            let cv_h = cv.reshape((1, text_len, num_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;

            let ck_h_t = ck_h.transpose(2, 3)?.contiguous()?;
            let ca_scores = (cq_h.matmul(&ck_h_t)? * scale)?;
            let ca_weights = candle_nn::ops::softmax(&ca_scores, candle_core::D::Minus1)?;
            let ca_out = ca_weights.matmul(&cv_h)?;
            let ca_flat = ca_out.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, num_tokens, self.config.hidden_size))?;
            let ca_proj = (ca_flat.broadcast_matmul(&ca_ow.t()?)?.broadcast_add(&ca_ob))?;

            x = (x + &ca_proj)?;

            // === C. Feed-Forward Network (GELU MLP) ===
            let x_norm2 = layer_norm(&x, 1e-6)?;
            let x_mlp_mod = (x_norm2.broadcast_mul(&(&scale_mlp + 1.0)?)?.broadcast_add(&shift_mlp))?;

            let ffn0_w  = sf.load_tensor(&format!("{}.ffn.0.weight", prefix), &self.device, self.dtype)?;
            let ffn0_b  = sf.load_tensor(&format!("{}.ffn.0.bias", prefix), &self.device, self.dtype)?;
            let ffn2_w  = sf.load_tensor(&format!("{}.ffn.2.weight", prefix), &self.device, self.dtype)?;
            let ffn2_b  = sf.load_tensor(&format!("{}.ffn.2.bias", prefix), &self.device, self.dtype)?;

            let ffn_h1 = gelu_tanh(&(x_mlp_mod.broadcast_matmul(&ffn0_w.t()?)?.broadcast_add(&ffn0_b))?)?;
            let ffn_out = (ffn_h1.broadcast_matmul(&ffn2_w.t()?)?.broadcast_add(&ffn2_b))?;

            x = (x + &ffn_out.broadcast_mul(&gate_mlp)?)?;

            if layer_idx == 0 || layer_idx == 29 {
                if let Ok(x_std) = x.sqr().and_then(|t| t.mean_all()).and_then(|t| t.to_vec0::<f32>()) {
                    let sa_std = sa_proj.sqr().and_then(|t| t.mean_all()).and_then(|t| t.to_vec0::<f32>()).unwrap_or(0.0);
                    let ca_std = ca_proj.sqr().and_then(|t| t.mean_all()).and_then(|t| t.to_vec0::<f32>()).unwrap_or(0.0);
                    let ffn_std = ffn_out.sqr().and_then(|t| t.mean_all()).and_then(|t| t.to_vec0::<f32>()).unwrap_or(0.0);
                    println!("    [DiT Layer {}] x_rms={:.4}, sa_rms={:.4}, ca_rms={:.4}, ffn_rms={:.4}", layer_idx, x_std.sqrt(), sa_std.sqrt(), ca_std.sqrt(), ffn_std.sqrt());
                }
            }
        }

        // 5. Final Output Head
        let head_mod = sf.load_tensor("model.diffusion_model.head.modulation", &self.device, self.dtype)?; // [1, 2, 1536]
        let h_mod_params = head_mod.broadcast_add(&t_emb.unsqueeze(1)?)?;
        let h_shift = h_mod_params.narrow(1, 0, 1)?;
        let h_scale = h_mod_params.narrow(1, 1, 1)?;

        let head_w = sf.load_tensor("model.diffusion_model.head.head.weight", &self.device, self.dtype)?; // [64, 1536]
        let head_b = sf.load_tensor("model.diffusion_model.head.head.bias", &self.device, self.dtype)?;   // [64]

        let x_norm_out = layer_norm(&x, 1e-6)?;
        let x_head = (x_norm_out.broadcast_mul(&(&h_scale + 1.0)?)?.broadcast_add(&h_shift))?;
        let out_patches = (x_head.broadcast_matmul(&head_w.t()?)?.broadcast_add(&head_b))?; // [1, num_tokens, 64]

        // 6. Official Wan 2.1 Unpatchify:
        // out_patches: [1, num_tokens, 64]
        // In WanModel, 64 features are viewed as: (*v, *patch_size, c) = (grid_t, grid_h, grid_w, 1, 2, 2, 16)
        // Einsum 'fhwpqrc->cfphqwr' -> [1, 16, grid_t, grid_h, 2, grid_w, 2]
        // Reshape -> [1, 16, grid_t, grid_h * 2, grid_w * 2]
        let v = out_patches
            .reshape(&[1, grid_t, grid_h, grid_w, 2, 2, 16][..])?
            .permute(&[0, 6, 1, 2, 4, 3, 5][..])? // [1, 16, grid_t, grid_h, 2, grid_w, 2]
            .contiguous()?
            .reshape((1, 16, grid_t, grid_h_raw, grid_w_raw))?;

        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wan_dit_rejects_non_safetensors_and_corrupt_files() {
        assert!(WanDiT::new("bad_weights.ckpt", &Device::Cpu, DType::F32).is_err());
        let bad_st = std::env::temp_dir().join(format!("wan_dit_corrupt_{}.safetensors", uuid::Uuid::new_v4()));
        std::fs::write(&bad_st, b"NOT_A_SAFETENSORS_HEADER").unwrap();
        assert!(WanDiT::new(&bad_st, &Device::Cpu, DType::F32).is_err());
        let _ = std::fs::remove_file(&bad_st);
    }

    #[test]
    fn test_apply_3d_rope_preserves_shape() {
        let q = Tensor::zeros((1, 12, 8, 128), DType::F32, &Device::Cpu).unwrap();
        let rot = apply_3d_rope(&q, 2, 2, 2, &Device::Cpu).unwrap();
        assert_eq!(rot.dims4().unwrap(), (1, 12, 8, 128));
    }
}
