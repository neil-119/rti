//! Pure-Rust Candle SeedVR2 Video & Image Super-Resolution / Restoration Pipeline.
//!
//! Runs 100% natively in Rust (NO Python) using exclusively `.safetensors` weights from
//! `Comfy-Org/SeedVR2`:
//! - Diffusion backbone (`SeedVR2NaDiT`): 3B or 7B / 7B-sharp in FP16, FP8, or INT8 ConvRot
//! - 3D Causal EMA VAE (`SeedVR2Vae`): `seedvr2_ema_vae_fp16.safetensors`
//! - Bundled `positive_conditioning` tensor inside the `.safetensors` checkpoint
//! - 1-step adversarial diffusion distillation sampling (`t = 1000.0`, `x_0 = noise - v_pred`)
//! - Pure-Rust Wavelet & AdaIN color correction to preserve source color grading
//! - Video I/O via `ffmpeg` RGB24 pipes (preserving original FPS and audio track) + Image I/O via `image` crate

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::inference::seedvr2_dit::SeedVR2NaDiT;
use crate::inference::seedvr2_vae::SeedVR2Vae;
use crate::inference::InferenceError;
use crate::model_store::ModelStore;

/// Color-correction method applied after SeedVR2 VAE decoding to preserve input color grading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SeedVR2ColorFix {
    Wavelet,
    Adain,
    None,
}

impl Default for SeedVR2ColorFix {
    fn default() -> Self {
        Self::Wavelet
    }
}

impl SeedVR2ColorFix {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("adain") => Self::Adain,
            Some("none") | Some("off") => Self::None,
            _ => Self::Wavelet,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedVR2Config {
    pub dit_filename: String,
    pub vae_filename: String,
    pub upscale_factor: f64,
    pub target_resolution: Option<usize>,
    /// Optional target aspect ratio (e.g. "16:9", "2.39:1", "9:16", "1:1") applied via clean center-crop before upscaling.
    pub aspect_ratio: Option<String>,
    /// Spatial tile size in pixels (multiple of 16) for constant-VRAM 4K/8K tiled diffusion restoration (default: 768).
    pub tile_size: usize,
    /// Spatial overlap in pixels between adjacent tiles for feathered blending (default: 64).
    pub tile_overlap: usize,
    pub batch_size: usize,
    /// Temporal overlap in frames between adjacent video chunks for raised-cosine cross-fading (default: 4; 5 aligns 4k+1 chunks on exact 4-frame latent strides).
    #[serde(default = "default_temporal_overlap")]
    pub temporal_overlap: usize,
    pub steps: usize,
    pub color_fix: SeedVR2ColorFix,
    pub seed: u64,
}

fn default_temporal_overlap() -> usize {
    4
}

impl Default for SeedVR2Config {
    fn default() -> Self {
        Self {
            dit_filename: "seedvr2_3b_int8_convrot.safetensors".to_string(),
            vae_filename: "seedvr2_ema_vae_fp16.safetensors".to_string(),
            upscale_factor: 2.0,
            target_resolution: None,
            aspect_ratio: None,
            tile_size: 768,
            tile_overlap: 64,
            batch_size: 5,       // 4k + 1 causal VAE alignment
            temporal_overlap: 4, // smooth raised-cosine cross-fade across chunk seams
            steps: 1,            // SeedVR2 is 1-step distilled by default
            color_fix: SeedVR2ColorFix::Wavelet,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedVR2UpscaleResult {
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: f64,
    pub is_video: bool,
    pub elapsed_secs: f64,
    pub model_variant: String,
}

// ---------------------------------------------------------------------------
// Resident GPU Cache (for fast back-to-back upscales + clean VRAM handoff)
// ---------------------------------------------------------------------------

struct ResidentSeedVR2 {
    dit_path: PathBuf,
    vae_path: PathBuf,
    dit: SeedVR2NaDiT,
    vae: SeedVR2Vae,
    device: Device,
    dtype: DType,
}

static RESIDENT_SEEDVR2: OnceLock<Mutex<Option<ResidentSeedVR2>>> = OnceLock::new();

fn resident_cache() -> &'static Mutex<Option<ResidentSeedVR2>> {
    RESIDENT_SEEDVR2.get_or_init(|| Mutex::new(None))
}

/// Drops resident SeedVR2 GPU weights so other pipelines (MiniMax-H3 / ACE-Step) can reclaim VRAM.
pub fn clear_resident_seedvr2_cache() {
    if let Ok(mut guard) = resident_cache().lock() {
        if guard.is_some() {
            println!("[SeedVR2] Clearing resident GPU cache to free VRAM");
            *guard = None;
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Helpers (Safetensors Validation, Deterministic RNG, Color Fix)
// ---------------------------------------------------------------------------

pub fn enforce_safetensors_path(path: &Path) -> Result<(), InferenceError> {
    if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
        return Err(InferenceError::Config(format!(
            "Model weight format policy violation: only .safetensors files are permitted (got {:?})",
            path
        )));
    }
    Ok(())
}

/// Resolves a SeedVR2 model_id alias to its canonical `Comfy-Org/SeedVR2` `.safetensors` filename.
pub fn resolve_seedvr2_dit_filename(model_id: &str) -> String {
    let lower = model_id.trim().to_ascii_lowercase();
    if lower.ends_with(".safetensors") && lower.contains("seedvr2") {
        return lower.replace('-', "_");
    }
    match lower.as_str() {
        "seedvr2-3b-fp16" | "seedvr2_3b_fp16" => "seedvr2_3b_fp16.safetensors".to_string(),
        "seedvr2-3b-fp8" | "seedvr2-3b-fp8-e4m3fn" | "seedvr2_3b_fp8_e4m3fn" => {
            "seedvr2_3b_fp8_e4m3fn.safetensors".to_string()
        }
        "seedvr2-3b" | "seedvr2" | "seedvr2-3b-int8-convrot" | "seedvr2_3b_int8_convrot" => {
            "seedvr2_3b_int8_convrot.safetensors".to_string()
        }
        "seedvr2-7b-fp16" | "seedvr2_7b_fp16" => "seedvr2_7b_fp16.safetensors".to_string(),
        "seedvr2-7b-fp8" | "seedvr2-7b-fp8-e4m3fn" | "seedvr2_7b_fp8_e4m3fn" => {
            "seedvr2_7b_fp8_e4m3fn.safetensors".to_string()
        }
        "seedvr2-7b" | "seedvr2-7b-int8-convrot" | "seedvr2_7b_int8_convrot" => {
            "seedvr2_7b_int8_convrot.safetensors".to_string()
        }
        "seedvr2-7b-sharp-fp16" | "seedvr2_7b_sharp_fp16" => {
            "seedvr2_7b_sharp_fp16.safetensors".to_string()
        }
        "seedvr2-7b-sharp-fp8" | "seedvr2-7b-sharp-fp8-e4m3fn" => {
            "seedvr2_7b_sharp_fp8_e4m3fn.safetensors".to_string()
        }
        "seedvr2-7b-sharp" | "seedvr2-7b-sharp-int8-convrot" | "seedvr2_7b_sharp_int8_convrot" => {
            "seedvr2_7b_sharp_int8_convrot.safetensors".to_string()
        }
        _ => "seedvr2_3b_int8_convrot.safetensors".to_string(),
    }
}

/// Computes target `(width, height)`.
/// When `aspect_ratio` is specified (e.g. `"16:9"` with `target_resolution = Some(2160)`),
/// returns exact broadcast dimensions such as `(3840, 2160)` (even, ready for tiled 16-aligned restoration).
/// Otherwise preserves source aspect ratio aligned to multiples of 16.
pub fn compute_target_dimensions(
    src_w: usize,
    src_h: usize,
    upscale_factor: f64,
    target_resolution: Option<usize>,
    aspect_ratio: Option<&str>,
) -> (usize, usize) {
    if let Some(ar) = aspect_ratio.map(|s| s.trim()) {
        let ratio = match ar {
            "16:9" => Some(16.0 / 9.0),
            "9:16" => Some(9.0 / 16.0),
            "1:1" => Some(1.0),
            "2.39:1" => Some(2.39),
            _ => ar.split_once(':').and_then(|(a, b)| {
                let fa: f64 = a.parse().ok()?;
                let fb: f64 = b.parse().ok()?;
                if fa > 0.0 && fb > 0.0 { Some(fa / fb) } else { None }
            }),
        };
        if let Some(r) = ratio {
            let short_side = target_resolution.unwrap_or_else(|| {
                ((src_w.min(src_h) as f64) * upscale_factor.clamp(1.0, 6.0)).round() as usize
            });
            let (raw_w, raw_h) = if r >= 1.0 {
                ((short_side as f64 * r).round() as usize, short_side)
            } else {
                (short_side, (short_side as f64 / r).round() as usize)
            };
            // Ensure even dimensions for YUV420p H.264 (3840x2160 for 16:9 4K!)
            let even = |v: usize| ((v + 1) / 2).max(16) * 2;
            return (even(raw_w), even(raw_h));
        }
    }

    let scale = if let Some(target_short) = target_resolution {
        let short_side = src_w.min(src_h).max(1) as f64;
        (target_short as f64 / short_side).clamp(1.0, 6.0)
    } else {
        upscale_factor.clamp(1.0, 6.0)
    };
    let raw_w = ((src_w as f64) * scale).round() as usize;
    let raw_h = ((src_h as f64) * scale).round() as usize;
    let align16 = |v: usize| ((v + 8) / 16).max(2) * 16;
    (align16(raw_w), align16(raw_h))
}

/// Deterministic Box-Muller Gaussian noise generator (`[B, C, T, H, W]`).
fn seeded_randn(shape: &[usize], seed: u64, device: &Device, dtype: DType) -> Result<Tensor, InferenceError> {
    let n: usize = shape.iter().product();
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let u1 = ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        data.push((r * theta.cos()) as f32);
        if data.len() < n {
            data.push((r * theta.sin()) as f32);
        }
    }
    Ok(Tensor::from_vec(data, shape, device)?.to_dtype(dtype)?)
}

/// Builds overlapping temporal `(start, end)` chunk ranges covering `0..num_frames`.
pub fn build_temporal_chunks(num_frames: usize, chunk_size: usize, temporal_overlap: usize) -> Vec<(usize, usize)> {
    if num_frames == 0 {
        return Vec::new();
    }
    let cs = chunk_size.max(1);
    if num_frames <= cs {
        return vec![(0, num_frames)];
    }
    let ov = temporal_overlap.min(cs.saturating_sub(1));
    let stride = (cs - ov).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < num_frames {
        let end = (start + cs).min(num_frames);
        chunks.push((start, end));
        if end >= num_frames {
            break;
        }
        start += stride;
    }
    chunks
}

/// Generates temporally-consistent initial latent noise `[1, C, T_lat, H_lat, W_lat]` where each
/// latent frame `lt` is seeded by its global latent index `global_lat_start + lt`, so overlapping
/// frames across adjacent chunks share correlated diffusion priors instead of popping textures.
fn seeded_randn_temporal(
    shape: &[usize],
    base_seed: u64,
    global_lat_start: usize,
    tile_counter: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor, InferenceError> {
    if shape.len() != 5 {
        return seeded_randn(shape, base_seed.wrapping_add(tile_counter as u64), device, dtype);
    }
    let (b, c, t_lat, h_lat, w_lat) = (shape[0], shape[1], shape[2], shape[3], shape[4]);
    let mut slices = Vec::with_capacity(t_lat);
    for lt in 0..t_lat {
        let global_t = (global_lat_start + lt) as u64;
        let slice_seed = base_seed
            ^ global_t.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (tile_counter as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        slices.push(seeded_randn(&[b, c, 1, h_lat, w_lat], slice_seed, device, dtype)?);
    }
    if slices.len() == 1 {
        Ok(slices.pop().unwrap())
    } else {
        Ok(Tensor::cat(&slices, 2)?)
    }
}

/// Smooth raised-cosine cross-fade weight in `(0, 1)` for overlap index `i` of `overlap_len`.
fn raised_cosine_alpha(i: usize, overlap_len: usize) -> f32 {
    if overlap_len == 0 {
        return 1.0;
    }
    (0.5 * (1.0 - (std::f64::consts::PI * (i as f64 + 1.0) / (overlap_len as f64 + 1.0)).cos())) as f32
}

/// Pure-Rust separable 5-tap Gaussian blur (`[1, 4, 6, 4, 1] / 16`) for Wavelet color correction.
/// Unrolled interior loop avoids branch/clamp overhead on 98% of pixels.
fn blur_rgb_f32(img: &[f32], w: usize, h: usize, radius_step: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; img.len()];
    let mut out = vec![0.0f32; img.len()];
    const W0: f32 = 1.0 / 16.0;
    const W1: f32 = 4.0 / 16.0;
    const W2: f32 = 6.0 / 16.0;
    let s1 = radius_step;
    let s2 = radius_step * 2;
    let row_stride = w * 3;

    // Horizontal pass
    for y in 0..h {
        let r0 = y * row_stride;
        let row = &img[r0..r0 + row_stride];
        let dst_row = &mut tmp[r0..r0 + row_stride];
        let x_fast_end = w.saturating_sub(s2);
        for x in 0..w {
            let (i0, i1, i2, i3, i4) = if x >= s2 && x < x_fast_end {
                ((x - s2) * 3, (x - s1) * 3, x * 3, (x + s1) * 3, (x + s2) * 3)
            } else {
                let xi = x as isize;
                let max_x = (w - 1) as isize;
                (
                    (xi - s2 as isize).clamp(0, max_x) as usize * 3,
                    (xi - s1 as isize).clamp(0, max_x) as usize * 3,
                    x * 3,
                    (xi + s1 as isize).clamp(0, max_x) as usize * 3,
                    (xi + s2 as isize).clamp(0, max_x) as usize * 3,
                )
            };
            let d = x * 3;
            dst_row[d] = row[i0] * W0 + row[i1] * W1 + row[i2] * W2 + row[i3] * W1 + row[i4] * W0;
            dst_row[d + 1] = row[i0 + 1] * W0 + row[i1 + 1] * W1 + row[i2 + 1] * W2 + row[i3 + 1] * W1 + row[i4 + 1] * W0;
            dst_row[d + 2] = row[i0 + 2] * W0 + row[i1 + 2] * W1 + row[i2 + 2] * W2 + row[i3 + 2] * W1 + row[i4 + 2] * W0;
        }
    }

    // Vertical pass
    let max_y = (h - 1) as isize;
    for y in 0..h {
        let yi = y as isize;
        let r0 = (yi - s2 as isize).clamp(0, max_y) as usize * row_stride;
        let r1 = (yi - s1 as isize).clamp(0, max_y) as usize * row_stride;
        let r2 = y * row_stride;
        let r3 = (yi + s1 as isize).clamp(0, max_y) as usize * row_stride;
        let r4 = (yi + s2 as isize).clamp(0, max_y) as usize * row_stride;
        let s0_row = &tmp[r0..r0 + row_stride];
        let s1_row = &tmp[r1..r1 + row_stride];
        let s2_row = &tmp[r2..r2 + row_stride];
        let s3_row = &tmp[r3..r3 + row_stride];
        let s4_row = &tmp[r4..r4 + row_stride];
        let dst_row = &mut out[r2..r2 + row_stride];
        for i in 0..row_stride {
            dst_row[i] = s0_row[i] * W0 + s1_row[i] * W1 + s2_row[i] * W2 + s3_row[i] * W1 + s4_row[i] * W0;
        }
    }
    out
}

/// Applies pure-Rust Wavelet or AdaIN color correction to an upscaled RGB frame (`[0, 1]` f32 interleaved).
pub fn apply_color_fix_rgb(
    target_rgb: &mut [f32],
    source_rgb: &[f32],
    w: usize,
    h: usize,
    mode: SeedVR2ColorFix,
) {
    match mode {
        SeedVR2ColorFix::None => {}
        SeedVR2ColorFix::Wavelet => {
            // 5-level à trous wavelet decomposition: high-freq details from target + low-freq color from source
            let mut tgt_low = target_rgb.to_vec();
            let mut src_low = source_rgb.to_vec();
            for level in 0..5 {
                let step = 1usize << level;
                tgt_low = blur_rgb_f32(&tgt_low, w, h, step);
                src_low = blur_rgb_f32(&src_low, w, h, step);
            }
            for i in 0..target_rgb.len() {
                target_rgb[i] = (target_rgb[i] - tgt_low[i] + src_low[i]).clamp(0.0, 1.0);
            }
        }
        SeedVR2ColorFix::Adain => {
            let pixels = (w * h).max(1) as f64;
            for c in 0..3 {
                let mut t_sum = 0.0f64;
                let mut s_sum = 0.0f64;
                for p in 0..(w * h) {
                    t_sum += target_rgb[p * 3 + c] as f64;
                    s_sum += source_rgb[p * 3 + c] as f64;
                }
                let t_mean = t_sum / pixels;
                let s_mean = s_sum / pixels;
                let mut t_var = 0.0f64;
                let mut s_var = 0.0f64;
                for p in 0..(w * h) {
                    let td = target_rgb[p * 3 + c] as f64 - t_mean;
                    let sd = source_rgb[p * 3 + c] as f64 - s_mean;
                    t_var += td * td;
                    s_var += sd * sd;
                }
                let t_std = (t_var / pixels).sqrt().max(1e-5);
                let s_std = (s_var / pixels).sqrt().max(1e-5);
                for p in 0..(w * h) {
                    let v = ((target_rgb[p * 3 + c] as f64 - t_mean) / t_std) * s_std + s_mean;
                    target_rgb[p * 3 + c] = (v as f32).clamp(0.0, 1.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SeedVR2 Pipeline Runner
// ---------------------------------------------------------------------------

pub struct SeedVR2Pipeline {
    pub config: SeedVR2Config,
    locked: bool,
}

impl SeedVR2Pipeline {
    pub fn new(config: SeedVR2Config, locked: bool) -> Result<Self, InferenceError> {
        Ok(Self { config, locked })
    }

    fn resolve_weight_path(filename: &str) -> Result<PathBuf, InferenceError> {
        let store_dir = ModelStore::default_dir();
        let candidates = [
            store_dir.join("seedvr2").join(filename),
            store_dir.join(filename),
            PathBuf::from("models").join("seedvr2").join(filename),
            PathBuf::from(r"c:\repos\rti\models\seedvr2").join(filename),
        ];
        for cand in &candidates {
            if cand.exists() {
                enforce_safetensors_path(cand)?;
                return Ok(cand.clone());
            }
        }
        Err(InferenceError::Config(format!(
            "SeedVR2 weight '{}' not found. Download from Comfy-Org/SeedVR2 into {}/seedvr2/",
            filename,
            store_dir.display()
        )))
    }

    /// Upscale a video (`.mp4`/`.mov`/`.mkv`) or still image (`.png`/`.jpg`/`.webp`) using SeedVR2.
    pub fn upscale_media<F>(
        &self,
        input_path: &Path,
        output_path: &Path,
        mut on_progress: F,
    ) -> Result<SeedVR2UpscaleResult, InferenceError>
    where
        F: FnMut(f32, &str),
    {
        if self.locked {
            return Err(InferenceError::ExecutionLocked);
        }

        let t0 = Instant::now();
        on_progress(0.02, "Validating SeedVR2 .safetensors weights");

        let dit_path = Self::resolve_weight_path(&self.config.dit_filename)?;
        let vae_path = Self::resolve_weight_path(&self.config.vae_filename)?;

        // Free competing resident pipelines before loading SeedVR2 onto CUDA
        crate::inference::acestep_pipeline::clear_resident_acestep_cache();
        crate::inference::sensenova_pipeline::clear_resident_sensenova_cache();

        on_progress(0.08, "Loading SeedVR2 NaDiT & 3D Causal EMA VAE onto GPU");
        let mut cache_guard = resident_cache()
            .lock()
            .map_err(|_| InferenceError::Config("SeedVR2 resident cache lock poisoned".to_string()))?;

        let needs_load = match cache_guard.as_ref() {
            Some(r) => r.dit_path != dit_path || r.vae_path != vae_path,
            None => true,
        };
        if needs_load {
            *cache_guard = None;
            let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
            let dtype = if matches!(device, Device::Cuda(_)) {
                DType::BF16
            } else {
                DType::F32
            };
            let vae = SeedVR2Vae::load(&vae_path, &device, dtype)?;
            let dit = SeedVR2NaDiT::load(&dit_path, &device, dtype)?;
            *cache_guard = Some(ResidentSeedVR2 {
                dit_path: dit_path.clone(),
                vae_path: vae_path.clone(),
                dit,
                vae,
                device,
                dtype,
            });
        }
        let resident = cache_guard.as_ref().expect("resident SeedVR2 loaded");

        let ext = input_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_video = matches!(ext.as_str(), "mp4" | "mov" | "mkv" | "webm" | "avi");

        let (src_w, src_h, fps) = probe_media_dimensions(input_path)?;
        let (tgt_w, tgt_h) = compute_target_dimensions(
            src_w,
            src_h,
            self.config.upscale_factor,
            self.config.target_resolution,
            self.config.aspect_ratio.as_deref(),
        );

        on_progress(
            0.15,
            if is_video {
                "Decoding & resizing input video frames via ffmpeg"
            } else {
                "Decoding & resizing input image via ffmpeg"
            },
        );
        let resized_frames_u8 = decode_and_resize_media_rgb24(
            input_path,
            tgt_w,
            tgt_h,
            self.config.aspect_ratio.is_some(),
        )?;
        let num_frames = resized_frames_u8.len();
        println!(
            "[SeedVR2] Upscaling {}x{} -> {}x{} ({} frames, {:.2} fps, aspect={:?}, tile={}, variant={})",
            src_w,
            src_h,
            tgt_w,
            tgt_h,
            num_frames,
            fps,
            self.config.aspect_ratio,
            self.config.tile_size,
            self.config.dit_filename
        );

        let cond_frames_f32: Vec<Vec<f32>> = resized_frames_u8
            .into_iter()
            .map(|raw| raw.into_iter().map(|b| b as f32 / 255.0).collect())
            .collect();

        // Spatial tiling grid (constant VRAM even at 4K 3840x2160 / 8K; chunked-Q MidAttention3D supports up to 2048!)
        let tile_sz = ((self.config.tile_size.clamp(256, 2048) + 8) / 16) * 16;
        let overlap = ((self.config.tile_overlap.min(tile_sz / 4) + 8) / 16) * 16;
        let tiles_x = build_tile_ranges(tgt_w, tile_sz, overlap);
        let tiles_y = build_tile_ranges(tgt_h, tile_sz, overlap);
        let total_tiles = tiles_x.len() * tiles_y.len();

        // Temporal chunking (4k + 1 frames per chunk) with raised-cosine temporal overlap blending
        let chunk_size = if is_video {
            let raw_bs = self.config.batch_size.max(1);
            if raw_bs == 1 { 1 } else { ((raw_bs - 1) / 4).max(1) * 4 + 1 }
        } else {
            1
        };
        let t_overlap = if is_video && chunk_size > 1 {
            self.config.temporal_overlap.min(chunk_size.saturating_sub(1))
        } else {
            0
        };
        let temporal_chunks = build_temporal_chunks(num_frames, chunk_size, t_overlap);
        let total_chunks = temporal_chunks.len();

        let mut out_frames_u8: Vec<Vec<u8>> = Vec::with_capacity(num_frames);
        let mut prev_tail_f32: Vec<Vec<f32>> = Vec::new();
        let mut prev_end: usize = 0;

        for (chunk_idx, &(frame_cursor, end)) in temporal_chunks.iter().enumerate() {
            let slice = &cond_frames_f32[frame_cursor..end];
            let t_actual = slice.len();

            // Pad temporal tail to 4k + 1 if needed for causal VAE
            let t_aligned = if t_actual == 1 {
                1
            } else {
                ((t_actual - 1 + 3) / 4) * 4 + 1
            };

            let mut accum_frames: Vec<Vec<f32>> = vec![vec![0.0f32; tgt_w * tgt_h * 3]; t_actual];
            let mut weight_frames: Vec<Vec<f32>> = vec![vec![0.0f32; tgt_w * tgt_h]; t_actual];
            let mut tile_counter = 0usize;

            for &(y0, y1) in &tiles_y {
                let raw_th = y1 - y0;
                let pad_th = ((raw_th + 15) / 16) * 16;
                for &(x0, x1) in &tiles_x {
                    let raw_tw = x1 - x0;
                    let pad_tw = ((raw_tw + 15) / 16) * 16;
                    tile_counter += 1;

                    let frac_in_chunk = (tile_counter - 1) as f32 / total_tiles.max(1) as f32;
                    let progress = 0.20 + 0.72 * ((chunk_idx as f32 + frac_in_chunk) / total_chunks.max(1) as f32);
                    on_progress(
                        progress,
                        &format!(
                            "SeedVR2 chunk {}/{} tile {}/{} ({}x{})",
                            chunk_idx + 1,
                            total_chunks,
                            tile_counter,
                            total_tiles,
                            tgt_w,
                            tgt_h
                        ),
                    );

                    // Pack tile [1, 3, t_aligned, pad_th, pad_tw] in [-1, 1] with edge-replicate pad
                    let mut planar = vec![0.0f32; 3 * t_aligned * pad_th * pad_tw];
                    for ti in 0..t_aligned {
                        let src_frame = &slice[ti.min(t_actual - 1)];
                        for ly in 0..pad_th {
                            let gy = (y0 + ly).min(y1 - 1);
                            for lx in 0..pad_tw {
                                let gx = (x0 + lx).min(x1 - 1);
                                let p = (gy * tgt_w + gx) * 3;
                                for c in 0..3 {
                                    let dst_idx = ((c * t_aligned + ti) * pad_th + ly) * pad_tw + lx;
                                    planar[dst_idx] = src_frame[p + c] * 2.0 - 1.0;
                                }
                            }
                        }
                    }

                    let cond_video = Tensor::from_vec(planar, (1, 3, t_aligned, pad_th, pad_tw), &resident.device)?
                        .to_dtype(resident.dtype)?;

                    // 1. VAE Encode
                    let t_enc = Instant::now();
                    let cond_latents = resident.vae.encode(&cond_video)?;
                    drop(cond_video);
                    let enc_s = t_enc.elapsed().as_secs_f64();

                    // 2. SeedVR2 1-step (or multi-step) Flow-Matching Sampling with temporally consistent noise
                    let t_dit = Instant::now();
                    let steps = self.config.steps.max(1);
                    let global_lat_start = frame_cursor / 4;
                    let mut x = seeded_randn_temporal(
                        cond_latents.dims(),
                        self.config.seed,
                        global_lat_start,
                        tile_counter,
                        &resident.device,
                        resident.dtype,
                    )?;

                    for s in 0..steps {
                        let sigma = 1.0 - (s as f64 / steps as f64);
                        let sigma_next = 1.0 - ((s + 1) as f64 / steps as f64);
                        let dt = sigma - sigma_next;
                        let timestep = sigma * 1000.0;
                        let v_pred = resident.dit.forward(&x, &cond_latents, timestep)?;
                        let step_delta = v_pred.to_dtype(DType::F32)?.affine(dt, 0.0)?;
                        x = (x.to_dtype(DType::F32)? - step_delta)?.to_dtype(resident.dtype)?;
                    }
                    drop(cond_latents);
                    let dit_s = t_dit.elapsed().as_secs_f64();

                    // 3. VAE Decode -> feathered blend into full-frame accumulator
                    let t_dec = Instant::now();
                    let decoded = resident.vae.decode(&x)?;
                    let dec_s = t_dec.elapsed().as_secs_f64();
                    println!(
                        "[SeedVR2 Timing] chunk {}/{} tile {}/{} ({}x{}x{}, overlap={}): vae_enc={:.2}s dit={:.2}s vae_dec={:.2}s",
                        chunk_idx + 1, total_chunks, tile_counter, total_tiles, pad_tw, pad_th, t_aligned, t_overlap, enc_s, dit_s, dec_s
                    );
                    let dec_vec = decoded.flatten_all()?.to_vec1::<f32>()?;
                    let dec_t = decoded.dim(2)?;

                    for ti in 0..t_actual {
                        let ti_clamped = ti.min(dec_t - 1);
                        for ly in 0..raw_th {
                            let gy = y0 + ly;
                            let wy = feather_weight(ly, raw_th, y0 > 0, y1 < tgt_h, overlap);
                            for lx in 0..raw_tw {
                                let gx = x0 + lx;
                                let wx = feather_weight(lx, raw_tw, x0 > 0, x1 < tgt_w, overlap);
                                let w_px = (wx * wy).max(1e-4);
                                let dst_px = gy * tgt_w + gx;
                                weight_frames[ti][dst_px] += w_px;
                                for c in 0..3 {
                                    let src_idx = ((c * dec_t + ti_clamped) * pad_th + ly) * pad_tw + lx;
                                    let val = ((dec_vec[src_idx] + 1.0) * 0.5).clamp(0.0, 1.0);
                                    accum_frames[ti][dst_px * 3 + c] += val * w_px;
                                }
                            }
                        }
                    }
                }
            }

            // Normalize feathered tile weights & apply pure-Rust Wavelet/AdaIN color fix IN PARALLEL across frames!
            let t_post = Instant::now();
            let color_fix = self.config.color_fix;
            let mut chunk_f32: Vec<Vec<f32>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..t_actual)
                    .map(|ti| {
                        let acc_ref = &accum_frames[ti];
                        let w_ref = &weight_frames[ti];
                        let src_ref = &slice[ti];
                        s.spawn(move || {
                            let n_px = tgt_w * tgt_h;
                            let mut rgb_f32 = vec![0.0f32; n_px * 3];
                            for p in 0..n_px {
                                let inv_w = 1.0 / w_ref[p].max(1e-6);
                                let o = p * 3;
                                rgb_f32[o] = (acc_ref[o] * inv_w).clamp(0.0, 1.0);
                                rgb_f32[o + 1] = (acc_ref[o + 1] * inv_w).clamp(0.0, 1.0);
                                rgb_f32[o + 2] = (acc_ref[o + 2] * inv_w).clamp(0.0, 1.0);
                            }
                            apply_color_fix_rgb(&mut rgb_f32, src_ref, tgt_w, tgt_h, color_fix);
                            rgb_f32
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("color-fix worker panicked")).collect()
            });
            println!(
                "[SeedVR2 Timing] chunk {}/{} parallel post+colorfix ({} frames): {:.2}s",
                chunk_idx + 1, total_chunks, t_actual, t_post.elapsed().as_secs_f64()
            );

            // Smooth raised-cosine temporal cross-fade over the overlap with the previous chunk
            let overlap_with_prev = prev_end.saturating_sub(frame_cursor).min(prev_tail_f32.len()).min(t_actual);
            for i in 0..overlap_with_prev {
                let alpha = raised_cosine_alpha(i, overlap_with_prev);
                let one_minus = 1.0 - alpha;
                let prev_f = &prev_tail_f32[i];
                let curr_f = &chunk_f32[i];
                let mut blended = Vec::with_capacity(curr_f.len());
                for (a, b) in prev_f.iter().zip(curr_f.iter()) {
                    blended.push(((a * one_minus + b * alpha).clamp(0.0, 1.0) * 255.0).round() as u8);
                }
                out_frames_u8.push(blended);
            }
            prev_tail_f32.clear();

            // Hold back trailing overlap frames for the next chunk (if any)
            let next_overlap = if let Some(&(next_start, _)) = temporal_chunks.get(chunk_idx + 1) {
                end.saturating_sub(next_start).min(t_actual.saturating_sub(overlap_with_prev))
            } else {
                0
            };
            let emit_end = t_actual - next_overlap;
            for f in chunk_f32.drain(overlap_with_prev..emit_end) {
                out_frames_u8.push(f.into_iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect());
            }
            if next_overlap > 0 {
                // Remaining tail frames in chunk_f32 (after draining overlap_with_prev..emit_end)
                prev_tail_f32 = chunk_f32.drain(overlap_with_prev..).collect();
            }
            prev_end = end;
        }

        // Write final output (video via ffmpeg preserving original audio, or PNG image)
        if let Some(parent) = output_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if is_video {
            on_progress(0.94, "Encoding restored video via ffmpeg (preserving audio)");
            encode_video_rgb24(output_path, input_path, tgt_w, tgt_h, fps, &out_frames_u8)?;
        } else {
            on_progress(0.94, "Encoding restored PNG image via ffmpeg");
            encode_image_rgb24(output_path, tgt_w, tgt_h, &out_frames_u8[0])?;
        }

        on_progress(1.0, "SeedVR2 restoration complete");
        Ok(SeedVR2UpscaleResult {
            output_path: output_path.to_path_buf(),
            width: tgt_w,
            height: tgt_h,
            num_frames,
            fps,
            is_video,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            model_variant: self.config.dit_filename.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Spatial Tiling Helpers (constant VRAM at 4K 3840x2160 and beyond)
// ---------------------------------------------------------------------------

fn build_tile_ranges(total: usize, tile_sz: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total <= tile_sz {
        return vec![(0, total)];
    }
    let step = tile_sz.saturating_sub(overlap).max(16);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < total {
        let end = (start + tile_sz).min(total);
        let adjusted_start = if end == total && end > tile_sz {
            total - tile_sz
        } else {
            start
        };
        if ranges.last().copied() != Some((adjusted_start, end)) {
            ranges.push((adjusted_start, end));
        }
        if end >= total {
            break;
        }
        start += step;
    }
    ranges
}

fn feather_weight(pos: usize, len: usize, has_prev: bool, has_next: bool, overlap: usize) -> f32 {
    if overlap == 0 {
        return 1.0;
    }
    let mut w = 1.0f32;
    if has_prev && pos < overlap {
        w = w.min((pos as f32 + 0.5) / overlap as f32);
    }
    if has_next && pos + overlap >= len {
        let dist_from_end = len.saturating_sub(1).saturating_sub(pos);
        w = w.min((dist_from_end as f32 + 0.5) / overlap as f32);
    }
    w.clamp(1e-4, 1.0)
}

// ---------------------------------------------------------------------------
// FFmpeg Raw RGB24 Video Decode / Encode Helpers
// ---------------------------------------------------------------------------

fn probe_media_dimensions(path: &Path) -> Result<(usize, usize, f64), InferenceError> {
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()?;
    if !probe.status.success() {
        return Err(InferenceError::Config(format!(
            "ffprobe failed on {:?}: {}",
            path,
            String::from_utf8_lossy(&probe.stderr)
        )));
    }
    let meta = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    let parts: Vec<&str> = meta.split(',').collect();
    if parts.len() < 2 {
        return Err(InferenceError::Config(format!(
            "Unexpected ffprobe output for {:?}: '{}'",
            path, meta
        )));
    }
    let w: usize = parts[0].parse().unwrap_or(640);
    let h: usize = parts[1].parse().unwrap_or(360);
    let fps: f64 = if parts.len() >= 3 {
        if let Some((num, den)) = parts[2].split_once('/') {
            let n: f64 = num.parse().unwrap_or(24.0);
            let d: f64 = den.parse().unwrap_or(1.0);
            if d > 0.0 { n / d } else { 24.0 }
        } else {
            parts[2].parse().unwrap_or(24.0)
        }
    } else {
        24.0
    };
    Ok((w, h, fps))
}

fn decode_and_resize_media_rgb24(
    path: &Path,
    tgt_w: usize,
    tgt_h: usize,
    center_crop: bool,
) -> Result<Vec<Vec<u8>>, InferenceError> {
    let vf = if center_crop {
        format!(
            "scale={}:{}:force_original_aspect_ratio=increase:flags=bicubic,crop={}:{},setsar=1",
            tgt_w, tgt_h, tgt_w, tgt_h
        )
    } else {
        format!("scale={}:{}:flags=bicubic,setsar=1", tgt_w, tgt_h)
    };
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut raw = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        stdout.read_to_end(&mut raw)?;
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(InferenceError::Config("ffmpeg media decode/resize failed".to_string()));
    }

    let frame_bytes = tgt_w * tgt_h * 3;
    if frame_bytes == 0 || raw.len() < frame_bytes {
        return Err(InferenceError::Config("Decoded media contains zero frames".to_string()));
    }
    let num_frames = raw.len() / frame_bytes;
    let mut frames = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        frames.push(raw[i * frame_bytes..(i + 1) * frame_bytes].to_vec());
    }
    Ok(frames)
}

fn encode_image_rgb24(output_path: &Path, w: usize, h: usize, frame: &[u8]) -> Result<(), InferenceError> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", w, h),
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
        ])
        .arg(output_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(frame)?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg image encode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

fn encode_video_rgb24(
    output_path: &Path,
    source_for_audio: &Path,
    w: usize,
    h: usize,
    fps: f64,
    frames: &[Vec<u8>],
) -> Result<(), InferenceError> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", w, h),
            "-r",
            &format!("{:.4}", fps),
            "-i",
            "pipe:0",
            "-i",
        ])
        .arg(source_for_audio)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
        ])
        .arg(output_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        for f in frames {
            stdin.write_all(f)?;
        }
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg video encode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_target_dimensions_align16() {
        assert_eq!(compute_target_dimensions(704, 480, 2.0, None, None), (1408, 960));
        assert_eq!(compute_target_dimensions(704, 480, 2.0, Some(1080), None), (1584, 1088));
        assert_eq!(compute_target_dimensions(704, 480, 2.0, Some(2160), Some("16:9")), (3840, 2160));
        assert_eq!(compute_target_dimensions(704, 480, 2.0, Some(1080), Some("16:9")), (1920, 1080));
    }

    #[test]
    fn test_build_tile_ranges_covers_4k() {
        let tx = build_tile_ranges(3840, 768, 64);
        let ty = build_tile_ranges(2160, 768, 64);
        assert_eq!(tx.first().unwrap().0, 0);
        assert_eq!(tx.last().unwrap().1, 3840);
        assert_eq!(ty.first().unwrap().0, 0);
        assert_eq!(ty.last().unwrap().1, 2160);
        assert!(feather_weight(0, 768, false, true, 64) == 1.0);
        assert!(feather_weight(0, 768, true, true, 64) < 0.1);
        assert!(feather_weight(384, 768, true, true, 64) == 1.0);
    }

    #[test]
    fn test_resolve_seedvr2_dit_filename_aliases() {
        assert_eq!(resolve_seedvr2_dit_filename("seedvr2"), "seedvr2_3b_int8_convrot.safetensors");
        assert_eq!(resolve_seedvr2_dit_filename("seedvr2-3b-fp16"), "seedvr2_3b_fp16.safetensors");
        assert_eq!(resolve_seedvr2_dit_filename("seedvr2-7b-sharp-fp8"), "seedvr2_7b_sharp_fp8_e4m3fn.safetensors");
    }

    #[test]
    fn test_wavelet_and_adain_color_fix_bounds() {
        let src = vec![0.4f32; 8 * 8 * 3];
        let mut tgt_w = vec![0.8f32; 8 * 8 * 3];
        apply_color_fix_rgb(&mut tgt_w, &src, 8, 8, SeedVR2ColorFix::Wavelet);
        for v in &tgt_w {
            assert!((*v - 0.4).abs() < 1e-3);
        }
        let mut tgt_a = vec![0.8f32; 8 * 8 * 3];
        apply_color_fix_rgb(&mut tgt_a, &src, 8, 8, SeedVR2ColorFix::Adain);
        for v in &tgt_a {
            assert!((*v - 0.4).abs() < 1e-3);
        }
    }

    #[test]
    fn test_temporal_chunks_and_raised_cosine_overlap_exact_count() {
        for &nf in &[1usize, 5, 9, 21, 50, 240] {
            let chunks = build_temporal_chunks(nf, 21, 5);
            assert!(!chunks.is_empty());
            assert_eq!(chunks.first().unwrap().0, 0);
            assert_eq!(chunks.last().unwrap().1, nf);
            // Simulate exact frame emission count
            let mut emitted = 0usize;
            let mut prev_end = 0usize;
            let mut prev_tail = 0usize;
            for (ci, &(start, end)) in chunks.iter().enumerate() {
                let t_actual = end - start;
                let ov_prev = prev_end.saturating_sub(start).min(prev_tail).min(t_actual);
                emitted += ov_prev;
                let next_ov = chunks
                    .get(ci + 1)
                    .map(|&(ns, _)| end.saturating_sub(ns).min(t_actual.saturating_sub(ov_prev)))
                    .unwrap_or(0);
                emitted += (t_actual - next_ov) - ov_prev;
                prev_tail = next_ov;
                prev_end = end;
            }
            assert_eq!(emitted, nf, "Frame count mismatch for num_frames={}", nf);
        }
        let a0 = raised_cosine_alpha(0, 5);
        let a2 = raised_cosine_alpha(2, 5);
        let a4 = raised_cosine_alpha(4, 5);
        assert!(a0 > 0.0 && a0 < 0.2);
        assert!((a2 - 0.5).abs() < 1e-5);
        assert!(a4 > 0.8 && a4 < 1.0);
    }
}
