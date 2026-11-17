//! Pure Rust MiniMax H3 Video+Audio Generation Pipeline (upstream Comfy-Org/MiniMax-H3 parity).
//! Orchestrates the sequential 4-stage flow matching upstream MiniMax-H3 behavior:
//!   Stage 1: 50-layer Causal Qwen3-VL 32B Prompt + Vision Encoder (alone in VRAM)
//!   Stage 2: Optional 3D Video VAE & BigVGAN Audio VAE conditioning encoders -> 50-block MiniMax DiT
//!            with PackedLayout (`[text | cond / cond_audio / ref_img / ref_audio | audio | video]`)
//!            sampled with `simple_scheduler` (`shift_v = 12.0`, `shift_a = 3.0`) and `res_multistep`
//!   Stage 3: 36-block 3D ViT Video VAE (`decode_temporal`) & 32 kHz Stereo BigVGAN v2 Audio Decoder
//!   Stage 4: FFmpeg lossless H.264 + 32 kHz stereo AAC MP4 muxing (zero manual audio/video post-processing)
//!
//! Licensed under the Apache License, Version 2.0.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use sha2::{Digest, Sha256};

use crate::inference::minimax_audio_vae::{BigVGANAudioDecoder, BigVGANAudioEncoder};
use crate::inference::minimax_dit::{
    time_shift_sigma, MiniMaxDiT, MiniMaxKeyframeCond, MiniMaxPackedConditioning, MiniMaxRefCond,
};
use crate::inference::minimax_qwen::encode_minimax_qwen3vl_with_vision;
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::ProgressUpdate;

/// Native frame rate of MiniMax H3 video generation (`24 fps`).
pub const MINIMAX_FPS: f64 = 24.0;
/// Audio latent frame rate of the MiniMax H3 BigVGAN Audio VAE (`32 kHz / 800 hop = 40 Hz`).
pub const AUDIO_LATENTS_PER_SEC: f64 = 40.0;
/// Reference image alignment grid multiple matching the 3D VAE (16px) and 2x2 DiT patch (32px).
const CANVAS_MULTIPLE: usize = 32;
/// Maximum reference image count per request (matching `MiniMaxH3ReferenceToVideo`, `max=9`).
const MAX_REF_IMAGES: usize = 9;
/// Maximum reference audio duration in seconds supported by MiniMax H3 (`<= 15.0s`).
const MAX_REF_AUDIO_SECS: f64 = 15.0;

/// Unified configuration options for MiniMax H3 generation.
#[derive(Clone, Default)]
pub struct MiniMaxChainedOptions<'a> {
    pub custom_sigmas: Option<Vec<f64>>,
    pub on_progress: Option<&'a dyn Fn(ProgressUpdate)>,
    pub reference_audio_path: Option<&'a Path>,
    pub reference_audio_tail_path: Option<&'a Path>,
    pub reference_image_paths: Option<&'a [PathBuf]>,
    pub first_frame_path: Option<&'a Path>,
    pub seed: Option<u64>,
    pub continuation: bool,
    pub enable_scene_cuts: bool,
    pub camera_movement: Option<&'a str>,
}

/// Snaps a frame count up to MiniMax H3's native `17k + 5` frame grid at `24 fps`
/// (`5, 22, 39, ..., 124, ..., 192, ..., 243, ..., 362`).
pub fn align_frame_count(n: usize) -> usize {
    let mut aligned = n.max(5);
    while aligned % 17 != 5 {
        aligned += 1;
    }
    aligned
}

/// Maps an aligned `17k + 5` pixel frame count to the DiT's video latent temporal length `T`.
pub fn video_latent_t(frame_count: usize) -> usize {
    if frame_count <= 5 {
        2
    } else {
        ((frame_count - 5) / 17) * 5 + 2
    }
}

/// Computes `(frame_count, video_latent_t, audio_latent_t)` matching `temporal_shape` in ComfyUI's
/// `comfy_extras/nodes_minimax_h3.py`.
pub fn temporal_shape(duration_secs: f64) -> (usize, usize, usize) {
    let clamped_dur = duration_secs.clamp(0.2, 15.0);
    let raw_frames = ((clamped_dur * MINIMAX_FPS).round() as usize).max(5);
    let frame_count = align_frame_count(raw_frames);
    let duration = (frame_count as f64) / MINIMAX_FPS;
    let lat_t = video_latent_t(frame_count);
    let audio_t = (duration * AUDIO_LATENTS_PER_SEC).round().max(1.0) as usize;
    (frame_count, lat_t, audio_t)
}

/// Aspect-preserving scale (down only) of a reference image `(orig_w, orig_h)` to fit the
/// generation pixel area `(target_area)`, rounded per-axis to multiples of `32` (`"match"` mode).
pub fn adapt_ref_image_dims(orig_w: usize, orig_h: usize, target_area: usize) -> (usize, usize) {
    if orig_w == 0 || orig_h == 0 || target_area == 0 {
        return (960, 544);
    }
    let scale = (target_area as f64 / (orig_w as f64 * orig_h as f64))
        .sqrt()
        .min(1.0);
    let round_32 = |v: f64| -> usize {
        (((v * scale) / (CANVAS_MULTIPLE as f64)).round() as usize * CANVAS_MULTIPLE)
            .max(CANVAS_MULTIPLE)
    };
    (round_32(orig_w as f64), round_32(orig_h as f64))
}

/// Generates unit-variance Gaussian noise deterministically when `seed` is provided.
pub fn seeded_randn(
    seed: Option<u64>,
    stream_tag: u64,
    shape: &[usize],
    device: &Device,
) -> CandleResult<Tensor> {
    let Some(base_seed) = seed else {
        return Tensor::randn(0.0f32, 1.0f32, shape, device);
    };
    let numel: usize = shape.iter().product();
    let mut state = base_seed
        ^ stream_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ 0xBF58_476D_1CE4_E5B9;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut vals = Vec::with_capacity(numel);
    while vals.len() < numel {
        let u1 = (((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
        let u2 = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        vals.push((mag * theta.cos()) as f32);
        if vals.len() < numel {
            vals.push((mag * theta.sin()) as f32);
        }
    }
    Tensor::from_vec(vals, shape, device)
}

/// Computes `simple_scheduler` sigmas over `ModelSamplingDiscreteFlow(shift, timesteps=1000)`
/// matching ComfyUI (`simple_scheduler` in `comfy/samplers.py` + `ModelSamplingDiscreteFlow` in
/// `comfy/model_sampling.py`). Returns `steps + 1` sigmas descending from `1.0` to `0.0`.
pub fn simple_flow_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    let steps = steps.max(1);
    let timesteps = 1000usize;
    let mut table = Vec::with_capacity(timesteps);
    for j in 1..=timesteps {
        let t_grid = (j as f64) / (timesteps as f64);
        table.push((shift * t_grid) / (1.0 + (shift - 1.0) * t_grid));
    }
    let ss = (timesteps as f64) / (steps as f64);
    let mut sigmas = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let offset = ((x as f64) * ss).floor() as usize;
        let idx = (timesteps - 1).saturating_sub(offset);
        sigmas.push(table[idx]);
    }
    sigmas.push(0.0);
    sigmas
}

/// Backward-compatible alias for `simple_flow_sigmas`.
pub fn build_flow_matching_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    simple_flow_sigmas(steps, shift)
}

/// Performs one deterministic (`eta = 0`) step of ComfyUI's `res_multistep` 2nd-order exponential
/// Adams-Bashforth ODE integrator in flow-matching `CONST` parameterization (`denoised = x + v_pred * sigma`).
/// Falls back to exact Euler on the initial step (`old_denoised == None`) and final `sigma_next == 0.0` step.
pub fn res_multistep_step(
    x: &Tensor,
    v_pred: &Tensor,
    sigma_prev: Option<f64>,
    sigma: f64,
    sigma_next: f64,
    old_denoised: Option<&Tensor>,
) -> CandleResult<(Tensor, Tensor)> {
    let denoised = (x + (v_pred * sigma)?)?;
    let next_x = if sigma_next <= 0.0 || old_denoised.is_none() || sigma_prev.is_none() {
        let dt = sigma_next - sigma;
        let d = v_pred.neg()?;
        (x + (d * dt)?)?
    } else {
        let prev_den = old_denoised.expect("checked Some");
        let s_prev = sigma_prev.expect("checked Some");
        let t = -sigma.ln();
        let t_next = -sigma_next.ln();
        let t_prev = -s_prev.ln();
        let h = t_next - t;
        let c2 = (t_prev - t) / h;

        let phi1 = (-h).exp_m1() / (-h);
        let phi2 = (phi1 - 1.0) / (-h);
        let (b1, b2) = if !c2.is_finite() || c2.abs() < 1e-12 {
            (phi1, 0.0)
        } else {
            (phi1 - phi2 / c2, phi2 / c2)
        };

        let exp_neg_h = (-h).exp();
        let term_curr = (&denoised * (h * b1))?;
        let term_prev = (prev_den * (h * b2))?;
        (((x * exp_neg_h)? + term_curr)? + term_prev)?
    };
    Ok((next_x, denoised))
}

fn resolve_ffmpeg() -> &'static str {
    if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

fn resolve_ffprobe() -> &'static str {
    if Path::new(r"C:\bin\ffprobe.exe").exists() {
        r"C:\bin\ffprobe.exe"
    } else {
        "ffprobe"
    }
}

fn validate_enclave_media_path(input_path: &Path) -> CandleResult<&str> {
    let file_name = input_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let input_str = input_path.to_str().unwrap_or("");
    if !input_path.is_file()
        || input_str.is_empty()
        || input_str.starts_with('-')
        || !crate::enclave::is_allowed_media_file(file_name)
    {
        return Err(candle_core::Error::Msg(format!(
            "Invalid or disallowed media input path: {:?}",
            input_path
        )));
    }
    Ok(input_str)
}

/// Probes width and height of an image or video via `ffprobe`.
pub fn probe_media_dimensions(input_path: &Path) -> Option<(usize, usize)> {
    let input_str = validate_enclave_media_path(input_path).ok()?;
    let output = Command::new(resolve_ffprobe())
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
            input_str,
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next()?.trim();
    let (w_str, h_str) = line.split_once('x')?;
    let w = w_str.trim().parse::<usize>().ok()?;
    let h = h_str.trim().parse::<usize>().ok()?;
    if w > 0 && h > 0 {
        Some((w, h))
    } else {
        None
    }
}

/// Extracts a raw RGB24 frame from an image or video input path using FFmpeg (Lanczos scaling)
/// with strict enclave validation.
pub fn extract_frame_rgb(
    input_path: &Path,
    width: usize,
    height: usize,
) -> CandleResult<Vec<u8>> {
    let input_str = validate_enclave_media_path(input_path)?;

    let temp_raw = std::env::temp_dir().join(format!("mm_ref_{}.raw", uuid::Uuid::new_v4()));
    let output = Command::new(resolve_ffmpeg())
        .args([
            "-nostdin",
            "-y",
            "-i",
            input_str,
            "-vframes",
            "1",
            "-vf",
            &format!("scale={}x{}:flags=lanczos", width, height),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            temp_raw.to_str().unwrap_or(""),
        ])
        .output()
        .map_err(|e| candle_core::Error::Msg(format!("Failed to execute ffmpeg: {}", e)))?;

    if !output.status.success() || !temp_raw.is_file() {
        let _ = std::fs::remove_file(&temp_raw);
        return Err(candle_core::Error::Msg(
            "Failed to extract reference frame via FFmpeg".into(),
        ));
    }

    let bytes_res = std::fs::read(&temp_raw);
    let _ = std::fs::remove_file(&temp_raw);
    let bytes = bytes_res
        .map_err(|e| candle_core::Error::Msg(format!("Failed to read raw frame: {}", e)))?;

    let expected = width * height * 3;
    if bytes.len() < expected {
        return Err(candle_core::Error::Msg(format!(
            "Reference frame raw data incomplete: got {} bytes, expected {}",
            bytes.len(),
            expected
        )));
    }
    Ok(bytes)
}

/// Decodes any FFmpeg-supported audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, etc.) into
/// interleaved 32 kHz stereo `f32` PCM (`<= MAX_REF_AUDIO_SECS`), matching ComfyUI `_encode_ref_audio`.
fn decode_audio_32k_stereo(input_path: &Path, max_secs: f64) -> CandleResult<Vec<f32>> {
    let input_str = validate_enclave_media_path(input_path)?;
    let max_arg = format!("{:.3}", max_secs.clamp(0.1, MAX_REF_AUDIO_SECS));
    let output = Command::new(resolve_ffmpeg())
        .args([
            "-nostdin",
            "-v",
            "error",
            "-i",
            input_str,
            "-t",
            &max_arg,
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "pipe:1",
        ])
        .output()
        .map_err(|e| candle_core::Error::Msg(format!("Failed to decode audio via ffmpeg: {}", e)))?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(candle_core::Error::Msg(format!(
            "FFmpeg audio decode error for {:?}: {}",
            input_path, err
        )));
    }
    let raw = &output.stdout;
    if raw.len() < 8 {
        return Err(candle_core::Error::Msg(format!(
            "Audio file {:?} produced empty 32 kHz PCM",
            input_path
        )));
    }
    let usable_bytes = (raw.len() / 8) * 8;
    let mut pcm = Vec::with_capacity(usable_bytes / 4);
    for chunk in raw[..usable_bytes].chunks_exact(4) {
        pcm.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(pcm)
}

/// Generates a photorealistic video clip at 960x544 using the pure Rust MiniMax H3 pipeline on CUDA.
pub fn generate_minimax_h3_video(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    steps: usize,
    cuda_device_id: usize,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_chained(
        prompt,
        models_dir,
        output_mp4,
        960,
        544,
        steps,
        5.0,
        true,
        cuda_device_id,
    )
}

/// Generates a photorealistic video clip with custom duration in seconds.
pub fn generate_minimax_h3_video_duration(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    duration_secs: f64,
    steps: usize,
    cuda_device_id: usize,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_chained(
        prompt,
        models_dir,
        output_mp4,
        960,
        544,
        steps,
        duration_secs,
        true,
        cuda_device_id,
    )
}

/// Generates a photorealistic video clip with explicit resolution (aligned to 32px for 16px VAE * 2x2 DiT patch).
pub fn generate_minimax_h3_video_with_resolution(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    width: usize,
    height: usize,
    steps: usize,
    cuda_device_id: usize,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_chained(
        prompt,
        models_dir,
        output_mp4,
        width,
        height,
        steps,
        5.0,
        true,
        cuda_device_id,
    )
}

/// Generates an AV video clip with synchronized 32 kHz stereo audio.
pub fn generate_minimax_h3_video_chained(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    width: usize,
    height: usize,
    steps: usize,
    duration_secs: f64,
    enable_audio: bool,
    cuda_device_id: usize,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_chained_with_progress(
        prompt,
        models_dir,
        output_mp4,
        width,
        height,
        steps,
        duration_secs,
        enable_audio,
        cuda_device_id,
        None,
    )
}

/// Generates an AV video clip with synchronized 32 kHz stereo audio and progress updates.
pub fn generate_minimax_h3_video_chained_with_progress(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    width: usize,
    height: usize,
    steps: usize,
    duration_secs: f64,
    enable_audio: bool,
    cuda_device_id: usize,
    on_progress: Option<&dyn Fn(ProgressUpdate)>,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_chained_with_options(
        prompt,
        models_dir,
        output_mp4,
        width,
        height,
        steps,
        duration_secs,
        enable_audio,
        cuda_device_id,
        None,
        on_progress,
        None,
        None,
        None,
    )
}

/// Generates an AV video clip with backward-compatible 14-argument signature delegating to `MiniMaxChainedOptions`.
pub fn generate_minimax_h3_video_chained_with_options(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    width: usize,
    height: usize,
    steps: usize,
    duration_secs: f64,
    enable_audio: bool,
    cuda_device_id: usize,
    custom_sigmas: Option<Vec<f64>>,
    on_progress: Option<&dyn Fn(ProgressUpdate)>,
    reference_audio_path: Option<&Path>,
    reference_image_paths: Option<&[PathBuf]>,
    first_frame_path: Option<&Path>,
) -> CandleResult<PathBuf> {
    generate_minimax_h3_video_with_options(
        prompt,
        models_dir,
        output_mp4,
        width,
        height,
        steps,
        duration_secs,
        enable_audio,
        cuda_device_id,
        MiniMaxChainedOptions {
            custom_sigmas,
            on_progress,
            reference_audio_path,
            reference_image_paths,
            first_frame_path,
            ..Default::default()
        },
    )
}

fn select_dit_checkpoint(models_dir: &Path, use_ref2va: bool, has_custom_sigmas: bool) -> PathBuf {
    if use_ref2va {
        let ref2va_candidates = [
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "minimax_h3_ref2va_pruned_bf16.safetensors",
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "minimax_h3_fl2va_pruned_bf16.safetensors",
        ];
        return ref2va_candidates
            .iter()
            .map(|name| models_dir.join(name))
            .find(|p| p.exists())
            .unwrap_or_else(|| models_dir.join("minimax_h3_ref2va_pruned_int8_convrot.safetensors"));
    }

    if has_custom_sigmas {
        let fast_candidates = [
            "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
            "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors",
            "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors",
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "minimax_h3_fl2va_pruned_bf16.safetensors",
        ];
        return fast_candidates
            .iter()
            .map(|name| models_dir.join(name))
            .find(|p| p.exists())
            .unwrap_or_else(|| models_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors"));
    }

    let fl2va_candidates = [
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "minimax_h3_fl2va_pruned_bf16.safetensors",
        "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
    ];
    fl2va_candidates
        .iter()
        .map(|name| models_dir.join(name))
        .find(|p| p.exists())
        .unwrap_or_else(|| models_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
}

/// Generates a MiniMax H3 audio-video clip in a single native pass (`5..15s` configurable on the
/// `17k + 5` frame grid at `24 fps`) using stock Qwen3-VL vision+text encoding, PackedLayout DiT,
/// `simple_scheduler` (`shift_v = 12.0`, `shift_a = 3.0`), `res_multistep` ODE sampling, and
/// temporal Video VAE + 32 kHz stereo BigVGAN Audio VAE decoding.
pub fn generate_minimax_h3_video_with_options(
    prompt: &str,
    models_dir: &Path,
    output_mp4: &Path,
    width: usize,
    height: usize,
    steps: usize,
    duration_secs: f64,
    enable_audio: bool,
    cuda_device_id: usize,
    opts: MiniMaxChainedOptions<'_>,
) -> CandleResult<PathBuf> {
    let t_total = Instant::now();
    let custom_sigmas = opts.custom_sigmas;
    let on_progress = opts.on_progress;

    let width = ((width.max(192) + 31) / 32) * 32;
    let height = ((height.max(192) + 31) / 32) * 32;
    let lat_h = height / 16;
    let lat_w = width / 16;

    let (frame_count, lat_t, audio_t) = temporal_shape(duration_secs);
    let effective_duration = (frame_count as f64) / MINIMAX_FPS;

    let shift_v = 12.0f64;
    let shift_a = 3.0f64;
    let sigmas_v = match custom_sigmas {
        Some(ref s) if s.len() >= 2 => s.clone(),
        _ => simple_flow_sigmas(steps.clamp(4, 50), shift_v),
    };
    let total_steps = sigmas_v.len().saturating_sub(1);
    let sigmas_a: Vec<f64> = sigmas_v
        .iter()
        .map(|&sv| {
            if sv <= 0.0 {
                0.0
            } else {
                time_shift_sigma(sv, shift_v, shift_a)
            }
        })
        .collect();

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 2,
            step: Some(0),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(1),
            stage: Some("Initializing".into()),
        });
    }

    // -----------------------------------------------------------------------
    // Prepare Conditioning Inputs (Images + Reference Audio, CPU-side FFmpeg)
    // -----------------------------------------------------------------------
    let mut keyframe_rgbs: Vec<(Vec<u8>, usize, usize)> = Vec::new();
    let first_frame_rgb = if let Some(fp) = opts.first_frame_path {
        if fp.is_file() {
            let rgb = extract_frame_rgb(fp, width, height)?;
            keyframe_rgbs.push((rgb.clone(), width, height));
            Some((rgb, width, height))
        } else {
            None
        }
    } else {
        None
    };

    let mut ref_image_rgbs: Vec<(Vec<u8>, usize, usize, PathBuf)> = Vec::new();
    if let Some(paths) = opts.reference_image_paths {
        let target_area = width * height;
        for p in paths.iter().take(MAX_REF_IMAGES) {
            if !p.is_file() {
                continue;
            }
            let (orig_w, orig_h) = probe_media_dimensions(p).unwrap_or((width, height));
            let (tw, th) = adapt_ref_image_dims(orig_w, orig_h, target_area);
            let rgb = extract_frame_rgb(p, tw, th)?;
            ref_image_rgbs.push((rgb, tw, th, p.clone()));
        }
    }

    // Order of <Picture i> presented to Qwen matches conditioning slots:
    //   - FL2VA: first_frame as <Picture 1>
    //   - Ref2VA: ref_images as <Picture 1..N> (after optional first_frame keyframe if both passed)
    let mut qwen_images: Vec<(Vec<u8>, usize, usize)> = Vec::with_capacity(
        keyframe_rgbs.len() + ref_image_rgbs.len(),
    );
    qwen_images.extend(keyframe_rgbs.iter().cloned());
    for (rgb, tw, th, _) in &ref_image_rgbs {
        qwen_images.push((rgb.clone(), *tw, *th));
    }

    let ref_audio_pcm_32k = if let Some(ap) = opts.reference_audio_path {
        if ap.is_file() {
            Some((decode_audio_32k_stereo(ap, MAX_REF_AUDIO_SECS)?, ap.to_path_buf()))
        } else {
            None
        }
    } else {
        None
    };

    let tail_audio_pcm_32k = if let Some(tp) = opts.reference_audio_tail_path {
        if tp.is_file() {
            let mut pcm = decode_audio_32k_stereo(tp, 1.0)?;
            let keep_samples = 16000usize * 2; // last ~0.5s (20 audio latents)
            if pcm.len() > keep_samples {
                pcm = pcm[pcm.len() - keep_samples..].to_vec();
            }
            Some(pcm)
        } else {
            None
        }
    } else {
        None
    };

    let has_ref_audio = ref_audio_pcm_32k.is_some();
    let use_ref2va = !ref_image_rgbs.is_empty() || has_ref_audio;
    let dit_path = select_dit_checkpoint(models_dir, use_ref2va, custom_sigmas.is_some());
    let text_path = models_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = models_dir.join("tokenizer");
    let video_vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");

    let mode_label = if use_ref2va {
        "Ref2VA"
    } else if first_frame_rgb.is_some() {
        "FL2VA"
    } else {
        "T2VA"
    };

    println!("==================================================================");
    println!("[RTI Pure Rust MiniMax-H3] Mode: {} | Checkpoint: {:?}", mode_label, dit_path.file_name().unwrap_or_default());
    println!(
        "  Duration: {:.2}s ({} frames @ 24fps, video lat_t={}, audio lat_t={}, {}x{}), Steps: {}, Seed: {:?}",
        effective_duration, frame_count, lat_t, audio_t, width, height, total_steps, opts.seed
    );
    println!(
        "  Conditioning: first_frame={}, ref_images={}, ref_audio={}, tail_audio={}",
        first_frame_rgb.is_some(),
        ref_image_rgbs.len(),
        has_ref_audio,
        tail_audio_pcm_32k.is_some()
    );
    println!("==================================================================");

    let dtype = DType::BF16;

    // -----------------------------------------------------------------------
    // Stage 1: Qwen3-VL 32B Prompt + Vision Encoding (alone in VRAM)
    // -----------------------------------------------------------------------
    let (qwen_embed_cpu, text_token_tags) = {
        let dev1 = Device::new_cuda(cuda_device_id)?;
        let (embed, tags) = encode_minimax_qwen3vl_with_vision(
            prompt,
            &qwen_images,
            has_ref_audio,
            &text_path,
            &tok_path,
            &dev1,
            dtype,
        )?;
        println!(
            "[RTI Pure Rust MiniMax-H3] Stage 1 complete: Qwen3-VL embeds {:?} ({} vision/text tags)",
            embed.dims(),
            tags.len()
        );
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 8,
                step: Some(0),
                total_steps: Some(total_steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Text & Vision Encoding".into()),
            });
        }
        (embed.to_device(&Device::Cpu)?, tags)
    };

    // -----------------------------------------------------------------------
    // Stage 1.5: Encode Visual & Audio Condition Latents before loading 21GB DiT
    // -----------------------------------------------------------------------
    let mut keyframes_cpu: Vec<MiniMaxKeyframeCond> = Vec::new();
    let mut refs_cpu: Vec<MiniMaxRefCond> = Vec::new();

    if first_frame_rgb.is_some() || !ref_image_rgbs.is_empty() {
        let dev_vae_enc = Device::new_cuda(cuda_device_id)?;
        if let Some((ref rgb, w, h)) = first_frame_rgb {
            let z_first = MiniMaxH3VideoVAE::encode_rgb_image(&video_vae_path, rgb, w, h, &dev_vae_enc)?
                .to_device(&Device::Cpu)?;
            keyframes_cpu.push(MiniMaxKeyframeCond {
                resolved_frame_index: 0,
                video_latent: Some(z_first),
                audio_latent: None,
            });
        }
        for (idx, (rgb, tw, th, p)) in ref_image_rgbs.iter().enumerate() {
            let z_ref = MiniMaxH3VideoVAE::encode_rgb_image(&video_vae_path, rgb, *tw, *th, &dev_vae_enc)?
                .to_device(&Device::Cpu)?;
            println!(
                "[RTI Pure Rust MiniMax-H3] Encoded <Picture {}> ({}x{}, {:?}) -> latent {:?}",
                keyframe_rgbs.len() + idx + 1,
                tw,
                th,
                p.file_name().unwrap_or_default(),
                z_ref.dims()
            );
            refs_cpu.push(MiniMaxRefCond::Image { latent: z_ref });
        }
    }

    if ref_audio_pcm_32k.is_some() || tail_audio_pcm_32k.is_some() {
        if audio_vae_path.exists() {
            let dev_aenc = Device::new_cuda(cuda_device_id)?;
            let audio_enc = BigVGANAudioEncoder::load(&audio_vae_path, &dev_aenc)?;
            if let Some((ref pcm, ref p)) = ref_audio_pcm_32k {
                let z_aud = audio_enc.encode(pcm, 2, &dev_aenc)?.to_device(&Device::Cpu)?;
                println!(
                    "[RTI Pure Rust MiniMax-H3] Encoded <Audio 1> ({:.2}s, {:?}) -> latent {:?}",
                    pcm.len() as f64 / 64000.0,
                    p.file_name().unwrap_or_default(),
                    z_aud.dims()
                );
                refs_cpu.push(MiniMaxRefCond::Audio { audio_latent: z_aud });
            }
            if let Some(ref tail_pcm) = tail_audio_pcm_32k {
                let z_tail = audio_enc.encode(tail_pcm, 2, &dev_aenc)?.to_device(&Device::Cpu)?;
                if let Some(kf0) = keyframes_cpu.first_mut() {
                    kf0.audio_latent = Some(z_tail);
                } else {
                    keyframes_cpu.push(MiniMaxKeyframeCond {
                        resolved_frame_index: 0,
                        video_latent: None,
                        audio_latent: Some(z_tail),
                    });
                }
            }
        } else {
            eprintln!(
                "[RTI Pure Rust MiniMax-H3] Warning: Audio VAE not found at {:?}; skipping audio reference encoding.",
                audio_vae_path
            );
        }
    }

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 14,
            step: Some(0),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(1),
            stage: Some("Loading DiT".into()),
        });
    }

    // -----------------------------------------------------------------------
    // Stage 2: 50-Block MiniMax DiT Packed Denoising (`res_multistep`, `eta = 0`)
    // -----------------------------------------------------------------------
    let seed_base = opts.seed.unwrap_or_else(|| {
        let mut h = Sha256::new();
        h.update(prompt.as_bytes());
        h.update(frame_count.to_le_bytes());
        h.update(width.to_le_bytes());
        h.update(height.to_le_bytes());
        let dig = h.finalize();
        u64::from_le_bytes(dig[0..8].try_into().unwrap_or([0x5A; 8]))
    });

    let (video_latents_cpu, audio_latents_cpu) = {
        let dev2 = Device::new_cuda(cuda_device_id)?;
        let dit = MiniMaxDiT::load(&dit_path, &dev2, dtype)?;
        let q_cuda = qwen_embed_cpu.to_device(&dev2)?;
        let refined_text = dit.refine_text(&q_cuda)?;
        drop(q_cuda);

        let mut keyframes_dev = Vec::with_capacity(keyframes_cpu.len());
        for kf in keyframes_cpu {
            keyframes_dev.push(MiniMaxKeyframeCond {
                resolved_frame_index: kf.resolved_frame_index,
                video_latent: kf
                    .video_latent
                    .as_ref()
                    .map(|t| t.to_device(&dev2))
                    .transpose()?,
                audio_latent: kf
                    .audio_latent
                    .as_ref()
                    .map(|t| t.to_device(&dev2))
                    .transpose()?,
            });
        }
        let mut refs_dev = Vec::with_capacity(refs_cpu.len());
        for r in refs_cpu {
            match r {
                MiniMaxRefCond::Image { latent } => {
                    refs_dev.push(MiniMaxRefCond::Image {
                        latent: latent.to_device(&dev2)?,
                    });
                }
                MiniMaxRefCond::Audio { audio_latent } => {
                    refs_dev.push(MiniMaxRefCond::Audio {
                        audio_latent: audio_latent.to_device(&dev2)?,
                    });
                }
            }
        }

        let packed_cond = MiniMaxPackedConditioning {
            text_token_tags: Some(text_token_tags),
            keyframes: keyframes_dev,
            refs: refs_dev,
        };

        let mut video_x = seeded_randn(Some(seed_base), 1, &[1, 24, lat_t, lat_h, lat_w], &dev2)?;
        let mut audio_x = seeded_randn(Some(seed_base), 2, &[1, 32, 2, audio_t], &dev2)?;

        let mut old_den_v: Option<Tensor> = None;
        let mut old_den_a: Option<Tensor> = None;

        for step_idx in 0..total_steps {
            let t_step = Instant::now();
            let sigma_v = sigmas_v[step_idx];
            let sigma_v_next = sigmas_v[step_idx + 1];
            let sigma_a = sigmas_a[step_idx];
            let sigma_a_next = sigmas_a[step_idx + 1];
            let sigma_v_prev = if step_idx > 0 { Some(sigmas_v[step_idx - 1]) } else { None };
            let sigma_a_prev = if step_idx > 0 { Some(sigmas_a[step_idx - 1]) } else { None };

            let v_in = video_x.to_dtype(dtype)?;
            let a_in = audio_x.to_dtype(dtype)?;
            let (v_pred, a_pred) = dit.forward_step_packed(
                &v_in,
                &a_in,
                sigma_v,
                &refined_text,
                &packed_cond,
                &dev2,
            )?;

            let v_pred_f32 = v_pred.to_dtype(DType::F32)?;
            let a_pred_f32 = a_pred.to_dtype(DType::F32)?;

            let (next_v, den_v) = res_multistep_step(
                &video_x,
                &v_pred_f32,
                sigma_v_prev,
                sigma_v,
                sigma_v_next,
                old_den_v.as_ref(),
            )?;
            let (next_a, den_a) = res_multistep_step(
                &audio_x,
                &a_pred_f32,
                sigma_a_prev,
                sigma_a,
                sigma_a_next,
                old_den_a.as_ref(),
            )?;

            video_x = next_v;
            audio_x = next_a;
            old_den_v = Some(den_v);
            old_den_a = Some(den_a);

            println!(
                "  [Step {:2}/{:2}] sigma_v={:.4}->{:.4}, sigma_a={:.4}->{:.4} ({:.2?})",
                step_idx + 1,
                total_steps,
                sigma_v,
                sigma_v_next,
                sigma_a,
                sigma_a_next,
                t_step.elapsed()
            );

            if let Some(cb) = on_progress {
                let pct = 15u8 + (((step_idx + 1) * 70) / total_steps.max(1)) as u8;
                cb(ProgressUpdate {
                    progress: pct.min(85),
                    step: Some((step_idx + 1) as u32),
                    total_steps: Some(total_steps as u32),
                    chunk: Some(1),
                    total_chunks: Some(1),
                    stage: Some("Diffusion Sampling".into()),
                });
            }
        }

        (
            video_x.to_device(&Device::Cpu)?,
            audio_x.to_device(&Device::Cpu)?,
        )
    };

    // -----------------------------------------------------------------------
    // Stage 3A: 3D Video VAE Temporal Decoding (`decode_temporal`)
    // -----------------------------------------------------------------------
    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 86,
            step: Some(total_steps as u32),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(1),
            stage: Some("Decoding Video VAE".into()),
        });
    }

    let (rgb_u8_flat, decoded_frames) = {
        let dev3 = Device::new_cuda(cuda_device_id)?;
        let vae = MiniMaxH3VideoVAE::load(&video_vae_path, &dev3, dtype)?;
        let z_cuda = video_latents_cpu.to_device(&dev3)?.to_dtype(dtype)?;
        let decoded = vae.decode(&z_cuda, &dev3)?; // [1, 3, T, H, W] in [0, 1] on CPU F32
        let t_dec = decoded.dim(2)?.min(frame_count);
        let cropped = decoded.narrow(2, 0, t_dec)?;
        let hw3 = cropped
            .get(0)?
            .permute((1, 2, 3, 0))? // [T, H, W, 3]
            .contiguous()?;
        let bytes_t = ((hw3 * 255.0)?.round()?.clamp(0.0f32, 255.0f32)?).to_dtype(DType::U8)?;
        let flat = bytes_t.flatten_all()?.to_vec1::<u8>()?;
        println!(
            "[RTI Pure Rust MiniMax-H3] Stage 3A complete: decoded {} RGB24 frames ({}x{})",
            t_dec, width, height
        );
        (flat, t_dec)
    };

    // -----------------------------------------------------------------------
    // Stage 3B: Native 32 kHz Stereo BigVGAN v2 Audio VAE Decoding (NO splicing)
    // -----------------------------------------------------------------------
    let audio_pcm = if enable_audio && audio_vae_path.exists() {
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 92,
                step: Some(total_steps as u32),
                total_steps: Some(total_steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Decoding Audio VAE".into()),
            });
        }
        let dev_audio = Device::new_cuda(cuda_device_id)?;
        let audio_decoder = BigVGANAudioDecoder::load(&audio_vae_path, &dev_audio)?;
        let mut pcm = audio_decoder.decode(&audio_latents_cpu.to_device(&dev_audio)?)?;
        // Match exact stereo sample count for `decoded_frames / 24.0` seconds cleanly.
        let target_samples_per_ch =
            (((decoded_frames as f64) / MINIMAX_FPS) * 32000.0).round() as usize;
        let target_floats = target_samples_per_ch * 2;
        if pcm.len() > target_floats {
            pcm.truncate(target_floats);
        } else if pcm.len() < target_floats {
            pcm.resize(target_floats, 0.0f32);
        }
        Some(pcm)
    } else {
        None
    };

    // -----------------------------------------------------------------------
    // Stage 4: FFmpeg Synchronized H.264 + AAC Stereo MP4 Muxing
    // -----------------------------------------------------------------------
    if let Some(parent) = output_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let ffmpeg_bin = resolve_ffmpeg();
    let size_arg = format!("{}x{}", width, height);
    let audio_temp_path = output_mp4.with_extension("pcm.tmp");
    if let Some(ref pcm) = audio_pcm {
        let mut pcm_bytes = Vec::with_capacity(pcm.len() * 4);
        for &sample in pcm {
            pcm_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(&audio_temp_path, &pcm_bytes)?;
    }

    struct AudioTempCleanupGuard<'a>(&'a Path);
    impl<'a> Drop for AudioTempCleanupGuard<'a> {
        fn drop(&mut self) {
            if self.0.exists() {
                let _ = std::fs::remove_file(self.0);
            }
        }
    }
    let _audio_cleanup = AudioTempCleanupGuard(&audio_temp_path);

    let mut ffmpeg_cmd = Command::new(ffmpeg_bin);
    ffmpeg_cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        &size_arg,
        "-pix_fmt",
        "rgb24",
        "-r",
        "24",
        "-i",
        "-",
    ]);

    if audio_temp_path.exists() {
        ffmpeg_cmd.args([
            "-f",
            "f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            audio_temp_path.to_str().unwrap_or(""),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            output_mp4.to_str().unwrap_or(""),
        ]);
    } else {
        ffmpeg_cmd.args([
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_mp4.to_str().unwrap_or(""),
        ]);
    }

    let mut child = ffmpeg_cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| candle_core::Error::Msg(format!("Failed to spawn ffmpeg: {}", e)))?;

    {
        let mut stdin = child.stdin.take().expect("Failed to open ffmpeg stdin");
        let frame_bytes = width * height * 3;
        for f in 0..decoded_frames {
            let start = f * frame_bytes;
            let end = start + frame_bytes;
            stdin
                .write_all(&rgb_u8_flat[start..end])
                .map_err(|e| candle_core::Error::Msg(format!("Failed to write to ffmpeg stdin: {}", e)))?;
        }
    }

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 98,
            step: Some(total_steps as u32),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(1),
            stage: Some("Multiplexing MP4".into()),
        });
    }

    let output = child
        .wait_with_output()
        .map_err(|e| candle_core::Error::Msg(format!("ffmpeg failed: {}", e)))?;
    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr);
        return Err(candle_core::Error::Msg(format!(
            "ffmpeg encoding error: {}",
            err_msg
        )));
    }

    let stem = output_mp4
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let frame_pat = output_mp4.with_file_name(format!("{}_frame_%02d.png", stem));
    if let (Some(mp4_str), Some(frame_str)) = (output_mp4.to_str(), frame_pat.to_str()) {
        let _ = Command::new(ffmpeg_bin)
            .args(["-y", "-i", mp4_str, "-vf", "fps=3", frame_str])
            .output();
    }

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 100,
            step: Some(total_steps as u32),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(1),
            stage: Some("Complete".into()),
        });
    }

    println!("==================================================================");
    println!("[RTI Pure Rust MiniMax-H3] SUCCESS! {:?}", output_mp4);
    println!("  Total pipeline runtime: {:.2?}", t_total.elapsed());
    println!("==================================================================");

    Ok(output_mp4.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_temporal_shape_matches_upstream_17k_plus_5_grid() {
        assert_eq!(temporal_shape(5.0), (124, 37, 207));
        assert_eq!(temporal_shape(8.0), (192, 57, 320));
        assert_eq!(temporal_shape(10.0), (243, 72, 405));
        assert_eq!(temporal_shape(15.0), (362, 107, 603));
        assert_eq!(align_frame_count(5), 5);
        assert_eq!(video_latent_t(5), 2);
        assert_eq!(align_frame_count(22), 22);
        assert_eq!(video_latent_t(22), 7);
    }

    #[test]
    fn test_simple_flow_sigmas_and_res_multistep_linear_exactness() {
        let sigmas = simple_flow_sigmas(20, 12.0);
        assert_eq!(sigmas.len(), 21);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(*sigmas.last().unwrap(), 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "sigmas must strictly decrease");
        }

        // Exact linear trajectory test: x(sigma) = (1 - sigma)*x0 + sigma*eps, v_pred = x0 - eps.
        let dev = Device::Cpu;
        let x0 = Tensor::from_slice(&[1.7f32, -0.4, 2.3], (1, 3), &dev).unwrap();
        let eps = Tensor::from_slice(&[-0.9f32, 1.2, -1.5], (1, 3), &dev).unwrap();
        let v_const = (&x0 - &eps).unwrap();

        let mut x = eps.clone();
        let mut old_den: Option<Tensor> = None;
        for i in 0..(sigmas.len() - 1) {
            let s_prev = if i > 0 { Some(sigmas[i - 1]) } else { None };
            let (nx, den) = res_multistep_step(
                &x,
                &v_const,
                s_prev,
                sigmas[i],
                sigmas[i + 1],
                old_den.as_ref(),
            )
            .unwrap();
            x = nx;
            old_den = Some(den);
        }
        let max_err = (&x - &x0)
            .unwrap()
            .abs()
            .unwrap()
            .max(1)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_err < 1e-4, "res_multistep linear error too high: {}", max_err);
    }

    #[test]
    fn test_adapt_ref_image_dims_match_mode() {
        // 16:9 image at 960x544 target stays <= target area and aligned to 32
        let (w, h) = adapt_ref_image_dims(1920, 1080, 960 * 544);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w <= 992 && h <= 576);
        // Smaller than target stays un-upscaled and rounded to 32
        let (w2, h2) = adapt_ref_image_dims(640, 360, 960 * 544);
        assert_eq!((w2, h2), (640, 352));
    }

    #[test]
    fn test_seeded_randn_is_deterministic() {
        let dev = Device::Cpu;
        let a = seeded_randn(Some(42), 1, &[1, 2, 8], &dev).unwrap();
        let b = seeded_randn(Some(42), 1, &[1, 2, 8], &dev).unwrap();
        let c = seeded_randn(Some(42), 2, &[1, 2, 8], &dev).unwrap();
        assert_eq!(
            a.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        assert_ne!(
            a.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            c.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }

    #[test]
    #[ignore = "requires DGX/GPU CUDA device and MiniMax H3 VAE weights"]
    fn test_stage3_video_audio_vae_decode_cuda() {
        let models_dir = [
            Path::new("/models/minimax-h3"),
            Path::new("/home/spark-01/models/rti/minimax-h3"),
        ]
        .into_iter()
        .find(|p| p.join("minimax_h3_video_vae_int8_convrot.safetensors").is_file())
        .expect("minimax-h3 models dir");
        let vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
        let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");
        assert!(audio_vae_path.is_file(), "missing {:?}", audio_vae_path);

        let dev = Device::new_cuda(0).expect("cuda device");
        let z_v_f32 = Tensor::zeros((1, 24, 37, 30, 44), DType::F32, &dev).unwrap();
        let vae = MiniMaxH3VideoVAE::load(&vae_path, &dev, DType::BF16).unwrap();
        let decoded = vae.decode(&z_v_f32, &dev).unwrap();
        assert_eq!(decoded.dims(), &[1, 3, 124, 480, 704]);
        let hw3 = decoded.get(0).unwrap().permute((1, 2, 3, 0)).unwrap().contiguous().unwrap();
        let bytes_t = ((hw3 * 255.0).unwrap().round().unwrap().clamp(0.0f32, 255.0f32).unwrap())
            .to_dtype(DType::U8)
            .unwrap();
        assert_eq!(bytes_t.elem_count(), 124 * 480 * 704 * 3);

        let z_a_f32 = Tensor::zeros((1, 32, 2, 207), DType::F32, &dev).unwrap();
        let aud = BigVGANAudioDecoder::load(&audio_vae_path, &dev).unwrap();
        let pcm = aud.decode(&z_a_f32).unwrap();
        assert_eq!(pcm.len(), 207 * 800 * 2);
    }
}
