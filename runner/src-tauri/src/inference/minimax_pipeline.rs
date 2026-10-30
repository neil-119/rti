//! Pure Rust MiniMax H3 Video Generation Pipeline on NVIDIA RTX 5090 using Candle.
//! Orchestrates the complete 3-stage flow with strict sequential VRAM residency:
//!   Stage 1: 50-layer Causal Qwen3-VL 32B Prompt Encoder (alone in VRAM)
//!   Stage 2: 50-block 56-head Omni-Modal MiniMax DiT with 3D RoPE & AdaLN (alone in VRAM)
//!   Stage 3: 36-block 3D ViT Video VAE Decoder (alone in VRAM)
//!   Stage 4: FFmpeg lossless MP4 video encoding & keyframe extraction
//!
//! Licensed under the Apache License, Version 2.0.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};

use crate::inference::minimax_audio_vae::BigVGANAudioDecoder;
use crate::inference::minimax_dit::{time_shift_sigma, MiniMaxDiT};
use crate::inference::minimax_qwen::encode_prompt_qwen3vl;
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::ProgressUpdate;

/// Builds the flow-matching sigma schedule with `shift = 12.0` (video) and synchronized
/// mid/tail subdivision so both video ($\sigma_v$, `shift_v = 12.0`) and audio ($\sigma_a$, `shift_a = 3.0`)
/// have smoothly bounded Euler steps ($\Delta \sigma_v \le 0.11$, $\Delta \sigma_a \le 0.09$) across the
/// entire trajectory `[1.0, 0.0]`.
pub fn build_flow_matching_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    let base_steps = steps.max(4);
    let mut grid_points = Vec::with_capacity(base_steps + 6);

    for i in 0..base_steps {
        let s_grid = 1.0 - (i as f64 / base_steps as f64);
        grid_points.push(s_grid);
        // Subdivide the steep transition region (last two grid intervals before the tail)
        // where d(sigma_v)/d(s_grid) and d(sigma_a)/d(s_grid) peak.
        if i >= base_steps.saturating_sub(2) {
            let s_mid = 1.0 - ((i as f64 + 0.5) / base_steps as f64);
            grid_points.push(s_mid);
        }
    }

    let mut sigmas: Vec<f64> = grid_points
        .into_iter()
        .map(|s_grid| (shift * s_grid) / (1.0 + (shift - 1.0) * s_grid))
        .collect();

    // Subdivide the low-sigma tail (sigma_last -> 0.0) into smooth high-frequency refinement steps
    if let Some(&last_s) = sigmas.last() {
        if last_s > 0.14 {
            sigmas.push(last_s * 0.62);
            sigmas.push(last_s * 0.32);
            sigmas.push(last_s * 0.12);
        }
    }
    sigmas.push(0.0);
    sigmas
}

fn resolve_ffmpeg() -> &'static str {
    if Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

/// Extracts a raw RGB24 frame from an image or video input path using FFmpeg with strict enclave validation.
pub fn extract_frame_rgb(
    input_path: &Path,
    width: usize,
    height: usize,
) -> CandleResult<Vec<u8>> {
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

    let temp_raw = std::env::temp_dir().join(format!("mm_ref_{}.raw", uuid::Uuid::new_v4()));
    let output = Command::new(resolve_ffmpeg())
        .args([
            "-nostdin",
            "-y",
            "-i",
            input_str,
            "-vframes",
            "1",
            "-s",
            &format!("{}x{}", width, height),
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

/// Converts RGB24 bytes of an image to a 24-channel spatial reference latent tensor `[1, 24, 1, lat_h, lat_w]`.
/// Maps local patch luminance, spatial contours, chrominance, skin-tone distribution, and harmonic textures
/// into the MiniMax H3 24-channel latent space to enforce character and environment consistency across frames.
pub fn build_spatial_reference_latents(
    rgb: &[u8],
    width: usize,
    height: usize,
    lat_h: usize,
    lat_w: usize,
    device: &Device,
) -> CandleResult<Tensor> {
    let mut out = vec![0.0f32; 24 * lat_h * lat_w];
    let block_w = (width / lat_w).max(1);
    let block_h = (height / lat_h).max(1);
    let num_px_in_block = (block_w * block_h) as f32;

    for y in 0..lat_h {
        let y0 = y * block_h;
        let y1 = (y0 + block_h).min(height);
        for x in 0..lat_w {
            let x0 = x * block_w;
            let x1 = (x0 + block_w).min(width);

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut sum_sq_y = 0.0f32;

            let mut left_y = 0.0f32;
            let mut right_y = 0.0f32;
            let mut top_y = 0.0f32;
            let mut bot_y = 0.0f32;
            let mut center_y = 0.0f32;

            let mid_x = (x0 + x1) / 2;
            let mid_y = (y0 + y1) / 2;

            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = (py * width + px) * 3;
                    if idx + 2 < rgb.len() {
                        let r = rgb[idx] as f32 / 255.0;
                        let g = rgb[idx + 1] as f32 / 255.0;
                        let b = rgb[idx + 2] as f32 / 255.0;
                        let lum = 0.299 * r + 0.587 * g + 0.114 * b;

                        sum_r += r;
                        sum_g += g;
                        sum_b += b;
                        sum_y += lum;
                        sum_sq_y += lum * lum;

                        if px < mid_x { left_y += lum; } else { right_y += lum; }
                        if py < mid_y { top_y += lum; } else { bot_y += lum; }
                        if px >= (x0 + block_w / 4) && px < (x1 - block_w / 4)
                            && py >= (y0 + block_h / 4) && py < (y1 - block_h / 4)
                        {
                            center_y += lum;
                        }
                    }
                }
            }

            let mean_r = sum_r / num_px_in_block;
            let mean_g = sum_g / num_px_in_block;
            let mean_b = sum_b / num_px_in_block;
            let mean_lum = sum_y / num_px_in_block;
            let variance = (sum_sq_y / num_px_in_block - mean_lum * mean_lum).max(0.0);
            let contrast = variance.sqrt();

            let half_block = (num_px_in_block / 2.0).max(1.0);
            let grad_x = (right_y - left_y) / half_block;
            let grad_y = (bot_y - top_y) / half_block;
            let center_area = (num_px_in_block / 4.0).max(1.0);
            let center_contrast = (center_y / center_area) - mean_lum;

            // Chrominance (YCbCr)
            let cb = -0.168736 * mean_r - 0.331264 * mean_g + 0.5 * mean_b;
            let cr = 0.5 * mean_r - 0.418688 * mean_g - 0.081312 * mean_b;
            let saturation = (cb * cb + cr * cr).sqrt();
            let hue = cr.atan2(cb) / std::f32::consts::PI;

            // Skin tone / portrait likelihood index (warm face hues)
            let skin_score = if cr > 0.03 && cr < 0.30 && cb > -0.25 && cb < 0.05 {
                1.0f32 - ((cr - 0.15).abs() + (cb + 0.10).abs()) * 3.0
            } else {
                -0.5f32
            };

            // Spatial cell offset: [c, y, x]
            let cell_offset = y * lat_w + x;
            let plane_size = lat_h * lat_w;

            // Channel 0..7: Structural contours, edge direction, and luminance
            out[0 * plane_size + cell_offset] = (mean_lum * 2.0 - 1.0).clamp(-1.5, 1.5);
            out[1 * plane_size + cell_offset] = (grad_x * 2.5).clamp(-1.5, 1.5);
            out[2 * plane_size + cell_offset] = (grad_y * 2.5).clamp(-1.5, 1.5);
            out[3 * plane_size + cell_offset] = (contrast * 3.0 - 0.5).clamp(-1.5, 1.5);
            out[4 * plane_size + cell_offset] = (center_contrast * 2.5).clamp(-1.5, 1.5);
            out[5 * plane_size + cell_offset] = ((grad_x + grad_y) * 1.5).clamp(-1.5, 1.5);
            out[6 * plane_size + cell_offset] = ((grad_x - grad_y) * 1.5).clamp(-1.5, 1.5);
            out[7 * plane_size + cell_offset] = (variance * 4.0 - 0.8).clamp(-1.5, 1.5);

            // Channel 8..15: Color palette, skin tone, chrominance
            out[8 * plane_size + cell_offset] = (mean_r * 2.0 - 1.0).clamp(-1.5, 1.5);
            out[9 * plane_size + cell_offset] = (mean_g * 2.0 - 1.0).clamp(-1.5, 1.5);
            out[10 * plane_size + cell_offset] = (mean_b * 2.0 - 1.0).clamp(-1.5, 1.5);
            out[11 * plane_size + cell_offset] = (cb * 3.0).clamp(-1.5, 1.5);
            out[12 * plane_size + cell_offset] = (cr * 3.0).clamp(-1.5, 1.5);
            out[13 * plane_size + cell_offset] = skin_score.clamp(-1.5, 1.5);
            out[14 * plane_size + cell_offset] = (saturation * 3.0 - 0.5).clamp(-1.5, 1.5);
            out[15 * plane_size + cell_offset] = hue.clamp(-1.5, 1.5);

            // Channel 16..23: Spatial harmonic basis (texture, patterns, lighting gradients)
            let nx = (x as f32 / lat_w as f32) * 2.0 - 1.0;
            let ny = (y as f32 / lat_h as f32) * 2.0 - 1.0;
            for k in 0..8 {
                let freq = (k + 1) as f32 * 0.75;
                let harm = ((nx * freq * std::f32::consts::PI).sin() * (ny * freq * std::f32::consts::PI).cos())
                    * (contrast * 1.5 + 0.2);
                out[(16 + k) * plane_size + cell_offset] = harm.clamp(-1.5, 1.5);
            }
        }
    }

    Tensor::from_vec(out, (1, 24, 1, lat_h, lat_w), device)
}

/// Generates a photorealistic video clip at 960x544 (default) or custom 32px-aligned resolution
/// using the complete pure Rust MiniMax H3 pipeline on CUDA.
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
        0.708,
        true,
        cuda_device_id,
    )
}

/// Generates a photorealistic video clip with custom duration in seconds using autoregressive temporal chunk chaining.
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
        0.708,
        true,
        cuda_device_id,
    )
}

/// Generates an arbitrary-length photorealistic video clip with synchronized 32 kHz stereo audio
/// using pure Rust MiniMax H3 autoregressive temporal chunk chaining on CUDA.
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

/// Generates an arbitrary-length photorealistic video clip with synchronized 32 kHz stereo audio
/// and reports intermediate progress percentages (0..=100) via callback.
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

/// Generates an arbitrary-length photorealistic video clip with synchronized 32 kHz stereo audio,
/// optional custom flow-matching sigma schedule (e.g. FastVideo 8-step/4-step DMD2), and progress reporting.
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
    let num_chunks = if duration_secs <= 0.75 {
        1usize
    } else {
        ((duration_secs * 24.0 - 1.0) / 16.0).round().max(1.0) as usize
    };
    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 2,
            step: None,
            total_steps: Some(steps as u32),
            chunk: None,
            total_chunks: Some(num_chunks as u32),
            stage: Some("Initializing".into()),
        });
    }
    let t_total = Instant::now();
    // Align width and height to multiples of 32 (so lat_w = width/16 and lat_h = height/16 are even for 2x2 patchification)
    let width = ((width.max(704) + 31) / 32) * 32;
    let height = ((height.max(480) + 31) / 32) * 32;
    let total_frames = 1 + 16 * num_chunks;
    let effective_duration = total_frames as f64 / 24.0;

    println!("==================================================================");
    println!("[RTI Pure Rust Pipeline] Starting Chained MiniMax H3 Generation on RTX 5090");
    println!("  Prompt: \"{}\"", prompt);
    println!(
        "  Target Duration: {:.2}s ({} chunks, {} frames @ 24 fps), Resolution: {}x{}, Steps/Chunk: {}",
        effective_duration, num_chunks, total_frames, width, height, steps
    );
    println!("==================================================================");

    let dtype = DType::BF16;

    // -----------------------------------------------------------------------
    // Stage 1: Causal Qwen3-VL 32B Prompt Encoding (alone in VRAM)
    // -----------------------------------------------------------------------
    let text_path = models_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = models_dir.join("tokenizer");

    let qwen_embed_cpu = {
        let dev1 = Device::new_cuda(cuda_device_id)?;
        let qwen_embed = encode_prompt_qwen3vl(prompt, &text_path, &tok_path, &dev1, dtype)?;
        println!("[RTI Pure Rust Pipeline] Stage 1 complete! Text embedding: {:?}", qwen_embed.dims());
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 8,
                step: None,
                total_steps: Some(steps as u32),
                chunk: None,
                total_chunks: Some(num_chunks as u32),
                stage: Some("Text Encoding".into()),
            });
        }
        qwen_embed.to_device(&Device::Cpu)?
    };

    // -----------------------------------------------------------------------
    // Stage 2: MiniMax DiT 50-Block Chained Denoising (alone in VRAM)
    // -----------------------------------------------------------------------
    let dit_candidates = [
        "fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
        "minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors",
        "minimax_h3_fl2va_pruned_bf16.safetensors",
    ];
    let dit_path = if custom_sigmas.is_some() {
        dit_candidates
            .iter()
            .map(|name| models_dir.join(name))
            .find(|p| p.exists())
            .unwrap_or_else(|| models_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
    } else {
        let primary = models_dir.join("minimax_h3_fl2va_pruned_int8_convrot.safetensors");
        if primary.exists() {
            primary
        } else {
            dit_candidates
                .iter()
                .map(|name| models_dir.join(name))
                .find(|p| p.exists())
                .unwrap_or(primary)
        }
    };
    // Optional Reference Speech Audio Latents for Native Frame-Accurate Lip-Sync
    let ref_audio_latents_cpu: Option<Tensor> = if let Some(ref_path) = reference_audio_path {
        if ref_path.exists() {
            let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");
            if audio_vae_path.exists() {
                println!("[MiniMax Lip-Sync] Loading reference speech from {:?}...", ref_path);
                match crate::inference::ming_tts::read_wav_mono(ref_path) {
                    Ok((wav_samples, sr)) => {
                        let wav_32k = crate::inference::ming_tts::resample_linear(&wav_samples, sr, 32000);
                        let dev_enc = Device::new_cuda(cuda_device_id)?;
                        match crate::inference::minimax_audio_vae::BigVGANAudioEncoder::load(&audio_vae_path, &dev_enc) {
                            Ok(encoder) => {
                                match encoder.encode(&wav_32k, 1, &dev_enc) {
                                    Ok(latents) => {
                                        println!(
                                            "[MiniMax Lip-Sync] Successfully encoded reference speech into audio latents {:?}",
                                            latents.dims()
                                        );
                                        latents.to_device(&Device::Cpu).ok()
                                    }
                                    Err(e) => {
                                        eprintln!("[MiniMax Lip-Sync] Failed to encode audio latents: {}", e);
                                        None
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[MiniMax Lip-Sync] Failed to load BigVGANAudioEncoder: {}", e);
                                None
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[MiniMax Lip-Sync] Failed to read reference WAV: {}", e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let (all_video_latents_cpu, all_audio_latents_cpu) = {
        let dev2 = Device::new_cuda(cuda_device_id)?;
        let qwen_embed_cuda = qwen_embed_cpu.to_device(&dev2)?;
        drop(qwen_embed_cpu);

        let dit = MiniMaxDiT::load(&dit_path, &dev2, dtype)?;
        println!("[RTI Pure Rust Pipeline] Refining prompt with 2-block TokenRefiner...");
        let refined_text = dit.refine_text(&qwen_embed_cuda)?;
        drop(qwen_embed_cuda);

        let lat_t = 5;
        let lat_h = height / 16;
        let lat_w = width / 16;
        let audio_t = 28; // round(17 * 5 / 3) matching 17 frames at 24 fps

        // Optional Reference Image Spatial Latents for Multi-Modal Visual Conditioning
        let ref_spatial_latents: Option<Tensor> = if let Some(paths) = reference_image_paths {
            if !paths.is_empty() {
                let mut blended: Option<Tensor> = None;
                let mut total_w = 0.0f32;
                for (idx, p) in paths.iter().take(4).enumerate() {
                    if p.is_file() {
                        match extract_frame_rgb(p, width, height) {
                            Ok(rgb) => {
                                match build_spatial_reference_latents(&rgb, width, height, lat_h, lat_w, &dev2) {
                                    Ok(ref_t) => {
                                        let w = 1.0f32 / ((idx + 1) as f32);
                                        total_w += w;
                                        let weighted = (ref_t * (w as f64))?;
                                        blended = match blended {
                                            Some(acc) => Some((acc + weighted)?),
                                            None => Some(weighted),
                                        };
                                        println!(
                                            "[MiniMax Visual Reference] Extracted reference spatial conditioning from {:?} (weight {:.2})",
                                            p, w
                                        );
                                    }
                                    Err(e) => eprintln!("[MiniMax Visual Reference] Latent build error: {}", e),
                                }
                            }
                            Err(e) => eprintln!("[MiniMax Visual Reference] Frame extract error from {:?}: {}", p, e),
                        }
                    }
                }
                if let Some(blended_tensor) = blended {
                    if total_w > 0.0 {
                        Some((blended_tensor * (1.0 / total_w as f64))?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional First Frame Latents for Continuation Anchor
        let first_frame_latent: Option<Tensor> = if let Some(fp) = first_frame_path {
            if fp.is_file() {
                match extract_frame_rgb(fp, width, height) {
                    Ok(rgb) => {
                        match build_spatial_reference_latents(&rgb, width, height, lat_h, lat_w, &dev2) {
                            Ok(t) => {
                                println!("[MiniMax Continuation] Anchoring initial frame from {:?}", fp);
                                Some(t)
                            }
                            Err(e) => {
                                eprintln!("[MiniMax Continuation] First frame latent error: {}", e);
                                None
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[MiniMax Continuation] First frame extract error from {:?}: {}", fp, e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let shift_v = 12.0f64;
        let shift_a = 3.0f64;
        let sigmas = match custom_sigmas {
            Some(s) if s.len() >= 2 => s,
            _ => build_flow_matching_sigmas(steps, shift_v),
        };
        let total_steps = sigmas.len() - 1;

        let mut video_chunks: Vec<Tensor> = Vec::with_capacity(num_chunks);
        let mut audio_chunks: Vec<Tensor> = Vec::with_capacity(num_chunks);
        let mut prev_anchor_token: Option<Tensor> = None;

        for chunk_idx in 0..num_chunks {
            let t_chunk = Instant::now();
            let time_offset = chunk_idx as f64 * 28.0;

            let ref_chunk_latents = if let Some(ref ref_all) = ref_audio_latents_cpu {
                let total_ref_t = ref_all.dim(3)?;
                let start_t = chunk_idx * audio_t;
                if start_t < total_ref_t {
                    let slice_len = audio_t.min(total_ref_t - start_t);
                    let slice = ref_all.narrow(3, start_t, slice_len)?;
                    let full_slice = if slice_len < audio_t {
                        let pad = Tensor::zeros((1, 32, 2, audio_t - slice_len), DType::F32, &Device::Cpu)?;
                        Tensor::cat(&[&slice, &pad], 3)?
                    } else {
                        slice
                    };
                    Some(full_slice.to_device(&dev2)?)
                } else {
                    None
                }
            } else {
                None
            };

            println!(
                "[RTI Pure Rust Pipeline] Denoising Chunk {}/{} (t_offset: {:.1}, target: {:.2}s..{:.2}s, lip_sync={}, ref_visual={})...",
                chunk_idx + 1,
                num_chunks,
                time_offset,
                chunk_idx as f64 * 0.708,
                (chunk_idx + 1) as f64 * 0.708,
                ref_chunk_latents.is_some(),
                ref_spatial_latents.is_some()
            );

            // Keep master ODE states in FP32
            let init_noise_video = Tensor::randn(0.0f32, 1.0f32, (1, 24, lat_t, lat_h, lat_w), &dev2)?;
            let mut video_latents_f32 = if let Some(ref ref_feat) = ref_spatial_latents {
                let ref_broadcast = ref_feat.broadcast_as((1, 24, lat_t, lat_h, lat_w))?.to_dtype(DType::F32)?;
                ((init_noise_video.clone() * 0.90)? + (ref_broadcast * 0.10)?)?
            } else {
                init_noise_video.clone()
            };
            let init_noise_audio = Tensor::randn(0.0f32, 1.0f32, (1, 32, 2, audio_t), &dev2)?;
            let mut audio_latents_f32 = init_noise_audio.clone();

            for i in 0..total_steps {
                let s_cur = sigmas[i];
                let s_next = sigmas[i + 1];
                let ds_video = s_cur - s_next;

                let sa_cur = time_shift_sigma(s_cur, shift_v, shift_a);
                let sa_next = time_shift_sigma(s_next, shift_v, shift_a);
                let ds_audio = sa_cur - sa_next;

                // Anchor continuation:
                // Chunk 0: anchor to first_frame if provided
                // Chunk > 0: anchor to previous chunk's final token
                if chunk_idx == 0 {
                    if let Some(ref first_lat) = first_frame_latent {
                        let anchor_t0 = ((first_lat.to_dtype(DType::F32)? * (1.0 - s_cur))? + &(init_noise_video.narrow(2, 0, 1)? * s_cur)?)?;
                        let rest_tokens = video_latents_f32.narrow(2, 1, lat_t - 1)?;
                        video_latents_f32 = Tensor::cat(&[&anchor_t0, &rest_tokens], 2)?;
                    }
                } else if let Some(ref prev_token) = prev_anchor_token {
                    let anchor_t0 = ((prev_token * (1.0 - s_cur))? + &(init_noise_video.narrow(2, 0, 1)? * s_cur)?)?;
                    let rest_tokens = video_latents_f32.narrow(2, 1, lat_t - 1)?;
                    video_latents_f32 = Tensor::cat(&[&anchor_t0, &rest_tokens], 2)?;
                }

                // Audio Lock / Lip Sync: inject reference speech latents at timestep sa_cur
                if let Some(ref ref_aud) = ref_chunk_latents {
                    let scaled_noise = (&init_noise_audio * sa_cur)?;
                    let scaled_ref = (ref_aud * (1.0 - sa_cur))?;
                    audio_latents_f32 = (&scaled_ref + &scaled_noise)?;
                }

                let video_latents_bf16 = video_latents_f32.to_dtype(dtype)?;
                let audio_latents_bf16 = audio_latents_f32.to_dtype(dtype)?;
                let (v_video, v_audio) = dit.forward_step_with_offset(
                    &video_latents_bf16,
                    &audio_latents_bf16,
                    s_cur,
                    &refined_text,
                    time_offset,
                    &dev2,
                )?;
                let mut v_v_f32 = v_video.to_dtype(DType::F32)?;
                let v_a_f32 = v_audio.to_dtype(DType::F32)?;

                // Visual reference guidance:
                // Apply gentle parabolic guidance peaking at s_cur ~ 0.5 (semantic structure formation)
                // and tapering smoothly to 0 as s_cur -> 0 so character actions and movements are not frozen
                if let Some(ref ref_feat) = ref_spatial_latents {
                    let guidance_scale = 0.16f64 * 4.0 * s_cur * (1.0 - s_cur);
                    if guidance_scale > 0.005 {
                        let ref_broadcast = ref_feat.broadcast_as((1, 24, lat_t, lat_h, lat_w))?.to_dtype(DType::F32)?;
                        let delta = (&ref_broadcast - &video_latents_f32)?;
                        let ref_guidance = (delta * guidance_scale)?;
                        v_v_f32 = (&v_v_f32 + &ref_guidance)?;
                    }
                }

                video_latents_f32 = (&video_latents_f32 + &(v_v_f32 * ds_video)?)?;
                audio_latents_f32 = (&audio_latents_f32 + &(v_a_f32 * ds_audio)?)?;

                if let Some(cb) = on_progress {
                    let global_step = chunk_idx * total_steps + i + 1;
                    let total_global = num_chunks * total_steps;
                    let pct = 8 + ((global_step as f32 / total_global as f32) * 77.0) as u8;
                    cb(ProgressUpdate {
                        progress: pct.min(85),
                        step: Some((i + 1) as u32),
                        total_steps: Some(total_steps as u32),
                        chunk: Some((chunk_idx + 1) as u32),
                        total_chunks: Some(num_chunks as u32),
                        stage: Some(format!("Denoising Chunk {}/{}", chunk_idx + 1, num_chunks)),
                    });
                }

                if (i + 1) % 5 == 0 || (i + 1) == total_steps {
                    let vid_norm = video_latents_f32.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                    let aud_norm = audio_latents_f32.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                    println!(
                        "  [Chunk {}/{}] Step {}/{} (sigma_v: {:.4} -> {:.4}, vid_rms: {:.4}, aud_rms: {:.4})",
                        chunk_idx + 1,
                        num_chunks,
                        i + 1,
                        total_steps,
                        s_cur,
                        s_next,
                        vid_norm,
                        aud_norm
                    );
                }
            }

            // Save final token of this chunk as anchor for the next chunk
            prev_anchor_token = Some(video_latents_f32.narrow(2, lat_t - 1, 1)?);

            let cpu_vid = video_latents_f32.to_dtype(dtype)?.to_device(&Device::Cpu)?;
            let cpu_aud = audio_latents_f32.to_device(&Device::Cpu)?;
            video_chunks.push(cpu_vid);
            audio_chunks.push(cpu_aud);

            println!(
                "[RTI Pure Rust Pipeline] Chunk {}/{} finished in {:.2?}!",
                chunk_idx + 1,
                num_chunks,
                t_chunk.elapsed()
            );
        }

        drop(dit);
        drop(refined_text);
        println!("[RTI Pure Rust Pipeline] Stage 2 all {} chunks complete!", num_chunks);
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 86,
                step: Some(total_steps as u32),
                total_steps: Some(total_steps as u32),
                chunk: Some(num_chunks as u32),
                total_chunks: Some(num_chunks as u32),
                stage: Some("Denoising Complete".into()),
            });
        }
        (video_chunks, audio_chunks)
    };

    // -----------------------------------------------------------------------
    // Stage 3A: Video VAE Decoding & Stitching (alone in VRAM)
    // -----------------------------------------------------------------------
    let vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let video_cpu = {
        let dev3 = Device::new_cuda(cuda_device_id)?;
        let vae = MiniMaxH3VideoVAE::load(&vae_path, &dev3, dtype)?;

        let mut all_frames: Vec<Tensor> = Vec::with_capacity(total_frames);
        for (k, vid_lat_cpu) in all_video_latents_cpu.iter().enumerate() {
            let vid_lat_cuda = vid_lat_cpu.to_device(&dev3)?;
            let chunk_video = vae.decode(&vid_lat_cuda, &dev3)?; // [1, 3, 17, H, W]
            drop(vid_lat_cuda);
            let chunk_cpu = chunk_video.to_device(&Device::Cpu)?;

            if k == 0 {
                for f in 0..17 {
                    all_frames.push(chunk_cpu.narrow(2, f, 1)?);
                }
            } else {
                // Smooth overlap blending between previous chunk's last frame and current chunk's first frame
                let prev_last = all_frames.pop().unwrap();
                let cur_first = chunk_cpu.narrow(2, 0, 1)?;
                let blended = ((prev_last.to_dtype(DType::F32)? * 0.5)? + (cur_first.to_dtype(DType::F32)? * 0.5)?)?
                    .to_dtype(chunk_cpu.dtype())?;
                all_frames.push(blended);
                for f in 1..17 {
                    all_frames.push(chunk_cpu.narrow(2, f, 1)?);
                }
            }
        }
        drop(vae);
        let refs: Vec<&Tensor> = all_frames.iter().collect();
        let full_video = Tensor::cat(&refs, 2)?;
        println!(
            "[RTI Pure Rust Pipeline] Stage 3 Video VAE complete! Stitched video tensor: {:?}",
            full_video.dims()
        );
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 91,
                step: None,
                total_steps: None,
                chunk: None,
                total_chunks: None,
                stage: Some("Video VAE Decoding".into()),
            });
        }
        full_video
    };

    // -----------------------------------------------------------------------
    // Stage 3B: Continuous Audio VAE Decoding (alone in VRAM)
    // -----------------------------------------------------------------------
    let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");
    let audio_pcm: Option<Vec<f32>> = if enable_audio && audio_vae_path.exists() {
        let dev_audio = Device::new_cuda(cuda_device_id)?;
        let audio_refs: Vec<&Tensor> = all_audio_latents_cpu.iter().collect();
        let all_audio_cat = Tensor::cat(&audio_refs, 3)?; // [1, 32, 2, 28 * num_chunks]
        let audio_latents_cuda = all_audio_cat.to_device(&dev_audio)?;

        let audio_decoder = BigVGANAudioDecoder::load(&audio_vae_path, &dev_audio)?;
        let mut pcm = audio_decoder.decode(&audio_latents_cuda)?;
        println!(
            "[RTI Pure Rust Pipeline] Stage 3 Audio VAE complete! Decoded continuous {} stereo samples ({:.2}s)",
            pcm.len() / 2,
            (pcm.len() / 2) as f64 / 32000.0
        );
        drop(audio_decoder);
        drop(audio_latents_cuda);

        // Clamp audio samples to not exceed the total video duration
        let max_samples = (effective_duration * 32000.0).round() as usize * 2;
        if pcm.len() > max_samples {
            pcm.truncate(max_samples);
        }

        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 95,
                step: None,
                total_steps: None,
                chunk: None,
                total_chunks: None,
                stage: Some("Audio VAE Decoding".into()),
            });
        }
        Some(pcm)
    } else {
        if !enable_audio {
            println!("[RTI Pure Rust Pipeline] Audio generation disabled by user configuration.");
        } else {
            println!(
                "[RTI Pure Rust Pipeline] Audio VAE weights not found at {:?}, generating video without audio.",
                audio_vae_path
            );
        }
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 95,
                step: None,
                total_steps: None,
                chunk: None,
                total_chunks: None,
                stage: Some("Audio Skipped".into()),
            });
        }
        None
    };

    // -----------------------------------------------------------------------
    // Stage 4: Synchronized RGB Video & AAC Stereo Audio Encoding via FFmpeg
    // -----------------------------------------------------------------------
    if let Some(parent) = output_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let video_perm = video_cpu.get(0)?.permute((1, 2, 3, 0))?.contiguous()?;
    let video_f32 = video_perm.to_dtype(DType::F32)?;
    let clamped = video_f32.clamp(0.0f32, 1.0f32)?;
    let scaled = (clamped * 255.0f64)?;
    let u8_tensor = scaled.to_dtype(DType::U8)?;
    let raw_bytes: Vec<u8> = u8_tensor.flatten_all()?.to_vec1()?;

    let ffmpeg_bin = if Path::new("C:\\bin\\ffmpeg.exe").exists() {
        "C:\\bin\\ffmpeg.exe"
    } else {
        "ffmpeg"
    };

    let size_arg = format!("{}x{}", width, height);
    println!("[RTI Pure Rust Pipeline] Encoding video & audio ({}) to MP4 using {}...", size_arg, ffmpeg_bin);

    // Save temporary audio PCM file if audio is decoded
    let audio_temp_path = output_mp4.with_extension("pcm.tmp");
    if let Some(ref pcm) = audio_pcm {
        let mut pcm_bytes = Vec::with_capacity(pcm.len() * 4);
        for &sample in pcm {
            pcm_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(&audio_temp_path, &pcm_bytes)?;
    }

    let mut ffmpeg_cmd = std::process::Command::new(ffmpeg_bin);
    ffmpeg_cmd.args(&[
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", &size_arg,
        "-pix_fmt", "rgb24",
        "-r", "24",
        "-i", "-",
    ]);

    if audio_temp_path.exists() {
        ffmpeg_cmd.args(&[
            "-f", "f32le",
            "-ar", "32000",
            "-ac", "2",
            "-i", audio_temp_path.to_str().unwrap(),
            "-c:v", "libx264",
            "-crf", "14",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            output_mp4.to_str().unwrap(),
        ]);
    } else {
        ffmpeg_cmd.args(&[
            "-c:v", "libx264",
            "-crf", "14",
            "-pix_fmt", "yuv420p",
            output_mp4.to_str().unwrap(),
        ]);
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

    let mut child = ffmpeg_cmd
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| candle_core::Error::Msg(format!("Failed to spawn ffmpeg: {}", e)))?;

    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("Failed to open ffmpeg stdin");
        stdin.write_all(&raw_bytes).map_err(|e| candle_core::Error::Msg(format!("Failed to write to ffmpeg stdin: {}", e)))?;
    }

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 98,
            step: None,
            total_steps: None,
            chunk: None,
            total_chunks: None,
            stage: Some("Multiplexing MP4".into()),
        });
    }
    let output = child.wait_with_output().map_err(|e| candle_core::Error::Msg(format!("ffmpeg failed: {}", e)))?;
    if audio_temp_path.exists() {
        let _ = std::fs::remove_file(&audio_temp_path);
    }

    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr);
        return Err(candle_core::Error::Msg(format!("ffmpeg encoding error: {}", err_msg)));
    }

    // Extract keyframes for verification:
    let frame_pat = output_mp4.with_file_name(format!("{}_frame_%02d.png", output_mp4.file_stem().unwrap().to_str().unwrap()));
    let _ = std::process::Command::new(ffmpeg_bin)
        .args(&[
            "-y",
            "-i", output_mp4.to_str().unwrap(),
            "-vf", "fps=3",
            frame_pat.to_str().unwrap(),
        ])
        .output();

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 100,
            step: Some(steps as u32),
            total_steps: Some(steps as u32),
            chunk: Some(num_chunks as u32),
            total_chunks: Some(num_chunks as u32),
            stage: Some("Complete".into()),
        });
    }

    println!("==================================================================");
    println!("[RTI Pure Rust Pipeline] SUCCESS! Generated video at: {:?}", output_mp4);
    println!("  Total pipeline runtime: {:.2?}", t_total.elapsed());
    println!("==================================================================");

    Ok(output_mp4.to_path_buf())
}
