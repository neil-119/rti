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
use crate::inference::minimax_qwen::encode_prompts_qwen3vl_batch;
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::ProgressUpdate;

/// Default DiT window length in latent frames (`4 * (n - 1) + 1 = 17` video frames per window).
/// The MiniMax H3 50-block DiT was trained strictly on `lat_t = 5` (`3,000` video patch tokens, `28` audio tokens).
/// Override with `RTI_MINIMAX_WINDOW_LATENT_FRAMES`.
pub const DEFAULT_WINDOW_LATENT_FRAMES: usize = 5;
/// Default number of clean latent frames carried over from the previous window as a locked anchor.
/// Override with `RTI_MINIMAX_WINDOW_OVERLAP_LATENTS`.
pub const DEFAULT_WINDOW_OVERLAP_LATENTS: usize = 1;
/// Audio latent rate of the MiniMax H3 audio VAE (32 kHz / hop 800) — also the DiT temporal position unit.
const AUDIO_LATENTS_PER_SEC: f64 = 40.0;

/// Number of audio latents aligned with a window of `lat_t` video latent frames (`28` for 5 latents / 17 frames).
pub fn audio_latents_for_window(lat_t: usize) -> usize {
    let frames = 4 * (lat_t.max(1) - 1) + 1;
    ((frames as f64) * AUDIO_LATENTS_PER_SEC / 24.0).round() as usize
}

/// DiT temporal position (in audio-latent units) of global latent frame `a`.
/// Latent `a > 0` covers video frames `4a - 3 ..= 4a`; a window starting at latent `a` treats it as its
/// single-frame first token, located at video frame `4a`.
pub fn latent_time_offset(a: usize) -> f64 {
    (4 * a) as f64 * AUDIO_LATENTS_PER_SEC / 24.0
}

/// Returns the narrative act index (`0..3`) for a given window `chunk_idx in 0..num_chunks`.
pub fn narrative_act_for_chunk(chunk_idx: usize, num_chunks: usize) -> usize {
    if num_chunks <= 1 {
        0
    } else if num_chunks == 4 {
        chunk_idx.min(3)
    } else {
        ((chunk_idx * 3) / num_chunks.max(1)).min(2)
    }
}

/// Trims leading silence from a mono reference speech recording using a 20ms sliding-window RMS
/// detector (immune to isolated single-sample microphone clicks/pops) and measures the active
/// speech duration `(trimmed_slice, trim_start_samples, active_speech_duration_sec)`.
pub fn trim_reference_speech_rms(samples: &[f32], sr: u32) -> (&[f32], usize, f64) {
    if samples.is_empty() || sr == 0 {
        return (samples, 0, 0.0);
    }
    let win = ((sr as usize) / 50).max(1); // 20ms window
    let hop = (win / 2).max(1); // 10ms hop
    let find_onset = |rms_thresh: f32| -> Option<usize> {
        let mut idx = 0usize;
        while idx + win <= samples.len() {
            let sum_sq: f32 = samples[idx..idx + win].iter().map(|&s| s * s).sum();
            let rms = (sum_sq / win as f32).sqrt();
            if rms >= rms_thresh {
                return Some(idx);
            }
            idx += hop;
        }
        None
    };
    let onset = find_onset(0.025)
        .or_else(|| find_onset(0.012))
        .unwrap_or(0);
    let preroll = ((sr as usize) / 25).min(onset); // 40ms breath pre-roll
    let trim_start = onset - preroll;
    let trimmed = &samples[trim_start..];

    let mut offset_end = trimmed.len();
    let mut r_idx = trimmed.len();
    while r_idx >= win {
        let start = r_idx - win;
        let sum_sq: f32 = trimmed[start..r_idx].iter().map(|&s| s * s).sum();
        let rms = (sum_sq / win as f32).sqrt();
        if rms >= 0.020 {
            let postroll = (sr as usize) / 25; // 40ms post-roll
            offset_end = (r_idx + postroll).min(trimmed.len());
            break;
        }
        r_idx = r_idx.saturating_sub(hop);
    }
    let speech_end_sec = (offset_end as f64 / sr as f64).max(0.0);
    (trimmed, trim_start, speech_end_sec)
}

/// Builds a temporally progressed narrative sub-prompt for a storyboard window `chunk_idx in 0..num_chunks`
/// using 100% domain-agnostic clause decomposition and universal cinematography framing rules (zero hardcoded
/// subject/domain keywords).
///
/// Key general-purpose principles:
/// 1. **Automatic Clause Classification**: Splits any user prompt into global style/setting modifiers and
///    sequential action clauses, pairing the primary character introduction (`clauses[1]`) with the opening
///    action beat (`narrative[0]`) and advancing chronologically through subsequent action beats.
/// 2. **Universal 32x32 DiT Patch Resolution Guardrail**: Because each 2x2 DiT patch token covers `32x32` pixels,
///    distant background faces shrink to ~1 token and lose fidelity. Each window is therefore guided with a
///    universal medium-close-up / foreground-focus framing directive on the active beat's subject (`no distant tiny
///    background figures`), while clean camera cuts (`same_act_as_prev == false`) separate distinct action acts.
pub fn build_phase_prompt(full_prompt: &str, chunk_idx: usize, num_chunks: usize) -> String {
    if num_chunks <= 1 {
        return full_prompt.to_string();
    }
    let clauses: Vec<&str> = full_prompt
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if clauses.len() < 4 {
        let cue = if chunk_idx == 0 {
            "medium close-up framing with sharp detail at the start of the motion"
        } else if chunk_idx + 1 == num_chunks {
            "clear foreground framing completing the motion smoothly"
        } else {
            "continuous fluid motion with sharp foreground detail"
        };
        return format!("{}, {}", full_prompt.trim(), cue);
    }

    let style_prefix = clauses[0];
    let (narrative, setting_clause) = if clauses.len() >= 6 {
        (&clauses[2..clauses.len() - 3], clauses[clauses.len() - 3])
    } else {
        (&clauses[2..clauses.len() - 2], clauses[1])
    };
    let style_suffix = format!("{}, {}", clauses[clauses.len() - 2], clauses[clauses.len() - 1]);
    if narrative.is_empty() {
        return full_prompt.to_string();
    }

    let num_acts = if num_chunks == 4 {
        4usize
    } else {
        narrative.len().clamp(1, 3)
    };
    let act_idx = ((chunk_idx * num_acts) / num_chunks.max(1)).min(num_acts - 1);
    let act_start_chunk = (act_idx * num_chunks) / num_acts;
    let sub_idx = chunk_idx.saturating_sub(act_start_chunk);
    let beat_idx = act_idx.min(narrative.len() - 1);
    let active_beat = narrative[beat_idx];

    // Universal cinematography framing cue (domain-agnostic):
    // - Act 0 pairs the primary subject introduction (`clauses[1]`) with the opening action (`narrative[0]`)
    //   in a medium close-up portrait/action shot so facial features and lip articulation have high token density.
    // - Subsequent acts (`act_idx > 0`) focus cleanly on the active clause `active_beat` in foreground/medium-close-up
    //   framing without carrying over `clauses[1]` as a tiny 1-token background figure.
    if act_idx == 0 {
        let framing_cue = if sub_idx == 0 {
            "medium close-up portrait framing focused on the primary subject with sharp facial detail and clear animated lip articulation at the start of the action"
        } else {
            "medium close-up action framing with sharp facial detail and expressive speaking articulation as the primary subject completes the opening action"
        };
        format!(
            "{}, {}, {}, {}, {}",
            style_prefix, clauses[1], active_beat, framing_cue, style_suffix
        )
    } else {
        let framing_cue = if sub_idx == 0 {
            "dynamic medium close-up framing focused cleanly on the active foreground subject filling the frame with vibrant energy and crisp detail"
        } else {
            "heroic foreground close-up completing the action with vibrant energy and crisp detail"
        };
        format!(
            "{}, {}, {}, {}, {}",
            style_prefix, active_beat, framing_cue, setting_clause, style_suffix
        )
    }
}

/// Builds the flow-matching sigma schedule with `shift = 12.0` (video) and synchronized
/// mid/tail subdivision so both video ($\sigma_v$, `shift_v = 12.0`) and audio ($\sigma_a$, `shift_a = 3.0`)
/// have smoothly bounded Euler steps ($\Delta \sigma_v \le 0.11$, $\Delta \sigma_a \le 0.09$) across the
/// entire trajectory `[1.0, 0.0]`.
pub fn build_flow_matching_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    let base_steps = steps.max(4);
    if base_steps <= 4 {
        // Fast 5-step schedule for 4-step requests: 4 shifted grid steps + 1 tail refinement step
        let mut sigmas = Vec::with_capacity(6);
        for i in 0..base_steps {
            let s_grid = 1.0 - (i as f64 / base_steps as f64);
            sigmas.push((shift * s_grid) / (1.0 + (shift - 1.0) * s_grid));
        }
        if let Some(&last_s) = sigmas.last() {
            if last_s > 0.20 {
                sigmas.push(last_s * 0.42);
            }
        }
        sigmas.push(0.0);
        return sigmas;
    }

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
    // In-distribution 5-latent-token DiT window planning:
    // The MiniMax H3 50-block DiT was trained strictly on `lat_t = 5` (`3,000` video patch tokens, `28` audio tokens,
    // decoding to `17` neural frames via the 3D ViT Video VAE).
    // Each `lat_t = 5` neural window executes a complete, self-contained action shot for its narrative beat.
    // Running 2 or 3 windows on the same narrative act causes the second window to re-execute the same shot and
    // alpha-crossfade in a second time (`2x` fade-in repetition). Assigning strictly 1 window per narrative act
    // (`3` windows for a 3-act prompt) ensures each scene plays strictly once at true 1:1 native 24 fps with clean cuts.
    let total_frames = ((duration_secs * 24.0).round() as usize).max(17);
    let needed_latents = (total_frames - 1).div_ceil(4) + 1;
    let env_usize = |key: &str| std::env::var(key).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let window_lat = env_usize("RTI_MINIMAX_WINDOW_LATENT_FRAMES")
        .unwrap_or(DEFAULT_WINDOW_LATENT_FRAMES)
        .max(5);
    let overlap_cfg = env_usize("RTI_MINIMAX_WINDOW_OVERLAP_LATENTS")
        .unwrap_or(DEFAULT_WINDOW_OVERLAP_LATENTS)
        .clamp(1, window_lat - 2);
    let prompt_clauses = prompt
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .count();
    let raw_needed_chunks = if needed_latents <= window_lat {
        1usize
    } else {
        (needed_latents - overlap_cfg).div_ceil(window_lat - overlap_cfg)
    };
    let default_max_chunks = if raw_needed_chunks <= 1 {
        1usize
    } else if prompt_clauses >= 4 {
        raw_needed_chunks.min(3)
    } else {
        raw_needed_chunks.min(2)
    };
    let max_chunks = env_usize("RTI_MAX_DIT_CHUNKS")
        .or_else(|| env_usize("RTI_MINIMAX_DIT_CHUNKS"))
        .unwrap_or(default_max_chunks)
        .max(1);
    let (overlap_lat, num_chunks) = if max_chunks == 1 || needed_latents <= window_lat {
        (0usize, 1usize)
    } else {
        let windows = (needed_latents - overlap_cfg)
            .div_ceil(window_lat - overlap_cfg)
            .min(max_chunks);
        (overlap_cfg, windows)
    };
    let window_stride = window_lat - overlap_lat;
    let total_latents = window_lat + window_stride * (num_chunks - 1);
    let effective_duration = total_frames as f64 / 24.0;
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
    let width = ((width.max(192) + 31) / 32) * 32;
    let height = ((height.max(192) + 31) / 32) * 32;

    println!("==================================================================");
    println!("[RTI Pure Rust Pipeline] Starting Chained MiniMax H3 Generation on RTX 5090");
    println!("  Prompt: \"{}\"", prompt);
    println!(
        "  Target Duration: {:.2}s ({} native frames @ 24 fps, {} latent frames in {} window(s) of {} latents, overlap {}), Resolution: {}x{}, Steps: {}",
        effective_duration, total_frames, total_latents, num_chunks, window_lat, overlap_lat, width, height, steps
    );
    println!("==================================================================");

    let dtype = DType::BF16;

    // -----------------------------------------------------------------------
    // Stage 1: Causal Qwen3-VL 32B Prompt Encoding (alone in VRAM)
    // -----------------------------------------------------------------------
    let text_path = models_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = models_dir.join("tokenizer");

    // Decompose multi-window generation into per-window progressive narrative beats so each `lat_t = 5`
    // DiT window advances chronologically through the story instead of repeating the same beat across multiple windows.
    let num_phases = num_chunks.max(1);
    let phase_prompts: Vec<String> = (0..num_phases)
        .map(|p_idx| build_phase_prompt(prompt, p_idx, num_phases))
        .collect();
    for (p_idx, p_str) in phase_prompts.iter().enumerate() {
        println!("  [Narrative Beat {}/{}] \"{}\"", p_idx + 1, num_phases, p_str);
    }

    let qwen_embeds_cpu: Vec<Tensor> = {
        let dev1 = Device::new_cuda(cuda_device_id)?;
        let qwen_embeds = encode_prompts_qwen3vl_batch(&phase_prompts, &text_path, &tok_path, &dev1, dtype)?;
        println!(
            "[RTI Pure Rust Pipeline] Stage 1 complete! Encoded {} narrative prompt phase(s)",
            qwen_embeds.len()
        );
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
        qwen_embeds
            .into_iter()
            .map(|t| t.to_device(&Device::Cpu))
            .collect::<CandleResult<Vec<Tensor>>>()?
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
    // Optional Reference Speech Audio Latents for Native Frame-Accurate Lip-Sync:
    // Automatically trim leading silence (keeping a 50ms breath pre-roll) so active speech begins
    // immediately in Window 0 (`t = 0.05s`) when the trainer is in close-up speaking, rather than
    // feeding 0.8s of dead silence into the opening scene.
    let (ref_audio_latents_cpu, speech_end_sec, trimmed_ref_32k): (Option<Tensor>, Option<f64>, Option<Vec<f32>>) = if let Some(ref_path) = reference_audio_path {
        if ref_path.exists() {
            let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");
            if audio_vae_path.exists() {
                println!("[MiniMax Lip-Sync] Loading reference speech from {:?}...", ref_path);
                match crate::inference::ming_tts::read_wav_mono(ref_path) {
                    Ok((wav_samples, sr)) => {
                        let (trimmed_wav, trim_start, speech_end) = trim_reference_speech_rms(&wav_samples, sr);
                        println!(
                            "[MiniMax Lip-Sync] Trimmed {:.2}s leading silence (20ms RMS); active speech duration: {:.2}s ({} samples @ {} Hz)",
                            trim_start as f64 / sr as f64,
                            speech_end,
                            trimmed_wav.len(),
                            sr
                        );
                        let mut wav_32k = crate::inference::ming_tts::resample_linear(trimmed_wav, sr, 32000);
                        let timeline_samples = ((effective_duration * 32000.0).ceil() as usize) + 3200;
                        if wav_32k.len() > timeline_samples {
                            wav_32k.truncate(timeline_samples);
                        } else {
                            wav_32k.resize(timeline_samples, 0.0f32);
                        }
                        let dev_enc = Device::new_cuda(cuda_device_id)?;
                        let lat_opt = match crate::inference::minimax_audio_vae::BigVGANAudioEncoder::load(&audio_vae_path, &dev_enc) {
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
                        };
                        (lat_opt, Some(speech_end), Some(wav_32k))
                    }
                    Err(e) => {
                        eprintln!("[MiniMax Lip-Sync] Failed to read reference WAV: {}", e);
                        (None, None, None)
                    }
                }
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    let (all_video_latents_cpu, all_audio_latents_cpu, window_audio_latents_cpu) = {
        let dev2 = Device::new_cuda(cuda_device_id)?;
        let dit = MiniMaxDiT::load(&dit_path, &dev2, dtype)?;
        println!(
            "[RTI Pure Rust Pipeline] Refining {} narrative prompt phase(s) with 2-block TokenRefiner...",
            qwen_embeds_cpu.len()
        );
        let mut refined_phases: Vec<Tensor> = Vec::with_capacity(qwen_embeds_cpu.len());
        for q_cpu in qwen_embeds_cpu.into_iter() {
            let q_cuda = q_cpu.to_device(&dev2)?;
            refined_phases.push(dit.refine_text(&q_cuda)?);
        }

        let lat_t = window_lat;
        let lat_h = height / 16;
        let lat_w = width / 16;
        let audio_t = audio_latents_for_window(window_lat); // 28 for 5 latents / 17 frames

        // Encode conditioning images exclusively through the real neural 3D Video VAE encoder (`MiniMaxH3VideoVAE::encode_rgb_image`).
        let ref_vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
        let encode_conditioning_image = |rgb: &[u8]| -> CandleResult<Tensor> {
            MiniMaxH3VideoVAE::encode_rgb_image(&ref_vae_path, rgb, width, height, &dev2)
        };

        // Optional Reference Image Latents for Multi-Modal Visual Conditioning
        let ref_spatial_latents: Option<Tensor> = if let Some(paths) = reference_image_paths {
            if !paths.is_empty() {
                let mut blended: Option<Tensor> = None;
                let mut total_w = 0.0f32;
                for (idx, p) in paths.iter().take(4).enumerate() {
                    if p.is_file() {
                        match extract_frame_rgb(p, width, height) {
                            Ok(rgb) => {
                                match encode_conditioning_image(&rgb) {
                                    Ok(ref_t) => {
                                        let w = 1.0f32 / ((idx + 1) as f32);
                                        total_w += w;
                                        let weighted = (ref_t * (w as f64))?;
                                        blended = match blended {
                                            Some(acc) => Some((acc + weighted)?),
                                            None => Some(weighted),
                                        };
                                        println!(
                                            "[MiniMax Visual Reference] Encoded reference image {:?} via 3D Video VAE (weight {:.2})",
                                            p, w
                                        );
                                    }
                                    Err(e) => eprintln!("[MiniMax Visual Reference] Neural VAE encode error: {}", e),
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

        // Optional First Frame Latents for `fl2va` First-Frame Conditioning:
        // When `first_frame_path` is omitted (`None`) and `reference_image_paths` is provided,
        // use the neural VAE-encoded reference image as the `fl2va` initial frame anchor.
        let first_frame_latent: Option<Tensor> = if let Some(fp) = first_frame_path {
            if fp.is_file() {
                match extract_frame_rgb(fp, width, height) {
                    Ok(rgb) => {
                        match encode_conditioning_image(&rgb) {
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
                ref_spatial_latents.clone()
            }
        } else {
            ref_spatial_latents.clone()
        };

        let shift_v = 12.0f64;
        let shift_a = 3.0f64;
        // The undistilled fl2va checkpoint needs a smoother Euler schedule than the 4-step distilled
        // checkpoints: very large sigma jumps (`steps < 8`) produce facial/anatomy distortion on small faces.
        let is_undistilled_dit = dit_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.contains("fl2va"))
            .unwrap_or(false);
        let schedule_steps = if is_undistilled_dit { steps.max(8) } else { steps };
        let sigmas = match custom_sigmas {
            Some(s) if s.len() >= 2 => s,
            _ => build_flow_matching_sigmas(schedule_steps, shift_v),
        };
        let total_steps = sigmas.len() - 1;

        // Global clean latent timelines accumulated across windows (FP32, on the DiT device).
        let mut global_video: Option<Tensor> = None; // [1, 24, filled_latents, lat_h, lat_w]
        let mut global_audio: Option<Tensor> = None; // [1, 32, 2, filled_audio]
        let mut window_latents: Vec<(usize, Tensor)> = Vec::with_capacity(num_chunks);
        let mut window_audio_latents: Vec<Tensor> = Vec::with_capacity(num_chunks);
        // Shared base noise across windows so all windows share a coherent spatial/style noise carrier
        // rather than re-rolling 3 completely different visual art styles per act.
        let base_noise_video = Tensor::randn(0.0f32, 1.0f32, (1, 24, lat_t, lat_h, lat_w), &dev2)?;

        for chunk_idx in 0..num_chunks {
            let t_chunk = Instant::now();
            let win_start_lat = chunk_idx * window_stride;
            let time_offset = latent_time_offset(win_start_lat);
            let native_time_sec = (4 * win_start_lat) as f64 / 24.0;
            // Keep the DiT's 3D RoPE temporal coordinate in-distribution (`0.0`).
            // The 50-block MiniMax DiT was trained strictly with `time_offset = 0.0` (`cursor = s_text`,
            // video tokens at `s_text + [0.0, 1.67, 8.33, 15.0, 21.67]`). Shifting `time_offset` up to `293+`
            // pushes 3D RoPE far out of distribution and weakens self-attention between `t = 0` and `t = 1..4`.
            let rope_time_offset = 0.0f64;
            let audio_start = time_offset.round() as usize;
            let anchor_audio_start = audio_start;
            let phase_idx = chunk_idx.min(refined_phases.len() - 1);
            let refined_text = &refined_phases[phase_idx];
            let cur_act = narrative_act_for_chunk(chunk_idx, num_chunks);
            let same_act_as_prev = chunk_idx > 0
                && narrative_act_for_chunk(chunk_idx - 1, num_chunks) == cur_act;

            // Reference speech latents for this window's time span:
            // Only apply reference speech conditioning while active speech is present (`cur_act == 0` and `native_time_sec < speech_end_sec`).
            // When speech has ended (Acts 1 & 2: Pokéball mid-air burst and Pikachu landing), allow the DiT to freely
            // denoise and synthesize action sound effects (Pokéball opening, lightning crackles, Pikachu cries).
            let window_has_speech = (cur_act == 0)
                && speech_end_sec
                    .map(|end_s| native_time_sec < end_s)
                    .unwrap_or(ref_audio_latents_cpu.is_some());

            let ref_chunk_latents = if window_has_speech {
                if let Some(ref ref_all) = ref_audio_latents_cpu {
                    let total_ref_t = ref_all.dim(3)?;
                    if total_ref_t == 0 {
                        None
                    } else {
                        let start = audio_start.min(total_ref_t - 1);
                        let avail = (total_ref_t - start).min(audio_t);
                        let mut slice = ref_all.narrow(3, start, avail)?;
                        if avail < audio_t {
                            let last = slice.narrow(3, avail - 1, 1)?;
                            let pad = last.repeat((1, 1, 1, audio_t - avail))?;
                            slice = Tensor::cat(&[&slice, &pad], 3)?;
                        }
                        Some(slice.to_device(&dev2)?.to_dtype(DType::F32)?)
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Locked overlap anchors carried over from the previous window's clean latents:
            // Only lock `t = 0` to the previous window (`video_anchor`) when continuing within the SAME narrative act/shot.
            // At act transitions (e.g. cutting from Trainer close-up -> Mid-air Pokéball burst -> Pikachu landing),
            // perform a clean anime camera cut (`video_anchor = None`) so the previous shot's subject is not forced
            // into `t = 0` of the new shot (which previously caused double-exposure ghosting and tiny background faces).
            let video_anchor: Option<Tensor> = match global_video {
                Some(ref g) if overlap_lat > 0 && same_act_as_prev => Some(g.narrow(2, win_start_lat, overlap_lat)?),
                _ => None,
            };
            let audio_anchor: Option<(usize, Tensor)> = match global_audio {
                Some(ref g) if same_act_as_prev && ref_chunk_latents.is_none() => {
                    let filled = g.dim(3)?;
                    if filled > anchor_audio_start {
                        let n = (filled - anchor_audio_start).min(audio_t);
                        Some((n, g.narrow(3, anchor_audio_start, n)?))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            println!(
                "[RTI Pure Rust Pipeline] Denoising Window {}/{} (act {}, beat {}/{}, latents {}..{}, frames {}..{}, t_offset {:.2}, lip_sync={}, ref_visual={}, anchored_latents={})...",
                chunk_idx + 1,
                num_chunks,
                cur_act + 1,
                phase_idx + 1,
                refined_phases.len(),
                win_start_lat,
                win_start_lat + lat_t,
                4 * win_start_lat,
                4 * (win_start_lat + lat_t - 1),
                time_offset,
                ref_chunk_latents.is_some(),
                ref_spatial_latents.is_some(),
                if video_anchor.is_some() { overlap_lat } else { 0 }
            );

            // Keep master ODE states in FP32.
            // Correlate per-window noise (`70%` shared base carrier + `30%` fresh innovation scaled to unit variance
            // `sqrt(0.7^2 + 0.3^2) = 0.7616`) so consecutive windows maintain identical anime cel-shading style
            // while still allowing natural motion progression.
            let fresh_noise_video = Tensor::randn(0.0f32, 1.0f32, (1, 24, lat_t, lat_h, lat_w), &dev2)?;
            let init_noise_video = if chunk_idx == 0 {
                base_noise_video.clone()
            } else {
                ((&base_noise_video * 0.919f64)? + (&fresh_noise_video * 0.394f64)?)?
            };
            let mut video_latents_f32 = init_noise_video.clone();
            let init_noise_audio = Tensor::randn(0.0f32, 1.0f32, (1, 32, 2, audio_t), &dev2)?;
            let mut audio_latents_f32 = init_noise_audio.clone();

            // When `first_frame_path` is explicitly provided (exact video continuation), lock `t = 0` down to `s_cur > 0.08`.
            // When `first_frame_latent` comes from a style/character reference image (`reference_image_paths`),
            // anchor `t = 0` only during coarse layout steps (`s_cur > 0.65`) so `t = 0` adopts the close-up framing
            // of `t = 1..4` and articulates the mouth in response to the audio latents right from Frame 1.
            let first_frame_sigma_cutoff = if first_frame_path.is_some() { 0.08 } else { 0.65 };

            for i in 0..total_steps {
                let s_cur = sigmas[i];
                let s_next = sigmas[i + 1];
                let ds_video = s_cur - s_next;

                let sa_cur = time_shift_sigma(s_cur, shift_v, shift_a);
                let sa_next = time_shift_sigma(s_next, shift_v, shift_a);
                let ds_audio = sa_cur - sa_next;

                // Flow-matching first-frame / overlap conditioning (`z * (1 - s) + noise * s`):
                if let Some(ref anchor) = video_anchor {
                    let target = ((anchor * (1.0 - s_cur))? + (init_noise_video.narrow(2, 0, overlap_lat)? * s_cur)?)?;
                    let rest = video_latents_f32.narrow(2, overlap_lat, lat_t - overlap_lat)?;
                    video_latents_f32 = Tensor::cat(&[&target, &rest], 2)?;
                } else if chunk_idx == 0 {
                    if let Some(ref first_lat) = first_frame_latent {
                        if s_cur > first_frame_sigma_cutoff {
                            let target_t0 = ((first_lat.to_dtype(DType::F32)? * (1.0 - s_cur))?
                                + &(init_noise_video.narrow(2, 0, 1)? * s_cur)?)?;
                            let rest_tokens = video_latents_f32.narrow(2, 1, lat_t - 1)?;
                            video_latents_f32 = Tensor::cat(&[&target_t0, &rest_tokens], 2)?;
                        }
                    }
                }

                // Audio Lock / Lip Sync: keep reference speech latents near-clean (sigma_a <= 0.02)
                // across the entire trajectory so DiT cross-attention sees clear phoneme formants from Step 0.
                // Without reference speech, the overlapping part of generated audio is anchored like video.
                let audio_sigma_override = if let Some(ref ref_aud) = ref_chunk_latents {
                    let cond_sigma = 0.02 * s_cur;
                    let scaled_noise = (&init_noise_audio * cond_sigma)?;
                    let scaled_ref = (ref_aud * (1.0 - cond_sigma))?;
                    audio_latents_f32 = (&scaled_ref + &scaled_noise)?;
                    Some(cond_sigma)
                } else {
                    if let Some((n, ref anchor_a)) = audio_anchor {
                        let target = ((anchor_a * (1.0 - sa_cur))? + (init_noise_audio.narrow(3, 0, n)? * sa_cur)?)?;
                        audio_latents_f32 = if n < audio_t {
                            let rest = audio_latents_f32.narrow(3, n, audio_t - n)?;
                            Tensor::cat(&[&target, &rest], 3)?
                        } else {
                            target
                        };
                    }
                    None
                };

                let video_latents_bf16 = video_latents_f32.to_dtype(dtype)?;
                let audio_latents_bf16 = audio_latents_f32.to_dtype(dtype)?;
                let (v_video, v_audio) = dit.forward_step_with_audio_sigma(
                    &video_latents_bf16,
                    &audio_latents_bf16,
                    s_cur,
                    audio_sigma_override,
                    refined_text,
                    rope_time_offset,
                    &dev2,
                )?;
                let v_v_f32 = v_video.to_dtype(DType::F32)?;
                let v_a_f32 = v_audio.to_dtype(DType::F32)?;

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
                        stage: Some(format!("Denoising Window {}/{}", chunk_idx + 1, num_chunks)),
                    });
                }

                if (i + 1) % 5 == 0 || (i + 1) == total_steps {
                    let vid_norm = video_latents_f32.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                    let aud_norm = audio_latents_f32.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                    println!(
                        "  [Window {}/{}] Step {}/{} (sigma_v: {:.4} -> {:.4}, vid_rms: {:.4}, aud_rms: {:.4})",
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

            if let Some(ref ref_aud) = ref_chunk_latents {
                audio_latents_f32 = ref_aud.clone();
            } else if let Some((n, ref anchor_a)) = audio_anchor {
                audio_latents_f32 = if n < audio_t {
                    let rest = audio_latents_f32.narrow(3, n, audio_t - n)?;
                    Tensor::cat(&[anchor_a, &rest], 3)?
                } else {
                    anchor_a.clone()
                };
            }
            if let Some(ref anchor) = video_anchor {
                let rest = video_latents_f32.narrow(2, overlap_lat, lat_t - overlap_lat)?;
                video_latents_f32 = Tensor::cat(&[anchor, &rest], 2)?;
            }

            // Append this window to the global latent timelines.
            global_video = Some(match global_video.take() {
                None => video_latents_f32.clone(),
                Some(g) => Tensor::cat(&[&g.narrow(2, 0, win_start_lat)?, &video_latents_f32], 2)?,
            });
            global_audio = Some(match global_audio.take() {
                None => audio_latents_f32.clone(),
                Some(g) => {
                    let keep = anchor_audio_start.min(g.dim(3)?);
                    Tensor::cat(&[&g.narrow(3, 0, keep)?, &audio_latents_f32], 3)?
                }
            });
            window_latents.push((win_start_lat, video_latents_f32.to_dtype(dtype)?.to_device(&Device::Cpu)?));
            window_audio_latents.push(audio_latents_f32.to_device(&Device::Cpu)?);

            println!(
                "[RTI Pure Rust Pipeline] Window {}/{} finished in {:.2?}!",
                chunk_idx + 1,
                num_chunks,
                t_chunk.elapsed()
            );
        }

        drop(dit);
        drop(refined_phases);
        println!("[RTI Pure Rust Pipeline] Stage 2 all {} windows complete!", num_chunks);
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
        let audio_cpu = match global_audio {
            Some(a) => Some(a.to_device(&Device::Cpu)?),
            None => None,
        };
        (window_latents, audio_cpu, window_audio_latents)
    };

    // -----------------------------------------------------------------------
    // Stage 3A: Video VAE Decoding & Discrete Anime Shot Pacing (alone in VRAM)
    // -----------------------------------------------------------------------
    // Each window decodes to `4 * (window_lat - 1) + 1 = 17` sharp neural frames.
    // To give each narrative act natural screen time (~1.1s-1.2s per shot instead of a rushed 0.58s-0.71s)
    // without repeating scenes (`1` window per act) and without linear frame blending (0% ghosting),
    // each window is paced onto a discrete nearest-frame anime cadence (16 fps cel cadence in 24 fps,
    // matched to `speech_end_sec` for the speaking window and holding the settled final pose on the last
    // window so the final voice/cry completes naturally).
    let vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let (video_cpu, window_frame_ranges) = {
        let dev3 = Device::new_cuda(cuda_device_id)?;
        let vae = MiniMaxH3VideoVAE::load(&vae_path, &dev3, dtype)?;

        let mut all_frames: Vec<Tensor> = Vec::with_capacity(num_chunks * 28);
        let mut frame_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_chunks);
        for (chunk_idx, (_win_start_lat, vid_lat_cpu)) in all_video_latents_cpu.iter().enumerate() {
            let vid_lat_cuda = vid_lat_cpu.to_device(&dev3)?;
            let chunk_video = vae.decode(&vid_lat_cuda, &dev3)?; // [1, 3, 4 * lat_t - 3, H, W]
            drop(vid_lat_cuda);
            let chunk_cpu = chunk_video.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let n_frames = chunk_cpu.dim(2)?;
            let same_act_as_prev = chunk_idx > 0
                && narrative_act_for_chunk(chunk_idx - 1, num_chunks)
                    == narrative_act_for_chunk(chunk_idx, num_chunks);
            let win_out_start = all_frames.len();
            if same_act_as_prev && overlap_lat > 0 && !all_frames.is_empty() {
                let n_overlap = (4 * overlap_lat + 1).min(all_frames.len()).min(n_frames);
                let start_idx = all_frames.len() - n_overlap;
                for j in 0..n_overlap {
                    let w = (j + 1) as f64 / (n_overlap + 1) as f64;
                    let prev = &all_frames[start_idx + j];
                    let cur = chunk_cpu.narrow(2, j, 1)?;
                    all_frames[start_idx + j] = ((prev * (1.0 - w))? + (cur * w)?)?;
                }
                for f in n_overlap..n_frames {
                    all_frames.push(chunk_cpu.narrow(2, f, 1)?);
                }
            } else {
                // When Window 0 (`chunk_idx == 0`) was conditioned on a character/style reference image
                // (`reference_image_paths` with `first_frame_path == None`), latent token `t = 0` (`frames 0..2`)
                // held the sacrificial reference-image latent during early ODE steps (`s_cur > 0.65`) so tokens
                // `t = 1..4` (`frames 3..16`) could attend to it via 3D self-attention. Discard the 3 sacrificial
                // reference-conditioning boundary frames (`0..3`) so Frame 0 of the output video starts directly
                // on the crisp, fully-consistent close-up shot (`frame 3`).
                let has_style_ref = first_frame_path.is_none()
                    && reference_image_paths.map(|p| !p.is_empty()).unwrap_or(false);
                let start_f = if chunk_idx == 0 && has_style_ref && n_frames > 4 {
                    3usize
                } else {
                    0usize
                };
                let raw_frames: Vec<Tensor> = (start_f..n_frames)
                    .map(|f| chunk_cpu.narrow(2, f, 1))
                    .collect::<CandleResult<Vec<Tensor>>>()?;
                let raw_len = raw_frames.len().max(1);
                let base_paced = ((raw_len * 3) / 2).max(raw_len);
                let target_paced = if chunk_idx == 0 {
                    if let Some(sp_sec) = speech_end_sec {
                        let sp_frames = (sp_sec * 24.0).round() as usize;
                        sp_frames.clamp(base_paced, raw_len * 2)
                    } else {
                        base_paced
                    }
                } else {
                    base_paced
                };
                for k in 0..target_paced {
                    let src_idx = if target_paced <= 1 {
                        0
                    } else {
                        (k * (raw_len - 1)) / (target_paced - 1)
                    };
                    all_frames.push(raw_frames[src_idx].clone());
                }
                if chunk_idx + 1 == num_chunks && num_chunks > 1 {
                    if let Some(last_frame) = raw_frames.last() {
                        for _ in 0..8 {
                            all_frames.push(last_frame.clone());
                        }
                    }
                }
            }
            let win_out_end = all_frames.len().min(total_frames);
            frame_ranges.push((win_out_start.min(win_out_end), win_out_end));
        }
        drop(vae);

        if all_frames.len() > total_frames {
            all_frames.truncate(total_frames);
        }

        let refs: Vec<&Tensor> = all_frames.iter().collect();
        let full_video = Tensor::cat(&refs, 2)?;
        println!(
            "[RTI Pure Rust Pipeline] Stage 3 Video VAE complete! Native 24 fps stitched video tensor ({} frames, {:.2}s): {:?}",
            all_frames.len(),
            all_frames.len() as f64 / 24.0,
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
        (full_video, frame_ranges)
    };

    // -----------------------------------------------------------------------
    // Stage 3B: Scene-Synchronized Audio VAE Decoding & Reference Speech Mixing
    // -----------------------------------------------------------------------
    let actual_duration = (video_cpu.dim(2)? as f64 / 24.0).min(effective_duration);
    let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");
    let max_samples = (actual_duration * 32000.0).round() as usize * 2;
    let audio_pcm: Option<Vec<f32>> = if enable_audio {
        // 1. Decode per-window action audio latents synthesized by MiniMax DiT via BigVGAN Audio Decoder
        //    and align each window's audio to its visual scene span `(start_frame, end_frame)` so action
        //    sound effects and character cries play in lockstep with their visual scenes and finish cleanly.
        let gen_pcm: Option<Vec<f32>> = if audio_vae_path.exists() && !window_audio_latents_cpu.is_empty() {
            let dev_audio = Device::new_cuda(cuda_device_id)?;
            let audio_decoder = BigVGANAudioDecoder::load(&audio_vae_path, &dev_audio)?;
            let mut timeline_pcm = vec![0.0f32; max_samples];
            for (chunk_idx, win_lat_cpu) in window_audio_latents_cpu.iter().enumerate() {
                let win_lat_cuda = win_lat_cpu.to_device(&dev_audio)?;
                let win_stereo = audio_decoder.decode(&win_lat_cuda)?;
                drop(win_lat_cuda);
                let (f_start, f_end) = window_frame_ranges
                    .get(chunk_idx)
                    .copied()
                    .unwrap_or((0, video_cpu.dim(2)?));
                if f_end <= f_start || win_stereo.len() < 2 {
                    continue;
                }
                let start_frame_sample = ((f_start as f64 / 24.0) * 32000.0).round() as usize;
                let end_frame_sample = ((f_end as f64 / 24.0) * 32000.0).round() as usize;
                let target_frames = end_frame_sample.saturating_sub(start_frame_sample).max(1);
                let src_frames = win_stereo.len() / 2;
                let copy_frames = src_frames.min(target_frames);
                let fade_frames = (copy_frames / 8).clamp(1, 3200);
                for k in 0..copy_frames {
                    let dst_frame = start_frame_sample + k;
                    if dst_frame * 2 + 1 >= max_samples {
                        break;
                    }
                    let env = if k < 640 {
                        (k as f32 / 640.0).min(1.0)
                    } else if k + fade_frames > copy_frames {
                        let rem = (copy_frames - k) as f32 / fade_frames as f32;
                        0.5 * (1.0 - (std::f32::consts::PI * rem.clamp(0.0, 1.0)).cos())
                    } else {
                        1.0
                    };
                    timeline_pcm[dst_frame * 2] = (win_stereo[k * 2] * env).clamp(-0.99, 0.99);
                    timeline_pcm[dst_frame * 2 + 1] = (win_stereo[k * 2 + 1] * env).clamp(-0.99, 0.99);
                }
            }
            drop(audio_decoder);
            let _ = &all_audio_latents_cpu;
            println!(
                "[RTI Pure Rust Pipeline] Stage 3B Audio VAE complete! Decoded scene-synchronized {} stereo samples ({:.2}s)",
                timeline_pcm.len() / 2,
                (timeline_pcm.len() / 2) as f64 / 32000.0
            );
            Some(timeline_pcm)
        } else {
            None
        };

        // 2. Load clean reference speech PCM (silence-trimmed and resampled to 32 kHz stereo) for studio-grade vocal fidelity
        let direct_ref_pcm: Option<Vec<f32>> = if let Some(ref mono_32k) = trimmed_ref_32k {
            let active_ref_samples = speech_end_sec
                .map(|s| ((s * 32000.0).round() as usize).min(mono_32k.len()))
                .unwrap_or(mono_32k.len());
            let mut stereo = Vec::with_capacity(max_samples);
            for &s in &mono_32k[..active_ref_samples] {
                if stereo.len() + 2 > max_samples {
                    break;
                }
                let clamped = s.clamp(-0.99, 0.99);
                stereo.push(clamped);
                stereo.push(clamped);
            }
            if stereo.len() < max_samples {
                stereo.resize(max_samples, 0.0f32);
            }
            println!(
                "[RTI Pure Rust Pipeline] Stage 3B preserved silence-trimmed reference speech audio ({} active stereo samples, {:.2}s @ 32 kHz)",
                active_ref_samples,
                active_ref_samples as f64 / 32000.0
            );
            Some(stereo)
        } else if let Some(ref_path) = reference_audio_path {
            if ref_path.is_file() {
                match crate::inference::ming_tts::read_wav_mono(ref_path) {
                    Ok((mono_samples, sr)) => {
                        let (trimmed_slice, _, sp_end) = trim_reference_speech_rms(&mono_samples, sr);
                        let mono_32k = crate::inference::ming_tts::resample_linear(trimmed_slice, sr, 32000);
                        let active_ref_samples = ((sp_end * 32000.0).round() as usize).min(mono_32k.len());
                        let mut stereo = Vec::with_capacity(max_samples);
                        for &s in &mono_32k[..active_ref_samples] {
                            if stereo.len() + 2 > max_samples {
                                break;
                            }
                            let clamped = s.clamp(-0.99, 0.99);
                            stereo.push(clamped);
                            stereo.push(clamped);
                        }
                        if stereo.len() < max_samples {
                            stereo.resize(max_samples, 0.0f32);
                        }
                        Some(stereo)
                    }
                    Err(_) => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        // 3. Multi-Track Audio Mixing:
        // When both reference speech and MiniMax synthesized SFX are present, seamlessly mix them:
        // - During active speech (t <= speech_end), Donald Trump's clean vocal track plays with full studio clarity.
        // - At the speech-to-action transition, smoothly crossfade (50ms) into MiniMax's synthesized sound effects
        //   (Pokéball throw/burst, electric lightning crackles, Pikachu yells, and cheering crowd).
        let mixed_pcm = match (direct_ref_pcm, gen_pcm) {
            (Some(ref_pcm), Some(gen_sfx)) => {
                let last_active_sample = ref_pcm.iter().rposition(|&s| s.abs() > 0.01).unwrap_or(0);
                let crossfade_len = 3200; // 50ms @ 32kHz stereo (1600 frames * 2 channels)
                let mut mixed = Vec::with_capacity(max_samples);
                for i in 0..max_samples {
                    let s_ref = ref_pcm.get(i).copied().unwrap_or(0.0);
                    let s_gen = gen_sfx.get(i).copied().unwrap_or(0.0);
                    let val = if i < last_active_sample {
                        s_ref
                    } else if i < last_active_sample + crossfade_len {
                        let alpha = (i - last_active_sample) as f32 / crossfade_len as f32;
                        s_ref * (1.0 - alpha) + s_gen * alpha
                    } else {
                        s_gen
                    };
                    mixed.push(val.clamp(-0.99, 0.99));
                }
                println!(
                    "[RTI Pure Rust Pipeline] Stage 3B mixed clean reference speech (0.0s..{:.2}s) with MiniMax action sound effects ({:.2}s..{:.2}s)",
                    last_active_sample as f64 / 64000.0,
                    last_active_sample as f64 / 64000.0,
                    max_samples as f64 / 64000.0
                );
                Some(mixed)
            }
            (Some(ref_pcm), None) => Some(ref_pcm),
            (None, Some(gen_sfx)) => Some(gen_sfx),
            (None, None) => None,
        };

        if let Some(ref _pcm) = mixed_pcm {
            if let Some(cb) = on_progress {
                cb(ProgressUpdate {
                    progress: 95,
                    step: None,
                    total_steps: None,
                    chunk: None,
                    total_chunks: None,
                    stage: Some("Audio Synchronized & Mixed".into()),
                });
            }
        } else {
            println!(
                "[RTI Pure Rust Pipeline] Audio VAE weights not found at {:?}, generating video without audio.",
                audio_vae_path
            );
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
        }
        mixed_pcm
    } else {
        println!("[RTI Pure Rust Pipeline] Audio generation disabled by user configuration.");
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

    // Lip-sync and facial animation are driven 100% natively by the 50-block MiniMax H3 DiT's
    // omni-modal joint video+audio self-attention and decoded by the 36-block 3D ViT Video VAE.
    // No 2D post-processing pixel warping is applied to the decoded RGB frames.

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
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-crf", "14",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_mp4.to_str().unwrap(),
        ]);
    } else {
        ffmpeg_cmd.args(&[
            "-map", "0:v:0",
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
    let stem = output_mp4.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let frame_pat = output_mp4.with_file_name(format!("{}_frame_%02d.png", stem));
    if let Some(mp4_str) = output_mp4.to_str() {
        if let Some(frame_str) = frame_pat.to_str() {
            let _ = std::process::Command::new(ffmpeg_bin)
                .args(&[
                    "-y",
                    "-i", mp4_str,
                    "-vf", "fps=3",
                    frame_str,
                ])
                .output();
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_phase_prompt_progression() {
        let prompt = "Cartoon 90s anime style, Donald Trump in colourful anime aesthetic standing boldly on a Pokémon battle stadium pitch, winding up and throwing a Pokéball forward with determination shouting 'I choose you! Go!', the Pokéball bursts open in mid-air with a dramatic flash of electric lightning and energy sparks, an energetic anime Pikachu leaps out and lands dynamically on the stadium grass yelling 'Pikachu!', roaring stadium floodlights and cheering anime crowd, expressive anime cel animation, fluid motion";
        let p0 = build_phase_prompt(prompt, 0, 4);
        let p1 = build_phase_prompt(prompt, 1, 4);
        let p2 = build_phase_prompt(prompt, 2, 4);
        let p3 = build_phase_prompt(prompt, 3, 4);

        // Phase 0 focuses on Donald Trump's close-up wind-up/throw, not Pikachu already leaping out
        assert!(p0.contains("Donald Trump"));
        assert!(p0.contains("winding up and throwing"));
        assert!(!p0.contains("Pikachu leaps out"));
        // Phase 1 focuses cleanly on the Pokéball bursting open in mid-air (without forcing a tiny background human)
        assert!(p1.contains("bursts open in mid-air"));
        assert!(!p1.contains("Donald Trump"));
        // Phase 2/3 focus cleanly on Pikachu leaping out and landing on the stadium grass
        assert!(p2.contains("Pikachu leaps out") && p3.contains("Pikachu leaps out"));
        assert!(!p2.contains("Donald Trump"));
        // All phases retain global style prefix and suffix
        for p in [&p0, &p1, &p2, &p3] {
            assert!(p.starts_with("Cartoon 90s anime style,"));
            assert!(p.ends_with("expressive anime cel animation, fluid motion"));
        }

        // Verify 6-window decomposition produces distinct progressive sub-beats within each 2-window act
        let beats_6: Vec<String> = (0..6).map(|i| build_phase_prompt(prompt, i, 6)).collect();
        assert_ne!(beats_6[0], beats_6[1]);
        assert_ne!(beats_6[2], beats_6[3]);
        assert_ne!(beats_6[4], beats_6[5]);
    }

    #[test]
    #[ignore = "requires CUDA and the local MiniMax H3 video VAE checkpoint"]
    fn test_real_vae_encode_reference_image_shape() {
        let vae_path = Path::new(r"c:\repos\rti\models\minimax-h3\minimax_h3_video_vae_int8_convrot.safetensors");
        if !vae_path.exists() {
            return;
        }
        let width = 704usize;
        let height = 480usize;
        let ref_img = Path::new(r"c:\repos\rti\sample_output\trump_cartoon_pokemon_ref.png");
        let rgb = if ref_img.exists() {
            extract_frame_rgb(ref_img, width, height).unwrap()
        } else {
            let mut rgb = vec![0u8; width * height * 3];
            for y in 0..height {
                for x in 0..width {
                    let idx = (y * width + x) * 3;
                    rgb[idx] = (x * 255 / width) as u8;
                    rgb[idx + 1] = (y * 255 / height) as u8;
                    rgb[idx + 2] = 128;
                }
            }
            rgb
        };
        let dev = Device::new_cuda(0).unwrap();
        let z_ref = MiniMaxH3VideoVAE::encode_rgb_image(vae_path, &rgb, width, height, &dev).unwrap();
        assert_eq!(z_ref.dims(), &[1, 24, 1, height / 16, width / 16]);
        let rms = z_ref.sqr().unwrap().mean_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap();
        assert!(rms.is_finite() && rms > 0.05 && rms < 5.0, "unexpected latent rms {}", rms);
    }

    #[test]
    #[ignore = "benchmark: requires CUDA and the local MiniMax H3 DiT checkpoint"]
    fn bench_dit_step_window_lengths() {
        let dit_path = Path::new(r"c:\repos\rti\models\minimax-h3\minimax_h3_fl2va_pruned_int8_convrot.safetensors");
        if !dit_path.exists() {
            return;
        }
        let dev = Device::new_cuda(0).unwrap();
        let t_load = Instant::now();
        let dit = MiniMaxDiT::load(dit_path, &dev, DType::BF16).unwrap();
        println!("[bench] DiT load {:.2?}", t_load.elapsed());
        let text = Tensor::randn(0.0f32, 1.0, (1, 128, 5376), &dev).unwrap().to_dtype(DType::BF16).unwrap();

        // Numerical equivalence: INT8-resident per-use dequant vs. reference FP32 dequant matmul
        {
            let sf = crate::inference::safetensors_loader::SafeTensorsFile::open(dit_path).unwrap();
            let w_ref = sf.load_tensor("blocks.0.attn.out_proj.weight", &dev, DType::F32).unwrap();
            let s_ref = sf.load_tensor("blocks.0.attn.out_proj.weight_scale", &dev, DType::F32).unwrap();
            let w_deq = w_ref.broadcast_mul(&s_ref).unwrap(); // [5376, 7168]
            let x = Tensor::randn(0.0f32, 1.0, (64, 7168), &dev).unwrap();
            let y_ref = x.matmul(&w_deq.t().unwrap()).unwrap();
            let y_new = dit.blocks[0].out.forward(&x.to_dtype(DType::BF16).unwrap()).unwrap().to_dtype(DType::F32).unwrap();
            let rel = ((&y_new - &y_ref).unwrap().sqr().unwrap().mean_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap())
                / y_ref.sqr().unwrap().mean_all().unwrap().sqrt().unwrap().to_scalar::<f32>().unwrap();
            println!("[bench] Int8Linear relative RMS error vs FP32 reference: {:.5}", rel);
            assert!(rel < 0.01, "Int8Linear mismatch: relative error {}", rel);
        }
        let windows: Vec<usize> = std::env::var("RTI_BENCH_WINDOWS")
            .ok()
            .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![5, 9, 13]);
        for lat_t in windows {
            let frames = 4 * (lat_t - 1) + 1;
            let audio_t = ((frames as f64) * 5.0 / 3.0).round() as usize;
            let v = Tensor::randn(0.0f32, 1.0, (1, 24, lat_t, 30, 44), &dev).unwrap().to_dtype(DType::BF16).unwrap();
            let a = Tensor::randn(0.0f32, 1.0, (1, 32, 2, audio_t), &dev).unwrap().to_dtype(DType::BF16).unwrap();
            for run in 0..2 {
                let t0 = Instant::now();
                let (vv, _) = dit.forward_step_with_audio_sigma(&v, &a, 0.5, Some(0.01), &text, 0.0, &dev).unwrap();
                let _ = vv.sum_all().unwrap().to_dtype(DType::F32).unwrap().to_scalar::<f32>().unwrap();
                println!("[bench] lat_t={} frames={} audio_t={} run={} step={:.2?}", lat_t, frames, audio_t, run, t0.elapsed());
            }
        }
    }
}