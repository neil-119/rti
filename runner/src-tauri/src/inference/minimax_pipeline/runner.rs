use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use sha2::{Digest, Sha256};

use crate::inference::minimax_audio_vae::{BigVGANAudioDecoder, BigVGANAudioEncoder};
use crate::inference::minimax_dit::{detect_hardware_opt_profile, time_shift_sigma, LoraSpec, MiniMaxDiT, MiniMaxKeyframeCond, MiniMaxPackedConditioning, MiniMaxRefCond};
use crate::inference::minimax_dwd::MiniMaxH3DWD;
use crate::inference::minimax_qwen::encode_minimax_qwen3vl_with_refs_progress;
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::ProgressUpdate;

use super::media::{decode_audio_32k_stereo, encode_mp4_from_rgb_and_audio, extract_frame_rgb, probe_media_dimensions};
use super::types::*;

#[derive(Clone, PartialEq, Eq)]
struct LoraCacheKey {
    path: PathBuf,
    strength_bits: u64,
    start_step: Option<usize>,
    end_step: Option<usize>,
}

struct CachedDiT {
    dit_path: PathBuf,
    overlay_path: Option<PathBuf>,
    loras_key: Vec<LoraCacheKey>,
    dtype: DType,
    cuda_device_id: usize,
    device: Device,
    model: MiniMaxDiT,
}

struct CachedDwd {
    adapter_path: PathBuf,
    dtype: DType,
    cuda_device_id: usize,
    device: Device,
    model: MiniMaxH3DWD,
}

struct CachedAudioDecoder {
    audio_vae_path: PathBuf,
    cuda_device_id: usize,
    device: Device,
    model: BigVGANAudioDecoder,
}

#[derive(Default)]
struct ResidentMiniMaxCache {
    dit: Option<CachedDiT>,
    dwd: Option<CachedDwd>,
    audio_dec: Option<CachedAudioDecoder>,
}

fn resident_cache() -> &'static Mutex<ResidentMiniMaxCache> {
    static CACHE: OnceLock<Mutex<ResidentMiniMaxCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ResidentMiniMaxCache::default()))
}

/// Immediately releases any resident MiniMax-H3 / pi-H3 DiT, DWD, and Audio VAE models from GPU memory.
pub fn clear_resident_minimax_cache() {
    if let Ok(mut guard) = resident_cache().lock() {
        let had_any = guard.dit.is_some() || guard.dwd.is_some() || guard.audio_dec.is_some();
        guard.dit = None;
        guard.dwd = None;
        guard.audio_dec = None;
        if had_any {
            println!("[RTI Pure Rust MiniMax-H3] Cleared resident GPU model cache.");
        }
    }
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

    let window_prompts_vec: Vec<String> = opts
        .window_prompts
        .map(|s| {
            s.iter()
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let use_multidiffusion = duration_secs > 15.1 || window_prompts_vec.len() > 1;
    let (frame_count, lat_t, audio_t, md_windows) = if use_multidiffusion {
        let overlap_sec = opts.window_overlap_sec.unwrap_or(2.33);
        compute_multidiffusion_windows(duration_secs, overlap_sec, window_prompts_vec.len().max(1))
    } else {
        let (fc, lt, at) = temporal_shape(duration_secs);
        (
            fc,
            lt,
            at,
            vec![MdWindow {
                index: 0,
                v_start: 0,
                v_len: lt,
                a_start: 0,
                a_len: at,
                left_overlap_v: 0,
                right_overlap_v: 0,
                left_overlap_a: 0,
                right_overlap_a: 0,
                prompt_index: 0,
            }],
        )
    };
    let is_multi_window = md_windows.len() > 1;
    let effective_duration = (frame_count as f64) / MINIMAX_FPS;

    let dwd_adapter_path = opts.dwd_adapter_path;
    let lora_adapter_path = opts.lora_adapter_path;
    let effective_loras: Vec<LoraSpec> = if let Some(list) = opts.loras.filter(|s| !s.is_empty()) {
        list.to_vec()
    } else if let Some(ap) = lora_adapter_path {
        vec![LoraSpec::full(ap.to_path_buf(), 1.0)]
    } else {
        Vec::new()
    };
    if dwd_adapter_path.is_some() && !effective_loras.is_empty() {
        return Err(candle_core::Error::Msg(
            "Cannot specify both dwd_adapter_path (pi-H3 DWD) and LoRA adapters simultaneously.".into(),
        ));
    }
    let use_dwd = dwd_adapter_path.is_some();
    let has_turbo_lora = effective_loras.iter().any(|l| {
        let name = l.path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        name.contains("turbo")
    });
    let use_lora_turbo = has_turbo_lora;
    let primary_turbo_path = effective_loras
        .iter()
        .find(|l| {
            l.path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_ascii_lowercase().contains("turbo"))
                .unwrap_or(false)
        })
        .map(|l| l.path.as_path());
    let active_adapter_path = dwd_adapter_path.or(primary_turbo_path);
    let active_sampler = match opts.sampler.unwrap_or(MiniMaxSampler::Auto) {
        MiniMaxSampler::Auto => {
            if use_dwd || use_lora_turbo {
                MiniMaxSampler::Euler
            } else {
                MiniMaxSampler::ResMultistep
            }
        }
        explicit => explicit,
    };

    let (default_shift_v, default_shift_a) = if use_lora_turbo {
        lightx2v_turbo_shifts(primary_turbo_path)
    } else {
        (12.0f64, 3.0f64)
    };
    let shift_v = opts.video_shift.unwrap_or(default_shift_v).clamp(1.0, 20.0);
    let shift_a = opts.audio_shift.unwrap_or(default_shift_a).clamp(1.0, 10.0);
    let mut sigmas_v = match custom_sigmas {
        Some(ref s) if s.len() >= 2 => s.clone(),
        _ if use_dwd => {
            let dwd_steps = steps.clamp(1, 4);
            let (max_raw_t, final_step_size_scale) = piflow_dwd_schedule_params(dwd_steps, dwd_adapter_path);
            piflow_sigmas(dwd_steps, 0.0, max_raw_t, final_step_size_scale, shift_v)
        }
        _ if use_lora_turbo => lightx2v_turbo_sigmas(steps.clamp(1, 16), shift_v),
        _ => simple_flow_sigmas(steps.clamp(4, 50), shift_v),
    };
    if opts.init_video_path.is_some() {
        let denoise = opts.denoise_strength.unwrap_or(0.45).clamp(0.05, 1.0);
        if denoise < 0.999 {
            // Treat `denoise` directly as the starting noise fraction `sigma_0` in
            // `x_0 = (1 - sigma_0) * z_clean + sigma_0 * noise`, then invert the flow shift
            // to step smoothly along the exact `shift_v` curvature from `sigma_0` down to `0.0`.
            let n_v2v = steps.clamp(2, 24);
            let q0 = denoise / (shift_v - (shift_v - 1.0) * denoise);
            let mut v2v_sigmas = Vec::with_capacity(n_v2v + 1);
            for i in 0..n_v2v {
                let q = q0 * ((n_v2v - i) as f64 / n_v2v as f64);
                let s = (shift_v * q) / (1.0 + (shift_v - 1.0) * q);
                v2v_sigmas.push(s);
            }
            v2v_sigmas.push(0.0);
            println!(
                "[RTI Pure Rust MiniMax-H3] V2V partial-noise schedule: denoise={:.2}, shift_v={:.1}, steps={}, sigma_0={:.4} -> 0.0",
                denoise, shift_v, n_v2v, v2v_sigmas[0]
            );
            sigmas_v = v2v_sigmas;
        }
    }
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
    crate::inference::vram_manager().prepare_for("minimax");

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

    let last_frame_rgb = if let Some(lp) = opts.last_frame_path {
        if lp.is_file() {
            let rgb = extract_frame_rgb(lp, width, height)?;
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

    let mut ref_audio_pcms_32k: Vec<(Vec<f32>, PathBuf)> = Vec::new();
    if let Some(paths) = opts.reference_audio_paths {
        for ap in paths.iter().take(MAX_REF_AUDIOS) {
            if ap.is_file() {
                ref_audio_pcms_32k.push((decode_audio_32k_stereo(ap, MAX_REF_AUDIO_SECS)?, ap.to_path_buf()));
            }
        }
    }
    if ref_audio_pcms_32k.is_empty() {
        if let Some(ap) = opts.reference_audio_path {
            if ap.is_file() {
                ref_audio_pcms_32k.push((decode_audio_32k_stereo(ap, MAX_REF_AUDIO_SECS)?, ap.to_path_buf()));
            }
        }
    }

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

    let ref_audio_count = ref_audio_pcms_32k.len();
    let has_ref_audio = ref_audio_count > 0;
    let use_ref2va = !ref_image_rgbs.is_empty() || has_ref_audio;
    if use_dwd && use_ref2va {
        return Err(candle_core::Error::Msg(
            "pi-H3 DWD adapter targets the MiniMax-H3 FL2VA/T2VA base checkpoint and does not support Ref2VA reference images or reference audio. Use minimax-h3-ref2va-int8.safetensors for Ref2VA.".into(),
        ));
    }
    let lora_adapter_lower = primary_turbo_path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let lora_is_ref2v = use_lora_turbo && lora_adapter_lower.contains("ref2v");
    let dit_path = if use_dwd {
        select_dit_checkpoint(models_dir, false, false)
    } else if use_lora_turbo {
        select_dit_checkpoint(models_dir, use_ref2va || lora_is_ref2v, false)
    } else {
        select_dit_checkpoint(models_dir, use_ref2va, custom_sigmas.is_some())
    };
    let text_path = models_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = models_dir.join("tokenizer");
    let video_vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");

    let mode_label = if use_dwd {
        let adapter_lower = dwd_adapter_path
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let is_v1_5 = adapter_lower.contains("1_5") || adapter_lower.contains("1.5");
        let is_4step = adapter_lower.contains("4step") || total_steps >= 3;
        match (is_v1_5, is_4step, first_frame_rgb.is_some() || last_frame_rgb.is_some()) {
            (true, true, true) => "pi-H3 1.5 4-Step DWD (FL2VA)",
            (true, true, false) => "pi-H3 1.5 4-Step DWD (T2VA)",
            (true, false, true) => "pi-H3 1.5 2-Step DWD (FL2VA)",
            (true, false, false) => "pi-H3 1.5 2-Step DWD (T2VA)",
            (false, true, true) => "pi-H3 4-Step DWD (FL2VA)",
            (false, true, false) => "pi-H3 4-Step DWD (T2VA)",
            (false, false, true) => "pi-H3 2-Step DWD (FL2VA)",
            (false, false, false) => "pi-H3 2-Step DWD (T2VA)",
        }
    } else if use_lora_turbo {
        let is_768p = lora_adapter_lower.contains("768p");
        let is_8step = lora_adapter_lower.contains("8step") || total_steps >= 6;
        match (lora_is_ref2v, is_8step, is_768p) {
            (true, true, true) => "LightX2V Ref2VA Turbo 8-Step (768p)",
            (true, true, false) => "LightX2V Ref2VA Turbo 8-Step (544p)",
            (true, false, true) => "LightX2V Ref2VA Turbo 4-Step (768p)",
            (true, false, false) => "LightX2V Ref2VA Turbo 4-Step (544p)",
            (false, true, true) => "LightX2V FL2VA Turbo 8-Step (768p)",
            (false, true, false) => "LightX2V FL2VA Turbo 8-Step (544p)",
            (false, false, true) => "LightX2V FL2VA Turbo 4-Step (768p)",
            (false, false, false) => "LightX2V FL2VA Turbo 4-Step (544p)",
        }
    } else if use_ref2va {
        "Ref2VA"
    } else if first_frame_rgb.is_some() || last_frame_rgb.is_some() {
        "FL2VA"
    } else {
        "T2VA"
    };

    println!("==================================================================");
    if let Some(ap) = active_adapter_path {
        println!(
            "[RTI Pure Rust MiniMax-H3] Mode: {} | Base: {:?} + Adapter: {:?} (shift_v={:.1}, shift_a={:.1})",
            mode_label,
            dit_path.file_name().unwrap_or_default(),
            ap.file_name().unwrap_or_default(),
            shift_v,
            shift_a
        );
    } else {
        println!(
            "[RTI Pure Rust MiniMax-H3] Mode: {} | Checkpoint: {:?}",
            mode_label,
            dit_path.file_name().unwrap_or_default()
        );
    }
    println!(
        "  Duration: {:.2}s ({} frames @ 24fps, video lat_t={}, audio lat_t={}, {}x{}), Steps: {}, Seed: {:?}",
        effective_duration, frame_count, lat_t, audio_t, width, height, total_steps, opts.seed
    );
    println!(
        "  Conditioning: first_frame={}, last_frame={}, latent_tail={}, sink={}, mid_anchors={}, hierakv_k={:?}, ctx_noise={:?}, md_windows={}",
        first_frame_rgb.is_some(),
        last_frame_rgb.is_some(),
        opts.latent_tail_path.is_some(),
        opts.sink_frame_path.is_some(),
        opts.mid_anchor_paths.map(|m| m.len()).unwrap_or(0),
        opts.hierakv_shallow_blocks,
        opts.context_noise_sigma,
        md_windows.len(),
    );
    println!("==================================================================");

    let dtype = DType::BF16;

    // -----------------------------------------------------------------------
    // Stage 1: Qwen3-VL 32B Prompt + Vision Encoding (alone in VRAM)
    // -----------------------------------------------------------------------
    // Build per-window prompt list (single-window = 1 entry; multi-window = distinct event prompts)
    let strip_alignment_prefix = |p: &str| -> String {
        if let Some(pos) = p.find("integrated_multimodal_description:") {
            p[pos..].trim().to_string()
        } else {
            p.trim().to_string()
        }
    };
    let mut prompt_specs: Vec<(String, bool)> = Vec::new();
    let mut win_to_spec_idx: Vec<usize> = Vec::with_capacity(md_windows.len());
    if !is_multi_window {
        prompt_specs.push((prompt.to_string(), !qwen_images.is_empty()));
        win_to_spec_idx.push(0);
    } else {
        for win in &md_windows {
            let raw_p = if !window_prompts_vec.is_empty() {
                window_prompts_vec
                    .get(win.prompt_index)
                    .map(|s| s.as_str())
                    .unwrap_or(prompt)
            } else {
                prompt
            };
            let attach_imgs = win.index == 0 && !qwen_images.is_empty();
            let clean_p = if attach_imgs {
                raw_p.to_string()
            } else {
                strip_alignment_prefix(raw_p)
            };
            if let Some(existing) = prompt_specs
                .iter()
                .position(|(ep, ei)| *ep == clean_p && *ei == attach_imgs)
            {
                win_to_spec_idx.push(existing);
            } else {
                let idx = prompt_specs.len();
                prompt_specs.push((clean_p, attach_imgs));
                win_to_spec_idx.push(idx);
            }
        }
    }

    let qwen_specs_cpu: Vec<(Tensor, Vec<usize>)> = {
        let dev1 = Device::new_cuda(cuda_device_id)?;
        let total_specs = prompt_specs.len().max(1);
        let mut encoded_specs = Vec::with_capacity(total_specs);
        for (spec_idx, (spec_prompt, attach_imgs)) in prompt_specs.iter().enumerate() {
            let qwen_layer_cb = |layer: usize, total_layers: usize| {
                if let Some(cb) = on_progress {
                    let frac = (spec_idx as f64 + (layer as f64 / total_layers.max(1) as f64))
                        / (total_specs as f64);
                    let pct = 2u8 + (frac * 8.0).round() as u8;
                    cb(ProgressUpdate {
                        progress: pct.min(10),
                        step: Some(0),
                        total_steps: Some(total_steps as u32),
                        chunk: Some((spec_idx + 1) as u32),
                        total_chunks: Some(total_specs as u32),
                        stage: Some(format!(
                            "Encoding Prompt {}/{} (Qwen3-VL Layer {}/{})",
                            spec_idx + 1,
                            total_specs,
                            layer,
                            total_layers
                        )),
                    });
                }
            };
            let imgs_slice: &[(Vec<u8>, usize, usize)] = if *attach_imgs { &qwen_images } else { &[] };
            let spec_ref_audio_count = if has_ref_audio && spec_idx == 0 {
                ref_audio_count
            } else {
                0
            };
            let (embed, tags) = encode_minimax_qwen3vl_with_refs_progress(
                spec_prompt,
                imgs_slice,
                spec_ref_audio_count,
                &text_path,
                &tok_path,
                &dev1,
                dtype,
                on_progress.map(|_| &qwen_layer_cb as &dyn Fn(usize, usize)),
            )?;
            println!(
                "[RTI Pure Rust MiniMax-H3] Stage 1 [{}/{}]: Qwen3-VL embeds {:?} ({} vision/text tags)",
                spec_idx + 1,
                total_specs,
                embed.dims(),
                tags.len()
            );
            encoded_specs.push((embed.to_device(&Device::Cpu)?, tags));
        }
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 10,
                step: Some(0),
                total_steps: Some(total_steps as u32),
                chunk: Some(1),
                total_chunks: Some(md_windows.len() as u32),
                stage: Some("Prompt Encoded".into()),
            });
        }
        encoded_specs
    };

    // -----------------------------------------------------------------------
    // Stage 1.5: Encode Visual & Audio Condition Latents before loading 21GB DiT
    // -----------------------------------------------------------------------
    let mut keyframes_cpu: Vec<MiniMaxKeyframeCond> = Vec::new();
    let mut refs_cpu: Vec<MiniMaxRefCond> = Vec::new();
    let mut loaded_latent_tail_used = false;

    // Feature #2: Zero-roundtrip `.safetensors` latent tail continuation (bypasses Video VAE re-encode!)
    if let Some(lt_path) = opts.latent_tail_path {
        if lt_path.is_file() {
            let desired_frames = opts.latent_tail_frames.unwrap_or(5);
            let loaded = load_latent_tail_safetensors(lt_path, desired_frames, lat_h, lat_w, &Device::Cpu)?;
            println!(
                "[RTI Pure Rust MiniMax-H3] Feature #2 Latent Tail HIT: loaded {:?} -> video {:?} ({} frames, modulo-5 aligned), audio={:?}",
                lt_path.file_name().unwrap_or_default(),
                loaded.video_tail.dims(),
                loaded.tail_frames,
                loaded.audio_tail.as_ref().map(|a| a.dims().to_vec()),
            );
            keyframes_cpu.push(MiniMaxKeyframeCond {
                resolved_frame_index: 0,
                video_latent: Some(loaded.video_tail),
                audio_latent: loaded.audio_tail,
            });
            loaded_latent_tail_used = true;
        }
    }

    if (!loaded_latent_tail_used && first_frame_rgb.is_some())
        || last_frame_rgb.is_some()
        || !ref_image_rgbs.is_empty()
    {
        let dev_vae_enc = Device::new_cuda(cuda_device_id)?;
        if !loaded_latent_tail_used {
            if let Some((ref rgb, w, h)) = first_frame_rgb {
                let z_first = MiniMaxH3VideoVAE::encode_rgb_image(&video_vae_path, rgb, w, h, &dev_vae_enc)?
                    .to_device(&Device::Cpu)?;
                keyframes_cpu.push(MiniMaxKeyframeCond {
                    resolved_frame_index: 0,
                    video_latent: Some(z_first),
                    audio_latent: None,
                });
            }
        }
        if let Some((ref rgb, w, h)) = last_frame_rgb {
            let z_last = MiniMaxH3VideoVAE::encode_rgb_image(&video_vae_path, rgb, w, h, &dev_vae_enc)?
                .to_device(&Device::Cpu)?;
            keyframes_cpu.push(MiniMaxKeyframeCond {
                resolved_frame_index: frame_count.saturating_sub(1),
                video_latent: Some(z_last),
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

    // Feature #3: MovieRoll Sink + Event-Mid Anchors (HieraKV shallow-only mid history)
    let sink_latent_cpu: Option<Tensor> = if let Some(sink_p) = opts.sink_frame_path {
        if sink_p.is_file() {
            let z_sink = load_anchor_latent_cpu(
                sink_p,
                width,
                height,
                lat_h,
                lat_w,
                &video_vae_path,
                cuda_device_id,
            )?;
            println!(
                "[RTI Pure Rust MiniMax-H3] Feature #3 Sink Anchor loaded from {:?} -> {:?}",
                sink_p.file_name().unwrap_or_default(),
                z_sink.dims()
            );
            Some(z_sink)
        } else {
            None
        }
    } else {
        None
    };

    let mut mid_anchors_cpu: Vec<Tensor> = Vec::new();
    if let Some(mid_paths) = opts.mid_anchor_paths {
        for mp in mid_paths.iter().take(3) {
            if mp.is_file() {
                let z_mid = load_anchor_latent_cpu(
                    mp,
                    width,
                    height,
                    lat_h,
                    lat_w,
                    &video_vae_path,
                    cuda_device_id,
                )?;
                println!(
                    "[RTI Pure Rust MiniMax-H3] Feature #3 HieraKV Mid-Anchor loaded from {:?} -> {:?}",
                    mp.file_name().unwrap_or_default(),
                    z_mid.dims()
                );
                mid_anchors_cpu.push(z_mid);
            }
        }
    }
    let effective_hierakv_k = if !mid_anchors_cpu.is_empty() {
        Some(opts.hierakv_shallow_blocks.unwrap_or(6).clamp(1, 49))
    } else {
        opts.hierakv_shallow_blocks
    };

    if !ref_audio_pcms_32k.is_empty() || tail_audio_pcm_32k.is_some() {
        if audio_vae_path.exists() {
            let dev_aenc = Device::new_cuda(cuda_device_id)?;
            let audio_enc = BigVGANAudioEncoder::load(&audio_vae_path, &dev_aenc)?;
            for (idx, (pcm, p)) in ref_audio_pcms_32k.iter().enumerate() {
                let z_aud = audio_enc.encode(pcm, 2, &dev_aenc)?.to_device(&Device::Cpu)?;
                println!(
                    "[RTI Pure Rust MiniMax-H3] Encoded <Audio {}> ({:.2}s, {:?}) -> latent {:?}",
                    idx + 1,
                    pcm.len() as f64 / 64000.0,
                    p.file_name().unwrap_or_default(),
                    z_aud.dims()
                );
                refs_cpu.push(MiniMaxRefCond::Audio { audio_latent: z_aud });
            }
            if let Some(ref tail_pcm) = tail_audio_pcm_32k {
                // Only override audio_tail if latent_tail did not already provide a clean latent audio tail
                let already_has_tail_audio = keyframes_cpu
                    .iter()
                    .any(|kf| kf.resolved_frame_index == 0 && kf.audio_latent.is_some());
                if !already_has_tail_audio {
                    let z_tail = audio_enc.encode(tail_pcm, 2, &dev_aenc)?.to_device(&Device::Cpu)?;
                    if let Some(kf0) = keyframes_cpu.iter_mut().find(|kf| kf.resolved_frame_index == 0) {
                        kf0.audio_latent = Some(z_tail);
                    } else {
                        keyframes_cpu.push(MiniMaxKeyframeCond {
                            resolved_frame_index: 0,
                            video_latent: None,
                            audio_latent: Some(z_tail),
                        });
                    }
                }
            }
        } else {
            eprintln!(
                "[RTI Pure Rust MiniMax-H3] Warning: Audio VAE not found at {:?}; skipping audio reference encoding.",
                audio_vae_path
            );
        }
    }

    // Optional V2V init video encoding via 3D Causal Video VAE (e.g. H3 Face Fix / V2V Detailer)
    let init_video_latent_cpu: Option<Tensor> = if let Some(init_vid_path) = opts.init_video_path {
        let mut cmd = crate::inference::ffmpeg::ffmpeg_command();
        let out = cmd
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(init_vid_path)
            .args([
                "-vf",
                &format!("scale={width}:{height}:flags=lanczos,setsar=1"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()
            .map_err(|e| candle_core::Error::Msg(format!("V2V ffmpeg decode failed: {e}")))?;
        if !out.status.success() {
            return Err(candle_core::Error::Msg(format!(
                "V2V ffmpeg decode exited with {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        let frame_bytes = width * height * 3;
        let n_dec = out.stdout.len() / frame_bytes;
        if n_dec == 0 {
            return Err(candle_core::Error::Msg(format!(
                "V2V init video {:?} decoded 0 frames",
                init_vid_path
            )));
        }
        let mut frames_rgb = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            frames_rgb.push(out.stdout[i * frame_bytes..(i + 1) * frame_bytes].to_vec());
        }
        let vae_dev = Device::new_cuda(cuda_device_id).unwrap_or(Device::Cpu);
        let z = MiniMaxH3VideoVAE::encode_rgb_video(&video_vae_path, &frames_rgb, width, height, &vae_dev)?;
        Some(z.to_device(&Device::Cpu)?)
    } else {
        None
    };

    let lat_t = if let Some(ref z_init) = init_video_latent_cpu {
        z_init.dim(2)?
    } else {
        lat_t
    };

    if let Some(cb) = on_progress {
        cb(ProgressUpdate {
            progress: 14,
            step: Some(0),
            total_steps: Some(total_steps as u32),
            chunk: Some(1),
            total_chunks: Some(md_windows.len() as u32),
            stage: Some("Loading DiT".into()),
        });
    }

    // -----------------------------------------------------------------------
    // Stage 2: 50-Block MiniMax DiT Packed Denoising
    //   - Single-window: stock pi-H3 / res_multistep with Dual-Head + Context Noise + Sink/HieraKV
    //   - Multi-window (>15s or window_prompts): Step-synchronized raised-cosine MultiDiffusion!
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

    let (video_latents_cpu, audio_latents_cpu, dwd_features_cpu) = {
        let overlay_key = dwd_adapter_path.map(|p| p.to_path_buf());
        let loras_key: Vec<LoraCacheKey> = effective_loras
            .iter()
            .map(|l| LoraCacheKey {
                path: l.path.clone(),
                strength_bits: l.strength.to_bits(),
                start_step: l.start_step,
                end_step: l.end_step,
            })
            .collect();
        let cached_hit = if let Ok(mut guard) = resident_cache().lock() {
            let matches = guard.dit.as_ref().map(|c| {
                c.dit_path == dit_path
                    && c.overlay_path == overlay_key
                    && c.loras_key == loras_key
                    && c.dtype == dtype
                    && c.cuda_device_id == cuda_device_id
            }).unwrap_or(false);
            if matches {
                guard.dit.take()
            } else {
                // Evict mismatched DiT before loading a different checkpoint/adapter/LoRA stack
                guard.dit = None;
                None
            }
        } else {
            None
        };

        let (dev2, dit) = match cached_hit {
            Some(c) if c.model.opt_profile.keep_models_resident => {
                println!(
                    "[RTI Pure Rust DiT] Resident cache HIT — reusing hot DiT weights in 0.00s (fused_unrot_bf16={}, flash_attn={})!",
                    c.model.opt_profile.fuse_bf16_unrotated_weights,
                    c.model.opt_profile.use_flash_attn
                );
                (c.device, c.model)
            }
            _ => {
                let d = Device::new_cuda(cuda_device_id)?;
                let m = MiniMaxDiT::load_with_adapters(
                    &dit_path,
                    dwd_adapter_path,
                    &effective_loras,
                    &d,
                    dtype,
                )?;
                (d, m)
            }
        };
        let keep_resident = detect_hardware_opt_profile(&dev2).keep_models_resident;
        if !keep_resident {
            clear_resident_minimax_cache();
        }

        let mut refined_specs: Vec<(Tensor, Vec<usize>)> = Vec::with_capacity(qwen_specs_cpu.len());
        for (q_cpu, tags) in qwen_specs_cpu {
            let q_cuda = q_cpu.to_device(&dev2)?;
            let refined = dit.refine_text(&q_cuda)?;
            drop(q_cuda);
            refined_specs.push((refined, tags));
        }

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
        let sink_dev = sink_latent_cpu
            .as_ref()
            .map(|t| t.to_device(&dev2))
            .transpose()?;
        let mut mid_anchors_dev = Vec::with_capacity(mid_anchors_cpu.len());
        for m in &mid_anchors_cpu {
            mid_anchors_dev.push(m.to_device(&dev2)?);
        }

        let mut video_x = seeded_randn(Some(seed_base), 1, &[1, 24, lat_t, lat_h, lat_w], &dev2)?;
        let mut audio_x = seeded_randn(Some(seed_base), 2, &[1, 32, 2, audio_t], &dev2)?;
        if let Some(ref z_init_cpu) = init_video_latent_cpu {
            let s0 = sigmas_v[0];
            let z_dev = z_init_cpu.to_device(&dev2)?.to_dtype(DType::F32)?;
            video_x = ((z_dev * (1.0 - s0))? + (video_x * s0)?)?;
            println!(
                "[RTI Pure Rust MiniMax-H3] Initialized V2V latent {:?} at sigma_0={:.4} (clean weight={:.4})",
                video_x.dims(), s0, 1.0 - s0
            );
        } else if use_dwd {
            // Match ComfyUI `CONST.noise_scaling(sigma_0, noise, zeros)` when `sigma_0 < 1.0`
            video_x = (video_x * sigmas_v[0])?;
            audio_x = (audio_x * sigmas_a[0])?;
        }

        let mut old_den_v: Option<Tensor> = None;
        let mut old_den_a: Option<Tensor> = None;
        let mut captured_dwd: Option<(Tensor, Tensor)> = None;

        if !is_multi_window {
            let (ref refined_text, ref text_token_tags) = refined_specs[0];
            let packed_cond = MiniMaxPackedConditioning {
                text_token_tags: Some(text_token_tags.clone()),
                keyframes: keyframes_dev,
                refs: refs_dev,
                sink_latent: sink_dev,
                mid_anchors: mid_anchors_dev,
                context_noise_sigma: opts.context_noise_sigma,
                context_noise_seed: Some(seed_base),
                hierakv_shallow_blocks: effective_hierakv_k,
            };

            for step_idx in 0..total_steps {
                let t_step = Instant::now();
                let sigma_v = sigmas_v[step_idx];
                let sigma_v_next = sigmas_v[step_idx + 1];
                let sigma_a = sigmas_a[step_idx];
                let sigma_a_next = sigmas_a[step_idx + 1];
                let sigma_v_prev = if step_idx > 0 { Some(sigmas_v[step_idx - 1]) } else { None };
                let sigma_a_prev = if step_idx > 0 { Some(sigmas_a[step_idx - 1]) } else { None };
                let is_last_step = step_idx + 1 == total_steps;

                let v_in = video_x.to_dtype(dtype)?;
                let a_in = audio_x.to_dtype(dtype)?;

                let block_cb = |done_blk: usize, total_blk: usize| {
                    if let Some(cb) = on_progress {
                        let overall_done = step_idx * total_blk + done_blk;
                        let overall_total = (total_steps * total_blk).max(1);
                        let pct = 15u8 + ((overall_done * 70) / overall_total) as u8;
                        cb(ProgressUpdate {
                            progress: pct.min(85),
                            step: Some(step_idx as u32),
                            total_steps: Some(total_steps as u32),
                            chunk: Some(1),
                            total_chunks: Some(1),
                            stage: Some(format!(
                                "Diffusion Sampling · Step {}/{} (Block {}/{})",
                                step_idx + 1,
                                total_steps,
                                done_blk,
                                total_blk
                            )),
                        });
                    }
                };
                let block_cb_opt = on_progress.map(|_| &block_cb as &dyn Fn(usize, usize));

                if use_dwd {
                    let step_out = dit.forward_step_packed_dwd_with_audio_sigma_step_progress(
                        &v_in,
                        &a_in,
                        sigma_v,
                        Some(sigma_a),
                        refined_text,
                        &packed_cond,
                        is_last_step,
                        step_idx,
                        &dev2,
                        block_cb_opt,
                    )?;
                    let a_pred_f32 = step_out.v_pred_audio.to_dtype(DType::F32)?;
                    audio_x = euler_flow_step(&audio_x, &a_pred_f32, sigma_a, sigma_a_next)?;

                    if let Some(v_pred) = step_out.v_pred_video {
                        let v_pred_f32 = v_pred.to_dtype(DType::F32)?;
                        video_x = euler_flow_step(&video_x, &v_pred_f32, sigma_v, sigma_v_next)?;
                    }
                    if is_last_step {
                        let feats = step_out.dwd_features.ok_or_else(|| {
                            candle_core::Error::Msg("DWD final step did not capture video hidden states".into())
                        })?;
                        captured_dwd = Some((
                            feats.video_hidden.to_device(&Device::Cpu)?,
                            feats.t_emb_video.to_device(&Device::Cpu)?,
                        ));
                    }
                } else {
                    let step_out = dit.forward_step_packed_dwd_with_audio_sigma_step_progress(
                        &v_in,
                        &a_in,
                        sigma_v,
                        Some(sigma_a),
                        refined_text,
                        &packed_cond,
                        false,
                        step_idx,
                        &dev2,
                        block_cb_opt,
                    )?;
                    let v_pred = step_out.v_pred_video.ok_or_else(|| {
                        candle_core::Error::Msg("Expected video velocity output".into())
                    })?;
                    let a_pred = step_out.v_pred_audio;

                    let v_pred_f32 = v_pred.to_dtype(DType::F32)?;
                    let a_pred_f32 = a_pred.to_dtype(DType::F32)?;

                    if matches!(active_sampler, MiniMaxSampler::Euler) {
                        video_x = euler_flow_step(&video_x, &v_pred_f32, sigma_v, sigma_v_next)?;
                        audio_x = euler_flow_step(&audio_x, &a_pred_f32, sigma_a, sigma_a_next)?;
                    } else {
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
                    }
                }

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
        } else {
            // Feature #4: Step-Synchronized Raised-Cosine MultiDiffusion across overlapping 5k+2 windows
            let n_wins = md_windows.len();
            let frame_rows = (lat_h / 2) * (lat_w / 2);
            let v_frame_elems = 24 * lat_h * lat_w;
            let a_frame_elems = 32 * 2;
            let dwd_frame_elems = frame_rows * 5376;

            println!(
                "[RTI MultiDiffusion] Running {} overlapping modulo-5 windows over {:.2}s (lat_t={}, audio_t={}) in {} steps",
                n_wins, effective_duration, lat_t, audio_t, total_steps
            );
            for w in &md_windows {
                println!(
                    "  Window {}: v=[{}..{}] (len={}, ovL={}, ovR={}) | a=[{}..{}] (len={}) | prompt_spec={}",
                    w.index + 1,
                    w.v_start,
                    w.v_start + w.v_len,
                    w.v_len,
                    w.left_overlap_v,
                    w.right_overlap_v,
                    w.a_start,
                    w.a_start + w.a_len,
                    w.a_len,
                    win_to_spec_idx[w.index]
                );
            }

            // Partition keyframes: frame-0 keyframes go to window 0; last-frame keyframes go to final window
            let kf_first: Vec<MiniMaxKeyframeCond> = keyframes_dev
                .iter()
                .filter(|kf| kf.resolved_frame_index == 0)
                .cloned()
                .collect();
            let kf_last: Vec<MiniMaxKeyframeCond> = keyframes_dev
                .iter()
                .filter(|kf| kf.resolved_frame_index > 0)
                .map(|kf| {
                    let last_win = &md_windows[n_wins - 1];
                    let last_win_frames = (last_win.v_len / 5) * 17 + 5;
                    MiniMaxKeyframeCond {
                        resolved_frame_index: last_win_frames.saturating_sub(1),
                        video_latent: kf.video_latent.clone(),
                        audio_latent: kf.audio_latent.clone(),
                    }
                })
                .collect();

            if sink_dev.is_none() && !kf_first.is_empty() && n_wins > 1 {
                println!(
                    "  [RTI MultiDiffusion] Auto-propagating Frame-0 keyframe as Sink anchor to windows 1..{} (prevents overlap lighting/architecture drift)",
                    n_wins - 1
                );
            }

            for step_idx in 0..total_steps {
                let t_step = Instant::now();
                let sigma_v = sigmas_v[step_idx];
                let sigma_v_next = sigmas_v[step_idx + 1];
                let sigma_a = sigmas_a[step_idx];
                let sigma_a_next = sigmas_a[step_idx + 1];
                let sigma_v_prev = if step_idx > 0 { Some(sigmas_v[step_idx - 1]) } else { None };
                let sigma_a_prev = if step_idx > 0 { Some(sigmas_a[step_idx - 1]) } else { None };
                let is_last_step = step_idx + 1 == total_steps;

                let mut v_vel_acc = vec![0.0f32; lat_t * v_frame_elems];
                let mut v_w_acc = vec![0.0f32; lat_t];
                let mut a_vel_acc = vec![0.0f32; audio_t * a_frame_elems];
                let mut a_w_acc = vec![0.0f32; audio_t];
                let mut dwd_acc: Option<Vec<f32>> = if is_last_step && use_dwd {
                    Some(vec![0.0f32; lat_t * dwd_frame_elems])
                } else {
                    None
                };
                let mut captured_t_emb: Option<Tensor> = None;

                for win in &md_windows {
                    let spec_idx = win_to_spec_idx[win.index];
                    let (ref refined_text, ref text_token_tags) = refined_specs[spec_idx];

                    let mut win_kfs: Vec<MiniMaxKeyframeCond> = Vec::new();
                    if win.index == 0 {
                        win_kfs.extend(kf_first.iter().cloned());
                    }
                    if win.index + 1 == n_wins {
                        win_kfs.extend(kf_last.iter().cloned());
                    }
                    let win_sink = resolve_multidiffusion_window_sink(
                        win.index,
                        sink_dev.as_ref(),
                        &kf_first,
                    );
                    let win_cond = MiniMaxPackedConditioning {
                        text_token_tags: Some(text_token_tags.clone()),
                        keyframes: win_kfs,
                        refs: if win.index == 0 || (use_lora_turbo && use_ref2va) {
                            refs_dev.clone()
                        } else {
                            Vec::new()
                        },
                        sink_latent: win_sink,
                        mid_anchors: mid_anchors_dev.clone(),
                        context_noise_sigma: opts.context_noise_sigma,
                        context_noise_seed: Some(seed_base ^ (win.index as u64).wrapping_mul(0x9E37_79B9)),
                        hierakv_shallow_blocks: effective_hierakv_k,
                    };

                    let v_win_in = video_x.narrow(2, win.v_start, win.v_len)?.contiguous()?.to_dtype(dtype)?;
                    let a_win_in = audio_x.narrow(3, win.a_start, win.a_len)?.contiguous()?.to_dtype(dtype)?;

                    let block_cb = |done_blk: usize, total_blk: usize| {
                        if let Some(cb) = on_progress {
                            let overall_done = (step_idx * n_wins + win.index) * total_blk + done_blk;
                            let overall_total = (total_steps * n_wins * total_blk).max(1);
                            let pct = 15u8 + ((overall_done * 70) / overall_total) as u8;
                            cb(ProgressUpdate {
                                progress: pct.min(85),
                                step: Some(step_idx as u32),
                                total_steps: Some(total_steps as u32),
                                chunk: Some((win.index + 1) as u32),
                                total_chunks: Some(n_wins as u32),
                                stage: Some(format!(
                                    "MultiDiffusion · Step {}/{} · Win {}/{} (Block {}/{})",
                                    step_idx + 1,
                                    total_steps,
                                    win.index + 1,
                                    n_wins,
                                    done_blk,
                                    total_blk
                                )),
                            });
                        }
                    };
                    let block_cb_opt = on_progress.map(|_| &block_cb as &dyn Fn(usize, usize));

                    let step_out = dit.forward_step_packed_dwd_with_audio_sigma_step_progress(
                        &v_win_in,
                        &a_win_in,
                        sigma_v,
                        Some(sigma_a),
                        refined_text,
                        &win_cond,
                        is_last_step && use_dwd,
                        step_idx,
                        &dev2,
                        block_cb_opt,
                    )?;

                    let w_v = raised_cosine_window_weights(win.v_len, win.left_overlap_v, win.right_overlap_v);
                    let w_a = raised_cosine_window_weights(win.a_len, win.left_overlap_a, win.right_overlap_a);

                    if let Some(v_pred) = step_out.v_pred_video {
                        // [1, 24, win.v_len, lat_h, lat_w] -> [win.v_len, 24, lat_h, lat_w]
                        let v_tchw = v_pred
                            .get(0)?
                            .permute((1, 0, 2, 3))?
                            .contiguous()?
                            .to_dtype(DType::F32)?
                            .to_device(&Device::Cpu)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        for dt in 0..win.v_len {
                            let wt = w_v[dt];
                            let dst_t = win.v_start + dt;
                            v_w_acc[dst_t] += wt;
                            let src_off = dt * v_frame_elems;
                            let dst_off = dst_t * v_frame_elems;
                            for j in 0..v_frame_elems {
                                v_vel_acc[dst_off + j] += v_tchw[src_off + j] * wt;
                            }
                        }
                    }

                    // [1, 32, 2, win.a_len] -> [win.a_len, 32, 2]
                    let a_tc2 = step_out
                        .v_pred_audio
                        .get(0)?
                        .permute((2, 0, 1))?
                        .contiguous()?
                        .to_dtype(DType::F32)?
                        .to_device(&Device::Cpu)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    for dt in 0..win.a_len {
                        let wt = w_a[dt];
                        let dst_t = win.a_start + dt;
                        a_w_acc[dst_t] += wt;
                        let src_off = dt * a_frame_elems;
                        let dst_off = dst_t * a_frame_elems;
                        for j in 0..a_frame_elems {
                            a_vel_acc[dst_off + j] += a_tc2[src_off + j] * wt;
                        }
                    }

                    if let (Some(ref mut acc), Some(feats)) = (&mut dwd_acc, step_out.dwd_features) {
                        if captured_t_emb.is_none() {
                            captured_t_emb = Some(feats.t_emb_video.to_device(&Device::Cpu)?);
                        }
                        let hid_vec = feats
                            .video_hidden
                            .to_dtype(DType::F32)?
                            .to_device(&Device::Cpu)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        for dt in 0..win.v_len {
                            let wt = w_v[dt];
                            let dst_t = win.v_start + dt;
                            let src_off = dt * dwd_frame_elems;
                            let dst_off = dst_t * dwd_frame_elems;
                            for j in 0..dwd_frame_elems {
                                acc[dst_off + j] += hid_vec[src_off + j] * wt;
                            }
                        }
                    }
                }

                // Normalize cosine-blended accumulators -> global [1, 24, lat_t, lat_h, lat_w] & [1, 32, 2, audio_t]
                for t in 0..lat_t {
                    let inv = 1.0f32 / v_w_acc[t].max(1e-6);
                    let off = t * v_frame_elems;
                    for j in 0..v_frame_elems {
                        v_vel_acc[off + j] *= inv;
                    }
                }
                for t in 0..audio_t {
                    let inv = 1.0f32 / a_w_acc[t].max(1e-6);
                    let off = t * a_frame_elems;
                    for j in 0..a_frame_elems {
                        a_vel_acc[off + j] *= inv;
                    }
                }

                let v_pred_global = Tensor::from_vec(v_vel_acc, (lat_t, 24, lat_h, lat_w), &dev2)?
                    .permute((1, 0, 2, 3))?
                    .unsqueeze(0)?
                    .contiguous()?;
                let a_pred_global = Tensor::from_vec(a_vel_acc, (audio_t, 32, 2), &dev2)?
                    .permute((1, 2, 0))?
                    .unsqueeze(0)?
                    .contiguous()?;

                if use_dwd {
                    video_x = euler_flow_step(&video_x, &v_pred_global, sigma_v, sigma_v_next)?;
                    audio_x = euler_flow_step(&audio_x, &a_pred_global, sigma_a, sigma_a_next)?;
                    if let (Some(mut acc), Some(t_emb)) = (dwd_acc, captured_t_emb) {
                        for t in 0..lat_t {
                            let inv = 1.0f32 / v_w_acc[t].max(1e-6);
                            let off = t * dwd_frame_elems;
                            for j in 0..dwd_frame_elems {
                                acc[off + j] *= inv;
                            }
                        }
                        let hid_cpu = Tensor::from_vec(acc, (lat_t * frame_rows, 5376), &Device::Cpu)?
                            .to_dtype(dtype)?;
                        captured_dwd = Some((hid_cpu, t_emb));
                    }
                } else if matches!(active_sampler, MiniMaxSampler::Euler) {
                    video_x = euler_flow_step(&video_x, &v_pred_global, sigma_v, sigma_v_next)?;
                    audio_x = euler_flow_step(&audio_x, &a_pred_global, sigma_a, sigma_a_next)?;
                } else {
                    let (next_v, den_v) = res_multistep_step(
                        &video_x,
                        &v_pred_global,
                        sigma_v_prev,
                        sigma_v,
                        sigma_v_next,
                        old_den_v.as_ref(),
                    )?;
                    let (next_a, den_a) = res_multistep_step(
                        &audio_x,
                        &a_pred_global,
                        sigma_a_prev,
                        sigma_a,
                        sigma_a_next,
                        old_den_a.as_ref(),
                    )?;
                    video_x = next_v;
                    audio_x = next_a;
                    old_den_v = Some(den_v);
                    old_den_a = Some(den_a);
                }

                println!(
                    "  [MultiDiffusion Step {:2}/{:2}] {} windows blended | sigma_v={:.4}->{:.4}, sigma_a={:.4}->{:.4} ({:.2?})",
                    step_idx + 1,
                    total_steps,
                    n_wins,
                    sigma_v,
                    sigma_v_next,
                    sigma_a,
                    sigma_a_next,
                    t_step.elapsed()
                );
            }
        }

        let v_cpu = Some(video_x.to_device(&Device::Cpu)?);
        let a_cpu = audio_x.to_device(&Device::Cpu)?;
        if keep_resident {
            if let Ok(mut guard) = resident_cache().lock() {
                guard.dit = Some(CachedDiT {
                    dit_path: dit_path.clone(),
                    overlay_path: overlay_key,
                    loras_key,
                    dtype,
                    cuda_device_id,
                    device: dev2,
                    model: dit,
                });
            }
        }
        (v_cpu, a_cpu, captured_dwd)
    };

    // Feature #2: Emit dual-head `.safetensors` latent tail checkpoint alongside MP4
    if let (Some(tail_path), Some(ref v_x0_cpu)) = (opts.emit_latent_tail_path, &video_latents_cpu) {
        save_latent_tail_safetensors(tail_path, v_x0_cpu, &audio_latents_cpu)?;
        let mean_v = v_x0_cpu.mean_all()?.to_scalar::<f32>().unwrap_or(0.0);
        let std_v = v_x0_cpu
            .sqr()
            .and_then(|s| s.mean_all())
            .and_then(|m| m.to_scalar::<f32>())
            .map(|msq| (msq - mean_v * mean_v).max(0.0).sqrt())
            .unwrap_or(0.0);
        println!(
            "[RTI Pure Rust MiniMax-H3] Feature #2 Dual-Head Latent Tail saved -> {:?} (video_x0 mean={:.4}, std={:.4})",
            tail_path.file_name().unwrap_or_default(),
            mean_v,
            std_v
        );
    }

    // -----------------------------------------------------------------------
    // Stage 3A: Direct DWD Pixel Head (pi-H3) OR 36-Layer 3D Video VAE Decoder
    // -----------------------------------------------------------------------
    let (rgb_u8_flat, decoded_frames) = if let (Some(adapter_path), Some((vid_h_cpu, t_emb_cpu))) =
        (dwd_adapter_path, dwd_features_cpu)
    {
        if let Some(cb) = on_progress {
            cb(ProgressUpdate {
                progress: 86,
                step: Some(total_steps as u32),
                total_steps: Some(total_steps as u32),
                chunk: Some(1),
                total_chunks: Some(1),
                stage: Some("Decoding DWD Pixel Head".into()),
            });
        }
        let cached_dwd = if let Ok(mut guard) = resident_cache().lock() {
            let matches = guard.dwd.as_ref().map(|c| {
                c.adapter_path == adapter_path
                    && c.dtype == dtype
                    && c.cuda_device_id == cuda_device_id
            }).unwrap_or(false);
            if matches {
                guard.dwd.take()
            } else {
                guard.dwd = None;
                None
            }
        } else {
            None
        };
        let (dev3, dwd) = match cached_dwd {
            Some(c) if detect_hardware_opt_profile(&c.device).keep_models_resident => {
                println!("[RTI Pure Rust DWD] Resident cache HIT — reusing hot 8-layer SolH3DWDHead in 0.00s!");
                (c.device, c.model)
            }
            _ => {
                let d = Device::new_cuda(cuda_device_id)?;
                let m = MiniMaxH3DWD::load(adapter_path, &d, dtype)?;
                (d, m)
            }
        };
        let keep_dwd_resident = detect_hardware_opt_profile(&dev3).keep_models_resident;
        let vid_h_cuda = vid_h_cpu.to_device(&dev3)?.to_dtype(dtype)?;
        let t_emb_cuda = t_emb_cpu.to_device(&dev3)?;
        let decoded = dwd.decode(&vid_h_cuda, &t_emb_cuda, lat_t, lat_h, lat_w, &dev3)?; // [1, 3, F, H, W] in [0, 1] on CPU F32
        if keep_dwd_resident {
            if let Ok(mut guard) = resident_cache().lock() {
                guard.dwd = Some(CachedDwd {
                    adapter_path: adapter_path.to_path_buf(),
                    dtype,
                    cuda_device_id,
                    device: dev3,
                    model: dwd,
                });
            }
        }
        let t_dec = decoded.dim(2)?.min(frame_count);
        let cropped = decoded.narrow(2, 0, t_dec)?;
        let hw3 = cropped
            .get(0)?
            .permute((1, 2, 3, 0))? // [T, H, W, 3]
            .contiguous()?;
        let bytes_t = ((hw3 * 255.0)?.round()?.clamp(0.0f32, 255.0f32)?).to_dtype(DType::U8)?;
        let mut flat = bytes_t.flatten_all()?.to_vec1::<u8>()?;
        // In I2VA/FL2VA mode, pi-H3 pins conditioning latent 0 (and last latent for FL2VA) at
        // clean timestep t_emb=0.999 rather than the final denoising sigma, causing SolH3DWDHead
        // to decode that single pinned boundary frame as a gray checkerboard grid. Replace the
        // pinned boundary frame with its adjacent clean decoded frame to keep exact A/V sync.
        let frame_bytes = width * height * 3;
        if t_dec >= 2 && flat.len() >= 2 * frame_bytes {
            if opts.first_frame_path.is_some() || opts.latent_tail_path.is_some() {
                flat.copy_within(frame_bytes..2 * frame_bytes, 0);
                println!("[RTI Pure Rust DWD] Replaced pinned I2VA Frame-0 checkerboard with clean Frame 1");
            }
            if opts.last_frame_path.is_some() {
                let last_off = (t_dec - 1) * frame_bytes;
                let prev_off = (t_dec - 2) * frame_bytes;
                flat.copy_within(prev_off..last_off, last_off);
                println!("[RTI Pure Rust DWD] Replaced pinned FL2VA final-frame checkerboard with clean Frame {}", t_dec - 2);
            }
        }
        println!(
            "[RTI Pure Rust MiniMax-H3] Stage 3A (DWD) complete: decoded {} RGB24 frames ({}x{}) without Video VAE",
            t_dec, width, height
        );
        (flat, t_dec)
    } else {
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
        let dev3 = Device::new_cuda(cuda_device_id)?;
        let vae = MiniMaxH3VideoVAE::load(&video_vae_path, &dev3, dtype)?;
        let v_lat_cpu = video_latents_cpu.ok_or_else(|| {
            candle_core::Error::Msg("Missing video latents for Video VAE decoding".into())
        })?;
        let z_cuda = v_lat_cpu.to_device(&dev3)?.to_dtype(dtype)?;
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
        let cached_aud = if let Ok(mut guard) = resident_cache().lock() {
            let matches = guard.audio_dec.as_ref().map(|c| {
                c.audio_vae_path == audio_vae_path && c.cuda_device_id == cuda_device_id
            }).unwrap_or(false);
            if matches {
                guard.audio_dec.take()
            } else {
                guard.audio_dec = None;
                None
            }
        } else {
            None
        };
        let (dev_audio, audio_decoder) = match cached_aud {
            Some(c) if detect_hardware_opt_profile(&c.device).keep_models_resident => {
                println!("[RTI Audio VAE] Resident cache HIT — reusing hot BigVGAN v2 decoder in 0.00s!");
                (c.device, c.model)
            }
            _ => {
                let d = Device::new_cuda(cuda_device_id)?;
                let m = BigVGANAudioDecoder::load(&audio_vae_path, &d)?;
                (d, m)
            }
        };
        let keep_aud_resident = detect_hardware_opt_profile(&dev_audio).keep_models_resident;
        let mut pcm = audio_decoder.decode(&audio_latents_cpu.to_device(&dev_audio)?)?;
        if keep_aud_resident {
            if let Ok(mut guard) = resident_cache().lock() {
                guard.audio_dec = Some(CachedAudioDecoder {
                    audio_vae_path: audio_vae_path.clone(),
                    cuda_device_id,
                    device: dev_audio,
                    model: audio_decoder,
                });
            }
        }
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
    encode_mp4_from_rgb_and_audio(
        output_mp4,
        width,
        height,
        decoded_frames,
        &rgb_u8_flat,
        audio_pcm.as_deref(),
        on_progress,
        total_steps,
    )?;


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
