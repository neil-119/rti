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

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use sha2::{Digest, Sha256};

use crate::inference::minimax_audio_vae::{BigVGANAudioDecoder, BigVGANAudioEncoder};
use crate::inference::minimax_dit::{
    detect_hardware_opt_profile, time_shift_sigma, MiniMaxDiT, MiniMaxKeyframeCond,
    MiniMaxPackedConditioning, MiniMaxRefCond,
};
use crate::inference::minimax_dwd::MiniMaxH3DWD;
use crate::inference::minimax_qwen::encode_minimax_qwen3vl_with_vision_progress;
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::safetensors_loader::SafeTensorsFile;
use crate::inference::ProgressUpdate;

struct CachedDiT {
    dit_path: PathBuf,
    adapter_path: Option<PathBuf>,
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
    pub last_frame_path: Option<&'a Path>,
    /// Optional path to a Lakonik `pi-H3` DWD adapter (e.g. `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`).
    /// When present, overlays the base FL2VA DiT, samples with the `pi-Flow` Euler ODE schedule (`steps = 2` or `4`),
    /// and decodes pixels directly from the final step via `SolH3DWDHead` (skipping the 36-layer Video VAE).
    pub dwd_adapter_path: Option<&'a Path>,
    pub seed: Option<u64>,
    pub continuation: bool,
    pub enable_scene_cuts: bool,
    pub camera_movement: Option<&'a str>,
    /// Feature #1 (MovieRoll P5): context noise sigma (`0.0..=0.25`) on clean history latents while pinning AdaLN at `0.999`.
    pub context_noise_sigma: Option<f64>,
    /// Feature #2 (Dual-Head Zero-Roundtrip): incoming `.safetensors` latent tail checkpoint from previous take.
    pub latent_tail_path: Option<&'a Path>,
    /// Feature #2: number of trailing frames to condition from `latent_tail_path` (`5` -> 2 latents, `22` -> 7 latents).
    pub latent_tail_frames: Option<usize>,
    /// Feature #2: destination `.safetensors` path to write clean denoised `(video_tail, audio_tail, sink_frame)`.
    pub emit_latent_tail_path: Option<&'a Path>,
    /// Feature #3 (MovieRoll Sink+Recent): immutable Shot-0 sink image or `.safetensors` latent checkpoint.
    pub sink_frame_path: Option<&'a Path>,
    /// Feature #3 (MovieRoll HieraKV): optional event-middle anchor frames attended by shallow blocks only.
    pub mid_anchor_paths: Option<&'a [PathBuf]>,
    /// Feature #3 (MovieRoll HieraKV): shallow block cutoff (e.g. `6`) after which mid-anchors are dropped.
    pub hierakv_shallow_blocks: Option<usize>,
    /// Feature #4 (Continuous MultiDiffusion): optional per-window prompts for uninterrupted >15s single takes.
    pub window_prompts: Option<&'a [String]>,
    /// Feature #4 (Continuous MultiDiffusion): overlap duration in seconds between adjacent windows (default `2.33s`).
    pub window_overlap_sec: Option<f64>,
}

/// Loaded zero-roundtrip `.safetensors` latent continuation bundle.
pub struct LoadedLatentTail {
    pub video_tail: Tensor,
    pub audio_tail: Option<Tensor>,
    pub sink_frame: Option<Tensor>,
    pub tail_frames: usize,
}

/// Saves modulo-5-aligned denoised tail latents (`video_tail`, `audio_tail`) plus Shot-0 `sink_frame`
/// strictly in `.safetensors` format for zero-VAE-roundtrip continuation.
pub fn save_latent_tail_safetensors(
    path: &Path,
    video_x0: &Tensor,
    audio_x0: &Tensor,
) -> CandleResult<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext != "safetensors" {
        return Err(candle_core::Error::Msg(format!(
            "Latent tail checkpoint must strictly use .safetensors extension, got {:?}",
            path
        )));
    }
    let v_dims = video_x0.dims();
    if v_dims.len() != 5 {
        return Err(candle_core::Error::Msg(format!(
            "Expected 5D video_x0 [1, 24, T, H, W], got {:?}",
            v_dims
        )));
    }
    let lat_t = v_dims[2];
    // Guarantee `start % 5 == 0` so `FRAME_PER_TOKEN = [1, 4, 4, 4, 4]` phase aligns with frame 0 of Clip N+1.
    let tail_t = if lat_t >= 7 && (lat_t - 7) % 5 == 0 {
        7usize // 22 frames (0.92s) — contains exact modulo-5 sub-tail [5..7] = 5 frames too!
    } else if lat_t >= 2 && (lat_t - 2) % 5 == 0 {
        2usize // 5 frames (0.21s)
    } else {
        1usize
    };
    let video_tail = video_x0
        .narrow(2, lat_t - tail_t, tail_t)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;
    let sink_frame = video_x0
        .narrow(2, 0, 1)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;

    let a_dims = audio_x0.dims();
    let audio_t = a_dims[3];
    let tail_a = audio_t.min(40); // up to 1.00s at 40 Hz
    let audio_tail = audio_x0
        .narrow(3, audio_t - tail_a, tail_a)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .contiguous()?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            candle_core::Error::Msg(format!("Failed to create latent tail parent dir: {}", e))
        })?;
    }
    let mut map: HashMap<String, Tensor> = HashMap::with_capacity(3);
    map.insert("video_tail".to_string(), video_tail);
    map.insert("audio_tail".to_string(), audio_tail);
    map.insert("sink_frame".to_string(), sink_frame);
    candle_core::safetensors::save(&map, path)?;
    Ok(())
}

/// Loads a `.safetensors` latent tail bundle, slicing cleanly to a modulo-5-aligned tail
/// (`5` frames -> `vt = 2`, or `22` frames -> `vt = 7`) matching `(expected_lat_h, expected_lat_w)`.
pub fn load_latent_tail_safetensors(
    path: &Path,
    desired_tail_frames: usize,
    expected_lat_h: usize,
    expected_lat_w: usize,
    device: &Device,
) -> CandleResult<LoadedLatentTail> {
    let sf = SafeTensorsFile::open(path)?;
    let full_v = sf.load_tensor("video_tail", device, DType::F32)?;
    let vd = full_v.dims();
    if vd.len() != 5 || vd[1] != 24 || vd[3] != expected_lat_h || vd[4] != expected_lat_w {
        return Err(candle_core::Error::Msg(format!(
            "Latent tail spatial mismatch: file {:?} has {:?}, expected [1, 24, T, {}, {}]",
            path, vd, expected_lat_h, expected_lat_w
        )));
    }
    let saved_t = vd[2];
    let (vt, tail_frames, target_aud) = if desired_tail_frames >= 22 && saved_t >= 7 {
        (7usize, 22usize, 37usize)
    } else if saved_t >= 2 {
        (2usize, 5usize, 9usize)
    } else {
        (saved_t, 1usize, 4usize)
    };
    let video_tail = full_v.narrow(2, saved_t - vt, vt)?.contiguous()?;

    let audio_tail = if sf.contains("audio_tail") {
        let full_a = sf.load_tensor("audio_tail", device, DType::F32)?;
        let saved_a = full_a.dim(3)?;
        if saved_a > 0 {
            let take_a = target_aud.min(saved_a);
            Some(full_a.narrow(3, saved_a - take_a, take_a)?.contiguous()?)
        } else {
            None
        }
    } else {
        None
    };

    let sink_frame = if sf.contains("sink_frame") {
        let s = sf.load_tensor("sink_frame", device, DType::F32)?;
        if s.dims() == [1, 24, 1, expected_lat_h, expected_lat_w] {
            Some(s)
        } else {
            None
        }
    } else {
        None
    };

    Ok(LoadedLatentTail {
        video_tail,
        audio_tail,
        sink_frame,
        tail_frames,
    })
}

/// Loads a single `[1, 24, 1, lat_h, lat_w]` anchor latent either directly from a `.safetensors`
/// bundle (`sink_frame` or first frame of `video_tail`) or by encoding an RGB image via Video VAE.
fn load_anchor_latent_cpu(
    path: &Path,
    width: usize,
    height: usize,
    lat_h: usize,
    lat_w: usize,
    video_vae_path: &Path,
    cuda_device_id: usize,
) -> CandleResult<Tensor> {
    let is_st = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("safetensors"))
        .unwrap_or(false);
    if is_st {
        let sf = SafeTensorsFile::open(path)?;
        let key = if sf.contains("sink_frame") {
            "sink_frame"
        } else {
            "video_tail"
        };
        let t = sf.load_tensor(key, &Device::Cpu, DType::F32)?;
        let dims = t.dims();
        if dims.len() != 5 || dims[1] != 24 || dims[3] != lat_h || dims[4] != lat_w {
            return Err(candle_core::Error::Msg(format!(
                "Anchor safetensors {:?} shape {:?} does not match [1, 24, T, {}, {}]",
                path, dims, lat_h, lat_w
            )));
        }
        return t.narrow(2, 0, 1)?.contiguous();
    }
    let rgb = extract_frame_rgb(path, width, height)?;
    let dev = Device::new_cuda(cuda_device_id)?;
    MiniMaxH3VideoVAE::encode_rgb_image(video_vae_path, &rgb, width, height, &dev)?
        .to_device(&Device::Cpu)
}

/// One modulo-5-aligned temporal window for continuous MultiDiffusion (>15s single takes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdWindow {
    pub index: usize,
    pub v_start: usize,
    pub v_len: usize,
    pub a_start: usize,
    pub a_len: usize,
    pub left_overlap_v: usize,
    pub right_overlap_v: usize,
    pub left_overlap_a: usize,
    pub right_overlap_a: usize,
    pub prompt_index: usize,
}

/// Computes overlapping modulo-5-aligned MultiDiffusion windows covering `[0..total_lat_t)`
/// where EVERY window starts on an exact `v_start % 5 == 0` block boundary and has exact
/// `5k + 2` MiniMax-H3 latent length (`72` latents = `10.13s`, default overlap `17` latents = `2.33s`).
/// Resolve the Sink anchor latent for a MultiDiffusion window.
///
/// When the caller explicitly provides `sink_frame_path` (`explicit_sink.is_some()`),
/// every window attends to that Sink. Otherwise, if `first_frame_path` was supplied
/// (`kf_first` non-empty), windows `1..N-1` automatically inherit Frame 0's latent
/// as their Sink anchor so later windows never denoise visually unanchored and
/// hallucinate ceiling lights or room brightness jumps across overlap seams.
/// Window 0 already receives `kf_first` directly as its Frame-0 keyframe, so it does
/// not duplicate it in `sink_latent`.
pub(crate) fn resolve_multidiffusion_window_sink(
    win_idx: usize,
    explicit_sink: Option<&Tensor>,
    kf_first: &[MiniMaxKeyframeCond],
) -> Option<Tensor> {
    if let Some(sink) = explicit_sink {
        return Some(sink.clone());
    }
    if win_idx > 0 {
        return kf_first.first().and_then(|kf| kf.video_latent.clone());
    }
    None
}

pub fn compute_multidiffusion_windows(
    duration_secs: f64,
    overlap_secs: f64,
    num_prompts: usize,
) -> (usize, usize, usize, Vec<MdWindow>) {
    let clamped_dur = duration_secs.clamp(5.0, 60.0);
    let raw_frames = ((clamped_dur * MINIMAX_FPS).round() as usize).max(124);
    let total_frames = align_frame_count(raw_frames);
    let total_lat_t = video_latent_t(total_frames);
    let total_audio_t = (((total_frames as f64) / MINIMAX_FPS) * AUDIO_LATENTS_PER_SEC)
        .round()
        .max(1.0) as usize;

    // Choose native 5k + 2 window length (72 = 10.13s when total >= 72, else full clip).
    let win_lat = if total_lat_t >= 72 {
        72usize
    } else if total_lat_t >= 52 && num_prompts > 1 {
        37usize // 5.17s windows when multi-prompting a 10..15s continuous take
    } else {
        total_lat_t
    };

    if total_lat_t <= win_lat {
        return (
            total_frames,
            total_lat_t,
            total_audio_t,
            vec![MdWindow {
                index: 0,
                v_start: 0,
                v_len: total_lat_t,
                a_start: 0,
                a_len: total_audio_t,
                left_overlap_v: 0,
                right_overlap_v: 0,
                left_overlap_a: 0,
                right_overlap_a: 0,
                prompt_index: 0,
            }],
        );
    }

    // Snap max_stride to a multiple of 5 (`% 5 == 0`) and distribute windows evenly across `[0..=span]`.
    let desired_ov_blocks = ((overlap_secs.clamp(0.7, 4.0) * MINIMAX_FPS) / 17.0).round() as usize;
    let ov_blocks = desired_ov_blocks.clamp(1, ((win_lat - 2) / 10).max(1));
    let max_stride = ((win_lat - 2) / 5 - ov_blocks).max(2) * 5;
    let span = total_lat_t - win_lat; // guaranteed % 5 == 0 since both are 5k + 2
    let n_wins_target = ((span + max_stride - 1) / max_stride) + 1;

    let mut starts: Vec<usize> = Vec::with_capacity(n_wins_target);
    for i in 0..n_wins_target {
        let raw = if n_wins_target <= 1 {
            0
        } else {
            (i * span) / (n_wins_target - 1)
        };
        let snapped = if i + 1 == n_wins_target {
            span
        } else {
            ((raw + 2) / 5) * 5
        };
        if starts.last().copied() != Some(snapped) {
            starts.push(snapped);
        }
    }

    let n_wins = starts.len();
    let n_prompts = num_prompts.max(1);
    let mut windows = Vec::with_capacity(n_wins);
    for (idx, &v_start) in starts.iter().enumerate() {
        let frame_start = (v_start / 5) * 17;
        let win_frames = (win_lat / 5) * 17 + 5;
        let a_start = (((frame_start as f64) / MINIMAX_FPS) * AUDIO_LATENTS_PER_SEC).round() as usize;
        let raw_a_len = (((win_frames as f64) / MINIMAX_FPS) * AUDIO_LATENTS_PER_SEC).round() as usize;
        let a_start = a_start.min(total_audio_t.saturating_sub(1));
        let a_len = if idx + 1 == n_wins {
            total_audio_t - a_start
        } else {
            raw_a_len.min(total_audio_t - a_start).max(1)
        };
        let prompt_index = if n_wins <= 1 {
            0
        } else {
            (idx * n_prompts / n_wins).min(n_prompts - 1)
        };
        windows.push(MdWindow {
            index: idx,
            v_start,
            v_len: win_lat,
            a_start,
            a_len,
            left_overlap_v: 0,
            right_overlap_v: 0,
            left_overlap_a: 0,
            right_overlap_a: 0,
            prompt_index,
        });
    }

    for i in 0..n_wins {
        if i > 0 {
            let prev_end_v = windows[i - 1].v_start + windows[i - 1].v_len;
            windows[i].left_overlap_v = prev_end_v.saturating_sub(windows[i].v_start);
            let prev_end_a = windows[i - 1].a_start + windows[i - 1].a_len;
            windows[i].left_overlap_a = prev_end_a.saturating_sub(windows[i].a_start);
        }
        if i + 1 < n_wins {
            let cur_end_v = windows[i].v_start + windows[i].v_len;
            windows[i].right_overlap_v = cur_end_v.saturating_sub(windows[i + 1].v_start);
            let cur_end_a = windows[i].a_start + windows[i].a_len;
            windows[i].right_overlap_a = cur_end_a.saturating_sub(windows[i + 1].a_start);
        }
    }

    (total_frames, total_lat_t, total_audio_t, windows)
}

/// Computes raised-cosine partition-of-unity blend weights over a window of length `len`
/// with `left_ov` leading overlap and `right_ov` trailing overlap (`w_left(k) + w_right(k) == 1.0`).
pub fn raised_cosine_window_weights(len: usize, left_ov: usize, right_ov: usize) -> Vec<f32> {
    let mut w = vec![1.0f32; len];
    if left_ov > 0 {
        let ov = left_ov.min(len);
        for k in 0..ov {
            let u = (k as f64 + 0.5) / (ov as f64);
            let ramp = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
            w[k] *= ramp as f32;
        }
    }
    if right_ov > 0 {
        let ov = right_ov.min(len);
        let start = len - ov;
        for k in 0..ov {
            let u = (k as f64 + 0.5) / (ov as f64);
            let ramp = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
            w[start + k] *= ramp as f32;
        }
    }
    w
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

/// Selects the official Lakonik `pi-H3` `max_raw_t` parameter (`0.93` for 2-step, `0.96` for 4-step),
/// matching `MAX_RAW_T = {2: 0.93, 4: 0.96}` in `Lakonik/pi-H3` and `ComfyUI-piFlow`.
pub fn piflow_dwd_max_raw_t(steps: usize, adapter_path: Option<&Path>) -> f64 {
    let is_4step_adapter = adapter_path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase().contains("4step"))
        .unwrap_or(false);
    if steps >= 3 || is_4step_adapter {
        0.96
    } else {
        0.93
    }
}

/// Computes `pi-Flow` scheduler sigmas matching `get_piflow_schedule` in `Lakonik/ComfyUI-piFlow/piflow_scheduler.py`
/// and `FlowEulerODEScheduler.set_timesteps` in `Lakonik/LakonLab`.
///
/// For `pi-H3` 2-step DWD (`steps = 2, min_raw_t = 0.0, max_raw_t = 0.93, final_step_size_scale = 0.6`):
/// - `raw_t = [0.93, 0.34875]`
/// - `shift = 12.0` (video) -> `[0.993767, 0.865340, 0.0]`
/// - `shift = 3.0` (audio)  -> `[0.975524, 0.616348, 0.0]`
pub fn piflow_sigmas(
    steps: usize,
    min_raw_t: f64,
    max_raw_t: f64,
    final_step_size_scale: f64,
    shift: f64,
) -> Vec<f64> {
    let n = steps.max(1);
    let end_t = (max_raw_t - min_raw_t) * final_step_size_scale
        / ((n.saturating_sub(1) as f64) + final_step_size_scale)
        + min_raw_t;
    let mut sigmas = Vec::with_capacity(n + 1);
    for i in 0..n {
        let raw_t = if n == 1 {
            max_raw_t
        } else {
            max_raw_t + (end_t - max_raw_t) * (i as f64 / (n - 1) as f64)
        };
        let t_clamped = raw_t.clamp(0.0, 1.0);
        let sigma = (shift * t_clamped) / (1.0 + (shift - 1.0) * t_clamped);
        sigmas.push(sigma);
    }
    sigmas.push(0.0);
    sigmas
}

/// Performs one 1st-order Flow Euler ODE step in MiniMax `CONST` parameterization
/// (`denoised = x + v_pred * sigma`, derivative `d = -v_pred`, `x_next = x + (sigma - sigma_next) * v_pred`).
pub fn euler_flow_step(
    x: &Tensor,
    v_pred: &Tensor,
    sigma: f64,
    sigma_next: f64,
) -> CandleResult<Tensor> {
    let dt = sigma_next - sigma; // negative
    let d = v_pred.neg()?;
    x + (d * dt)?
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
    let use_dwd = dwd_adapter_path.is_some();

    let shift_v = 12.0f64;
    let shift_a = 3.0f64;
    let sigmas_v = match custom_sigmas {
        Some(ref s) if s.len() >= 2 => s.clone(),
        _ if use_dwd => {
            let dwd_steps = steps.clamp(1, 4);
            let max_raw_t = piflow_dwd_max_raw_t(dwd_steps, dwd_adapter_path);
            piflow_sigmas(dwd_steps, 0.0, max_raw_t, 0.6, shift_v)
        }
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
    if use_dwd && use_ref2va {
        return Err(candle_core::Error::Msg(
            "pi-H3 2-step DWD adapter targets the MiniMax-H3 FL2VA/T2VA base checkpoint and does not support Ref2VA reference images or reference audio. Use minimax-h3-ref2va-int8.safetensors for Ref2VA.".into(),
        ));
    }
    let dit_path = if use_dwd {
        select_dit_checkpoint(models_dir, false, false)
    } else {
        select_dit_checkpoint(models_dir, use_ref2va, custom_sigmas.is_some())
    };
    let text_path = models_dir.join("qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_path = models_dir.join("tokenizer");
    let video_vae_path = models_dir.join("minimax_h3_video_vae_int8_convrot.safetensors");
    let audio_vae_path = models_dir.join("minimax_h3_audio_vae_fp32.safetensors");

    let mode_label = if use_dwd {
        let is_4step = dwd_adapter_path
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase().contains("4step"))
            .unwrap_or(false)
            || total_steps >= 3;
        match (is_4step, first_frame_rgb.is_some() || last_frame_rgb.is_some()) {
            (true, true) => "pi-H3 4-Step DWD (FL2VA)",
            (true, false) => "pi-H3 4-Step DWD (T2VA)",
            (false, true) => "pi-H3 2-Step DWD (FL2VA)",
            (false, false) => "pi-H3 2-Step DWD (T2VA)",
        }
    } else if use_ref2va {
        "Ref2VA"
    } else if first_frame_rgb.is_some() || last_frame_rgb.is_some() {
        "FL2VA"
    } else {
        "T2VA"
    };

    println!("==================================================================");
    if let Some(ap) = dwd_adapter_path {
        println!(
            "[RTI Pure Rust MiniMax-H3] Mode: {} | Base: {:?} + Adapter: {:?}",
            mode_label,
            dit_path.file_name().unwrap_or_default(),
            ap.file_name().unwrap_or_default()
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
            let (embed, tags) = encode_minimax_qwen3vl_with_vision_progress(
                spec_prompt,
                imgs_slice,
                has_ref_audio && spec_idx == 0,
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
        let adapter_key = dwd_adapter_path.map(|p| p.to_path_buf());
        let cached_hit = if let Ok(mut guard) = resident_cache().lock() {
            let matches = guard.dit.as_ref().map(|c| {
                c.dit_path == dit_path
                    && c.adapter_path == adapter_key
                    && c.dtype == dtype
                    && c.cuda_device_id == cuda_device_id
            }).unwrap_or(false);
            if matches {
                guard.dit.take()
            } else {
                // Evict mismatched DiT before loading a different checkpoint/adapter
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
                let m = MiniMaxDiT::load_with_adapter(&dit_path, dwd_adapter_path, &d, dtype)?;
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
        if use_dwd {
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
                    let step_out = dit.forward_step_packed_dwd_with_progress(
                        &v_in,
                        &a_in,
                        sigma_v,
                        refined_text,
                        &packed_cond,
                        is_last_step,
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
                    let step_out = dit.forward_step_packed_dwd_with_progress(
                        &v_in,
                        &a_in,
                        sigma_v,
                        refined_text,
                        &packed_cond,
                        false,
                        &dev2,
                        block_cb_opt,
                    )?;
                    let v_pred = step_out.v_pred_video.ok_or_else(|| {
                        candle_core::Error::Msg("Expected video velocity output".into())
                    })?;
                    let a_pred = step_out.v_pred_audio;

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
                        refs: if win.index == 0 { refs_dev.clone() } else { Vec::new() },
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

                    let step_out = dit.forward_step_packed_dwd_with_progress(
                        &v_win_in,
                        &a_win_in,
                        sigma_v,
                        refined_text,
                        &win_cond,
                        is_last_step && use_dwd,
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
                    adapter_path: adapter_key,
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

    if std::env::var("RTI_DUMP_FRAMES").ok().as_deref() == Some("1") {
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
    fn test_piflow_sigmas_2step_dwd_and_euler_step() {
        let sigmas_v = piflow_sigmas(2, 0.0, 0.93, 0.6, 12.0);
        assert_eq!(sigmas_v.len(), 3);
        assert!((sigmas_v[0] - 0.9937666963).abs() < 1e-6, "sv0={}", sigmas_v[0]);
        assert!((sigmas_v[1] - 0.8653402946).abs() < 1e-6, "sv1={}", sigmas_v[1]);
        assert_eq!(sigmas_v[2], 0.0);

        let sigmas_a: Vec<f64> = sigmas_v
            .iter()
            .map(|&sv| if sv <= 0.0 { 0.0 } else { time_shift_sigma(sv, 12.0, 3.0) })
            .collect();
        let sigmas_a_direct = piflow_sigmas(2, 0.0, 0.93, 0.6, 3.0);
        assert!((sigmas_a[0] - 0.9755244755).abs() < 1e-6, "sa0={}", sigmas_a[0]);
        assert!((sigmas_a[1] - 0.6163475699).abs() < 1e-6, "sa1={}", sigmas_a[1]);
        for (a, b) in sigmas_a.iter().zip(sigmas_a_direct.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Exact 2-step linear ODE integration check
        let dev = Device::Cpu;
        let x0 = Tensor::from_slice(&[2.5f32, -1.25], (1, 2), &dev).unwrap();
        let eps = Tensor::from_slice(&[-0.5f32, 0.75], (1, 2), &dev).unwrap();
        let v_const = (&x0 - &eps).unwrap();
        let mut x = ((&x0 * (1.0 - sigmas_v[0])).unwrap() + (&eps * sigmas_v[0]).unwrap()).unwrap();
        for i in 0..2 {
            x = euler_flow_step(&x, &v_const, sigmas_v[i], sigmas_v[i + 1]).unwrap();
        }
        let max_err = (&x - &x0)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "euler_flow_step error: {}", max_err);
    }

    #[test]
    fn test_piflow_sigmas_4step_dwd_and_euler_step() {
        assert_eq!(
            piflow_dwd_max_raw_t(2, Some(Path::new("pi_h3_2step_dwd_adapter_int8_convrot.safetensors"))),
            0.93
        );
        assert_eq!(
            piflow_dwd_max_raw_t(4, Some(Path::new("pi_h3_4step_dwd_adapter_int8_convrot.safetensors"))),
            0.96
        );
        assert_eq!(
            piflow_dwd_max_raw_t(2, Some(Path::new("pi_h3_4step_dwd_adapter_int8_convrot.safetensors"))),
            0.96
        );

        let sigmas_v = piflow_sigmas(4, 0.0, 0.96, 0.6, 12.0);
        assert_eq!(sigmas_v.len(), 5);
        assert!((sigmas_v[0] - 0.9965397924).abs() < 1e-6, "sv0={}", sigmas_v[0]);
        assert!((sigmas_v[1] - 0.9644513138).abs() < 1e-6, "sv1={}", sigmas_v[1]);
        assert!((sigmas_v[2] - 0.8992974239).abs() < 1e-6, "sv2={}", sigmas_v[2]);
        assert!((sigmas_v[3] - 0.6956521739).abs() < 1e-6, "sv3={}", sigmas_v[3]);
        assert_eq!(sigmas_v[4], 0.0);

        let sigmas_a: Vec<f64> = sigmas_v
            .iter()
            .map(|&sv| if sv <= 0.0 { 0.0 } else { time_shift_sigma(sv, 12.0, 3.0) })
            .collect();
        let sigmas_a_direct = piflow_sigmas(4, 0.0, 0.96, 0.6, 3.0);
        assert!((sigmas_a[0] - 0.9863013699).abs() < 1e-6, "sa0={}", sigmas_a[0]);
        assert!((sigmas_a[1] - 0.8715083799).abs() < 1e-6, "sa1={}", sigmas_a[1]);
        assert!((sigmas_a[2] - 0.6906474820).abs() < 1e-6, "sa2={}", sigmas_a[2]);
        assert!((sigmas_a[3] - 0.3636363636).abs() < 1e-6, "sa3={}", sigmas_a[3]);
        assert_eq!(sigmas_a[4], 0.0);
        for (a, b) in sigmas_a.iter().zip(sigmas_a_direct.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Exact 4-step linear ODE integration check
        let dev = Device::Cpu;
        let x0 = Tensor::from_slice(&[2.5f32, -1.25], (1, 2), &dev).unwrap();
        let eps = Tensor::from_slice(&[-0.5f32, 0.75], (1, 2), &dev).unwrap();
        let v_const = (&x0 - &eps).unwrap();
        let mut x = ((&x0 * (1.0 - sigmas_v[0])).unwrap() + (&eps * sigmas_v[0]).unwrap()).unwrap();
        for i in 0..4 {
            x = euler_flow_step(&x, &v_const, sigmas_v[i], sigmas_v[i + 1]).unwrap();
        }
        let max_err = (&x - &x0)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "4-step euler_flow_step error: {}", max_err);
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
    fn test_latent_tail_safetensors_roundtrip_and_modulo5_slicing() {
        let dev = Device::Cpu;
        // 72 latents = 14 * 5 + 2 (10.13s clip), 4x4 spatial, 405 audio latents
        let mut v_data = vec![0.0f32; 24 * 72 * 4 * 4];
        for t in 0..72 {
            for c in 0..24 {
                for y in 0..4 {
                    for x in 0..4 {
                        let idx = ((c * 72 + t) * 4 + y) * 4 + x;
                        v_data[idx] = t as f32 + (c as f32) * 0.01;
                    }
                }
            }
        }
        let v_x0 = Tensor::from_vec(v_data, (1, 24, 72, 4, 4), &dev).unwrap();
        let a_x0 = Tensor::ones((1, 32, 2, 405), DType::F32, &dev).unwrap();

        // Policy check: must reject non-.safetensors extension
        let bad_path = std::env::temp_dir().join("bad_tail.pt");
        assert!(save_latent_tail_safetensors(&bad_path, &v_x0, &a_x0).is_err());

        let ok_path = std::env::temp_dir().join(format!("test_tail_{}.safetensors", uuid::Uuid::new_v4()));
        save_latent_tail_safetensors(&ok_path, &v_x0, &a_x0).unwrap();

        // Reload 5 frames (vt = 2, latents 70 and 71 -> 70 % 5 == 0!)
        let loaded_5 = load_latent_tail_safetensors(&ok_path, 5, 4, 4, &dev).unwrap();
        assert_eq!(loaded_5.tail_frames, 5);
        assert_eq!(loaded_5.video_tail.dims(), &[1, 24, 2, 4, 4]);
        let v0 = loaded_5.video_tail.get(0).unwrap().get(0).unwrap().get(0).unwrap().get(0).unwrap().get(0).unwrap().to_scalar::<f32>().unwrap();
        let v1 = loaded_5.video_tail.get(0).unwrap().get(0).unwrap().get(1).unwrap().get(0).unwrap().get(0).unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(v0, 70.0);
        assert_eq!(v1, 71.0);
        assert_eq!(loaded_5.audio_tail.as_ref().unwrap().dims(), &[1, 32, 2, 9]);
        assert_eq!(loaded_5.sink_frame.as_ref().unwrap().dims(), &[1, 24, 1, 4, 4]);

        // Reload 22 frames (vt = 7, latents 65..72 -> 65 % 5 == 0!)
        let loaded_22 = load_latent_tail_safetensors(&ok_path, 22, 4, 4, &dev).unwrap();
        assert_eq!(loaded_22.tail_frames, 22);
        assert_eq!(loaded_22.video_tail.dims(), &[1, 24, 7, 4, 4]);
        let v65 = loaded_22.video_tail.get(0).unwrap().get(0).unwrap().get(0).unwrap().get(0).unwrap().get(0).unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(v65, 65.0);
        assert_eq!(loaded_22.audio_tail.as_ref().unwrap().dims(), &[1, 32, 2, 37]);

        let _ = std::fs::remove_file(&ok_path);
    }

    #[test]
    fn test_multidiffusion_windows_modulo5_and_partition_of_unity() {
        for &dur in &[18.0f64, 25.0, 30.0, 45.0] {
            let (total_frames, total_lat_t, total_audio_t, wins) =
                compute_multidiffusion_windows(dur, 2.33, 3);
            assert!(wins.len() >= 2, "dur={} should split into >=2 windows", dur);
            assert_eq!(total_frames % 17, 5);
            assert_eq!((total_lat_t - 2) % 5, 0);

            let mut v_sum = vec![0.0f32; total_lat_t];
            let mut a_sum = vec![0.0f32; total_audio_t];
            for w in &wins {
                assert_eq!(w.v_start % 5, 0, "window start must be modulo-5 aligned");
                assert_eq!((w.v_len - 2) % 5, 0, "window length must be 5k+2");
                assert!(w.v_start + w.v_len <= total_lat_t);
                assert!(w.a_start + w.a_len <= total_audio_t);

                let wv = raised_cosine_window_weights(w.v_len, w.left_overlap_v, w.right_overlap_v);
                for (dt, &wt) in wv.iter().enumerate() {
                    v_sum[w.v_start + dt] += wt;
                }
                let wa = raised_cosine_window_weights(w.a_len, w.left_overlap_a, w.right_overlap_a);
                for (dt, &wt) in wa.iter().enumerate() {
                    a_sum[w.a_start + dt] += wt;
                }
            }
            let has_triple_overlap = wins
                .windows(3)
                .any(|w| w[2].v_start < w[0].v_start + w[0].v_len);
            for (t, &s) in v_sum.iter().enumerate() {
                assert!(s >= 0.999, "dur={} video latent t={} uncovered (sum={})", dur, t, s);
                if !has_triple_overlap {
                    assert!(
                        (s - 1.0).abs() < 1e-4,
                        "dur={} video latent t={} weight sum={}, expected 1.0",
                        dur, t, s
                    );
                }
            }
            let has_triple_overlap_a = wins
                .windows(3)
                .any(|w| w[2].a_start < w[0].a_start + w[0].a_len);
            for (t, &s) in a_sum.iter().enumerate() {
                assert!(s >= 0.999, "dur={} audio latent t={} uncovered (sum={})", dur, t, s);
                if !has_triple_overlap_a {
                    assert!(
                        (s - 1.0).abs() < 1e-4,
                        "dur={} audio latent t={} weight sum={}, expected 1.0",
                        dur, t, s
                    );
                }
            }
        }
    }

    #[test]
    fn test_resolve_multidiffusion_window_sink_auto_propagates_frame0() {
        let dev = Device::Cpu;
        let kf0 = Tensor::ones((1, 24, 1, 2, 2), DType::F32, &dev).unwrap();
        let explicit = Tensor::zeros((1, 24, 1, 2, 2), DType::F32, &dev).unwrap();
        let kf_first = vec![MiniMaxKeyframeCond {
            resolved_frame_index: 0,
            video_latent: Some(kf0.clone()),
            audio_latent: None,
        }];

        // No explicit sink: Window 0 skips duplicate sink; Window 1+ inherits Frame 0
        assert!(resolve_multidiffusion_window_sink(0, None, &kf_first).is_none());
        let w1 = resolve_multidiffusion_window_sink(1, None, &kf_first).expect("win 1 auto-sink");
        assert_eq!(w1.dims(), kf0.dims());
        assert!((w1.mean_all().unwrap().to_scalar::<f32>().unwrap() - 1.0).abs() < 1e-6);

        // No explicit sink and no first frame: stays None
        assert!(resolve_multidiffusion_window_sink(1, None, &[]).is_none());

        // Explicit sink overrides auto-sink on all windows
        let w0_exp = resolve_multidiffusion_window_sink(0, Some(&explicit), &kf_first).unwrap();
        let w1_exp = resolve_multidiffusion_window_sink(1, Some(&explicit), &kf_first).unwrap();
        assert!(w0_exp.mean_all().unwrap().to_scalar::<f32>().unwrap().abs() < 1e-6);
        assert!(w1_exp.mean_all().unwrap().to_scalar::<f32>().unwrap().abs() < 1e-6);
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
