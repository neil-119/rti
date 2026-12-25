use std::collections::HashMap;
use std::path::{Path, PathBuf};
use candle_core::{DType, Device, Result as CandleResult, Tensor};
use super::media::extract_frame_rgb;
use crate::inference::minimax_dit::{LoraSpec, MiniMaxKeyframeCond};
use crate::inference::minimax_vae::MiniMaxH3VideoVAE;
use crate::inference::safetensors_loader::SafeTensorsFile;
use crate::inference::ProgressUpdate;

/// Native frame rate of MiniMax H3 video generation (`24 fps`).
pub const MINIMAX_FPS: f64 = 24.0;
/// Audio latent frame rate of the MiniMax H3 BigVGAN Audio VAE (`32 kHz / 800 hop = 40 Hz`).
pub const AUDIO_LATENTS_PER_SEC: f64 = 40.0;
/// Reference image alignment grid multiple matching the 3D VAE (16px) and 2x2 DiT patch (32px).
pub(crate) const CANVAS_MULTIPLE: usize = 32;
/// Maximum reference image count per request (matching `MiniMaxH3ReferenceToVideo`, `max=9`).
pub(crate) const MAX_REF_IMAGES: usize = 9;
/// Maximum reference audio count per request (matching `MiniMaxH3ReferenceToVideo`, `max=3`).
pub(crate) const MAX_REF_AUDIOS: usize = 3;
/// Maximum reference audio duration in seconds supported by MiniMax H3 (`<= 15.0s`).
pub(crate) const MAX_REF_AUDIO_SECS: f64 = 15.0;

/// Explicit sampling method override for MiniMax H3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MiniMaxSampler {
    #[default]
    Auto,
    Euler,
    ResMultistep,
}

/// Unified configuration options for MiniMax H3 generation.
#[derive(Clone, Default)]
pub struct MiniMaxChainedOptions<'a> {
    pub custom_sigmas: Option<Vec<f64>>,
    pub on_progress: Option<&'a dyn Fn(ProgressUpdate)>,
    pub reference_audio_path: Option<&'a Path>,
    /// Optional list of up to 3 reference audio paths (`<Audio 1>`, `<Audio 2>`, `<Audio 3>`).
    /// When provided and non-empty, supersedes `reference_audio_path`.
    pub reference_audio_paths: Option<&'a [PathBuf]>,
    pub reference_audio_tail_path: Option<&'a Path>,
    pub reference_image_paths: Option<&'a [PathBuf]>,
    pub first_frame_path: Option<&'a Path>,
    pub last_frame_path: Option<&'a Path>,
    /// Optional path to a Lakonik `pi-H3` DWD adapter (e.g. `pi_h3_4step_dwd_adapter_int8_convrot.safetensors`).
    /// When present, overlays the base FL2VA DiT, samples with the `pi-Flow` Euler ODE schedule (`steps = 2` or `4`),
    /// and decodes pixels directly from the final step via `SolH3DWDHead` (skipping the 36-layer Video VAE).
    pub dwd_adapter_path: Option<&'a Path>,
    /// Optional single path to a LightX2V MiniMax-H3 Turbo LoRA adapter (legacy convenience field).
    /// Superseded when `loras` is provided and non-empty.
    pub lora_adapter_path: Option<&'a Path>,
    /// Optional list of one or more stackable / step-gated `.safetensors` LoRA adapters.
    pub loras: Option<&'a [LoraSpec]>,
    /// Optional explicit video-stream flow shift override (defaults to `12.0` for Ref2V / Base, `6.0` for FL2VA 768p Turbo).
    pub video_shift: Option<f64>,
    /// Optional explicit audio-stream flow shift override (defaults to `3.0`).
    pub audio_shift: Option<f64>,
    /// Optional explicit sampler override (`Auto` uses `Euler` for Turbo/DWD, `ResMultistep` for pure Base/Combat).
    pub sampler: Option<MiniMaxSampler>,
    /// Optional source video path for Video-to-Video (V2V) partial-noise refinement (e.g. H3 Face Fix).
    pub init_video_path: Option<&'a Path>,
    /// Optional V2V denoise strength in `(0.05..=1.0]` when `init_video_path` is set (default `0.45`).
    pub denoise_strength: Option<f64>,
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
pub(crate) fn load_anchor_latent_cpu(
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

/// Selects the official Lakonik `pi-H3` `(max_raw_t, final_step_size_scale)` schedule parameters:
/// - `pi-H3 1.5` (`1_5` / `1.5` in adapter filename): `(1.0, 0.5)` for both 2-step and 4-step.
/// - Legacy `pi-H3 1.0`: `(0.96, 0.6)` for 4-step, `(0.93, 0.6)` for 2-step.
pub fn piflow_dwd_schedule_params(steps: usize, adapter_path: Option<&Path>) -> (f64, f64) {
    let fname = adapter_path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if fname.contains("1_5") || fname.contains("1.5") {
        return (1.0, 0.5);
    }
    if steps >= 3 || fname.contains("4step") {
        (0.96, 0.6)
    } else {
        (0.93, 0.6)
    }
}

/// Selects the official Lakonik `pi-H3` `max_raw_t` parameter (`1.0` for v1.5; `0.93` / `0.96` for legacy v1.0).
pub fn piflow_dwd_max_raw_t(steps: usize, adapter_path: Option<&Path>) -> f64 {
    piflow_dwd_schedule_params(steps, adapter_path).0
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

/// Returns `(shift_video, shift_audio)` recommended by LightX2V `Minimax-H3-Turbo`:
/// - Ref2V Turbo checkpoints (`ref2v`): `(12.0, 3.0)` per `ModelTC/Minimax-H3-Turbo` Ref2V release
/// - FL2VA 768p Turbo checkpoints: `(6.0, 3.0)`
/// - Other / 544p checkpoints: `(12.0, 3.0)`
pub fn lightx2v_turbo_shifts(adapter_path: Option<&Path>) -> (f64, f64) {
    let fname = adapter_path
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if fname.contains("ref2v") {
        (12.0, 3.0)
    } else if fname.contains("768p") {
        (6.0, 3.0)
    } else {
        (12.0, 3.0)
    }
}

/// Generates the exact LightX2V `Minimax-H3-Turbo` shifted Euler sigma schedule:
/// `q_i = (N - i) / N` for `i = 0..N-1`, `sigma_i = (shift * q_i) / (1 + (shift - 1) * q_i)`,
/// terminated with `0.0` (`N + 1` entries, `N` NFEs).
pub fn lightx2v_turbo_sigmas(steps: usize, shift: f64) -> Vec<f64> {
    let n = steps.max(1);
    let mut sigmas = Vec::with_capacity(n + 1);
    for i in 0..n {
        let q = (n - i) as f64 / (n as f64);
        let sigma = (shift * q) / (1.0 + (shift - 1.0) * q);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::minimax_audio_vae::BigVGANAudioDecoder;
    use crate::inference::minimax_dit::{time_shift_sigma, MiniMaxKeyframeCond};
    use crate::inference::minimax_vae::MiniMaxH3VideoVAE;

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
    fn test_piflow_dwd_1_5_schedule_params_and_sigmas() {
        // v1.5 uses (max_raw_t = 1.0, final_step_size_scale = 0.5) for both 2-step and 4-step
        assert_eq!(
            piflow_dwd_schedule_params(2, Some(Path::new("pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"))),
            (1.0, 0.5)
        );
        assert_eq!(
            piflow_dwd_schedule_params(4, Some(Path::new("pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"))),
            (1.0, 0.5)
        );
        assert_eq!(
            piflow_dwd_max_raw_t(2, Some(Path::new("pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"))),
            1.0
        );
        // Legacy v1.0 stays backward-compatible
        assert_eq!(
            piflow_dwd_schedule_params(2, Some(Path::new("pi_h3_2step_dwd_adapter_int8_convrot.safetensors"))),
            (0.93, 0.6)
        );
        assert_eq!(
            piflow_dwd_schedule_params(4, Some(Path::new("pi_h3_4step_dwd_adapter_int8_convrot.safetensors"))),
            (0.96, 0.6)
        );

        // 2-step v1.5: raw_t = [1.0, 1/3] -> shift 12.0: [1.0, 12/14, 0.0]
        let sv2 = piflow_sigmas(2, 0.0, 1.0, 0.5, 12.0);
        assert_eq!(sv2.len(), 3);
        assert!((sv2[0] - 1.0).abs() < 1e-9);
        assert!((sv2[1] - (12.0 / 14.0)).abs() < 1e-9);
        assert_eq!(sv2[2], 0.0);

        // 4-step v1.5: raw_t = [1.0, 5/7, 3/7, 1/7]
        let sv4 = piflow_sigmas(4, 0.0, 1.0, 0.5, 12.0);
        let sa4_shifted: Vec<f64> = sv4
            .iter()
            .map(|&sv| if sv <= 0.0 { 0.0 } else { time_shift_sigma(sv, 12.0, 3.0) })
            .collect();
        let sa4_direct = piflow_sigmas(4, 0.0, 1.0, 0.5, 3.0);
        assert_eq!(sv4.len(), 5);
        assert!((sv4[0] - 1.0).abs() < 1e-9);
        assert_eq!(sv4[4], 0.0);
        for (a, b) in sa4_shifted.iter().zip(sa4_direct.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_lightx2v_turbo_shifts_and_sigmas() {
        assert_eq!(
            lightx2v_turbo_shifts(Some(Path::new("minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"))),
            (12.0, 3.0)
        );
        assert_eq!(
            lightx2v_turbo_shifts(Some(Path::new("minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"))),
            (12.0, 3.0)
        );
        assert_eq!(
            lightx2v_turbo_shifts(Some(Path::new("minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"))),
            (6.0, 3.0)
        );
        assert_eq!(
            lightx2v_turbo_shifts(Some(Path::new("minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"))),
            (12.0, 3.0)
        );

        // ModelTC README example: NFE=4, shift_v=12 -> [1, 0.9730, 0.9231, 0.8000, 0]
        let sv12 = lightx2v_turbo_sigmas(4, 12.0);
        assert_eq!(sv12.len(), 5);
        assert!((sv12[0] - 1.0).abs() < 1e-9);
        assert!((sv12[1] - (9.0 / 9.25)).abs() < 1e-9);
        assert!((sv12[2] - (6.0 / 6.5)).abs() < 1e-9);
        assert!((sv12[3] - 0.8).abs() < 1e-9);
        assert_eq!(sv12[4], 0.0);

        // NFE=4, shift_a=3 -> [1, 0.9000, 0.7500, 0.5000, 0]
        let sa3 = lightx2v_turbo_sigmas(4, 3.0);
        assert_eq!(sa3.len(), 5);
        assert!((sa3[0] - 1.0).abs() < 1e-9);
        assert!((sa3[1] - 0.9).abs() < 1e-9);
        assert!((sa3[2] - 0.75).abs() < 1e-9);
        assert!((sa3[3] - 0.5).abs() < 1e-9);
        assert_eq!(sa3[4], 0.0);

        // 768p NFE=4, shift_v=6 -> [1, 0.9474, 0.8571, 0.6667, 0]
        let sv6 = lightx2v_turbo_sigmas(4, 6.0);
        assert_eq!(sv6.len(), 5);
        assert!((sv6[0] - 1.0).abs() < 1e-9);
        assert!((sv6[1] - (4.5 / 4.75)).abs() < 1e-9);
        assert!((sv6[2] - (3.0 / 3.5)).abs() < 1e-9);
        assert!((sv6[3] - (1.5 / 2.25)).abs() < 1e-9);
        assert_eq!(sv6[4], 0.0);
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
