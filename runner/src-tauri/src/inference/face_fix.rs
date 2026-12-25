//! Pure-Rust H3 Face Fix (V2V Track-Crop-Refine-Composite) Pipeline.
//!
//! Strictly `.safetensors`-only (NO Python, NO external face-swap binaries).
//! Reuses MiniMax-H3 Ref2VA + 3D Causal Video VAE + optional Turbo/Anime LoRAs to
//! rebuild crisp character faces/eyes on wide or distant shots where a character's head
//! originally had too few 16x16 DiT tokens:
//! 1. Extracts a smoothly tracked crop (`start_box` -> `end_box`, linearly interpolated)
//!    from the source video over `[start_sec..end_sec)` and Lanczos-scales it up to
//!    `crop_size x crop_size` (default `512x512`, giving small faces 4x-10x more DiT tokens).
//! 2. Runs partial-noise Ref2VA V2V (`denoise_strength ~ 0.40-0.55`) conditioned on the
//!    canonical character bust reference `<Picture 1>` to reconstruct crisp eyes/features
//!    while locking exact head pose, blinks, lip-sync, and timing.
//! 3. Blends the refined crop back into the original video frames using a smooth
//!    cosine-feathered elliptical mask and preserves 100% of the original audio (`-c:a copy`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::inference::minimax_dit::LoraSpec;
use crate::inference::minimax_pipeline::{
    generate_minimax_h3_video_with_options, MiniMaxChainedOptions, MiniMaxSampler,
};
use crate::inference::InferenceError;
use crate::model_store::ModelStore;

/// Normalized bounding box `[cx, cy, w, h]` in `[0.0, 1.0]` image coordinates.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormBox {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for NormBox {
    fn default() -> Self {
        Self {
            cx: 0.5,
            cy: 0.28,
            w: 0.34,
            h: 0.48,
        }
    }
}

impl NormBox {
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let a = t.clamp(0.0, 1.0);
        Self {
            cx: self.cx + (other.cx - self.cx) * a,
            cy: self.cy + (other.cy - self.cy) * a,
            w: self.w + (other.w - self.w) * a,
            h: self.h + (other.h - self.h) * a,
        }
    }

    /// Converts normalized box to clamped pixel rectangle `(x0, y0, bw, bh)` (even dimensions >= 32).
    pub fn to_pixel_rect(self, img_w: usize, img_h: usize) -> (usize, usize, usize, usize) {
        let bw = (((self.w * img_w as f32).round() as usize / 2) * 2).clamp(32, img_w);
        let bh = (((self.h * img_h as f32).round() as usize / 2) * 2).clamp(32, img_h);
        let cx_px = (self.cx * img_w as f32).round() as isize;
        let cy_px = (self.cy * img_h as f32).round() as isize;
        let x0 = (cx_px - (bw as isize) / 2).clamp(0, (img_w - bw) as isize) as usize;
        let y0 = (cy_px - (bh as isize) / 2).clamp(0, (img_h - bh) as isize) as usize;
        (x0, y0, bw, bh)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceFixConfig {
    pub reference_image_path: PathBuf,
    pub prompt: String,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub start_box: NormBox,
    pub end_box: Option<NormBox>,
    /// Square crop resolution passed to MiniMax-H3 V2V (multiple of 32, default 512).
    pub crop_size: usize,
    /// Partial-noise V2V denoise strength in `(0.15..=0.85]` (default 0.45).
    pub denoise_strength: f64,
    /// Denoising steps for the V2V pass (default 8 with Turbo LoRA).
    pub steps: usize,
    /// Video flow shift for the V2V pass (default 4.0 for balanced low-denoise detail).
    pub video_shift: f64,
    /// Inner full-opacity radius ratio `[0.3..=0.9]` of the cosine-feathered ellipse (default 0.68).
    pub feather_inner_ratio: f32,
    pub use_anime_lora: bool,
    pub seed: Option<u64>,
}

impl Default for FaceFixConfig {
    fn default() -> Self {
        Self {
            reference_image_path: PathBuf::new(),
            prompt: String::new(),
            start_sec: None,
            end_sec: None,
            start_box: NormBox::default(),
            end_box: None,
            crop_size: 512,
            denoise_strength: 0.42,
            steps: 10,
            video_shift: 12.0,
            feather_inner_ratio: 0.65,
            use_anime_lora: true,
            seed: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceFixResult {
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub total_frames: usize,
    pub refined_frames: usize,
    pub fps: f64,
    pub elapsed_secs: f64,
}

fn probe_video(path: &Path) -> Result<(usize, usize, f64, usize, bool), InferenceError> {
    let out = super::ffmpeg::ffprobe_command()
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
        ])
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffprobe failed on {:?}: {}",
            path,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| InferenceError::Config(format!("ffprobe JSON error: {e}")))?;
    let streams = val
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();
    let v = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|c| c.as_str()) == Some("video"))
        .ok_or_else(|| InferenceError::Config(format!("No video stream in {:?}", path)))?;
    let has_audio = streams
        .iter()
        .any(|s| s.get("codec_type").and_then(|c| c.as_str()) == Some("audio"));
    let w = v.get("width").and_then(|x| x.as_u64()).unwrap_or(1280) as usize;
    let h = v.get("height").and_then(|x| x.as_u64()).unwrap_or(704) as usize;
    let nb = v
        .get("nb_frames")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let fps = v
        .get("r_frame_rate")
        .and_then(|x| x.as_str())
        .map(|s| {
            if let Some((n, d)) = s.split_once('/') {
                let nf: f64 = n.parse().unwrap_or(24.0);
                let df: f64 = d.parse().unwrap_or(1.0);
                if df > 0.0 { nf / df } else { 24.0 }
            } else {
                s.parse().unwrap_or(24.0)
            }
        })
        .unwrap_or(24.0);
    Ok((w, h, fps, nb, has_audio))
}

fn decode_all_rgb24(path: &Path, w: usize, h: usize) -> Result<Vec<Vec<u8>>, InferenceError> {
    let mut child = super::ffmpeg::ffmpeg_command()
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("scale={w}:{h}:flags=lanczos,setsar=1"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdout = child.stdout.take().expect("stdout");
    let frame_bytes = w * h * 3;
    let mut frames = Vec::new();
    loop {
        let mut buf = vec![0u8; frame_bytes];
        let mut filled = 0;
        while filled < frame_bytes {
            let n = stdout.read(&mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < frame_bytes {
            break;
        }
        frames.push(buf);
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg RGB24 decode failed on {:?}",
            path
        )));
    }
    Ok(frames)
}

/// Bilinearly resizes an RGB24 sub-rectangle `(x0, y0, sw, sh)` from `src (img_w x img_h)` into `dst (dw x dh)`.
fn crop_and_resize_rgb(
    src: &[u8],
    img_w: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for dy in 0..dh {
        let fy = ((dy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y_lo = fy.floor() as usize;
        let y_hi = (y_lo + 1).min(sh - 1);
        let wy = fy - y_lo as f32;
        for dx in 0..dw {
            let fx = ((dx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x_lo = fx.floor() as usize;
            let x_hi = (x_lo + 1).min(sw - 1);
            let wx = fx - x_lo as f32;

            let i00 = ((y0 + y_lo) * img_w + (x0 + x_lo)) * 3;
            let i10 = ((y0 + y_lo) * img_w + (x0 + x_hi)) * 3;
            let i01 = ((y0 + y_hi) * img_w + (x0 + x_lo)) * 3;
            let i11 = ((y0 + y_hi) * img_w + (x0 + x_hi)) * 3;
            let di = (dy * dw + dx) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - wx) + src[i10 + c] as f32 * wx;
                let bot = src[i01 + c] as f32 * (1.0 - wx) + src[i11 + c] as f32 * wx;
                out[di + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Blends a refined square crop (`crop_w x crop_h`) back into `dst (img_w x img_h)` at `(x0, y0, bw, bh)`
/// using a smooth cosine-feathered elliptical mask.
pub fn composite_feathered_ellipse(
    dst: &mut [u8],
    img_w: usize,
    refined_crop: &[u8],
    crop_w: usize,
    crop_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    inner_ratio: f32,
) {
    let inner = inner_ratio.clamp(0.25, 0.92);
    let sx_scale = crop_w as f32 / bw as f32;
    let sy_scale = crop_h as f32 / bh as f32;
    let half_w = bw as f32 * 0.5;
    let half_h = bh as f32 * 0.5;

    for by in 0..bh {
        let ny = ((by as f32 + 0.5) - half_h) / half_h;
        let fy = ((by as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (crop_h - 1) as f32);
        let y_lo = fy.floor() as usize;
        let y_hi = (y_lo + 1).min(crop_h - 1);
        let wy = fy - y_lo as f32;

        for bx in 0..bw {
            let nx = ((bx as f32 + 0.5) - half_w) / half_w;
            let r = (nx * nx + ny * ny).sqrt();
            if r >= 1.0 {
                continue;
            }
            let alpha = if r <= inner {
                1.0f32
            } else {
                let u = ((r - inner) / (1.0 - inner)).clamp(0.0, 1.0);
                0.5 * (1.0 + (std::f32::consts::PI * u).cos())
            };

            let fx = ((bx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (crop_w - 1) as f32);
            let x_lo = fx.floor() as usize;
            let x_hi = (x_lo + 1).min(crop_w - 1);
            let wx = fx - x_lo as f32;

            let i00 = (y_lo * crop_w + x_lo) * 3;
            let i10 = (y_lo * crop_w + x_hi) * 3;
            let i01 = (y_hi * crop_w + x_lo) * 3;
            let i11 = (y_hi * crop_w + x_hi) * 3;
            let di = ((y0 + by) * img_w + (x0 + bx)) * 3;
            for c in 0..3 {
                let top = refined_crop[i00 + c] as f32 * (1.0 - wx) + refined_crop[i10 + c] as f32 * wx;
                let bot = refined_crop[i01 + c] as f32 * (1.0 - wx) + refined_crop[i11 + c] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                let orig = dst[di + c] as f32;
                dst[di + c] = (orig * (1.0 - alpha) + val * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn encode_rgb24_mp4(
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    fps: f64,
    audio_source: Option<&Path>,
    out_mp4: &Path,
) -> Result<(), InferenceError> {
    let mut cmd = super::ffmpeg::ffmpeg_command();
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &format!("{fps:.6}"),
        "-i",
        "pipe:0",
    ]);
    if let Some(asrc) = audio_source {
        cmd.arg("-i").arg(asrc).args(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]);
    } else {
        cmd.args(["-map", "0:v:0", "-an"]);
    }
    cmd.args([
        "-fps_mode",
        "cfr",
        "-r",
        &format!("{fps:.6}"),
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ])
    .arg(out_mp4);

    let mut child = cmd.stdin(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    {
        let mut stdin = child.stdin.take().expect("stdin");
        for f in frames {
            stdin.write_all(f)?;
        }
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(InferenceError::Config(format!(
            "H3 Face Fix ffmpeg encode failed for {:?}",
            out_mp4
        )));
    }
    Ok(())
}

pub struct H3FaceFixPipeline {
    pub config: FaceFixConfig,
}

impl H3FaceFixPipeline {
    pub fn new(config: FaceFixConfig) -> Self {
        Self { config }
    }

    pub fn refine_video(
        &self,
        source_video: &Path,
        output_video: &Path,
        models_dir_override: Option<&Path>,
    ) -> Result<FaceFixResult, InferenceError> {
        let t0 = Instant::now();
        let models_dir = models_dir_override
            .map(PathBuf::from)
            .unwrap_or_else(|| ModelStore::default_dir().join("minimax-h3"));

        let (src_w, src_h, fps, _nb_hint, has_audio) = probe_video(source_video)?;
        let mut src_frames = decode_all_rgb24(source_video, src_w, src_h)?;
        let total_frames = src_frames.len();
        if total_frames == 0 {
            return Err(InferenceError::Config("Source video has 0 frames".to_string()));
        }

        let f_start = self
            .config
            .start_sec
            .map(|s| ((s * fps).round() as usize).min(total_frames - 1))
            .unwrap_or(0);
        let f_end = self
            .config
            .end_sec
            .map(|s| ((s * fps).round() as usize).clamp(f_start + 1, total_frames))
            .unwrap_or(total_frames);
        let window_len = f_end - f_start;

        let crop_sz = ((self.config.crop_size / 32) * 32).clamp(256, 768);
        let end_box = self.config.end_box.unwrap_or(self.config.start_box);

        let mut tracked_rects = Vec::with_capacity(window_len);
        let mut crop_frames = Vec::with_capacity(window_len);
        for i in 0..window_len {
            let t = if window_len > 1 {
                i as f32 / (window_len - 1) as f32
            } else {
                0.0
            };
            let b = self.config.start_box.lerp(end_box, t);
            let rect = b.to_pixel_rect(src_w, src_h);
            tracked_rects.push(rect);
            crop_frames.push(crop_and_resize_rgb(
                &src_frames[f_start + i],
                src_w,
                rect.0,
                rect.1,
                rect.2,
                rect.3,
                crop_sz,
                crop_sz,
            ));
        }

        let tmp_dir = output_video
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!(".h3_facefix_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir)?;
        let crop_init_mp4 = tmp_dir.join("crop_init.mp4");
        let crop_refined_mp4 = tmp_dir.join("crop_refined.mp4");
        encode_rgb24_mp4(&crop_frames, crop_sz, crop_sz, fps, None, &crop_init_mp4)?;

        // Use Base Ref2VA (`res_multistep`, NO Turbo LoRA!) for partial-noise V2V:
        // step-distilled Turbo LoRAs expect `sigma_0 = 1.0` and cause severe oversaturation when
        // started mid-trajectory, whereas Base Ref2VA is a continuous flow-matching velocity field.
        let mut loras: Vec<LoraSpec> = Vec::new();
        if self.config.use_anime_lora {
            let anime = models_dir.join("loras").join("h3_anime_lora.safetensors");
            if anime.exists() {
                loras.push(LoraSpec::full(anime, 0.35));
            }
        }

        let ref_imgs = vec![self.config.reference_image_path.clone()];
        let dur_secs = window_len as f64 / fps;
        let v2v_prompt = if self.config.prompt.trim().is_empty() {
            "subject_definitions:\n- Character (<Picture 1>): exact character face, eyes, hair, and facial markings from <Picture 1>.\n\nsummary:\nCrisp close-up portrait refinement preserving exact pose, head angle, expression, and motion while restoring razor-sharp eyes, clean ink linework, and facial identity matching <Picture 1>.\n\nretention_analysis:\n- <Picture 1>: fully_preserved (exact facial structure, eyes, hair, and markings).\n\ndetailed_description:\n[Shot 1] Close-up 2D anime portrait matching <Picture 1> with clean crisp black ink linework, symmetrical expressive eyes, smooth cel shading, and faithful character identity.\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A".to_string()
        } else {
            self.config.prompt.clone()
        };

        println!(
            "[H3 Face Fix] Refining {} frames ({}..{}) at {}x{}, denoise={:.2}, steps={}, loras={}",
            window_len,
            f_start,
            f_end,
            crop_sz,
            crop_sz,
            self.config.denoise_strength,
            self.config.steps,
            loras.len()
        );

        generate_minimax_h3_video_with_options(
            &v2v_prompt,
            &models_dir,
            &crop_refined_mp4,
            crop_sz,
            crop_sz,
            self.config.steps,
            dur_secs,
            false,
            0,
            MiniMaxChainedOptions {
                reference_image_paths: Some(&ref_imgs),
                init_video_path: Some(&crop_init_mp4),
                denoise_strength: Some(self.config.denoise_strength),
                loras: if loras.is_empty() { None } else { Some(&loras) },
                video_shift: Some(self.config.video_shift),
                audio_shift: Some(3.0),
                sampler: Some(MiniMaxSampler::ResMultistep),
                seed: self.config.seed,
                ..Default::default()
            },
        )
        .map_err(|e| InferenceError::Config(format!("H3 Face Fix V2V failed: {e}")))?;

        let refined_frames = decode_all_rgb24(&crop_refined_mp4, crop_sz, crop_sz)?;
        let n_blend = refined_frames.len().min(window_len);
        for i in 0..n_blend {
            let (x0, y0, bw, bh) = tracked_rects[i];
            composite_feathered_ellipse(
                &mut src_frames[f_start + i],
                src_w,
                &refined_frames[i],
                crop_sz,
                crop_sz,
                x0,
                y0,
                bw,
                bh,
                self.config.feather_inner_ratio,
            );
        }

        encode_rgb24_mp4(
            &src_frames,
            src_w,
            src_h,
            fps,
            if has_audio { Some(source_video) } else { None },
            output_video,
        )?;
        let _ = std::fs::remove_dir_all(&tmp_dir);

        Ok(FaceFixResult {
            output_path: output_video.to_path_buf(),
            width: src_w,
            height: src_h,
            total_frames,
            refined_frames: n_blend,
            fps,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_box_lerp_and_pixel_rect() {
        let a = NormBox { cx: 0.5, cy: 0.2, w: 0.2, h: 0.3 };
        let b = NormBox { cx: 0.5, cy: 0.3, w: 0.4, h: 0.5 };
        let mid = a.lerp(b, 0.5);
        assert!((mid.cy - 0.25).abs() < 1e-5);
        assert!((mid.w - 0.30).abs() < 1e-5);
        let (x0, y0, bw, bh) = mid.to_pixel_rect(1280, 704);
        assert_eq!(bw % 2, 0);
        assert_eq!(bh % 2, 0);
        assert!(x0 + bw <= 1280);
        assert!(y0 + bh <= 704);
    }

    #[test]
    fn test_composite_feathered_ellipse_center_vs_corner() {
        let mut dst = vec![10u8; 64 * 64 * 3];
        let crop = vec![210u8; 32 * 32 * 3];
        composite_feathered_ellipse(&mut dst, 64, &crop, 32, 32, 16, 16, 32, 32, 0.5);
        // Exact center (32, 32) -> 100% refined (210)
        let center = (32 * 64 + 32) * 3;
        assert_eq!(dst[center], 210);
        // Corner of bounding box (16, 16) -> outside ellipse (r = sqrt(2) > 1), untouched (10)
        let corner = (16 * 64 + 16) * 3;
        assert_eq!(dst[corner], 10);
    }
}
