use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use candle_core::Result as CandleResult;

use crate::inference::ffmpeg::{resolve_ffmpeg_bin, resolve_ffprobe_bin};
use crate::inference::ProgressUpdate;

use super::types::MAX_REF_AUDIO_SECS;

pub(crate) fn validate_enclave_media_path(input_path: &Path) -> CandleResult<&str> {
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
    let output = Command::new(resolve_ffprobe_bin())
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
    let output = Command::new(resolve_ffmpeg_bin())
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
/// interleaved 32 kHz stereo `f32` PCM (`<= MAX_REF_AUDIO_SECS`).
pub(crate) fn decode_audio_32k_stereo(input_path: &Path, max_secs: f64) -> CandleResult<Vec<f32>> {
    let input_str = validate_enclave_media_path(input_path)?;
    let max_arg = format!("{:.3}", max_secs.clamp(0.1, MAX_REF_AUDIO_SECS));
    let output = Command::new(resolve_ffmpeg_bin())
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

/// Multiplexes decoded RGB24 frames and optional 32 kHz stereo PCM audio into H.264 + AAC MP4.
pub(crate) fn encode_mp4_from_rgb_and_audio(
    output_mp4: &Path,
    width: usize,
    height: usize,
    decoded_frames: usize,
    rgb_u8_flat: &[u8],
    audio_pcm: Option<&[f32]>,
    on_progress: Option<&dyn Fn(ProgressUpdate)>,
    total_steps: usize,
) -> CandleResult<()> {
    if let Some(parent) = output_mp4.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let size_arg = format!("{}x{}", width, height);
    let audio_temp_path = output_mp4.with_extension("pcm.tmp");
    if let Some(pcm) = audio_pcm {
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

    let mut ffmpeg_cmd = Command::new(&ffmpeg_bin);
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
            let _ = Command::new(&ffmpeg_bin)
                .args(["-y", "-i", mp4_str, "-vf", "fps=3", frame_str])
                .output();
        }
    }

    Ok(())
}
