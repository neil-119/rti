use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use super::InferenceError;

/// Resolves the `ffmpeg` binary cleanly across Windows, macOS, and Linux.
/// Precedence:
/// 1. `RTI_FFMPEG_BIN` env override (if non-empty)
/// 2. Windows `C:\bin\ffmpeg.exe` if present
/// 3. Unix `/opt/homebrew/bin/ffmpeg`, `/usr/local/bin/ffmpeg`, `/usr/bin/ffmpeg` if present
/// 4. `"ffmpeg"` on `PATH`
pub fn resolve_ffmpeg_bin() -> String {
    resolve_binary_with_env("RTI_FFMPEG_BIN", "ffmpeg", &[r"C:\bin\ffmpeg.exe"], &[
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ])
}

/// Resolves the `ffprobe` binary cleanly across Windows, macOS, and Linux.
pub fn resolve_ffprobe_bin() -> String {
    resolve_binary_with_env("RTI_FFPROBE_BIN", "ffprobe", &[r"C:\bin\ffprobe.exe"], &[
        "/opt/homebrew/bin/ffprobe",
        "/usr/local/bin/ffprobe",
        "/usr/bin/ffprobe",
    ])
}

fn resolve_binary_with_env(
    env_var: &str,
    default_name: &str,
    windows_candidates: &[&str],
    unix_candidates: &[&str],
) -> String {
    if let Ok(custom) = std::env::var(env_var) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    #[cfg(target_os = "windows")]
    {
        let _ = unix_candidates;
        for candidate in windows_candidates {
            if Path::new(candidate).is_file() {
                return (*candidate).to_string();
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = windows_candidates;
        for candidate in unix_candidates {
            if Path::new(candidate).is_file() {
                return (*candidate).to_string();
            }
        }
    }
    default_name.to_string()
}

/// Builds a `std::process::Command` configured to invoke `ffmpeg`.
pub fn ffmpeg_command() -> Command {
    Command::new(resolve_ffmpeg_bin())
}

/// Builds a `std::process::Command` configured to invoke `ffprobe`.
pub fn ffprobe_command() -> Command {
    Command::new(resolve_ffprobe_bin())
}

fn format_ffmpeg_stderr(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let trimmed = text.trim();
    if trimmed.len() <= 512 {
        trimmed.to_string()
    } else {
        format!("...{}", &trimmed[trimmed.len() - 512..])
    }
}

/// Runs `ffmpeg` with the supplied arguments and checks exit status cleanly.
pub fn run_ffmpeg(args: &[&str]) -> Result<Output, InferenceError> {
    let bin = resolve_ffmpeg_bin();
    let out = Command::new(&bin).args(args).output().map_err(|e| {
        InferenceError::Config(format!("Failed to execute ffmpeg ({}): {}", bin, e))
    })?;
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg ({}) exited with {:?}: {}",
            bin,
            out.status.code(),
            format_ffmpeg_stderr(&out.stderr)
        )));
    }
    Ok(out)
}

/// Runs `ffmpeg` feeding `stdin_bytes` via piped stdin, checking exit status cleanly.
pub fn run_ffmpeg_with_stdin(args: &[&str], stdin_bytes: &[u8]) -> Result<Output, InferenceError> {
    let bin = resolve_ffmpeg_bin();
    let mut child = Command::new(&bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| InferenceError::Config(format!("Failed to spawn ffmpeg ({}): {}", bin, e)))?;

    let write_res = if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_bytes)
    } else {
        Ok(())
    };
    let out = child.wait_with_output().map_err(|e| {
        InferenceError::Config(format!("Failed waiting for ffmpeg ({}): {}", bin, e))
    })?;
    if let Err(err) = write_res {
        return Err(InferenceError::Config(format!(
            "Failed writing stdin to ffmpeg ({}): {}; stderr={}",
            bin,
            err,
            format_ffmpeg_stderr(&out.stderr)
        )));
    }
    if !out.status.success() {
        return Err(InferenceError::Config(format!(
            "ffmpeg ({}) exited with {:?}: {}",
            bin,
            out.status.code(),
            format_ffmpeg_stderr(&out.stderr)
        )));
    }
    Ok(out)
}

/// Probes actual media duration in seconds via `ffprobe`, returning `None` if unavailable.
pub fn probe_media_duration_secs(media_path: &Path) -> Option<f64> {
    let path_str = media_path.to_str()?;
    let out = ffprobe_command()
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val = String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().ok()?;
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

/// Resolves relative media candidates without hardcoding machine-specific repository paths.
pub fn resolve_repo_relative_dir(rel: &str) -> Option<PathBuf> {
    for prefix in [".", "..", "../..", "../../.."] {
        let candidate = Path::new(prefix).join(rel);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_resolve_ffmpeg_and_ffprobe_env_override() {
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_ff = std::env::var("RTI_FFMPEG_BIN").ok();
        let prev_fp = std::env::var("RTI_FFPROBE_BIN").ok();

        std::env::set_var("RTI_FFMPEG_BIN", "/custom/bin/my-ffmpeg");
        std::env::set_var("RTI_FFPROBE_BIN", "/custom/bin/my-ffprobe");
        assert_eq!(resolve_ffmpeg_bin(), "/custom/bin/my-ffmpeg");
        assert_eq!(resolve_ffprobe_bin(), "/custom/bin/my-ffprobe");

        if let Some(v) = prev_ff {
            std::env::set_var("RTI_FFMPEG_BIN", v);
        } else {
            std::env::remove_var("RTI_FFMPEG_BIN");
        }
        if let Some(v) = prev_fp {
            std::env::set_var("RTI_FFPROBE_BIN", v);
        } else {
            std::env::remove_var("RTI_FFPROBE_BIN");
        }
    }

    #[test]
    fn test_format_ffmpeg_stderr_truncates_safely() {
        let long = "x".repeat(800);
        let formatted = format_ffmpeg_stderr(long.as_bytes());
        assert!(formatted.starts_with("..."));
        assert_eq!(formatted.len(), 515);
        assert_eq!(format_ffmpeg_stderr(b"  short err \n"), "short err");
    }

    #[test]
    fn test_probe_media_duration_returns_none_for_missing_file() {
        let missing = std::env::temp_dir().join("rti_definitely_missing_media_12345.mp4");
        assert!(probe_media_duration_secs(&missing).is_none());
    }
}
