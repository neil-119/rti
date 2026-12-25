use std::path::{Path, PathBuf};

use crate::gateway::ControlPlane;
use crate::inference::ffmpeg::{resolve_ffmpeg_bin, resolve_repo_relative_dir};
use crate::model_store::{ModelManifest, ModelStore};

pub(crate) fn canonical_store_model_id(safe_model_id: &str) -> &str {
    match safe_model_id {
        m if m == "minimax-h3"
            || m.starts_with("minimax-h3-fl2va")
            || m.starts_with("minimax-h3-ref2va")
            || m.starts_with("minimax-h3-pi")
            || m.starts_with("pi-h3")
            || m == "minimax-h3-fl2va-int8.safetensors"
            || m == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            || m == "minimax-h3-ref2va-int8.safetensors"
            || m == "minimax-h3-pi-2step-dwd-int8.safetensors"
            || m == "minimax-h3-pi-4step-dwd-int8.safetensors" =>
        {
            "minimax-h3"
        }
        m if m.starts_with("minimax-h3-fastvideo") || m.contains("fastvideo") => "minimax-h3-fastvideo",
        m if m.starts_with("ace-music") || m.contains("acemusic") => "ace-music-v1-flash",
        m if m.starts_with("ace-step") || m.contains("acestep") => "ace-step-1.5",
        m if m.starts_with("seedvr2") || m.contains("seedvr2") => "seedvr2",
        m if m.starts_with("span")
            || m.contains("spanimation")
            || m.contains("anisd")
            || m.contains("animesharp")
            || m.contains("rcan") => "span",
        m if m.starts_with("sensenova") || m.contains("sensenova") => "sensenova-u1.6-8b-mot",
        m if m.starts_with("ming-3.0-tts") || m == "ming-tts" => "ming-3.0-tts-0.5b",
        m if m.starts_with("wan-2.1") => "wan-2.1",
        m if m.starts_with("ltx-video") => "ltx-video",
        other => other,
    }
}

pub(crate) fn resolve_model_manifest(
    store: &ModelStore,
    safe_model_id: &str,
    store_model_id: &str,
    quant_id: Option<&str>,
) -> ModelManifest {
    if let Ok(mut discovered) = store.inspect_model(store_model_id) {
        if let Some(target_q) = quant_id {
            discovered.safetensor_files = discovered.files_for_quant(Some(target_q));
            discovered.active_quant = Some(target_q.to_string());
        }
        return discovered;
    }

    let filename = if store_model_id == "ace-music-v1-flash" {
        "dit/weights.safetensors"
    } else if store_model_id == "ace-step-1.5" {
        "acestep_v15_turbo.safetensors"
    } else if store_model_id == "seedvr2" {
        "seedvr2_3b_int8_convrot.safetensors"
    } else if store_model_id == "span" {
        "2x_ModernSpanimationV1.safetensors"
    } else if store_model_id == "sensenova-u1.6-8b-mot" {
        "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"
    } else if store_model_id.contains("ming") || store_model_id.contains("tts") {
        "model.safetensors"
    } else if safe_model_id.contains("ref2va") {
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    } else {
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    };

    let candidate_env_dir = ModelStore::default_dir().join(store_model_id);
    let candidate_env = candidate_env_dir.join(filename);
    let (resolved_dir, model_file) = if candidate_env.exists() {
        (candidate_env_dir, candidate_env)
    } else if let Some(repo_models) = resolve_repo_relative_dir("models") {
        let repo_dir = repo_models.join(store_model_id);
        let repo_file = repo_dir.join(filename);
        (repo_dir, repo_file)
    } else {
        (candidate_env_dir, candidate_env)
    };

    let safetensor_files = if model_file.exists() {
        vec![model_file]
    } else {
        Vec::new()
    };

    ModelManifest {
        model_id: store_model_id.to_string(),
        directory: resolved_dir,
        safetensor_files,
        total_bytes: 0,
        available_quants: Vec::new(),
        active_quant: quant_id.map(|s| s.to_string()),
        is_valid: true,
    }
}

pub(crate) fn resolve_ming_manifest(store: &ModelStore) -> ModelManifest {
    store.inspect_model("ming-3.0-tts-0.5b").unwrap_or_else(|_| {
        let ming_dir = ModelStore::default_dir().join("ming-3.0-tts-0.5b");
        let env_file = ming_dir.join("model.safetensors");
        let (resolved_dir, model_file) = if env_file.exists() {
            (ming_dir, env_file)
        } else if let Some(repo_models) = resolve_repo_relative_dir("models") {
            let repo_dir = repo_models.join("ming-3.0-tts-0.5b");
            let repo_file = repo_dir.join("model.safetensors");
            (repo_dir, repo_file)
        } else {
            (ming_dir, env_file)
        };
        let safetensor_files = if model_file.exists() {
            vec![model_file]
        } else {
            Vec::new()
        };
        ModelManifest {
            model_id: "ming-3.0-tts-0.5b".to_string(),
            directory: resolved_dir,
            safetensor_files,
            total_bytes: 0,
            available_quants: Vec::new(),
            active_quant: Some("bf16".into()),
            is_valid: true,
        }
    })
}

pub(crate) async fn resolve_enclave_asset(
    plane: &dyn ControlPlane,
    enclave_dir: &Path,
    raw: &str,
) -> Option<String> {
    let raw_trimmed = raw.trim();
    if raw_trimmed.is_empty() {
        return None;
    }

    // 1. Direct Base64 Data URI from web browser upload
    if raw_trimmed.starts_with("data:image/") {
        if let Some(comma_pos) = raw_trimmed.find(',') {
            let header = &raw_trimmed[..comma_pos];
            let base64_data = &raw_trimmed[comma_pos + 1..];
            let ext = if header.contains("png") {
                "png"
            } else if header.contains("jpeg") || header.contains("jpg") {
                "jpg"
            } else if header.contains("webp") {
                "webp"
            } else {
                "png"
            };
            use base64::Engine;
            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(base64_data.trim()) {
                if bytes.len() <= 20 * 1024 * 1024 {
                    use sha2::{Digest, Sha256};
                    let hash = format!("{:x}", Sha256::digest(&bytes));
                    let safe_name = format!("upload_{}.{}", &hash[..16], ext);
                    if let Ok(dest_path) = crate::enclave::resolve_safe_path(enclave_dir, &safe_name) {
                        if !dest_path.exists() {
                            let _ = std::fs::write(&dest_path, &bytes);
                        }
                        if dest_path.is_file() {
                            return Some(dest_path.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }
        return None;
    }

    let is_http = raw_trimmed.starts_with("http://") || raw_trimmed.starts_with("https://");
    if !is_http && raw_trimmed.contains("..") {
        return None;
    }

    let cleaned = raw_trimmed
        .strip_prefix("/assets/")
        .unwrap_or(raw_trimmed)
        .split('?')
        .next()
        .unwrap_or(raw_trimmed);
    let file_name = Path::new(cleaned).file_name().and_then(|n| n.to_str()).unwrap_or("");

    // 2. Named asset resolution within enclave_dir or repo static asset folders
    for candidate_rel in [cleaned, file_name] {
        if candidate_rel.is_empty() {
            continue;
        }
        if let Ok(safe_path) = crate::enclave::resolve_safe_path(enclave_dir, candidate_rel) {
            if safe_path.is_file() {
                return Some(safe_path.to_string_lossy().to_string());
            }

            let candidate_file = safe_path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if crate::enclave::is_allowed_media_file(candidate_file) {
                let candidates = [
                    crate::enclave::get_standalone_asset_path(candidate_rel),
                    resolve_repo_relative_dir("server/static/assets").map(|d| d.join(candidate_rel)),
                    resolve_repo_relative_dir("sample_output").map(|d| d.join(candidate_rel)),
                ];
                for src in candidates.into_iter().flatten() {
                    if src.is_file() && std::fs::copy(&src, &safe_path).is_ok() {
                        println!("[Runner Enclave] Staged bundled asset {:?} -> {:?}", src, safe_path);
                        return Some(safe_path.to_string_lossy().to_string());
                    }
                }
            }
        }
    }

    // 3. Fallback: download asset via authenticated ControlPlane
    if crate::enclave::is_allowed_media_file(file_name) {
        if let Ok(downloaded) = plane.download_asset(raw_trimmed, enclave_dir).await {
            println!(
                "[Runner Enclave] Downloaded server asset '{}' -> {:?}",
                raw_trimmed, downloaded
            );
            return Some(downloaded.to_string_lossy().to_string());
        }
    }

    None
}

fn mux_speech_only(ffmpeg_bin: &str, raw_video: &Path, speech_wav: &Path, out_path: &Path) -> bool {
    let output = std::process::Command::new(ffmpeg_bin)
        .args([
            "-nostdin",
            "-y",
            "-i",
            raw_video.to_str().unwrap_or(""),
            "-i",
            speech_wav.to_str().unwrap_or(""),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            out_path.to_str().unwrap_or(""),
        ])
        .output();
    output.map(|o| o.status.success() && out_path.exists()).unwrap_or(false)
}

pub(crate) fn mux_video_with_speech(
    raw_video: &Path,
    speech_wav: &Path,
    out_path: &Path,
    video_ambient_audio: bool,
) -> bool {
    let ffmpeg_bin = resolve_ffmpeg_bin();
    if video_ambient_audio {
        let mix_out = std::process::Command::new(&ffmpeg_bin)
            .args([
                "-nostdin",
                "-y",
                "-i",
                raw_video.to_str().unwrap_or(""),
                "-i",
                speech_wav.to_str().unwrap_or(""),
                "-filter_complex",
                "[0:a]volume=0.35[amb];[1:a]volume=1.0[vox];[amb][vox]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                out_path.to_str().unwrap_or(""),
            ])
            .output();
        if let Ok(ref out) = mix_out {
            if out.status.success() && out_path.exists() {
                return true;
            }
        }
    }
    mux_speech_only(&ffmpeg_bin, raw_video, speech_wav, out_path)
}

pub(crate) fn concat_episode_scenes(
    enclave_root: &Path,
    scene_paths: &[PathBuf],
    output_path: &Path,
) -> Result<(), String> {
    let concat_txt = enclave_root.join(format!("concat_{}.txt", uuid::Uuid::new_v4().simple()));
    let mut concat_content = String::new();
    for p in scene_paths {
        let path_str = p.to_string_lossy();
        if path_str.contains('\r') || path_str.contains('\n') {
            continue;
        }
        let escaped = path_str.replace('\\', "/").replace('\'', "'\\''");
        concat_content.push_str(&format!("file '{}'\n", escaped));
    }

    std::fs::write(&concat_txt, &concat_content)
        .map_err(|e| format!("Failed to write concat file: {}", e))?;

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let status = std::process::Command::new(ffmpeg_bin)
        .args([
            "-nostdin",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_txt.to_str().unwrap_or(""),
            "-c",
            "copy",
            output_path.to_str().unwrap_or(""),
        ])
        .status()
        .map_err(|e| format!("FFmpeg execution failed: {}", e));

    let _ = std::fs::remove_file(&concat_txt);
    let status = status?;
    if !status.success() {
        return Err("FFmpeg concat command returned non-zero exit code".to_string());
    }
    if !output_path.exists() {
        return Err("FFmpeg output file was not created".to_string());
    }
    Ok(())
}
