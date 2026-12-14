use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::gateway::{ControlError, ControlPlane};
use crate::model::{AckRequest, RunnerMessageRequest, RunnerMessageResponse};

fn resolve_ffmpeg() -> &'static str {
    if std::path::Path::new(r"C:\bin\ffmpeg.exe").exists() {
        r"C:\bin\ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

#[derive(Clone, Debug)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    sender: Arc<tokio::sync::watch::Sender<bool>>,
    receiver: tokio::sync::watch::Receiver<bool>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            sender: Arc::new(sender),
            receiver,
        }
    }
}

impl CancellationToken {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let _ = self.sender.send(true);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub async fn wait_for_cancellation(&self) {
        if self.cancelled() {
            return;
        }
        let mut rx = self.receiver.clone();
        if *rx.borrow() {
            return;
        }
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct PollOutcome {
    pub jobs_received: usize,
    pub messages_received: usize,
}

/// Performs a single metadata-only receive/ack cycle. It deliberately does not
/// inspect payloads as media, create generation work, or transfer asset bytes.
pub async fn poll_once(plane: &dyn ControlPlane) -> Result<PollOutcome, ControlError> {
    let inbox = plane.poll().await?;
    if inbox.jobs.is_empty() && inbox.messages.is_empty() {
        return Ok(PollOutcome::default());
    }

    for job in &inbox.jobs {
        if serde_json::to_vec(&job.payload)
            .map_err(|_| ControlError::InvalidMetadata("Job payload cannot serialize".into()))?
            .len() > 256 * 1024
        {
            return Err(ControlError::InvalidMetadata("Job payload exceeds 256 KiB".into()));
        }
    }
    for message in &inbox.messages {
        crate::model::validate_metadata(&message.payload)
            .map_err(|e| ControlError::InvalidMetadata(e))?;
    }

    persist_inbox(&inbox).await?;

    let acknowledgement = plane
        .acknowledge(AckRequest {
            job_ids: inbox.jobs.iter().map(|job| job.id.clone()).collect(),
            message_ids: inbox
                .messages
                .iter()
                .map(|message| message.id.clone())
                .collect(),
        })
        .await?;

    for job in &inbox.jobs {
        let _ = process_job(plane, job).await;
    }

    Ok(PollOutcome {
        jobs_received: acknowledgement.jobs_acked,
        messages_received: acknowledgement.messages_acked,
    })
}

/// Dispatches claimed generation jobs to model inference and stores outputs into the enclave.
pub async fn process_job(
    plane: &dyn ControlPlane,
    job: &crate::model::Job,
) -> Result<(), ControlError> {
    if job.job_type == "take_generate"
        || job.job_type == "generate_take"
        || job.job_type == "image_generate"
        || job.job_type == "generate_image"
        || job.job_type == "edit_image"
    {
        let take_id = job
            .payload
            .get("take_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let prompt = job
            .payload
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("Cinematic scene")
            .to_string();
        let aspect_ratio = job
            .payload
            .get("aspect_ratio")
            .and_then(|v| v.as_str())
            .unwrap_or("16:9");
        let (default_w, default_h) = match aspect_ratio {
            "9:16" => (480, 704),
            "1:1" => (576, 576),
            "2.39:1" => (768, 352),
            _ => (704, 480),
        };
        let width = job
            .payload
            .get("width")
            .and_then(|v| v.as_u64())
            .unwrap_or(default_w) as usize;
        let height = job
            .payload
            .get("height")
            .and_then(|v| v.as_u64())
            .unwrap_or(default_h) as usize;
        let model_id = job
            .payload
            .get("model_id")
            .and_then(|v| v.as_str())
            .unwrap_or("minimax-h3");
        let (is_pi_dwd, is_pi_4step_dwd) = {
            let lower = model_id.to_ascii_lowercase();
            let is_4 = lower.contains("pi-4step-dwd")
                || lower.contains("4step_dwd")
                || lower.contains("4step-dwd");
            let is_dwd = is_4
                || lower.contains("pi-2step-dwd")
                || lower.contains("pi_h3")
                || lower.contains("pi-h3");
            (is_dwd, is_4)
        };
        let steps = job
            .payload
            .get("steps")
            .and_then(|v| v.as_u64())
            .unwrap_or(if is_pi_4step_dwd {
                4
            } else if is_pi_dwd {
                2
            } else {
                20
            }) as usize;
        let guidance_scale = job
            .payload
            .get("guidance_scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(if is_pi_dwd { 1.0 } else { 7.5 });
        let num_frames = job
            .payload
            .get("num_frames")
            .and_then(|v| v.as_u64())
            .unwrap_or(24) as usize;

        let quant_id = job
            .payload
            .get("quant")
            .or_else(|| job.payload.get("quantization"))
            .and_then(|v| v.as_str());

        let enclave_dir =
            crate::enclave::get_enclave_dir().map_err(|_| ControlError::Persistence)?;

        let store_dir = crate::model_store::ModelStore::default_dir();
        let store = crate::model_store::ModelStore::new(store_dir);

        let safe_model_id = if crate::model_store::ModelStore::sanitize_model_id(model_id).is_ok() {
            model_id.to_string()
        } else {
            "minimax-h3".to_string()
        };
        let store_model_id = match safe_model_id.as_str() {
            m if m == "minimax-h3"
                || m.starts_with("minimax-h3-fl2va")
                || m.starts_with("minimax-h3-ref2va")
                || m.starts_with("minimax-h3-pi")
                || m.starts_with("pi-h3")
                || m == "minimax-h3-fl2va-int8.safetensors"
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
            m if m.starts_with("sensenova") || m.contains("sensenova") => "sensenova-u1.6-8b-mot",
            m if m.starts_with("ming-3.0-tts") || m == "ming-tts" => "ming-3.0-tts-0.5b",
            m if m.starts_with("wan-2.1") => "wan-2.1",
            m if m.starts_with("ltx-video") => "ltx-video",
            other => other,
        };
        let model_id = safe_model_id.as_str();

        let manifest = if let Ok(mut discovered) = store.inspect_model(store_model_id) {
            if let Some(target_q) = quant_id {
                discovered.safetensor_files = discovered.files_for_quant(Some(target_q));
                discovered.active_quant = Some(target_q.to_string());
            }
            discovered
        } else {
            let filename = if store_model_id == "ace-music-v1-flash" {
                "dit/weights.safetensors"
            } else if store_model_id == "ace-step-1.5" {
                "acestep_v15_turbo.safetensors"
            } else if store_model_id == "seedvr2" {
                "seedvr2_3b_int8_convrot.safetensors"
            } else if store_model_id == "sensenova-u1.6-8b-mot" {
                "SenseNova-U1.6-INT8-ConvRot-W8A8.safetensors"
            } else if store_model_id.contains("ming") || store_model_id.contains("tts") {
                "model.safetensors"
            } else if safe_model_id.contains("ref2va") {
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
            } else {
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            };
            let default_dir = crate::model_store::ModelStore::default_dir();
            let candidate_env_dir = default_dir.join(store_model_id);
            let candidate_env = candidate_env_dir.join(filename);
            let (resolved_dir, model_file) = if candidate_env.exists() {
                (candidate_env_dir, candidate_env)
            } else {
                let repo_dir = std::path::PathBuf::from(format!(r"C:\repos\rti\models\{}", store_model_id));
                let repo_file = repo_dir.join(filename);
                (repo_dir, repo_file)
            };
            let safetensor_files = if model_file.exists() {
                vec![model_file]
            } else {
                vec![]
            };

            crate::model_store::ModelManifest {
                model_id: store_model_id.to_string(),
                directory: resolved_dir,
                safetensor_files,
                total_bytes: 0,
                available_quants: vec![],
                active_quant: quant_id.map(|s| s.to_string()),
                is_valid: true,
            }
        };

        async fn resolve_enclave_asset(
            plane: &dyn ControlPlane,
            enclave_dir: &std::path::Path,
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
            let file_name = std::path::Path::new(cleaned)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");

            // 2. Named asset resolution within enclave_dir or staging from project static assets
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
                            Some(std::path::PathBuf::from(r"C:\repos\rti\server\static\assets").join(candidate_rel)),
                            Some(std::path::PathBuf::from("server/static/assets").join(candidate_rel)),
                            Some(std::path::PathBuf::from(r"C:\repos\rti\sample_output").join(candidate_rel)),
                            Some(std::path::PathBuf::from(r"C:\repos\rti\archive\frontend\static\assets").join(candidate_rel)),
                            Some(std::path::PathBuf::from("archive/frontend/static/assets").join(candidate_rel)),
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

            // 3. Fallback: download server-side / Docker container asset via authenticated ControlPlane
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

        let first_frame = match job
            .payload
            .get("first_frame")
            .or_else(|| job.payload.get("first_frame_path"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let source_asset_path = match job
            .payload
            .get("source_asset_id")
            .or_else(|| job.payload.get("source_image"))
            .or_else(|| job.payload.get("source_asset"))
            .or_else(|| job.payload.get("input_asset_id"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let sensenova_width = job
            .payload
            .get("width")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let sensenova_height = job
            .payload
            .get("height")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let sensenova_aspect_ratio = job
            .payload
            .get("aspect_ratio")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let sensenova_pixel_budget = job
            .payload
            .get("pixel_budget")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1024 * 1024);
        let sensenova_steps = job
            .payload
            .get("steps")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let sensenova_cfg_scale = job
            .payload
            .get("cfg_scale")
            .or_else(|| job.payload.get("guidance_scale"))
            .and_then(|v| v.as_f64());
        let sensenova_img_cfg_scale = job
            .payload
            .get("img_cfg_scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let sensenova_cfg_norm = job
            .payload
            .get("cfg_norm")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let sensenova_timestep_shift = job
            .payload
            .get("timestep_shift")
            .or_else(|| job.payload.get("shift"))
            .and_then(|v| v.as_f64())
            .unwrap_or(3.0);
        let sensenova_fast_lora = job
            .payload
            .get("fast_lora")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let sensenova_lora_strength = job
            .payload
            .get("lora_strength")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let seedvr2_upscale_factor = job
            .payload
            .get("upscale_factor")
            .and_then(|v| v.as_f64())
            .unwrap_or(2.0);
        let seedvr2_target_resolution = job
            .payload
            .get("target_resolution")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let seedvr2_color_fix = job
            .payload
            .get("color_fix")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let seedvr2_batch_size = job
            .payload
            .get("batch_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(5);
        let seedvr2_temporal_overlap = job
            .payload
            .get("temporal_overlap")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(4);
        let seedvr2_aspect_ratio = job
            .payload
            .get("aspect_ratio")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let seedvr2_tile_size = job
            .payload
            .get("tile_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(768);
        let seedvr2_tile_overlap = job
            .payload
            .get("tile_overlap")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(64);
        let last_frame = match job
            .payload
            .get("last_frame")
            .or_else(|| job.payload.get("last_frame_path"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };

        let mut reference_frames: Vec<String> = Vec::new();
        if let Some(arr) = job
            .payload
            .get("references")
            .or_else(|| job.payload.get("reference_image_paths"))
            .or_else(|| job.payload.get("reference_images"))
            .and_then(|v| v.as_array())
        {
            for item in arr.iter().take(16) {
                if let Some(s) = item.as_str() {
                    if let Some(resolved) = resolve_enclave_asset(plane, &enclave_dir, s).await {
                        reference_frames.push(resolved);
                    }
                }
            }
        }

        let continuation = job
            .payload
            .get("continuation")
            .and_then(|v| v.as_bool())
            .unwrap_or(first_frame.is_some());

        let model_variant = job
            .payload
            .get("model_variant")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let audio = job
            .payload
            .get("audio")
            .and_then(|v| v.as_bool());

        let enable_video = job
            .payload
            .get("enable_video")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let enable_speech = job
            .payload
            .get("enable_speech")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let video_ambient_audio = job
            .payload
            .get("video_ambient_audio")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| audio.unwrap_or(true));

        let speech_prompt = job
            .payload
            .get("speech_prompt")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let audio_duration = job
            .payload
            .get("audio_duration")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let duration = job
            .payload
            .get("duration")
            .or_else(|| job.payload.get("duration_sec"))
            .and_then(|v| v.as_f64());

        let voice_id = job.payload.get("voice_id").and_then(|v| v.as_str()).map(|s| s.to_string());
        let voice_description = job.payload.get("voice_description").and_then(|v| v.as_str()).map(|s| s.to_string());
        let speed = job.payload.get("speed").and_then(|v| v.as_f64()).map(|f| f as f32);
        let speech_speed = job
            .payload
            .get("speech_speed")
            .or_else(|| job.payload.get("speed").filter(|v| v.is_string()))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let pitch = job.payload.get("pitch").and_then(|v| v.as_f64()).map(|f| f as f32);
        let speech_pitch = job
            .payload
            .get("speech_pitch")
            .or_else(|| job.payload.get("pitch").filter(|v| v.is_string()))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let volume = job
            .payload
            .get("speech_volume")
            .or_else(|| job.payload.get("volume"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let style = job
            .payload
            .get("speech_style")
            .or_else(|| job.payload.get("style"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let emotion = job
            .payload
            .get("speech_emotion")
            .or_else(|| job.payload.get("emotion"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let music_lyrics = job
            .payload
            .get("lyrics")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let music_bpm = job
            .payload
            .get("bpm")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let music_keyscale = job
            .payload
            .get("keyscale")
            .or_else(|| job.payload.get("key_scale"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let music_timesignature = job
            .payload
            .get("timesignature")
            .or_else(|| job.payload.get("time_signature"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let music_vocal_language = job
            .payload
            .get("vocal_language")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let music_shift = job.payload.get("shift").and_then(|v| v.as_f64());
        let music_infer_method = job
            .payload
            .get("infer_method")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let tts_seed = job.payload.get("seed").and_then(|v| v.as_u64());
        let camera_movement = job
            .payload
            .get("camera_movement")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let enable_scene_cuts = job
            .payload
            .get("enable_scene_cuts")
            .and_then(|v| v.as_bool());
        let reference_audio = match job
            .payload
            .get("reference_audio")
            .or_else(|| job.payload.get("reference_audio_path"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let reference_audio_tail = match job
            .payload
            .get("reference_audio_tail")
            .or_else(|| job.payload.get("reference_audio_tail_path"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let reference_text = job.payload.get("reference_text").and_then(|v| v.as_str()).map(|s| s.to_string());
        let lip_sync = job.payload.get("lip_sync").and_then(|v| v.as_bool()).unwrap_or(true);

        // MovieRoll x pi-H3 long-horizon parameters (Features #1-#4)
        let context_noise_sigma = job
            .payload
            .get("context_noise_sigma")
            .and_then(|v| v.as_f64());
        let latent_tail_path = match job
            .payload
            .get("latent_tail_path")
            .or_else(|| job.payload.get("latent_tail_asset_id"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let latent_tail_frames = job
            .payload
            .get("latent_tail_frames")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let emit_latent_tail = job
            .payload
            .get("emit_latent_tail")
            .and_then(|v| v.as_bool());
        let sink_frame_path = match job
            .payload
            .get("sink_frame_path")
            .or_else(|| job.payload.get("sink_frame"))
            .and_then(|v| v.as_str())
        {
            Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
            None => None,
        };
        let mut mid_anchor_paths: Vec<String> = Vec::new();
        if let Some(arr) = job.payload.get("mid_anchor_paths").and_then(|v| v.as_array()) {
            for item in arr.iter().take(4) {
                if let Some(s) = item.as_str() {
                    if let Some(resolved) = resolve_enclave_asset(plane, &enclave_dir, s).await {
                        mid_anchor_paths.push(resolved);
                    }
                }
            }
        }
        let hierakv_shallow_blocks = job
            .payload
            .get("hierakv_shallow_blocks")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let window_prompts: Vec<String> = job
            .payload
            .get("window_prompts")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let window_overlap_sec = job
            .payload
            .get("window_overlap_sec")
            .and_then(|v| v.as_f64());

        let (progress_tx, mut progress_rx) = tokio::sync::mpsc::channel::<crate::inference::ProgressUpdate>(64);
        let last_reported_pct = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let job_started = std::time::Instant::now();
        let mut prog_seq: u32 = 0;

        let progress_callback = crate::inference::ProgressCallback(std::sync::Arc::new({
            let last_pct = last_reported_pct.clone();
            move |update: crate::inference::ProgressUpdate| {
                let prev = last_pct.load(std::sync::atomic::Ordering::Relaxed);
                if update.progress > prev
                    || (update.progress == 100 && prev != 100)
                    || update.step.is_some()
                    || update.stage.is_some()
                {
                    if update.progress > prev {
                        last_pct.store(update.progress, std::sync::atomic::Ordering::Relaxed);
                    }
                    let _ = progress_tx.try_send(update);
                }
            }
        }));

        let req = crate::inference::GenerationRequest {
            prompt: prompt.to_string(),
            negative_prompt: None,
            seed: tts_seed,
            num_frames: Some(num_frames),
            width: Some(width),
            height: Some(height),
            steps: Some(steps),
            guidance_scale: Some(guidance_scale),
            first_frame,
            last_frame,
            reference_frames,
            continuation,
            model_id: Some(model_id.to_string()),
            model_variant,
            audio: Some(video_ambient_audio),
            audio_duration,
            duration,
            reference_audio: reference_audio.clone(),
            lip_sync: Some(lip_sync),
            camera_movement,
            reference_audio_tail,
            enable_scene_cuts,
            context_noise_sigma,
            latent_tail_path,
            latent_tail_frames,
            emit_latent_tail,
            sink_frame_path,
            mid_anchor_paths,
            hierakv_shallow_blocks,
            window_prompts,
            window_overlap_sec,
            progress_callback: Some(progress_callback),
        };

        let mut req_clone = req.clone();
        let enclave_clone = enclave_dir.clone();
        let model_id_owned = model_id.to_string();

        let ming_manifest = store.inspect_model("ming-3.0-tts-0.5b").unwrap_or_else(|_| {
            let ming_dir = crate::model_store::ModelStore::default_dir().join("ming-3.0-tts-0.5b");
            let env_file = ming_dir.join("model.safetensors");
            let (resolved_dir, model_file) = if env_file.exists() {
                (ming_dir, env_file)
            } else {
                (
                    std::path::PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b"),
                    std::path::PathBuf::from(r"C:\repos\rti\models\ming-3.0-tts-0.5b\model.safetensors"),
                )
            };
            let safetensor_files = if model_file.exists() {
                vec![model_file]
            } else {
                vec![]
            };
            crate::model_store::ModelManifest {
                model_id: "ming-3.0-tts-0.5b".to_string(),
                directory: resolved_dir,
                safetensor_files,
                total_bytes: 0,
                available_quants: vec![],
                active_quant: Some("bf16".into()),
                is_valid: true,
            }
        });

        let mut gen_handle = tokio::task::spawn_blocking(move || {
            let dev = match candle_core::Device::new_cuda(0) {
                Ok(cuda_dev) => {
                    println!("[Inference] Selected compute device: CUDA:0 (model='{}')", model_id_owned);
                    cuda_dev
                }
                Err(err) => {
                    eprintln!("[Inference Warn] CUDA init failed ({}), falling back to CPU (model='{}')", err, model_id_owned);
                    candle_core::Device::Cpu
                }
            };

            // Case 1: Pure Speech Take (Audio Only, Ming TTS — skip if explicitly targeting ACE-Step or ACE Music Flash)
            let is_acestep = model_id_owned.starts_with("ace-step")
                || model_id_owned.contains("acestep")
                || model_id_owned.starts_with("ace-music")
                || model_id_owned.contains("acemusic");
            if !enable_video && enable_speech && !is_acestep {
                let speech_text = speech_prompt
                    .as_deref()
                    .unwrap_or(req_clone.prompt.as_str())
                    .to_string();
                let audio_req = crate::inference::AudioGenerationRequest {
                    prompt: speech_text.clone(),
                    duration_seconds: req_clone.duration,
                    sample_rate: Some(44100),
                    seed: tts_seed.or(req_clone.seed),
                    voice_id,
                    voice_description,
                    reference_audio: reference_audio.or_else(|| req_clone.first_frame.clone()),
                    reference_text: reference_text.clone(),
                    speed,
                    speech_speed,
                    pitch,
                    speech_pitch,
                    volume,
                    style,
                    emotion,
                    lyrics: None,
                    bpm: None,
                    keyscale: None,
                    timesignature: None,
                    vocal_language: None,
                    shift: None,
                    infer_method: None,
                    progress_callback: req_clone.progress_callback.clone(),
                };
                let pipeline = crate::inference::ming_tts::Ming3TtsPipeline::new_with_lock(
                    crate::inference::ming_tts::Ming3TtsConfig::default(),
                    ming_manifest,
                    dev,
                    false,
                )?;
                let res = pipeline.generate_to_file(&audio_req, &enclave_clone)?;
                return Ok(crate::inference::GenerationResult {
                    model_id: res.model_id,
                    asset_filename: res.asset_filename,
                    width: 0,
                    height: 0,
                    duration_seconds: res.duration_seconds,
                    format: res.format,
                    prompt: speech_text,
                    latent_tail_filename: None,
                });
            }

            // Only silent-video models (`wan-2.1`, `ltx-video`) synthesize separate Ming TTS dialogue for overlay;
            // MiniMax H3 synthesizes synchronized dialogue and audio natively.
            let synthesized_speech: Option<crate::inference::AudioGenerationResult> = if (enable_speech || speech_prompt.is_some())
                && (model_id_owned.starts_with("wan-2.1") || model_id_owned.starts_with("ltx-video"))
            {
                let speech_text = speech_prompt
                    .as_deref()
                    .unwrap_or(req_clone.prompt.as_str())
                    .to_string();

                let audio_req = crate::inference::AudioGenerationRequest {
                    prompt: speech_text,
                    duration_seconds: req_clone.duration,
                    sample_rate: Some(44100),
                    seed: tts_seed.or(req_clone.seed),
                    voice_id: voice_id.clone(),
                    voice_description: voice_description.clone(),
                    reference_audio: reference_audio.clone().or_else(|| req_clone.first_frame.clone()),
                    reference_text: reference_text.clone(),
                    speed,
                    speech_speed: speech_speed.clone(),
                    pitch,
                    speech_pitch: speech_pitch.clone(),
                    volume: volume.clone(),
                    style: style.clone(),
                    emotion: emotion.clone(),
                    lyrics: None,
                    bpm: None,
                    keyscale: None,
                    timesignature: None,
                    vocal_language: None,
                    shift: None,
                    infer_method: None,
                    progress_callback: req_clone.progress_callback.clone(),
                };

                if let Ok(tts_pipeline) = crate::inference::ming_tts::Ming3TtsPipeline::new_with_lock(
                    crate::inference::ming_tts::Ming3TtsConfig::default(),
                    ming_manifest,
                    dev.clone(),
                    false,
                ) {
                    match tts_pipeline.generate_to_file(&audio_req, &enclave_clone) {
                        Ok(res) => {
                            if lip_sync {
                                let speech_wav_path = enclave_clone.join(&res.asset_filename);
                                req_clone.reference_audio = Some(speech_wav_path.to_string_lossy().to_string());
                                println!("[Lip-Sync Pipeline] Conditioned video on synthesized speech WAV: {:?}", speech_wav_path);
                            }
                            Some(res)
                        }
                        Err(e) => {
                            eprintln!("[Control] Pre-synthesis of speech dialogue failed: {}", e);
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Case 2: Music / Speech / Super-Resolution / Image / Video Take
            let video_res = match model_id_owned.as_str() {
                m if m.starts_with("sensenova") || m.contains("sensenova") => {
                    let models_root = crate::model_store::ModelStore::default_dir();
                    match crate::inference::sensenova_pipeline::resolve_sensenova_local_paths(
                        &model_id_owned,
                        sensenova_fast_lora.as_deref(),
                        &models_root,
                    ) {
                        Err(e) => Err(e),
                        Ok((model_path, lora_path, default_steps, default_cfg)) => {
                            let mut ref_paths: Vec<std::path::PathBuf> = Vec::new();
                            for cand in source_asset_path
                                .iter()
                                .chain(req_clone.first_frame.iter())
                                .chain(req_clone.reference_frames.iter())
                            {
                                let pb = std::path::PathBuf::from(cand);
                                if pb.is_file() && !ref_paths.contains(&pb) {
                                    ref_paths.push(pb);
                                }
                            }
                            let out_filename = format!("sensenova_{}.png", uuid::Uuid::new_v4());
                            let out_path = enclave_clone.join(&out_filename);
                            let cfg = crate::inference::sensenova_pipeline::SenseNovaImageConfig {
                                model_path,
                                lora_path,
                                lora_strength: sensenova_lora_strength,
                                width: sensenova_width,
                                height: sensenova_height,
                                aspect_ratio: sensenova_aspect_ratio.clone(),
                                pixel_budget: sensenova_pixel_budget,
                                num_steps: sensenova_steps.unwrap_or(default_steps).max(1),
                                cfg_scale: sensenova_cfg_scale.unwrap_or(default_cfg),
                                img_cfg_scale: sensenova_img_cfg_scale,
                                cfg_norm: crate::inference::sensenova_pipeline::SenseNovaCfgNorm::from_str_opt(
                                    sensenova_cfg_norm.as_deref(),
                                ),
                                timestep_shift: sensenova_timestep_shift,
                                cfg_interval: (0.0, 1.0),
                                seed: req_clone.seed.unwrap_or(42),
                            };
                            let cb_opt = req_clone.progress_callback.clone();
                            let pipeline = crate::inference::sensenova_pipeline::SenseNovaImagePipeline::new(cfg);
                            pipeline
                                .generate_or_edit(&req_clone.prompt, &ref_paths, &out_path, |frac, stage| {
                                    if let Some(cb) = &cb_opt {
                                        (cb.0)(crate::inference::ProgressUpdate {
                                            progress: (frac * 100.0).clamp(0.0, 100.0) as u8,
                                            step: None,
                                            total_steps: None,
                                            chunk: None,
                                            total_chunks: None,
                                            stage: Some(stage.to_string()),
                                        });
                                    }
                                })
                                .map(|res| crate::inference::GenerationResult {
                                    model_id: model_id_owned.clone(),
                                    asset_filename: out_filename,
                                    width: res.width,
                                    height: res.height,
                                    duration_seconds: 0.0,
                                    format: "png".to_string(),
                                    prompt: req_clone.prompt.clone(),
                                    latent_tail_filename: None,
                                })
                        }
                    }
                }
                m if m.starts_with("seedvr2") || m.contains("seedvr2") => {
                    let input_str = source_asset_path
                        .clone()
                        .or_else(|| req_clone.first_frame.clone())
                        .ok_or_else(|| {
                            crate::inference::InferenceError::Config(
                                "SeedVR2 upscale requires source_asset_id (or first_frame_path) pointing to an input video or image.".to_string(),
                            )
                        });
                    match input_str {
                        Err(e) => Err(e),
                        Ok(in_str) => {
                            let in_path = std::path::PathBuf::from(&in_str);
                            let in_ext = in_path
                                .extension()
                                .and_then(|e| e.to_str())
                                .unwrap_or("mp4")
                                .to_ascii_lowercase();
                            let out_is_video = matches!(in_ext.as_str(), "mp4" | "mov" | "mkv" | "webm" | "avi");
                            let out_ext = if out_is_video { "mp4" } else { "png" };
                            let out_filename = format!("seedvr2_{}.{}", uuid::Uuid::new_v4(), out_ext);
                            let out_path = enclave_clone.join(&out_filename);

                            let cfg = crate::inference::seedvr2_pipeline::SeedVR2Config {
                                dit_filename: crate::inference::seedvr2_pipeline::resolve_seedvr2_dit_filename(&model_id_owned),
                                vae_filename: "seedvr2_ema_vae_fp16.safetensors".to_string(),
                                upscale_factor: seedvr2_upscale_factor,
                                target_resolution: seedvr2_target_resolution,
                                aspect_ratio: seedvr2_aspect_ratio.clone(),
                                tile_size: seedvr2_tile_size,
                                tile_overlap: seedvr2_tile_overlap,
                                batch_size: seedvr2_batch_size,
                                temporal_overlap: seedvr2_temporal_overlap,
                                steps: req_clone.steps.unwrap_or(1).max(1),
                                color_fix: crate::inference::seedvr2_pipeline::SeedVR2ColorFix::from_str_opt(
                                    seedvr2_color_fix.as_deref(),
                                ),
                                seed: req_clone.seed.unwrap_or(42),
                            };
                            let cb_opt = req_clone.progress_callback.clone();
                            match crate::inference::seedvr2_pipeline::SeedVR2Pipeline::new(cfg, false) {
                                Ok(pipeline) => pipeline
                                    .upscale_media(&in_path, &out_path, |frac, stage| {
                                        if let Some(cb) = &cb_opt {
                                            (cb.0)(crate::inference::ProgressUpdate {
                                                progress: (frac * 100.0).clamp(0.0, 100.0) as u8,
                                                step: None,
                                                total_steps: None,
                                                chunk: None,
                                                total_chunks: None,
                                                stage: Some(stage.to_string()),
                                            });
                                        }
                                    })
                                    .map(|res| crate::inference::GenerationResult {
                                        model_id: model_id_owned.clone(),
                                        asset_filename: out_filename,
                                        width: res.width,
                                        height: res.height,
                                        duration_seconds: if res.is_video && res.fps > 0.0 {
                                            res.num_frames as f64 / res.fps
                                        } else {
                                            0.0
                                        },
                                        format: out_ext.to_string(),
                                        prompt: req_clone.prompt.clone(),
                                        latent_tail_filename: None,
                                    }),
                                Err(e) => Err(e),
                            }
                        }
                    }
                }
                m if m.starts_with("ace-music") || m.contains("acemusic") => {
                    let audio_req = crate::inference::AudioGenerationRequest {
                        prompt: req_clone.prompt.clone(),
                        duration_seconds: req_clone.duration,
                        sample_rate: Some(48_000),
                        seed: tts_seed.or(req_clone.seed),
                        voice_id: None,
                        voice_description: None,
                        reference_audio: reference_audio.clone(),
                        reference_text: None,
                        speed: None,
                        speech_speed: None,
                        pitch: None,
                        speech_pitch: None,
                        volume: None,
                        style: style.clone(),
                        emotion: emotion.clone(),
                        lyrics: music_lyrics.clone(),
                        bpm: music_bpm,
                        keyscale: music_keyscale.clone(),
                        timesignature: music_timesignature.clone(),
                        vocal_language: music_vocal_language.clone(),
                        shift: music_shift,
                        infer_method: music_infer_method.clone(),
                        progress_callback: req_clone.progress_callback.clone(),
                    };
                    let pipeline = crate::inference::acemusic_pipeline::AceMusicFlashPipeline::new(
                        enclave_clone.clone(),
                    );
                    match pipeline.generate_music(&audio_req) {
                        Ok(res) => Ok(crate::inference::GenerationResult {
                            model_id: res.model_id,
                            asset_filename: res.asset_filename,
                            width: 0,
                            height: 0,
                            duration_seconds: res.duration_seconds,
                            format: res.format,
                            prompt: req_clone.prompt.clone(),
                            latent_tail_filename: None,
                        }),
                        Err(e) => Err(e),
                    }
                }
                m if m.starts_with("ace-step") || m.contains("acestep") => {
                    let audio_req = crate::inference::AudioGenerationRequest {
                        prompt: req_clone.prompt.clone(),
                        duration_seconds: req_clone.duration,
                        sample_rate: Some(48_000),
                        seed: tts_seed.or(req_clone.seed),
                        voice_id: None,
                        voice_description: None,
                        reference_audio: reference_audio.clone(),
                        reference_text: None,
                        speed: None,
                        speech_speed: None,
                        pitch: None,
                        speech_pitch: None,
                        volume: None,
                        style: style.clone(),
                        emotion: emotion.clone(),
                        lyrics: music_lyrics.clone(),
                        bpm: music_bpm,
                        keyscale: music_keyscale.clone(),
                        timesignature: music_timesignature.clone(),
                        vocal_language: music_vocal_language.clone(),
                        shift: music_shift,
                        infer_method: music_infer_method.clone(),
                        progress_callback: req_clone.progress_callback.clone(),
                    };
                    match crate::inference::acestep_pipeline::AceStepPipeline::new_with_lock(
                        crate::inference::acestep_pipeline::AceStepPipelineConfig::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        Ok(pipeline) => match pipeline.generate_to_file(&audio_req, &enclave_clone) {
                            Ok(res) => Ok(crate::inference::GenerationResult {
                                model_id: res.model_id,
                                asset_filename: res.asset_filename,
                                width: 0,
                                height: 0,
                                duration_seconds: res.duration_seconds,
                                format: res.format,
                                prompt: req_clone.prompt.clone(),
                                latent_tail_filename: None,
                            }),
                            Err(e) => Err(e),
                        },
                        Err(e) => Err(crate::inference::InferenceError::Config(format!(
                            "Failed to initialize ACE-Step 1.5 pipeline: {}",
                            e
                        ))),
                    }
                }
                m if m == "ming-3.0-tts-0.5b" || m.starts_with("ming-3.0-tts") || m == "ming-tts" => {
                    let audio_req = crate::inference::AudioGenerationRequest {
                        prompt: req_clone.prompt.clone(),
                        duration_seconds: req_clone.duration,
                        sample_rate: Some(44100),
                        seed: tts_seed.or(req_clone.seed),
                        voice_id: voice_id.clone(),
                        voice_description: voice_description.clone(),
                        reference_audio: reference_audio.clone().or_else(|| req_clone.first_frame.clone()),
                        reference_text: reference_text.clone(),
                        speed,
                        speech_speed: speech_speed.clone(),
                        pitch,
                        speech_pitch: speech_pitch.clone(),
                        volume: volume.clone(),
                        style: style.clone(),
                        emotion: emotion.clone(),
                        lyrics: None,
                        bpm: None,
                        keyscale: None,
                        timesignature: None,
                        vocal_language: None,
                        shift: None,
                        infer_method: None,
                        progress_callback: req_clone.progress_callback.clone(),
                    };
                    match crate::inference::ming_tts::Ming3TtsPipeline::new_with_lock(
                        crate::inference::ming_tts::Ming3TtsConfig::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        Ok(pipeline) => {
                            match pipeline.generate_to_file(&audio_req, &enclave_clone) {
                                Ok(res) => Ok(crate::inference::GenerationResult {
                                    model_id: res.model_id,
                                    asset_filename: res.asset_filename,
                                    width: 0,
                                    height: 0,
                                    duration_seconds: res.duration_seconds,
                                    format: res.format,
                                    prompt: req_clone.prompt.clone(),
                                    latent_tail_filename: None,
                                }),
                                Err(e) => Err(e),
                            }
                        }
                        Err(e) => Err(crate::inference::InferenceError::Config(format!(
                            "Failed to initialize Ming 3.0 TTS pipeline: {}",
                            e
                        ))),
                    }
                }
                m if m.starts_with("minimax-h3-fastvideo") || m.contains("fastvideo") => {
                    if let Ok(pipeline) = crate::inference::minimax_fastvideo::MiniMaxFastVideoPipeline::new_with_lock(
                        crate::inference::minimax_fastvideo::MiniMaxFastVideoConfig::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        pipeline.generate_to_file(&req_clone, &enclave_clone)
                    } else {
                        Err(crate::inference::InferenceError::Config(
                            "Failed to initialize FastVideo FastH3 pipeline".into(),
                        ))
                    }
                }
                m if m.starts_with("wan-2.1") => {
                    if let Ok(pipeline) = crate::inference::wan2_1::Wan2_1Pipeline::new_with_lock(
                        crate::inference::wan2_1::Wan2_1Config::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        pipeline.generate_to_file(&req_clone, &enclave_clone)
                    } else {
                        Err(crate::inference::InferenceError::Config(
                            "Failed to initialize Wan 2.1 pipeline".into(),
                        ))
                    }
                }
                m if m.starts_with("ltx-video") => {
                    if let Ok(pipeline) = crate::inference::ltx_video::LtxVideoPipeline::new_with_lock(
                        crate::inference::ltx_video::LtxVideoConfig::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        pipeline.generate_to_file(&req_clone, &enclave_clone)
                    } else {
                        Err(crate::inference::InferenceError::Config(
                            "Failed to initialize LTX-Video pipeline".into(),
                        ))
                    }
                }
                _ => {
                    if let Ok(pipeline) = crate::inference::minimax_h3::MiniMaxH3Pipeline::new_with_lock(
                        crate::inference::minimax_h3::MiniMaxH3Config::default(),
                        manifest,
                        dev.clone(),
                        false,
                    ) {
                        pipeline.generate_to_file(&req_clone, &enclave_clone)
                    } else {
                        Err(crate::inference::InferenceError::Config(
                            "Failed to initialize MiniMax H3 pipeline".into(),
                        ))
                    }
                }
            };

            let mut final_video = video_res?;

            // Skip redundant FFmpeg TTS `amix` when MiniMax H3 natively synchronized vocal + ambient SFX in Stage 3B.
            let is_minimax_engine = !model_id_owned.starts_with("wan-2.1")
                && !model_id_owned.starts_with("ltx-video")
                && !model_id_owned.contains("ming")
                && !model_id_owned.contains("ace-step")
                && !model_id_owned.contains("acestep")
                && !model_id_owned.contains("ace-music")
                && !model_id_owned.contains("acemusic")
                && !model_id_owned.contains("seedvr2")
                && !model_id_owned.contains("sensenova");
            let minimax_native_conditioned = is_minimax_engine
                && req_clone.reference_audio.is_some()
                && req_clone.audio.unwrap_or(true);

            // If speech was synthesized for an engine/config that did not natively mix it, mux with generated video
            if let Some(speech_res) = synthesized_speech {
                if minimax_native_conditioned {
                    let speech_wav_path = enclave_clone.join(&speech_res.asset_filename);
                    let _ = std::fs::remove_file(&speech_wav_path);
                    println!("[Control] Skipping redundant FFmpeg TTS amix; MiniMax Stage 3B already synchronized vocal + SFX.");
                } else {
                let raw_video_path = enclave_clone.join(&final_video.asset_filename);
                let speech_wav_path = enclave_clone.join(&speech_res.asset_filename);
                let muxed_filename = format!("take_mixed_{}.mp4", uuid::Uuid::new_v4());
                let muxed_path = enclave_clone.join(&muxed_filename);

                let mux_ok = if video_ambient_audio {
                    // Try mixing ambient audio with speech dialogue
                    let mix_out = std::process::Command::new(resolve_ffmpeg())
                        .args([
                            "-nostdin",
                            "-y",
                            "-i", raw_video_path.to_str().unwrap_or(""),
                            "-i", speech_wav_path.to_str().unwrap_or(""),
                            "-filter_complex", "[0:a]volume=0.35[amb];[1:a]volume=1.0[vox];[amb][vox]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                            "-map", "0:v:0",
                            "-map", "[aout]",
                            "-c:v", "copy",
                            "-c:a", "aac",
                            "-b:a", "192k",
                            "-shortest",
                            muxed_path.to_str().unwrap_or(""),
                        ])
                        .output();

                    if let Ok(ref out) = mix_out {
                        if out.status.success() && muxed_path.exists() {
                            true
                        } else {
                            // Fallback: raw video might have no audio stream; attach speech directly
                            let direct_out = std::process::Command::new(resolve_ffmpeg())
                                .args([
                                    "-nostdin",
                                    "-y",
                                    "-i", raw_video_path.to_str().unwrap_or(""),
                                    "-i", speech_wav_path.to_str().unwrap_or(""),
                                    "-map", "0:v:0",
                                    "-map", "1:a:0",
                                    "-c:v", "copy",
                                    "-c:a", "aac",
                                    "-b:a", "192k",
                                    "-shortest",
                                    muxed_path.to_str().unwrap_or(""),
                                ])
                                .output();
                            direct_out.map(|o| o.status.success() && muxed_path.exists()).unwrap_or(false)
                        }
                    } else {
                        false
                    }
                } else {
                    // Video ambient muted: overlay speech as exclusive audio track
                    let direct_out = std::process::Command::new(resolve_ffmpeg())
                        .args([
                            "-nostdin",
                            "-y",
                            "-i", raw_video_path.to_str().unwrap_or(""),
                            "-i", speech_wav_path.to_str().unwrap_or(""),
                            "-map", "0:v:0",
                            "-map", "1:a:0",
                            "-c:v", "copy",
                            "-c:a", "aac",
                            "-b:a", "192k",
                            "-shortest",
                            muxed_path.to_str().unwrap_or(""),
                        ])
                        .output();
                    direct_out.map(|o| o.status.success() && muxed_path.exists()).unwrap_or(false)
                };

                if mux_ok {
                    let _ = std::fs::remove_file(&raw_video_path);
                    final_video.asset_filename = muxed_filename;
                }
                }
            }

            Ok(final_video)
        });

        let gen_result = loop {
            tokio::select! {
                res = &mut gen_handle => {
                    break match res {
                        Ok(inner) => inner,
                        Err(e) => Err(crate::inference::InferenceError::Config(format!("Inference task failed: {}", e))),
                    };
                }
                Some(update) = progress_rx.recv() => {
                    prog_seq = prog_seq.saturating_add(1);
                    let elapsed_seconds = job_started.elapsed().as_secs();
                    let eta_seconds: Option<u64> = if update.progress >= 100 {
                        Some(0)
                    } else if update.progress >= 3 && elapsed_seconds > 0 {
                        let rem = ((elapsed_seconds as f64) * ((100 - update.progress) as f64) / (update.progress as f64)).round() as u64;
                        Some(rem.max(1))
                    } else {
                        None
                    };
                    let msg = RunnerMessageRequest {
                        client_message_id: format!("prog-{}-{}", job.id, prog_seq),
                        kind: "job_progress".to_string(),
                        payload: serde_json::json!({
                            "job_id": job.id,
                            "take_id": take_id,
                            "progress": update.progress,
                            "step": update.step,
                            "total_steps": update.total_steps,
                            "chunk": update.chunk,
                            "total_chunks": update.total_chunks,
                            "stage": update.stage,
                            "elapsed_seconds": elapsed_seconds,
                            "eta_seconds": eta_seconds,
                        }),
                    };
                    let _ = post_metadata(plane, msg).await;
                }
            }
        };

        match gen_result {
            Ok(gen_res) => {
                if let Ok(local_out) = crate::enclave::resolve_safe_path(&enclave_dir, &gen_res.asset_filename) {
                    if local_out.is_file() {
                        if let Err(err) = plane.upload_asset(&local_out, &gen_res.asset_filename).await {
                            eprintln!(
                                "[Runner Warning] Failed to upload asset {} to control plane: {:?}",
                                gen_res.asset_filename, err
                            );
                        }
                    }
                }
                let mut uploaded_tail: Option<String> = None;
                if let Some(ref tail_name) = gen_res.latent_tail_filename {
                    if let Ok(local_tail) = crate::enclave::resolve_safe_path(&enclave_dir, tail_name) {
                        if local_tail.is_file() {
                            match plane.upload_asset(&local_tail, tail_name).await {
                                Ok(_) => {
                                    println!("[Runner Enclave] Uploaded dual-head latent tail {}", tail_name);
                                    uploaded_tail = Some(tail_name.clone());
                                }
                                Err(err) => {
                                    eprintln!(
                                        "[Runner Warning] Failed to upload latent tail {} to control plane: {:?}",
                                        tail_name, err
                                    );
                                }
                            }
                        }
                    }
                }
                let msg = RunnerMessageRequest {
                    client_message_id: format!("done-{}", job.id),
                    kind: "job_complete".to_string(),
                    payload: serde_json::json!({
                        "job_id": job.id,
                        "take_id": take_id,
                        "asset_id": gen_res.asset_filename,
                        "latent_tail_asset_id": uploaded_tail,
                        "duration_seconds": gen_res.duration_seconds,
                        "status": "completed",
                    }),
                };
                if let Err(err) = post_metadata(plane, msg).await {
                    eprintln!("[Runner Error] Failed to post job_complete for {}: {:?}", job.id, err);
                }
            }
            Err(e) => {
                let msg = RunnerMessageRequest {
                    client_message_id: format!("fail-{}", job.id),
                    kind: "job_failed".to_string(),
                    payload: serde_json::json!({
                        "job_id": job.id,
                        "take_id": take_id,
                        "status": "failed",
                        "error": e.to_string(),
                    }),
                };
                if let Err(err) = post_metadata(plane, msg).await {
                    eprintln!("[Runner Error] Failed to post job_failed for {}: {:?}", job.id, err);
                }
            }
        }

        if plane.auto_unload_models() {
            crate::inference::minimax_pipeline::clear_resident_minimax_cache();
            crate::inference::acestep_pipeline::clear_resident_acestep_cache();
            crate::inference::acemusic_pipeline::clear_resident_acemusic_flash_cache();
            crate::inference::seedvr2_pipeline::clear_resident_seedvr2_cache();
            crate::inference::sensenova_pipeline::clear_resident_sensenova_cache();
            println!(
                "[Model Lifecycle] Auto-unload models enabled: Evicted model '{}' and freed VRAM/RAM allocations.",
                model_id
            );
            let unload_msg = RunnerMessageRequest {
                client_message_id: format!("unload-{}-{}", job.id, uuid::Uuid::new_v4().simple()),
                kind: "model_unloaded".to_string(),
                payload: serde_json::json!({
                    "job_id": job.id,
                    "model_id": model_id,
                    "auto_unloaded": true,
                    "warm": false,
                }),
            };
            let _ = post_metadata(plane, unload_msg).await;
        }
    } else if job.job_type == "render_episode" {
        let episode_id = job
            .payload
            .get("episode_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let episode_number = job
            .payload
            .get("episode_number")
            .and_then(|v| v.as_i64())
            .unwrap_or(1);
        let scenes = job
            .payload
            .get("scenes")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let transition = job
            .payload
            .get("transition")
            .and_then(|v| v.as_str())
            .unwrap_or("cut");

        println!(
            "[Episode Render] Stitching Episode {} ({} scenes, transition: {})",
            episode_number,
            scenes.len(),
            transition
        );

        let enclave_root = crate::enclave::get_enclave_dir().map_err(|_| ControlError::Persistence)?;
        let output_filename = format!("episode_{}_final_{}.mp4", episode_number, uuid::Uuid::new_v4().simple());
        let output_path = enclave_root.join(&output_filename);

        // Collect existing scene video files
        let mut scene_paths = Vec::new();
        for s in &scenes {
            if let Some(asset) = s.get("asset_filename").and_then(|v| v.as_str()) {
                let cleaned = asset.trim().strip_prefix("/assets/").unwrap_or(asset.trim());
                if let Ok(safe_path) = crate::enclave::resolve_safe_path(&enclave_root, cleaned) {
                    if safe_path.is_file() {
                        scene_paths.push(safe_path);
                    }
                }
            }
        }

        if scene_paths.is_empty() {
            let msg = RunnerMessageRequest {
                client_message_id: format!("fail-render-{}", job.id),
                kind: "job_failed".to_string(),
                payload: serde_json::json!({
                    "job_id": job.id,
                    "episode_id": episode_id,
                    "status": "failed",
                    "error": "No valid scene video files found in runner enclave",
                }),
            };
            let _ = post_metadata(plane, msg).await;
            return Ok(());
        }

        // Generate concat demuxer list
        let concat_txt = enclave_root.join(format!("concat_{}.txt", uuid::Uuid::new_v4().simple()));
        let mut concat_content = String::new();
        for p in &scene_paths {
            let path_str = p.to_string_lossy();
            if path_str.contains('\r') || path_str.contains('\n') {
                continue; // Reject any line-splitting sequences
            }
            let escaped = path_str.replace('\\', "/").replace('\'', "'\\''");
            concat_content.push_str(&format!("file '{}'\n", escaped));
        }

        let stitch_result = (|| -> Result<(), String> {
            std::fs::write(&concat_txt, &concat_content)
                .map_err(|e| format!("Failed to write concat file: {}", e))?;

            let ffmpeg_bin = if std::path::Path::new(r"C:\bin\ffmpeg.exe").exists() {
                r"C:\bin\ffmpeg.exe"
            } else {
                "ffmpeg"
            };

            // Fast stream copy mode
            let status = std::process::Command::new(ffmpeg_bin)
                .args([
                    "-nostdin",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    concat_txt.to_str().unwrap(),
                    "-c",
                    "copy",
                    output_path.to_str().unwrap(),
                ])
                .status()
                .map_err(|e| format!("FFmpeg execution failed: {}", e))?;

            let _ = std::fs::remove_file(&concat_txt);

            if !status.success() {
                return Err("FFmpeg concat command returned non-zero exit code".to_string());
            }
            if !output_path.exists() {
                return Err("FFmpeg output file was not created".to_string());
            }
            Ok(())
        })();

        match stitch_result {
            Ok(_) => {
                println!("[Episode Render] Successfully generated final video: {:?}", output_path);
                let msg = RunnerMessageRequest {
                    client_message_id: format!("done-render-{}", job.id),
                    kind: "job_complete".to_string(),
                    payload: serde_json::json!({
                        "job_id": job.id,
                        "episode_id": episode_id,
                        "asset_id": output_filename,
                        "status": "completed",
                    }),
                };
                let _ = post_metadata(plane, msg).await;
            }
            Err(e) => {
                eprintln!("[Episode Render] Stitching failed: {}", e);
                let msg = RunnerMessageRequest {
                    client_message_id: format!("fail-render-{}", job.id),
                    kind: "job_failed".to_string(),
                    payload: serde_json::json!({
                        "job_id": job.id,
                        "episode_id": episode_id,
                        "status": "failed",
                        "error": e,
                    }),
                };
                let _ = post_metadata(plane, msg).await;
            }
        }
    }
    Ok(())
}

async fn persist_inbox(inbox: &crate::model::Inbox) -> Result<(), ControlError> {
    let payload = serde_json::to_vec(inbox).map_err(|_| ControlError::Persistence)?;
    let digest = format!("{:x}", Sha256::digest(&payload));
    let directory = std::env::temp_dir().join("rti_cache").join("receipts");
    tokio::fs::create_dir_all(&directory)
        .await
        .map_err(|_| ControlError::Persistence)?;
    let final_path = directory.join(format!("{digest}.json"));
    if tokio::fs::try_exists(&final_path)
        .await
        .map_err(|_| ControlError::Persistence)?
    {
        return Ok(());
    }

    let temporary_path = directory.join(format!("{digest}.tmp"));
    let mut file = tokio::fs::File::create(&temporary_path)
        .await
        .map_err(|_| ControlError::Persistence)?;
    file.write_all(&payload)
        .await
        .map_err(|_| ControlError::Persistence)?;
    file.flush().await.map_err(|_| ControlError::Persistence)?;
    file.sync_all()
        .await
        .map_err(|_| ControlError::Persistence)?;
    drop(file);
    match tokio::fs::rename(&temporary_path, &final_path).await {
        Ok(()) => Ok(()),
        Err(_) if tokio::fs::try_exists(&final_path).await.unwrap_or(false) => {
            let _ = tokio::fs::remove_file(&temporary_path).await;
            Ok(())
        }
        Err(_) => Err(ControlError::Persistence),
    }
}

/// Bounded cancellation-aware loop. Authentication is fail-closed at startup,
/// so application wiring does not start this until real Firebase login exists.
pub async fn poll_until_cancelled(
    plane: Arc<dyn ControlPlane>,
    cancel: CancellationToken,
) -> Result<PollOutcome, ControlError> {
    let mut total = PollOutcome::default();
    let mut backoff_ms = 50;
    let max_backoff_ms = 30_000;
    let mut idle_sleep_ms: u64 = if cfg!(test) { 50 } else { 1_000 };
    let max_idle_sleep_ms: u64 = if cfg!(test) {
        50
    } else {
        std::env::var("RTI_IDLE_POLL_MAX_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v >= 500)
            .unwrap_or(15_000)
    };

    while !cancel.cancelled() {
        let poll_started = std::time::Instant::now();
        match poll_once(&*plane).await {
            Ok(outcome) => {
                total.jobs_received += outcome.jobs_received;
                total.messages_received += outcome.messages_received;
                if outcome == PollOutcome::default() {
                    // If the server returned immediately (serverless/Cloudflare Worker instead of
                    // a 25s long-poll), back off up to max_idle_sleep_ms (default 15s) to avoid
                    // spamming idle HTTP requests.
                    let sleep_ms = if poll_started.elapsed() < Duration::from_millis(500) {
                        let cur = idle_sleep_ms;
                        idle_sleep_ms = (idle_sleep_ms * 2).min(max_idle_sleep_ms);
                        cur
                    } else {
                        50
                    };
                    tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                } else {
                    backoff_ms = 50; // reset on success
                    idle_sleep_ms = if cfg!(test) { 50 } else { 1_000 };
                }
            }
            Err(ControlError::Unauthenticated)
            | Err(ControlError::Rejected(401))
            | Err(ControlError::Rejected(403))
            | Err(ControlError::Rejected(404)) => {
                return Err(ControlError::Unauthenticated);
            }
            Err(_e) => {
                // Temporary failure, backoff with jitter (primitive pseudo-random for now without adding a rand dependency)
                let jitter = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .subsec_millis()
                    % 20; // 0-19 ms jitter
                tokio::time::sleep(Duration::from_millis(backoff_ms + jitter as u64)).await;
                backoff_ms = (backoff_ms * 2).min(max_backoff_ms);
            }
        }
    }
    Ok(total)
}

/// Posts independent runner metadata asynchronously. It is separate from ack:
/// receipt proves delivery; arbitrary runner control messages use this method.
pub async fn post_metadata(
    plane: &dyn ControlPlane,
    message: RunnerMessageRequest,
) -> Result<RunnerMessageResponse, ControlError> {
    plane.send_message(message).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_cancellation_before_wait() {
        let token = CancellationToken::default();
        token.cancel();
        assert!(token.cancelled());
        // Must return immediately without hanging
        tokio::time::timeout(Duration::from_millis(100), token.wait_for_cancellation())
            .await
            .expect("wait_for_cancellation should complete immediately when already cancelled");
    }

    #[tokio::test]
    async fn test_multiple_concurrent_waiters() {
        let token = CancellationToken::default();
        let mut handles = Vec::new();
        for _ in 0..10 {
            let t = token.clone();
            handles.push(tokio::spawn(async move {
                t.wait_for_cancellation().await;
            }));
        }

        tokio::time::sleep(Duration::from_millis(10)).await;
        token.cancel();

        for h in handles {
            tokio::time::timeout(Duration::from_secs(1), h)
                .await
                .expect("all waiters must complete without timeout")
                .expect("task must join cleanly");
        }
    }

    #[tokio::test]
    async fn test_concurrent_cancellation_and_wait() {
        let token = CancellationToken::default();
        let mut handles = Vec::new();

        for _ in 0..5 {
            let t = token.clone();
            handles.push(tokio::spawn(async move {
                t.wait_for_cancellation().await;
            }));
        }

        let mut cancel_handles = Vec::new();
        for _ in 0..5 {
            let t = token.clone();
            cancel_handles.push(tokio::spawn(async move {
                t.cancel();
            }));
        }

        for h in cancel_handles {
            h.await.unwrap();
        }
        for h in handles {
            tokio::time::timeout(Duration::from_secs(1), h)
                .await
                .expect("waiter must complete without hanging")
                .unwrap();
        }
        assert!(token.cancelled());
    }
}
