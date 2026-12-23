use std::path::PathBuf;

use super::inbox::post_metadata;
use super::job_payload::{
    canonical_store_model_id, concat_episode_scenes, mux_video_with_speech,
    resolve_enclave_asset, resolve_ming_manifest, resolve_model_manifest,
};
use crate::gateway::{ControlError, ControlPlane};
use crate::inference::vram_manager::vram_manager;
use crate::model::RunnerMessageRequest;

/// Dispatches claimed generation or episode-render jobs to inference and posts status back.
pub async fn process_job(
    plane: &dyn ControlPlane,
    job: &crate::model::Job,
) -> Result<(), ControlError> {
    match job.job_type.as_str() {
        "take_generate" | "generate_take" | "image_generate" | "generate_image" | "edit_image" => {
            execute_generation_job(plane, job).await
        }
        "render_episode" => execute_render_episode_job(plane, job).await,
        _ => Ok(()),
    }
}

async fn execute_generation_job(
    plane: &dyn ControlPlane,
    job: &crate::model::Job,
) -> Result<(), ControlError> {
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
    let width = job.payload.get("width").and_then(|v| v.as_u64()).unwrap_or(default_w) as usize;
    let height = job.payload.get("height").and_then(|v| v.as_u64()).unwrap_or(default_h) as usize;
    let raw_model_id = job
        .payload
        .get("model_id")
        .and_then(|v| v.as_str())
        .unwrap_or("minimax-h3");

    let (is_pi_dwd, is_pi_4step_dwd, is_ref2va_turbo, is_ref2va_turbo_8step) = {
        let lower = raw_model_id.to_ascii_lowercase();
        let is_4 = lower.contains("pi-4step-dwd") || lower.contains("4step_dwd") || lower.contains("4step-dwd");
        let is_dwd = is_4 || lower.contains("pi-2step-dwd") || lower.contains("pi_h3") || lower.contains("pi-h3");
        let is_r8 = lower.contains("ref2va-turbo-8step")
            || lower.contains("ref2v_turbo_8step")
            || lower.contains("ref2va_turbo_8step")
            || lower.contains("ref2v-turbo-8step");
        let is_r4 = lower.contains("ref2va-turbo-4step")
            || lower.contains("ref2v_turbo_4step")
            || lower.contains("ref2va_turbo_4step")
            || lower.contains("ref2v-turbo-4step")
            || ((lower.contains("ref2va") || lower.contains("ref2v")) && lower.contains("turbo") && !is_r8);
        (is_dwd, is_4, !is_dwd && (is_r4 || is_r8), !is_dwd && is_r8)
    };
    let steps = job
        .payload
        .get("steps")
        .and_then(|v| v.as_u64())
        .unwrap_or(if is_pi_4step_dwd {
            4
        } else if is_pi_dwd {
            2
        } else if is_ref2va_turbo_8step {
            8
        } else if is_ref2va_turbo {
            4
        } else {
            20
        }) as usize;
    let guidance_scale = job
        .payload
        .get("guidance_scale")
        .and_then(|v| v.as_f64())
        .unwrap_or(if is_pi_dwd || is_ref2va_turbo { 1.0 } else { 7.5 });
    let num_frames = job.payload.get("num_frames").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
    let quant_id = job
        .payload
        .get("quant")
        .or_else(|| job.payload.get("quantization"))
        .and_then(|v| v.as_str());

    let enclave_dir = crate::enclave::get_enclave_dir().map_err(|_| ControlError::Persistence)?;
    let store = crate::model_store::ModelStore::new(crate::model_store::ModelStore::default_dir());

    let safe_model_id = if crate::model_store::ModelStore::sanitize_model_id(raw_model_id).is_ok() {
        raw_model_id.to_string()
    } else {
        "minimax-h3".to_string()
    };
    let store_model_id = canonical_store_model_id(&safe_model_id);
    let model_id = safe_model_id.as_str();
    let manifest = resolve_model_manifest(&store, &safe_model_id, store_model_id, quant_id);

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

    let sensenova_width = job.payload.get("width").and_then(|v| v.as_u64()).map(|v| v as usize);
    let sensenova_height = job.payload.get("height").and_then(|v| v.as_u64()).map(|v| v as usize);
    let sensenova_aspect_ratio = job.payload.get("aspect_ratio").and_then(|v| v.as_str()).map(|s| s.to_string());
    let sensenova_pixel_budget = job
        .payload
        .get("pixel_budget")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(1024 * 1024);
    let sensenova_steps = job.payload.get("steps").and_then(|v| v.as_u64()).map(|v| v as usize);
    let sensenova_cfg_scale = job
        .payload
        .get("cfg_scale")
        .or_else(|| job.payload.get("guidance_scale"))
        .and_then(|v| v.as_f64());
    let sensenova_img_cfg_scale = job.payload.get("img_cfg_scale").and_then(|v| v.as_f64()).unwrap_or(1.0);
    let sensenova_cfg_norm = job.payload.get("cfg_norm").and_then(|v| v.as_str()).map(|s| s.to_string());
    let sensenova_timestep_shift = job
        .payload
        .get("timestep_shift")
        .or_else(|| job.payload.get("shift"))
        .and_then(|v| v.as_f64())
        .unwrap_or(3.0);
    let sensenova_fast_lora = job.payload.get("fast_lora").and_then(|v| v.as_str()).map(|s| s.to_string());
    let sensenova_lora_strength = job.payload.get("lora_strength").and_then(|v| v.as_f64()).unwrap_or(1.0);

    let seedvr2_upscale_factor = job.payload.get("upscale_factor").and_then(|v| v.as_f64()).unwrap_or(2.0);
    let seedvr2_target_resolution = job.payload.get("target_resolution").and_then(|v| v.as_u64()).map(|v| v as usize);
    let seedvr2_color_fix = job.payload.get("color_fix").and_then(|v| v.as_str()).map(|s| s.to_string());
    let seedvr2_batch_size = job.payload.get("batch_size").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(5);
    let seedvr2_temporal_overlap = job.payload.get("temporal_overlap").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(4);
    let seedvr2_aspect_ratio = job.payload.get("aspect_ratio").and_then(|v| v.as_str()).map(|s| s.to_string());
    let seedvr2_tile_size = job.payload.get("tile_size").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(768);
    let seedvr2_tile_overlap = job.payload.get("tile_overlap").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(64);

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

    let continuation = job.payload.get("continuation").and_then(|v| v.as_bool()).unwrap_or(first_frame.is_some());
    let model_variant = job.payload.get("model_variant").and_then(|v| v.as_str()).map(|s| s.to_string());
    let audio = job.payload.get("audio").and_then(|v| v.as_bool());
    let enable_video = job.payload.get("enable_video").and_then(|v| v.as_bool()).unwrap_or(true);
    let enable_speech = job.payload.get("enable_speech").and_then(|v| v.as_bool()).unwrap_or(false);
    let video_ambient_audio = job
        .payload
        .get("video_ambient_audio")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| audio.unwrap_or(true));
    let speech_prompt = job.payload.get("speech_prompt").and_then(|v| v.as_str()).map(|s| s.to_string());
    let audio_duration = job.payload.get("audio_duration").and_then(|v| v.as_str()).map(|s| s.to_string());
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

    let music_lyrics = job.payload.get("lyrics").and_then(|v| v.as_str()).map(|s| s.to_string());
    let music_bpm = job.payload.get("bpm").and_then(|v| v.as_u64()).map(|v| v as u32);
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
    let music_vocal_language = job.payload.get("vocal_language").and_then(|v| v.as_str()).map(|s| s.to_string());
    let music_shift = job.payload.get("shift").and_then(|v| v.as_f64());
    let music_infer_method = job.payload.get("infer_method").and_then(|v| v.as_str()).map(|s| s.to_string());
    let tts_seed = job.payload.get("seed").and_then(|v| v.as_u64());
    let camera_movement = job.payload.get("camera_movement").and_then(|v| v.as_str()).map(|s| s.to_string());
    let enable_scene_cuts = job.payload.get("enable_scene_cuts").and_then(|v| v.as_bool());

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

    let context_noise_sigma = job.payload.get("context_noise_sigma").and_then(|v| v.as_f64());
    let latent_tail_path = match job
        .payload
        .get("latent_tail_path")
        .or_else(|| job.payload.get("latent_tail_asset_id"))
        .and_then(|v| v.as_str())
    {
        Some(s) => resolve_enclave_asset(plane, &enclave_dir, s).await,
        None => None,
    };
    let latent_tail_frames = job.payload.get("latent_tail_frames").and_then(|v| v.as_u64()).map(|v| v as usize);
    let emit_latent_tail = job.payload.get("emit_latent_tail").and_then(|v| v.as_bool());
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
    let hierakv_shallow_blocks = job.payload.get("hierakv_shallow_blocks").and_then(|v| v.as_u64()).map(|v| v as usize);
    let window_prompts: Vec<String> = job
        .payload
        .get("window_prompts")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let window_overlap_sec = job.payload.get("window_overlap_sec").and_then(|v| v.as_f64());
    let mut reference_audio_paths: Vec<String> = Vec::new();
    if let Some(arr) = job.payload.get("reference_audio_paths").and_then(|v| v.as_array()) {
        for item in arr.iter().take(3) {
            if let Some(s) = item.as_str() {
                if let Some(resolved) = resolve_enclave_asset(plane, &enclave_dir, s).await {
                    reference_audio_paths.push(resolved);
                }
            }
        }
    }
    let loras: Vec<crate::inference::LoraRequestItem> = job
        .payload
        .get("loras")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let video_shift = job.payload.get("video_shift").and_then(|v| v.as_f64());
    let audio_shift = job.payload.get("audio_shift").and_then(|v| v.as_f64());
    let sampler = job
        .payload
        .get("sampler")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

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
        prompt,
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
        reference_audio_paths,
        loras,
        video_shift,
        audio_shift,
        sampler,
        progress_callback: Some(progress_callback),
    };

    let mut req_clone = req.clone();
    let enclave_clone = enclave_dir.clone();
    let model_id_owned = model_id.to_string();
    let ming_manifest = resolve_ming_manifest(&store);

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

        let synthesized_speech = if (enable_speech || speech_prompt.is_some())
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

        let video_res = match model_id_owned.as_str() {
            m if m.starts_with("sensenova") || m.contains("sensenova") => {
                let models_root = crate::model_store::ModelStore::default_dir();
                crate::inference::sensenova_pipeline::resolve_sensenova_local_paths(
                    &model_id_owned,
                    sensenova_fast_lora.as_deref(),
                    &models_root,
                )
                .and_then(|(model_path, lora_path, default_steps, default_cfg)| {
                    let mut ref_paths: Vec<PathBuf> = Vec::new();
                    for cand in source_asset_path
                        .iter()
                        .chain(req_clone.first_frame.iter())
                        .chain(req_clone.reference_frames.iter())
                    {
                        let pb = PathBuf::from(cand);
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
                })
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
                input_str.and_then(|in_str| {
                    let in_path = PathBuf::from(&in_str);
                    let in_ext = in_path.extension().and_then(|e| e.to_str()).unwrap_or("mp4").to_ascii_lowercase();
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
                    let pipeline = crate::inference::seedvr2_pipeline::SeedVR2Pipeline::new(cfg, false)?;
                    pipeline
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
                        })
                })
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
                let pipeline = crate::inference::acemusic_pipeline::AceMusicFlashPipeline::new(enclave_clone.clone());
                pipeline.generate_music(&audio_req).map(|res| crate::inference::GenerationResult {
                    model_id: res.model_id,
                    asset_filename: res.asset_filename,
                    width: 0,
                    height: 0,
                    duration_seconds: res.duration_seconds,
                    format: res.format,
                    prompt: req_clone.prompt.clone(),
                    latent_tail_filename: None,
                })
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
                let pipeline = crate::inference::acestep_pipeline::AceStepPipeline::new_with_lock(
                    crate::inference::acestep_pipeline::AceStepPipelineConfig::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&audio_req, &enclave_clone).map(|res| crate::inference::GenerationResult {
                    model_id: res.model_id,
                    asset_filename: res.asset_filename,
                    width: 0,
                    height: 0,
                    duration_seconds: res.duration_seconds,
                    format: res.format,
                    prompt: req_clone.prompt.clone(),
                    latent_tail_filename: None,
                })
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
                let pipeline = crate::inference::ming_tts::Ming3TtsPipeline::new_with_lock(
                    crate::inference::ming_tts::Ming3TtsConfig::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&audio_req, &enclave_clone).map(|res| crate::inference::GenerationResult {
                    model_id: res.model_id,
                    asset_filename: res.asset_filename,
                    width: 0,
                    height: 0,
                    duration_seconds: res.duration_seconds,
                    format: res.format,
                    prompt: req_clone.prompt.clone(),
                    latent_tail_filename: None,
                })
            }
            m if m.starts_with("minimax-h3-fastvideo") || m.contains("fastvideo") => {
                let pipeline = crate::inference::minimax_fastvideo::MiniMaxFastVideoPipeline::new_with_lock(
                    crate::inference::minimax_fastvideo::MiniMaxFastVideoConfig::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&req_clone, &enclave_clone)
            }
            m if m.starts_with("wan-2.1") => {
                let pipeline = crate::inference::wan2_1::Wan2_1Pipeline::new_with_lock(
                    crate::inference::wan2_1::Wan2_1Config::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&req_clone, &enclave_clone)
            }
            m if m.starts_with("ltx-video") => {
                let pipeline = crate::inference::ltx_video::LtxVideoPipeline::new_with_lock(
                    crate::inference::ltx_video::LtxVideoConfig::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&req_clone, &enclave_clone)
            }
            _ => {
                let pipeline = crate::inference::minimax_h3::MiniMaxH3Pipeline::new_with_lock(
                    crate::inference::minimax_h3::MiniMaxH3Config::default(),
                    manifest,
                    dev.clone(),
                    false,
                )?;
                pipeline.generate_to_file(&req_clone, &enclave_clone)
            }
        };

        let mut final_video = video_res?;
        let is_minimax_engine = !model_id_owned.starts_with("wan-2.1")
            && !model_id_owned.starts_with("ltx-video")
            && !model_id_owned.contains("ming")
            && !model_id_owned.contains("ace-step")
            && !model_id_owned.contains("acestep")
            && !model_id_owned.contains("ace-music")
            && !model_id_owned.contains("acemusic")
            && !model_id_owned.contains("seedvr2")
            && !model_id_owned.contains("sensenova");
        let minimax_native_conditioned =
            is_minimax_engine && req_clone.reference_audio.is_some() && req_clone.audio.unwrap_or(true);

        if let Some(speech_res) = synthesized_speech {
            let speech_wav_path = enclave_clone.join(&speech_res.asset_filename);
            if minimax_native_conditioned {
                let _ = std::fs::remove_file(&speech_wav_path);
            } else {
                let raw_video_path = enclave_clone.join(&final_video.asset_filename);
                let muxed_filename = format!("take_mixed_{}.mp4", uuid::Uuid::new_v4());
                let muxed_path = enclave_clone.join(&muxed_filename);
                if mux_video_with_speech(&raw_video_path, &speech_wav_path, &muxed_path, video_ambient_audio) {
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
                    Err(e) => Err(crate::inference::InferenceError::Config(format!("Inference task panicked: {}", e))),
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
        let _unloaded = vram_manager().unload_all();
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

    Ok(())
}

async fn execute_render_episode_job(
    plane: &dyn ControlPlane,
    job: &crate::model::Job,
) -> Result<(), ControlError> {
    let episode_id = job.payload.get("episode_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let episode_number = job.payload.get("episode_number").and_then(|v| v.as_i64()).unwrap_or(1);
    let scenes = job.payload.get("scenes").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let transition = job.payload.get("transition").and_then(|v| v.as_str()).unwrap_or("cut");

    println!(
        "[Episode Render] Stitching Episode {} ({} scenes, transition: {})",
        episode_number,
        scenes.len(),
        transition
    );

    let enclave_root = crate::enclave::get_enclave_dir().map_err(|_| ControlError::Persistence)?;
    let output_filename = format!("episode_{}_final_{}.mp4", episode_number, uuid::Uuid::new_v4().simple());
    let output_path = enclave_root.join(&output_filename);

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

    match concat_episode_scenes(&enclave_root, &scene_paths, &output_path) {
        Ok(_) => {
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
    Ok(())
}
