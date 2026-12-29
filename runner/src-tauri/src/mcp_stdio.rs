//! Local stdio MCP server (`rti-runner mcp`).
//!
//! Runs directly on the user's agent machine (no Node.js, no `mcp-remote`, no cloud MCP).
//! Uses `https://mcp.rti.ai` strictly for Firebase auth, online runner discovery, and
//! 1-time ephemeral WebRTC SDP/ICE signaling. All prompts, jobs, takes, profiles, and
//! media bytes travel directly peer-to-peer over WebRTC DataChannels (`rti-rpc` and
//! `rti-assets`) between this process and the user's GPU runners.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::auth::TokenProvider;
use crate::state::AppState;
use crate::webrtc::P2pRunnerClient;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const PROHIBITED_WEIGHT_EXTS: [&str; 7] = [
    ".ckpt", ".pt", ".bin", ".pth", ".pickle", ".pkl", ".joblib",
];

fn now_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn validate_safetensors_policy_str(value: &str, field: &str) -> Result<(), String> {
    let lower = value.trim().to_ascii_lowercase();
    for ext in PROHIBITED_WEIGHT_EXTS {
        if lower.ends_with(ext) {
            return Err(format!(
                "Security policy violation: '{value}' in '{field}' is strictly prohibited. ONLY '.safetensors' weights are permitted."
            ));
        }
    }
    Ok(())
}

fn validate_safetensors_args(args: &Value) -> Result<(), String> {
    let Some(obj) = args.as_object() else {
        return Ok(());
    };
    if let Some(fmt) = obj.get("weights_format").and_then(|v| v.as_str()) {
        if !fmt.trim().eq_ignore_ascii_case("safetensors") {
            return Err(format!(
                "Security policy violation: weights_format '{fmt}' is strictly prohibited. ONLY '.safetensors' is permitted."
            ));
        }
    }
    for key in [
        "model_id",
        "upscale_model_id",
        "model",
        "weights_path",
        "model_path",
        "lora_path",
        "vae_path",
    ] {
        if let Some(s) = obj.get(key).and_then(|v| v.as_str()) {
            validate_safetensors_policy_str(s, key)?;
        }
    }
    if let Some(loras) = obj.get("loras").and_then(|v| v.as_array()) {
        for (idx, entry) in loras.iter().enumerate() {
            if let Some(name) = entry.get("name").and_then(|v| v.as_str()) {
                let trimmed = name.trim();
                if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
                    return Err(format!(
                        "Invalid loras[{idx}].name '{trimmed}': filename-only .safetensors names are required"
                    ));
                }
                validate_safetensors_policy_str(trimmed, &format!("loras[{idx}].name"))?;
                if !trimmed.to_ascii_lowercase().ends_with(".safetensors") {
                    return Err(format!(
                        "Security policy violation: loras[{idx}].name '{trimmed}' must end with .safetensors"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn resolve_default_model_id(tool_name: &str, args: &Value) -> String {
    if let Some(m) = args.get("model_id").and_then(|v| v.as_str()) {
        if !m.trim().is_empty() {
            return m.trim().to_string();
        }
    }
    match tool_name {
        "rti_generate_image" | "rti_edit_image" => "sensenova-u1.6-int8-convrot.safetensors".into(),
        "rti_generate_music" => "ace-music-v1-flash.safetensors".into(),
        "rti_upscale_take" => "seedvr2-3b-int8-convrot.safetensors".into(),
        "rti_face_fix" => "minimax-h3-ref2va-turbo-8step-int8.safetensors".into(),
        _ => {
            let has_audio = args
                .get("reference_audio_path")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty())
                || args
                    .get("reference_audio_paths")
                    .and_then(|v| v.as_array())
                    .is_some_and(|a| !a.is_empty());
            let has_img = args
                .get("reference_image_paths")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty());
            if has_audio || has_img {
                "minimax-h3-ref2va-turbo-4step-int8.safetensors".into()
            } else {
                "minimax-h3-pi-4step-dwd-int8.safetensors".into()
            }
        }
    }
}

pub fn mcp_tools_schema() -> Value {
    json!([
        { "name": "rti_list_runners", "description": "List online and offline GPU runners registered to your RTI account.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "rti_get_model_catalog", "description": "List approved .safetensors models supported by RTI.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "rti_generate_take", "description": "Generate synchronized video + audio on a GPU runner via P2P WebRTC. Local reference paths are auto-uploaded directly to the runner.", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "label": { "type": "string" }, "width": { "type": "integer" }, "height": { "type": "integer" }, "num_frames": { "type": "integer" }, "steps": { "type": "integer" }, "seed": { "type": "integer" }, "runner_id": { "type": "string" }, "first_frame_path": { "type": "string" }, "reference_image_paths": { "type": "array", "items": { "type": "string" } }, "reference_audio_paths": { "type": "array", "items": { "type": "string" } }, "loras": { "type": "array", "items": { "type": "object" } } } } },
        { "name": "rti_generate_image", "description": "Generate an image on a GPU runner via P2P WebRTC (SenseNova-U1.6).", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "label": { "type": "string" }, "width": { "type": "integer" }, "height": { "type": "integer" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_edit_image", "description": "Edit an existing image via instruction on a GPU runner over P2P WebRTC.", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "reference_image_paths": { "type": "array", "items": { "type": "string" } }, "model_id": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_generate_music", "description": "Generate 48 kHz stereo music/score on a GPU runner via P2P WebRTC (ACE Music V1 Flash).", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "duration_sec": { "type": "number" }, "lyrics": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_upscale_take", "description": "Upscale a video/image take on a GPU runner via P2P WebRTC (SPAN for 2D anime, SeedVR2 for photoreal/3D).", "inputSchema": { "type": "object", "properties": { "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "model_id": { "type": "string" }, "prompt": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_face_fix", "description": "Run H3 Face Fix portrait refinement on a video take via P2P WebRTC.", "inputSchema": { "type": "object", "properties": { "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "enabled": { "type": "boolean" }, "prompt": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_prepare_webrtc_upload", "description": "Upload a local media file directly to one or more GPU runners over P2P WebRTC DataChannel (or inspect online runners).", "inputSchema": { "type": "object", "properties": { "file_path": { "type": "string" }, "asset_id": { "type": "string" }, "runner_id": { "type": "string" }, "normalize_audio_32k": { "type": "boolean" } } } },
        { "name": "rti_inspect_take", "description": "Generate a contact sheet PNG + MP3 audio preview + motion stats locally on the GPU runner.", "inputSchema": { "type": "object", "properties": { "take_id": { "type": "string" }, "asset_id": { "type": "string" }, "start_sec": { "type": "number" }, "end_sec": { "type": "number" }, "grid_cols": { "type": "integer" }, "grid_rows": { "type": "integer" }, "burn_timestamps": { "type": "boolean" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_stitch_takes", "description": "Stitch multiple video/title_card clips with optional score/subtitles via FFmpeg locally on the GPU runner.", "inputSchema": { "type": "object", "properties": { "take_ids": { "type": "array", "items": { "type": "string" } }, "clips": { "type": "array", "items": { "type": "object" } }, "score_audio_asset_id": { "type": "string" }, "subtitles": { "type": "array", "items": { "type": "object" } }, "label": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_get_job_status", "description": "Query take/job status directly from connected GPU runners over P2P WebRTC.", "inputSchema": { "type": "object", "required": ["id"], "properties": { "id": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_list_takes", "description": "List recent takes directly from connected GPU runners over P2P WebRTC.", "inputSchema": { "type": "object", "properties": { "limit": { "type": "integer" } } } },
        { "name": "rti_get_asset", "description": "Download a rendered MP4/PNG/WAV asset directly from a GPU runner over P2P WebRTC to local disk.", "inputSchema": { "type": "object", "properties": { "asset_id": { "type": "string" }, "id": { "type": "string" }, "runner_id": { "type": "string" }, "output_path": { "type": "string" } } } },
        { "name": "rti_cancel_job", "description": "Cancel a queued or running job directly on connected GPU runners over P2P WebRTC.", "inputSchema": { "type": "object", "required": ["id"], "properties": { "id": { "type": "string" } } } },
        { "name": "rti_upsert_profile", "description": "Create or update a continuity profile stored locally on your GPU runner.", "inputSchema": { "type": "object", "required": ["name"], "properties": { "id": { "type": "string" }, "name": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_get_profile", "description": "Fetch a continuity profile directly from your GPU runners.", "inputSchema": { "type": "object", "required": ["id"], "properties": { "id": { "type": "string" } } } },
        { "name": "rti_list_profiles", "description": "List continuity profiles directly from your GPU runners.", "inputSchema": { "type": "object", "properties": {} } }
    ])
}

fn default_download_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("RTI_DOWNLOAD_DIR") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom.trim());
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join("Downloads").join("rti");
    }
    std::env::temp_dir().join("rti_downloads")
}

struct McpRuntime {
    backend_url: url::Url,
    token_provider: Arc<dyn TokenProvider>,
    http: reqwest::Client,
    peers: Mutex<HashMap<String, Arc<P2pRunnerClient>>>,
}

impl McpRuntime {
    async fn fetch_runners(&self) -> Result<Vec<Value>, String> {
        let token = self
            .token_provider
            .fresh_token()
            .await
            .map_err(|e| format!("Not authenticated ({e}). Run `rti-runner login` first."))?;
        let mut url = self.backend_url.clone();
        url.set_path("/runners");
        url.set_query(None);
        let resp = self
            .http
            .get(url)
            .bearer_auth(token)
            .send()
            .await
            .map_err(|e| format!("Failed listing runners: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GET /runners failed with HTTP {}", resp.status()));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid /runners JSON: {e}"))?;
        Ok(body
            .get("runners")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default())
    }

    async fn pick_runner(&self, explicit: Option<&str>) -> Result<String, String> {
        let runners = self.fetch_runners().await?;
        if let Some(id) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(found) = runners.iter().find(|r| {
                r.get("id").and_then(|v| v.as_str()) == Some(id)
                    || r.get("name").and_then(|v| v.as_str()) == Some(id)
            }) {
                let rid = found.get("id").and_then(|v| v.as_str()).unwrap_or(id);
                return Ok(rid.to_string());
            }
            return Ok(id.to_string());
        }
        // Prefer ws_connected runners first, then status == "online".
        if let Some(r) = runners.iter().find(|r| {
            r.get("ws_connected").and_then(|v| v.as_bool()) == Some(true)
        }) {
            if let Some(id) = r.get("id").and_then(|v| v.as_str()) {
                return Ok(id.to_string());
            }
        }
        if let Some(r) = runners
            .iter()
            .find(|r| r.get("status").and_then(|v| v.as_str()) == Some("online"))
        {
            if let Some(id) = r.get("id").and_then(|v| v.as_str()) {
                return Ok(id.to_string());
            }
        }
        Err("No online GPU runner found. Start `rti-runner` on your GPU machine first.".into())
    }

    async fn online_runner_ids(&self) -> Result<Vec<String>, String> {
        let runners = self.fetch_runners().await?;
        Ok(runners
            .into_iter()
            .filter(|r| {
                r.get("ws_connected").and_then(|v| v.as_bool()) == Some(true)
                    || r.get("status").and_then(|v| v.as_str()) == Some("online")
            })
            .filter_map(|r| r.get("id").and_then(|v| v.as_str()).map(str::to_string))
            .collect())
    }

    async fn get_peer(&self, runner_id: &str) -> Result<Arc<P2pRunnerClient>, String> {
        {
            let guard = self.peers.lock().await;
            if let Some(existing) = guard.get(runner_id) {
                if existing.is_open() {
                    return Ok(existing.clone());
                }
            }
        }
        let token = self
            .token_provider
            .fresh_token()
            .await
            .map_err(|e| format!("Authentication failed ({e}). Run `rti-runner login` first."))?;
        let client = Arc::new(
            P2pRunnerClient::connect(&self.backend_url, &token, runner_id).await?,
        );
        self.peers
            .lock()
            .await
            .insert(runner_id.to_string(), client.clone());
        Ok(client)
    }

    async fn maybe_upload_local_ref(
        &self,
        peer: &P2pRunnerClient,
        raw: &str,
        normalize_audio_32k: bool,
    ) -> Result<String, String> {
        let path = Path::new(raw);
        if path.exists() && path.is_file() {
            let asset_id = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("upload.bin")
                .to_string();
            let receipt = peer
                .upload_file(path, &asset_id, normalize_audio_32k)
                .await?;
            return Ok(receipt.normalized_id.unwrap_or(receipt.asset_id));
        }
        Ok(raw.to_string())
    }

    async fn execute_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        validate_safetensors_args(args)?;

        match name {
            "rti_list_runners" => {
                let runners = self.fetch_runners().await?;
                Ok(json!({ "runners": runners, "count": runners.len() }))
            }
            "rti_get_model_catalog" => {
                Ok(json!({
                    "policy": "strictly_safetensors_only",
                    "models": [
                        { "id": "minimax-h3-pi-4step-dwd-int8.safetensors", "kind": "video_audio" },
                        { "id": "minimax-h3-ref2va-turbo-4step-int8.safetensors", "kind": "video_audio_ref" },
                        { "id": "minimax-h3-ref2va-turbo-8step-int8.safetensors", "kind": "video_audio_ref" },
                        { "id": "minimax-h3-ref2va-int8.safetensors", "kind": "video_audio_ref" },
                        { "id": "sensenova-u1.6-int8-convrot.safetensors", "kind": "image_gen_edit" },
                        { "id": "ace-music-v1-flash.safetensors", "kind": "music" },
                        { "id": "ace-step-1.5-turbo.safetensors", "kind": "music" },
                        { "id": "ming-3.0-tts-0.5b.safetensors", "kind": "tts_voice_clone" },
                        { "id": "span-modern-spanimation-2x.safetensors", "kind": "upscale_anime" },
                        { "id": "seedvr2-3b-int8-convrot.safetensors", "kind": "upscale_photoreal" }
                    ]
                }))
            }
            "rti_prepare_webrtc_upload" => {
                let explicit = args.get("runner_id").and_then(|v| v.as_str());
                let runner_id = self.pick_runner(explicit).await?;
                if let Some(fp) = args.get("file_path").and_then(|v| v.as_str()) {
                    let path = Path::new(fp);
                    if !path.exists() {
                        return Err(format!("Local file not found: {fp}"));
                    }
                    let asset_id = args
                        .get("asset_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            path.file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("upload.bin")
                                .to_string()
                        });
                    let normalize = args
                        .get("normalize_audio_32k")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let peer = self.get_peer(&runner_id).await?;
                    let r = peer.upload_file(path, &asset_id, normalize).await?;
                    return Ok(json!({
                        "mode": "p2p_webrtc_direct",
                        "runner_id": r.runner_id,
                        "asset_id": r.asset_id,
                        "normalized_id": r.normalized_id,
                        "sha256": r.sha256,
                        "bytes_sent": r.bytes_sent,
                    }));
                }
                Ok(json!({
                    "mode": "p2p_webrtc_direct",
                    "runner_id": runner_id,
                    "note": "Pass local file paths directly to rti_generate_take / rti_prepare_webrtc_upload; bytes transfer P2P over WebRTC DataChannel."
                }))
            }
            "rti_generate_take"
            | "rti_generate_image"
            | "rti_edit_image"
            | "rti_generate_music"
            | "rti_upscale_take"
            | "rti_face_fix"
            | "rti_inspect_take"
            | "rti_stitch_takes" => {
                if name == "rti_face_fix"
                    && args.get("enabled").and_then(|v| v.as_bool()) == Some(false)
                {
                    return Ok(json!({ "skipped": true, "reason": "face_fix_disabled" }));
                }
                let explicit = args.get("runner_id").and_then(|v| v.as_str());
                let runner_id = self.pick_runner(explicit).await?;
                let peer = self.get_peer(&runner_id).await?;

                let mut payload = args.clone();
                if let Some(p_obj) = payload.as_object_mut() {
                    // Auto-upload any local filesystem reference paths directly over P2P DataChannel.
                    for key in ["first_frame_path", "first_frame", "source_asset_id", "source_image"] {
                        if let Some(raw) = p_obj.get(key).and_then(|v| v.as_str()).map(str::to_string) {
                            let staged = self.maybe_upload_local_ref(&peer, &raw, false).await?;
                            p_obj.insert(key.to_string(), json!(staged));
                        }
                    }
                    if let Some(raw) = p_obj
                        .get("reference_audio_path")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                    {
                        let staged = self.maybe_upload_local_ref(&peer, &raw, true).await?;
                        p_obj.insert("reference_audio_path".to_string(), json!(staged));
                    }
                    if let Some(arr) = p_obj
                        .get("reference_image_paths")
                        .and_then(|v| v.as_array())
                        .cloned()
                    {
                        let mut staged_imgs = Vec::with_capacity(arr.len());
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                staged_imgs.push(json!(self.maybe_upload_local_ref(&peer, s, false).await?));
                            }
                        }
                        p_obj.insert("reference_image_paths".to_string(), Value::Array(staged_imgs));
                    }
                    if let Some(arr) = p_obj
                        .get("reference_audio_paths")
                        .and_then(|v| v.as_array())
                        .cloned()
                    {
                        let mut staged_auds = Vec::with_capacity(arr.len());
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                staged_auds.push(json!(self.maybe_upload_local_ref(&peer, s, true).await?));
                            }
                        }
                        p_obj.insert("reference_audio_paths".to_string(), Value::Array(staged_auds));
                    }
                }

                let take_id = uuid::Uuid::new_v4().to_string();
                let job_id = uuid::Uuid::new_v4().to_string();
                let model_id = resolve_default_model_id(name, &payload);
                let job_type = match name {
                    "rti_generate_image" | "rti_edit_image" => "image_generate",
                    "rti_inspect_take" => "inspect_take",
                    "rti_stitch_takes" => "stitch_takes",
                    _ => "generate_take",
                };
                if let Some(p_obj) = payload.as_object_mut() {
                    p_obj.insert("take_id".to_string(), json!(take_id));
                    p_obj.insert("model_id".to_string(), json!(model_id));
                    p_obj.insert("weights_format".to_string(), json!("safetensors"));
                    if name == "rti_face_fix" {
                        p_obj.insert("action".to_string(), json!("face_fix"));
                    }
                }
                let prompt = payload
                    .get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or(name)
                    .to_string();
                let label = payload
                    .get("label")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("{} ({})", name.trim_start_matches("rti_"), &take_id[..8]));
                let now = now_sec();
                let take = json!({
                    "id": take_id,
                    "label": label,
                    "prompt": prompt,
                    "model_id": model_id,
                    "status": "queued",
                    "stage": "Dispatched over P2P WebRTC",
                    "progress": 0,
                    "image": null,
                    "error_message": null,
                    "elapsed_seconds": null,
                    "metadata": { "tool": name, "runner_id": runner_id },
                    "created_at": now,
                    "updated_at": now,
                });
                let job = json!({
                    "id": job_id,
                    "runner_id": runner_id,
                    "take_id": take_id,
                    "job_type": job_type,
                    "status": "queued",
                    "payload": payload,
                    "created_at": now,
                    "updated_at": now,
                });
                let res = peer
                    .rpc("enqueue_job", json!({ "take": take, "job": job }), Duration::from_secs(20))
                    .await?;
                Ok(json!({
                    "mode": "p2p_webrtc_direct",
                    "runner_id": runner_id,
                    "take": res.get("take").cloned().unwrap_or(take),
                    "job": res.get("job").cloned().unwrap_or(job),
                }))
            }
            "rti_get_job_status" => {
                let id = args
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if id.is_empty() {
                    return Err("id is required".into());
                }
                let candidates = match args.get("runner_id").and_then(|v| v.as_str()) {
                    Some(r) if !r.trim().is_empty() => vec![r.trim().to_string()],
                    _ => self.online_runner_ids().await?,
                };
                for rid in candidates {
                    if let Ok(peer) = self.get_peer(&rid).await {
                        if let Ok(v) = peer.rpc("get_take", json!({ "id": id }), Duration::from_secs(10)).await {
                            if let Some(take) = v.get("take").filter(|t| !t.is_null()) {
                                return Ok(json!({ "runner_id": rid, "take": take }));
                            }
                        }
                    }
                }
                Err(format!("Job or Take '{id}' not found on any online runner"))
            }
            "rti_list_takes" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
                let mut merged = Vec::new();
                for rid in self.online_runner_ids().await? {
                    if let Ok(peer) = self.get_peer(&rid).await {
                        if let Ok(v) = peer
                            .rpc("list_takes", json!({ "limit": limit }), Duration::from_secs(10))
                            .await
                        {
                            if let Some(arr) = v.get("takes").and_then(|a| a.as_array()) {
                                for mut t in arr.iter().cloned() {
                                    if let Some(obj) = t.as_object_mut() {
                                        obj.insert("runner_id".to_string(), json!(rid));
                                    }
                                    merged.push(t);
                                }
                            }
                        }
                    }
                }
                merged.sort_by(|a, b| {
                    let ta = a.get("created_at").and_then(|v| v.as_i64()).unwrap_or(0);
                    let tb = b.get("created_at").and_then(|v| v.as_i64()).unwrap_or(0);
                    tb.cmp(&ta)
                });
                merged.truncate(limit.clamp(1, 200));
                Ok(json!({ "takes": merged, "count": merged.len() }))
            }
            "rti_get_asset" => {
                let asset_id = args
                    .get("asset_id")
                    .or_else(|| args.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if asset_id.is_empty() {
                    return Err("asset_id is required".into());
                }
                let explicit = args.get("runner_id").and_then(|v| v.as_str());
                let runner_id = self.pick_runner(explicit).await?;
                let peer = self.get_peer(&runner_id).await?;
                let dest = args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| default_download_dir().join(asset_id));
                let receipt = peer.download_file(asset_id, &dest).await?;
                Ok(json!({
                    "mode": "p2p_webrtc_direct",
                    "runner_id": receipt.runner_id,
                    "asset_id": receipt.asset_id,
                    "local_path": receipt.local_path,
                    "bytes_received": receipt.bytes_received,
                }))
            }
            "rti_cancel_job" => {
                let id = args
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if id.is_empty() {
                    return Err("id is required".into());
                }
                let mut cancelled = false;
                for rid in self.online_runner_ids().await? {
                    if let Ok(peer) = self.get_peer(&rid).await {
                        if let Ok(v) = peer.rpc("cancel_job", json!({ "id": id }), Duration::from_secs(10)).await {
                            if v.get("cancelled").and_then(|b| b.as_bool()) == Some(true) {
                                cancelled = true;
                            }
                        }
                    }
                }
                Ok(json!({ "id": id, "cancelled": cancelled }))
            }
            "rti_upsert_profile" => {
                let explicit = args.get("runner_id").and_then(|v| v.as_str());
                let runner_id = self.pick_runner(explicit).await?;
                let peer = self.get_peer(&runner_id).await?;
                let res = peer
                    .rpc("upsert_profile", json!({ "profile": args }), Duration::from_secs(10))
                    .await?;
                Ok(json!({ "runner_id": runner_id, "profile": res.get("profile").cloned().unwrap_or(args.clone()) }))
            }
            "rti_get_profile" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("").trim();
                for rid in self.online_runner_ids().await? {
                    if let Ok(peer) = self.get_peer(&rid).await {
                        if let Ok(v) = peer.rpc("get_profile", json!({ "id": id }), Duration::from_secs(10)).await {
                            if let Some(p) = v.get("profile").filter(|p| !p.is_null()) {
                                return Ok(json!({ "runner_id": rid, "profile": p }));
                            }
                        }
                    }
                }
                Err(format!("Profile '{id}' not found on any online runner"))
            }
            "rti_list_profiles" => {
                let mut by_id: HashMap<String, Value> = HashMap::new();
                for rid in self.online_runner_ids().await? {
                    if let Ok(peer) = self.get_peer(&rid).await {
                        if let Ok(v) = peer.rpc("list_profiles", json!({}), Duration::from_secs(10)).await {
                            if let Some(arr) = v.get("profiles").and_then(|a| a.as_array()) {
                                for p in arr {
                                    if let Some(pid) = p.get("id").and_then(|v| v.as_str()) {
                                        by_id.insert(pid.to_string(), p.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                let profiles: Vec<Value> = by_id.into_values().collect();
                Ok(json!({ "profiles": profiles, "count": profiles.len() }))
            }
            _ => Err(format!("Unknown MCP tool: {name}")),
        }
    }
}

pub async fn dispatch_jsonrpc_pure(method: &str, id: Value, params: &Value) -> Option<Value> {
    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": { "tools": {}, "resources": {} },
                "serverInfo": { "name": "rti-runner-mcp", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "RTI local stdio MCP server. Communicates directly with your GPU runners over P2P WebRTC DataChannels (zero cloud job/take/media storage). Strictly .safetensors-only."
            }
        })),
        "notifications/initialized" => None,
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": mcp_tools_schema() }
        })),
        "resources/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "resources": [
                    { "uri": "rti://runners", "name": "Connected GPU Runners", "mimeType": "application/json" },
                    { "uri": "rti://catalog", "name": "SafeTensors Model Catalog", "mimeType": "application/json" },
                    { "uri": "rti://takes", "name": "Recent Takes (P2P)", "mimeType": "application/json" }
                ]
            }
        })),
        _ => {
            let _ = params;
            None
        }
    }
}

pub fn run_mcp_stdio_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");

    rt.block_on(async {
        let state = AppState::from_environment();
        let Some(config) = state.config.as_ref() else {
            eprintln!("[RTI MCP] Runner configuration missing.");
            std::process::exit(1);
        };
        let Some(provider) = state.token_provider.as_ref() else {
            eprintln!("[RTI MCP] Authentication provider not configured.");
            std::process::exit(1);
        };
        let runtime = McpRuntime {
            backend_url: config.backend_url.clone(),
            token_provider: provider.clone(),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .expect("reqwest client"),
            peers: Mutex::new(HashMap::new()),
        };

        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut out = stdout.lock();

        for line_res in stdin.lock().lines() {
            let Ok(line) = line_res else { break };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": "Parse error" }
                });
                let _ = writeln!(out, "{err}");
                let _ = out.flush();
                continue;
            };
            let id = req.get("id").cloned().unwrap_or(Value::Null);
            let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
            let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

            // Notifications have no id
            if method == "notifications/initialized" {
                continue;
            }

            let response = if let Some(pure) = dispatch_jsonrpc_pure(method, id.clone(), &params).await {
                pure
            } else if method == "tools/call" {
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match runtime.execute_tool(tool_name, &tool_args).await {
                    Ok(output) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&output).unwrap_or_default() }],
                            "structuredContent": output,
                            "isError": false
                        }
                    }),
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": msg }],
                            "isError": true
                        }
                    }),
                }
            } else if method == "resources/read" {
                let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
                let tool_res = match uri {
                    "rti://runners" => runtime.execute_tool("rti_list_runners", &json!({})).await,
                    "rti://catalog" => runtime.execute_tool("rti_get_model_catalog", &json!({})).await,
                    "rti://takes" => runtime.execute_tool("rti_list_takes", &json!({ "limit": 50 })).await,
                    _ => Err(format!("Unknown resource URI: {uri}")),
                };
                match tool_res {
                    Ok(data) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": serde_json::to_string_pretty(&data).unwrap_or_default()
                            }]
                        }
                    }),
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32000, "message": msg }
                    }),
                }
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("Method not found: {method}") }
                })
            };

            let _ = writeln!(out, "{response}");
            let _ = out.flush();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mcp_stdio_initialize_and_tools_list() {
        let init = dispatch_jsonrpc_pure("initialize", json!(1), &json!({})).await.unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "rti-runner-mcp");

        let list = dispatch_jsonrpc_pure("tools/list", json!(2), &json!({})).await.unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 18);
        assert!(tools.iter().any(|t| t["name"] == "rti_generate_take"));
        assert!(tools.iter().any(|t| t["name"] == "rti_face_fix"));
        assert!(tools.iter().any(|t| t["name"] == "rti_get_asset"));
    }

    #[test]
    fn mcp_stdio_enforces_safetensors_only() {
        assert!(validate_safetensors_args(&json!({ "model_id": "bad.ckpt" })).is_err());
        assert!(validate_safetensors_args(&json!({ "model_id": "bad.pt" })).is_err());
        assert!(validate_safetensors_args(&json!({ "loras": [{ "name": "evil.bin" }] })).is_err());
        assert!(validate_safetensors_args(&json!({ "loras": [{ "name": "../escape.safetensors" }] })).is_err());
        assert!(validate_safetensors_args(&json!({
            "model_id": "minimax-h3-ref2va-int8.safetensors",
            "loras": [{ "name": "h3_anime_lora.safetensors" }]
        }))
        .is_ok());
    }
}
