//! Local stdio MCP server (`rti-runner mcp`) over direct LAN/VPN HTTP (`:8787`).
//!
//! Zero Node.js, zero `mcp-remote`, zero WebSockets, zero cloud relay.
//! Supports two runner discovery modes:
//! 1. **Zero-cloud mode:** set `RTI_RUNNER_URLS=http://192.168.1.10:8787,http://192.168.1.11:8787`
//!    (with optional `RTI_LAN_SECRET`). Never contacts `mcp.rti.ai`!
//! 2. **Auth-directory mode:** fetches `GET /runners` from `mcp.rti.ai` using your
//!    Firebase session and reads each runner's `capabilities.lan_url`.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;

use crate::auth::TokenProvider;
use crate::state::AppState;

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
        { "name": "rti_list_runners", "description": "List online and offline GPU runners (from RTI_RUNNER_URLS or auth directory).", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "rti_get_model_catalog", "description": "List approved .safetensors models supported by RTI.", "inputSchema": { "type": "object", "properties": {} } },
        { "name": "rti_generate_take", "description": "Generate synchronized video + audio directly on a GPU runner over LAN/VPN HTTP. Local reference paths are auto-uploaded directly.", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "label": { "type": "string" }, "width": { "type": "integer" }, "height": { "type": "integer" }, "num_frames": { "type": "integer" }, "steps": { "type": "integer" }, "seed": { "type": "integer" }, "runner_id": { "type": "string" }, "first_frame_path": { "type": "string" }, "reference_image_paths": { "type": "array", "items": { "type": "string" } }, "reference_audio_paths": { "type": "array", "items": { "type": "string" } }, "loras": { "type": "array", "items": { "type": "object" } } } } },
        { "name": "rti_generate_image", "description": "Generate an image directly on a GPU runner over LAN/VPN HTTP (SenseNova-U1.6).", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "label": { "type": "string" }, "width": { "type": "integer" }, "height": { "type": "integer" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_edit_image", "description": "Edit an existing image via instruction directly on a GPU runner.", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "reference_image_paths": { "type": "array", "items": { "type": "string" } }, "model_id": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_generate_music", "description": "Generate 48 kHz stereo music/score directly on a GPU runner (ACE Music V1 Flash).", "inputSchema": { "type": "object", "required": ["prompt"], "properties": { "prompt": { "type": "string" }, "model_id": { "type": "string" }, "duration_sec": { "type": "number" }, "lyrics": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_upscale_take", "description": "Upscale a video/image take directly on a GPU runner (SPAN for 2D anime, SeedVR2 for photoreal/3D).", "inputSchema": { "type": "object", "properties": { "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "model_id": { "type": "string" }, "prompt": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_face_fix", "description": "Run H3 Face Fix portrait refinement directly on a GPU runner.", "inputSchema": { "type": "object", "properties": { "source_take_id": { "type": "string" }, "source_asset_id": { "type": "string" }, "enabled": { "type": "boolean" }, "prompt": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_prepare_webrtc_upload", "description": "Upload a local media file directly to a GPU runner over LAN/VPN HTTP (PUT /assets/<id>).", "inputSchema": { "type": "object", "properties": { "file_path": { "type": "string" }, "asset_id": { "type": "string" }, "runner_id": { "type": "string" }, "normalize_audio_32k": { "type": "boolean" } } } },
        { "name": "rti_inspect_take", "description": "Generate a contact sheet PNG + MP3 audio preview + motion stats locally on the GPU runner.", "inputSchema": { "type": "object", "properties": { "take_id": { "type": "string" }, "asset_id": { "type": "string" }, "start_sec": { "type": "number" }, "end_sec": { "type": "number" }, "grid_cols": { "type": "integer" }, "grid_rows": { "type": "integer" }, "burn_timestamps": { "type": "boolean" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_stitch_takes", "description": "Stitch multiple video/title_card clips with optional score/subtitles via FFmpeg locally on the GPU runner.", "inputSchema": { "type": "object", "properties": { "take_ids": { "type": "array", "items": { "type": "string" } }, "clips": { "type": "array", "items": { "type": "object" } }, "score_audio_asset_id": { "type": "string" }, "subtitles": { "type": "array", "items": { "type": "object" } }, "label": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_get_job_status", "description": "Query take/job status directly from GPU runners over LAN/VPN HTTP.", "inputSchema": { "type": "object", "required": ["id"], "properties": { "id": { "type": "string" }, "runner_id": { "type": "string" } } } },
        { "name": "rti_list_takes", "description": "List recent takes directly from GPU runners over LAN/VPN HTTP.", "inputSchema": { "type": "object", "properties": { "limit": { "type": "integer" } } } },
        { "name": "rti_get_asset", "description": "Download a rendered MP4/PNG/WAV asset directly from a GPU runner over LAN/VPN HTTP to local disk.", "inputSchema": { "type": "object", "properties": { "asset_id": { "type": "string" }, "id": { "type": "string" }, "runner_id": { "type": "string" }, "output_path": { "type": "string" } } } },
        { "name": "rti_cancel_job", "description": "Cancel a queued or running job directly on GPU runners over LAN/VPN HTTP.", "inputSchema": { "type": "object", "required": ["id"], "properties": { "id": { "type": "string" } } } },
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

#[derive(Debug, Clone)]
struct LanRunnerTarget {
    id: String,
    name: String,
    lan_url: String,
    raw: Value,
}

struct McpRuntime {
    backend_url: Option<url::Url>,
    token_provider: Option<Arc<dyn TokenProvider>>,
    lan_secret: Option<String>,
    static_runner_urls: Vec<String>,
    http: reqwest::Client,
}

impl McpRuntime {
    async fn runner_auth_token(&self) -> Result<String, String> {
        if let Some(secret) = self.lan_secret.as_ref().filter(|s| !s.trim().is_empty()) {
            return Ok(secret.trim().to_string());
        }
        if let Some(provider) = &self.token_provider {
            return provider
                .fresh_token()
                .await
                .map_err(|e| format!("Not authenticated ({e}). Run `rti-runner login` or set RTI_LAN_SECRET."));
        }
        Err("Not authenticated. Run `rti-runner login` or set RTI_LAN_SECRET.".into())
    }

    async fn fetch_runners(&self) -> Result<Vec<LanRunnerTarget>, String> {
        if !self.static_runner_urls.is_empty() {
            let mut list = Vec::new();
            for url in &self.static_runner_urls {
                let clean = url.trim().trim_end_matches('/').to_string();
                let mut id = clean.clone();
                let mut name = clean.clone();
                let mut online = false;
                if let Ok(resp) = self
                    .http
                    .get(format!("{clean}/healthz"))
                    .timeout(Duration::from_secs(3))
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        online = true;
                        if let Ok(j) = resp.json::<Value>().await {
                            if let Some(rid) = j.get("runner_id").and_then(|v| v.as_str()) {
                                id = rid.to_string();
                            }
                            if let Some(n) = j.get("name").and_then(|v| v.as_str()) {
                                name = n.to_string();
                            }
                        }
                    }
                }
                let raw = json!({
                    "id": id,
                    "name": name,
                    "status": if online { "online" } else { "offline" },
                    "capabilities": { "lan_url": clean },
                });
                list.push(LanRunnerTarget {
                    id,
                    name,
                    lan_url: clean,
                    raw,
                });
            }
            return Ok(list);
        }

        let Some(backend_url) = &self.backend_url else {
            return Err("Set RTI_RUNNER_URLS or configure RTI backend URL.".into());
        };
        let Some(provider) = &self.token_provider else {
            return Err("Not authenticated. Run `rti-runner login` or set RTI_RUNNER_URLS + RTI_LAN_SECRET.".into());
        };
        let token = provider
            .fresh_token()
            .await
            .map_err(|e| format!("Not authenticated ({e}). Run `rti-runner login` or set RTI_RUNNER_URLS + RTI_LAN_SECRET."))?;
        let mut url = backend_url.clone();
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
        let arr = body
            .get("runners")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(arr
            .into_iter()
            .map(|r| {
                let id = r.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let name = r.get("name").and_then(|v| v.as_str()).unwrap_or(&id).to_string();
                let lan_url = r
                    .get("capabilities")
                    .and_then(|c| c.get("lan_url"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim_end_matches('/')
                    .to_string();
                LanRunnerTarget { id, name, lan_url, raw: r }
            })
            .collect())
    }

    async fn pick_runner(&self, explicit: Option<&str>) -> Result<LanRunnerTarget, String> {
        let runners = self.fetch_runners().await?;
        let with_url: Vec<LanRunnerTarget> = runners
            .into_iter()
            .filter(|r| !r.lan_url.is_empty())
            .collect();
        if let Some(key) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(found) = with_url
                .iter()
                .find(|r| r.id == key || r.name == key || r.lan_url == key.trim_end_matches('/'))
            {
                return Ok(found.clone());
            }
            if key.starts_with("http://") || key.starts_with("https://") {
                return Ok(LanRunnerTarget {
                    id: key.to_string(),
                    name: key.to_string(),
                    lan_url: key.trim_end_matches('/').to_string(),
                    raw: json!({ "id": key, "capabilities": { "lan_url": key } }),
                });
            }
            return Err(format!("Runner '{key}' not found or has no advertised lan_url."));
        }
        if let Some(online) = with_url
            .iter()
            .find(|r| r.raw.get("status").and_then(|v| v.as_str()) == Some("online"))
        {
            return Ok(online.clone());
        }
        if let Some(first) = with_url.into_iter().next() {
            return Ok(first);
        }
        Err("No runner with a reachable lan_url found. Start `rti-runner` on your GPU machine or set RTI_RUNNER_URLS.".into())
    }

    async fn reachable_runners(&self) -> Result<Vec<LanRunnerTarget>, String> {
        Ok(self
            .fetch_runners()
            .await?
            .into_iter()
            .filter(|r| {
                !r.lan_url.is_empty()
                    && r.raw.get("status").and_then(|v| v.as_str()) == Some("online")
            })
            .collect())
    }

    async fn lan_rpc(
        &self,
        runner: &LanRunnerTarget,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let token = self.runner_auth_token().await?;
        let resp = self
            .http
            .post(format!("{}/rpc", runner.lan_url))
            .bearer_auth(token)
            .timeout(timeout)
            .json(&json!({ "method": method, "params": params }))
            .send()
            .await
            .map_err(|e| format!("Direct LAN RPC '{method}' to {} failed: {e}", runner.lan_url))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid LAN RPC JSON from {}: {e}", runner.lan_url))?;
        if !status.is_success() || body.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            let err = body
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Runner rejected RPC");
            return Err(format!("{err} (HTTP {status})"));
        }
        Ok(body.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn lan_upload(
        &self,
        runner: &LanRunnerTarget,
        file_path: &Path,
        asset_id: &str,
        normalize_audio_32k: bool,
    ) -> Result<Value, String> {
        let token = self.runner_auth_token().await?;
        let bytes = tokio::fs::read(file_path)
            .await
            .map_err(|e| format!("Failed reading {}: {e}", file_path.display()))?;
        let mut url = format!("{}/assets/{}", runner.lan_url, url_encode_segment(asset_id));
        if normalize_audio_32k {
            url.push_str("?normalize_audio_32k=true");
        }
        let resp = self
            .http
            .put(&url)
            .bearer_auth(token)
            .timeout(Duration::from_secs(120))
            .body(bytes)
            .send()
            .await
            .map_err(|e| format!("Direct LAN upload to {} failed: {e}", runner.lan_url))?;
        let status = resp.status();
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid upload response JSON: {e}"))?;
        if !status.is_success() {
            return Err(body
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Upload rejected")
                .to_string());
        }
        Ok(body)
    }

    async fn lan_download(
        &self,
        runner: &LanRunnerTarget,
        asset_id: &str,
        dest_path: &Path,
    ) -> Result<u64, String> {
        let token = self.runner_auth_token().await?;
        let url = format!("{}/assets/{}", runner.lan_url, url_encode_segment(asset_id));
        let mut resp = self
            .http
            .get(&url)
            .bearer_auth(token)
            .timeout(Duration::from_secs(300))
            .send()
            .await
            .map_err(|e| format!("Direct LAN download from {} failed: {e}", runner.lan_url))?;
        if !resp.status().is_success() {
            return Err(format!("Asset '{asset_id}' not found on {} (HTTP {})", runner.lan_url, resp.status()));
        }
        if let Some(parent) = dest_path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        let tmp = dest_path.with_extension("part");
        let mut file = tokio::fs::File::create(&tmp)
            .await
            .map_err(|e| format!("Failed creating {}: {e}", tmp.display()))?;
        let mut total: u64 = 0;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Download stream error: {e}"))?
        {
            file.write_all(&chunk)
                .await
                .map_err(|e| format!("Write failed: {e}"))?;
            total += chunk.len() as u64;
        }
        file.flush().await.map_err(|e| e.to_string())?;
        drop(file);
        tokio::fs::rename(&tmp, dest_path)
            .await
            .map_err(|e| format!("Failed finalizing {}: {e}", dest_path.display()))?;
        Ok(total)
    }

    async fn maybe_upload_local_ref(
        &self,
        runner: &LanRunnerTarget,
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
            let receipt = self
                .lan_upload(runner, path, &asset_id, normalize_audio_32k)
                .await?;
            return Ok(receipt
                .get("normalized_id")
                .and_then(|v| v.as_str())
                .or_else(|| receipt.get("asset_id").and_then(|v| v.as_str()))
                .unwrap_or(&asset_id)
                .to_string());
        }
        Ok(raw.to_string())
    }

    async fn execute_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        validate_safetensors_args(args)?;

        match name {
            "rti_list_runners" => {
                let runners: Vec<Value> = self.fetch_runners().await?.into_iter().map(|r| r.raw).collect();
                Ok(json!({ "runners": runners, "count": runners.len() }))
            }
            "rti_get_model_catalog" => Ok(json!({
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
            })),
            "rti_prepare_webrtc_upload" => {
                let runner = self.pick_runner(args.get("runner_id").and_then(|v| v.as_str())).await?;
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
                    let receipt = self.lan_upload(&runner, path, &asset_id, normalize).await?;
                    return Ok(json!({
                        "mode": "lan_direct",
                        "runner_id": runner.id,
                        "lan_url": runner.lan_url,
                        "receipt": receipt,
                    }));
                }
                Ok(json!({
                    "mode": "lan_direct",
                    "runner_id": runner.id,
                    "lan_url": runner.lan_url,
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
                let runner = self.pick_runner(args.get("runner_id").and_then(|v| v.as_str())).await?;
                let mut payload = args.clone();
                if let Some(p_obj) = payload.as_object_mut() {
                    for key in ["first_frame_path", "first_frame", "source_asset_id", "source_image"] {
                        if let Some(raw) = p_obj.get(key).and_then(|v| v.as_str()).map(str::to_string) {
                            let staged = self.maybe_upload_local_ref(&runner, &raw, false).await?;
                            p_obj.insert(key.to_string(), json!(staged));
                        }
                    }
                    if let Some(raw) = p_obj
                        .get("reference_audio_path")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                    {
                        let staged = self.maybe_upload_local_ref(&runner, &raw, true).await?;
                        p_obj.insert("reference_audio_path".to_string(), json!(staged));
                    }
                    if let Some(arr) = p_obj
                        .get("reference_image_paths")
                        .and_then(|v| v.as_array())
                        .cloned()
                    {
                        let mut staged = Vec::with_capacity(arr.len());
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                staged.push(json!(self.maybe_upload_local_ref(&runner, s, false).await?));
                            }
                        }
                        p_obj.insert("reference_image_paths".to_string(), Value::Array(staged));
                    }
                    if let Some(arr) = p_obj
                        .get("reference_audio_paths")
                        .and_then(|v| v.as_array())
                        .cloned()
                    {
                        let mut staged = Vec::with_capacity(arr.len());
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                staged.push(json!(self.maybe_upload_local_ref(&runner, s, true).await?));
                            }
                        }
                        p_obj.insert("reference_audio_paths".to_string(), Value::Array(staged));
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
                    "stage": "Dispatched over direct LAN HTTP",
                    "progress": 0,
                    "image": null,
                    "error_message": null,
                    "elapsed_seconds": null,
                    "metadata": { "tool": name, "runner_id": runner.id },
                    "created_at": now,
                    "updated_at": now,
                });
                let job = json!({
                    "id": job_id,
                    "runner_id": runner.id,
                    "take_id": take_id,
                    "job_type": job_type,
                    "status": "queued",
                    "payload": payload,
                    "created_at": now,
                    "updated_at": now,
                });
                let res = self
                    .lan_rpc(&runner, "enqueue_job", json!({ "take": take, "job": job }), Duration::from_secs(20))
                    .await?;
                Ok(json!({
                    "mode": "lan_direct",
                    "runner_id": runner.id,
                    "take": res.get("take").cloned().unwrap_or(take),
                    "job": res.get("job").cloned().unwrap_or(job),
                }))
            }
            "rti_get_job_status" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("").trim();
                if id.is_empty() {
                    return Err("id is required".into());
                }
                let candidates = match args.get("runner_id").and_then(|v| v.as_str()) {
                    Some(r) if !r.trim().is_empty() => vec![self.pick_runner(Some(r)).await?],
                    _ => self.reachable_runners().await?,
                };
                for r in candidates {
                    if let Ok(v) = self
                        .lan_rpc(&r, "get_take", json!({ "id": id }), Duration::from_secs(10))
                        .await
                    {
                        if let Some(take) = v.get("take").filter(|t| !t.is_null()) {
                            return Ok(json!({ "runner_id": r.id, "take": take }));
                        }
                    }
                }
                Err(format!("Job or Take '{id}' not found on any reachable runner"))
            }
            "rti_list_takes" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
                let mut merged = Vec::new();
                for r in self.reachable_runners().await? {
                    if let Ok(v) = self
                        .lan_rpc(&r, "list_takes", json!({ "limit": limit }), Duration::from_secs(10))
                        .await
                    {
                        if let Some(arr) = v.get("takes").and_then(|a| a.as_array()) {
                            for mut t in arr.iter().cloned() {
                                if let Some(obj) = t.as_object_mut() {
                                    obj.insert("runner_id".to_string(), json!(r.id));
                                }
                                merged.push(t);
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
                let runner = self.pick_runner(args.get("runner_id").and_then(|v| v.as_str())).await?;
                let dest = args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| default_download_dir().join(asset_id));
                let bytes = self.lan_download(&runner, asset_id, &dest).await?;
                Ok(json!({
                    "mode": "lan_direct",
                    "runner_id": runner.id,
                    "asset_id": asset_id,
                    "local_path": dest.to_string_lossy(),
                    "bytes_received": bytes,
                }))
            }
            "rti_cancel_job" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("").trim();
                if id.is_empty() {
                    return Err("id is required".into());
                }
                let mut cancelled = false;
                for r in self.reachable_runners().await? {
                    if let Ok(v) = self
                        .lan_rpc(&r, "cancel_job", json!({ "id": id }), Duration::from_secs(10))
                        .await
                    {
                        if v.get("cancelled").and_then(|b| b.as_bool()) == Some(true) {
                            cancelled = true;
                        }
                    }
                }
                Ok(json!({ "id": id, "cancelled": cancelled }))
            }
            "rti_upsert_profile" => {
                let runner = self.pick_runner(args.get("runner_id").and_then(|v| v.as_str())).await?;
                let res = self
                    .lan_rpc(&runner, "upsert_profile", json!({ "profile": args }), Duration::from_secs(10))
                    .await?;
                Ok(json!({ "runner_id": runner.id, "profile": res.get("profile").cloned().unwrap_or(args.clone()) }))
            }
            "rti_get_profile" => {
                let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("").trim();
                for r in self.reachable_runners().await? {
                    if let Ok(v) = self
                        .lan_rpc(&r, "get_profile", json!({ "id": id }), Duration::from_secs(10))
                        .await
                    {
                        if let Some(p) = v.get("profile").filter(|p| !p.is_null()) {
                            return Ok(json!({ "runner_id": r.id, "profile": p }));
                        }
                    }
                }
                Err(format!("Profile '{id}' not found on any reachable runner"))
            }
            "rti_list_profiles" => {
                let mut by_id: HashMap<String, Value> = HashMap::new();
                for r in self.reachable_runners().await? {
                    if let Ok(v) = self
                        .lan_rpc(&r, "list_profiles", json!({}), Duration::from_secs(10))
                        .await
                    {
                        if let Some(arr) = v.get("profiles").and_then(|a| a.as_array()) {
                            for p in arr {
                                if let Some(pid) = p.get("id").and_then(|v| v.as_str()) {
                                    by_id.insert(pid.to_string(), p.clone());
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

fn url_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub async fn dispatch_jsonrpc_pure(method: &str, id: Value, _params: &Value) -> Option<Value> {
    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": { "tools": {}, "resources": {} },
                "serverInfo": { "name": "rti-runner-mcp", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "RTI local stdio MCP server. Communicates directly with your GPU runners over LAN/VPN HTTP (port 8787) — zero WebSockets, zero cloud relay, zero cloud job/media storage. Strictly .safetensors-only."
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
                    { "uri": "rti://takes", "name": "Recent Takes (LAN Direct)", "mimeType": "application/json" }
                ]
            }
        })),
        _ => None,
    }
}

pub fn run_mcp_stdio_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");

    rt.block_on(async {
        let state = AppState::from_environment();
        let static_runner_urls: Vec<String> = std::env::var("RTI_RUNNER_URLS")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        let runtime = McpRuntime {
            backend_url: state.config.as_ref().map(|c| c.backend_url.clone()),
            token_provider: state
                .token_provider
                .as_ref()
                .map(|p| p.clone() as Arc<dyn TokenProvider>),
            lan_secret: std::env::var("RTI_LAN_SECRET").ok(),
            static_runner_urls,
            http: reqwest::Client::builder()
                .use_rustls_tls()
                .timeout(Duration::from_secs(30))
                .build()
                .expect("reqwest client"),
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
