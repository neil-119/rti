use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use webrtc::api::APIBuilder;
use webrtc::ice_transport::ice_server::RTCIceServer;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::peer_connection::RTCPeerConnection;

pub const MAX_TRANSFER_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_CHUNK_SIZE: u32 = 64 * 1024;
pub const MAX_TEXT_SIZE: usize = 32 * 1024;
pub const UPLOAD_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
pub const MAX_CHANNELS_PER_PEER: usize = 4;

#[derive(Debug, Error)]
pub enum TransferError {
    #[error("transfer exceeded size limit")]
    TooLarge,
    #[error("integrity check failed")]
    DigestMismatch,
    #[error("invalid protocol message")]
    InvalidProtocol,
    #[error("transfer cancelled or timed out")]
    Cancelled,
    #[error("storage error: {0}")]
    Storage(String),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TransferMetadata {
    pub transfer_id: String,
    pub content_type: String,
    pub byte_length: u64,
    pub sha256: String,
    pub chunk_size: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", content = "payload")]
#[serde(rename_all = "snake_case")]
pub enum ProtocolMessage {
    Metadata(TransferMetadata),
    State(TransferState),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TransferState {
    Ready,
    Complete,
    Error(String),
}

pub struct WebRtcTransport {
    pub connection: Arc<RTCPeerConnection>,
}

impl WebRtcTransport {
    pub async fn new() -> Result<Self, webrtc::Error> {
        let api = APIBuilder::new().build();
        let config = RTCConfiguration {
            ice_servers: vec![RTCIceServer {
                urls: vec!["stun:stun.cloudflare.com:3478".to_string()],
                ..Default::default()
            }],
            ..Default::default()
        };
        let connection = Arc::new(api.new_peer_connection(config).await?);
        Ok(Self { connection })
    }
}

pub fn get_cache_dir() -> Result<PathBuf, TransferError> {
    let directory = std::env::temp_dir().join("rti_cache");
    std::fs::create_dir_all(&directory)
        .map_err(|error| TransferError::Storage(error.to_string()))?;
    Ok(directory)
}

pub struct ReceiverSession {
    metadata: Option<TransferMetadata>,
    file: Option<File>,
    partial_path: Option<PathBuf>,
    received: u64,
    hasher: Sha256,
}

impl ReceiverSession {
    pub fn new() -> Self {
        Self {
            metadata: None,
            file: None,
            partial_path: None,
            received: 0,
            hasher: Sha256::new(),
        }
    }

    pub fn handle_metadata(&mut self, metadata: TransferMetadata) -> Result<(), TransferError> {
        if self.metadata.is_some() || metadata.byte_length > MAX_TRANSFER_BYTES {
            return Err(if metadata.byte_length > MAX_TRANSFER_BYTES {
                TransferError::TooLarge
            } else {
                TransferError::InvalidProtocol
            });
        }
        if metadata.chunk_size == 0 || metadata.chunk_size > MAX_CHUNK_SIZE {
            return Err(TransferError::InvalidProtocol);
        }
        if !valid_identifier(&metadata.transfer_id)
            || metadata.content_type.is_empty()
            || metadata.content_type.len() > 128
            || !metadata
                .content_type
                .bytes()
                .all(|byte| byte.is_ascii_graphic())
            || metadata.sha256.len() != 64
            || !metadata.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(TransferError::InvalidProtocol);
        }

        let directory = get_cache_dir()?;
        let partial_path = directory.join(format!("{}.part", metadata.transfer_id));
        let completed_path = directory.join(format!("{}.cache", metadata.transfer_id));
        if completed_path.exists() {
            return Err(TransferError::InvalidProtocol);
        }
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial_path)
            .map_err(|error| TransferError::Storage(error.to_string()))?;

        self.file = Some(file);
        self.partial_path = Some(partial_path);
        self.metadata = Some(metadata);
        Ok(())
    }

    pub fn handle_chunk(&mut self, data: &[u8]) -> Result<(), TransferError> {
        let metadata = self
            .metadata
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?;
        if data.len() > metadata.chunk_size as usize {
            return Err(TransferError::InvalidProtocol);
        }
        let next = self
            .received
            .checked_add(data.len() as u64)
            .ok_or(TransferError::TooLarge)?;
        if next > metadata.byte_length {
            return Err(TransferError::TooLarge);
        }
        self.file
            .as_mut()
            .ok_or(TransferError::InvalidProtocol)?
            .write_all(data)
            .map_err(|error| TransferError::Storage(error.to_string()))?;
        self.hasher.update(data);
        self.received = next;
        Ok(())
    }

    pub async fn finalize(&mut self) -> Result<PathBuf, TransferError> {
        let metadata = self
            .metadata
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?;
        let transfer_id = metadata.transfer_id.clone();
        let expected_length = metadata.byte_length;
        let expected_digest = metadata.sha256.clone();
        if self.received != expected_length {
            return Err(TransferError::InvalidProtocol);
        }
        let digest = format!("{:x}", self.hasher.clone().finalize());
        if !digest.eq_ignore_ascii_case(&expected_digest) {
            self.remove_partial();
            return Err(TransferError::DigestMismatch);
        }

        let file = self.file.take().ok_or(TransferError::InvalidProtocol)?;
        file.sync_all()
            .map_err(|error| TransferError::Storage(error.to_string()))?;
        drop(file);
        let partial_path = self
            .partial_path
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?
            .clone();
        let completed_path = get_cache_dir()?.join(format!("{transfer_id}.cache"));
        if let Err(error) = std::fs::rename(&partial_path, &completed_path) {
            self.remove_partial();
            return Err(TransferError::Storage(error.to_string()));
        }
        self.partial_path = None;
        Ok(completed_path)
    }

    fn remove_partial(&mut self) {
        self.file.take();
        if let Some(path) = self.partial_path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Default for ReceiverSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ReceiverSession {
    fn drop(&mut self) {
        self.remove_partial();
    }
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

pub struct ActiveUpload {
    pub id: String,
    pub expected_size: u64,
    pub received_size: u64,
    pub expected_sha256: String,
    pub hasher: Sha256,
    pub temp_path: PathBuf,
    pub target_path: PathBuf,
    pub file: File,
    pub last_activity: std::time::Instant,
    pub normalize_audio_32k: bool,
}

#[derive(Debug, PartialEq)]
pub enum HandlerResponse {
    Text(String),
    StreamAsset { id: String, path: PathBuf },
    None,
}

pub struct DataChannelHandler {
    assets_dir: PathBuf,
    active_upload: Option<ActiveUpload>,
}

impl DataChannelHandler {
    pub fn new(assets_dir: PathBuf) -> Self {
        Self {
            assets_dir,
            active_upload: None,
        }
    }

    pub fn active_upload(&self) -> Option<&ActiveUpload> {
        self.active_upload.as_ref()
    }

    pub fn cancel_active_upload(&mut self) -> Option<String> {
        if let Some(upload) = self.active_upload.take() {
            drop(upload.file);
            let _ = std::fs::remove_file(&upload.temp_path);
            Some(upload.id)
        } else {
            None
        }
    }

    pub fn check_and_clean_idle_upload(&mut self) -> bool {
        if let Some(upload) = &self.active_upload {
            if upload.last_activity.elapsed() > UPLOAD_IDLE_TIMEOUT {
                let _ = self.cancel_active_upload();
                return true;
            }
        }
        false
    }

    pub fn handle_text(&mut self, text: &str) -> HandlerResponse {
        if text.len() > MAX_TEXT_SIZE {
            return HandlerResponse::Text(
                serde_json::json!({ "action": "error", "message": "Text frame exceeds MAX_TEXT_SIZE" }).to_string(),
            );
        }

        self.check_and_clean_idle_upload();
        let json: serde_json::Value = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(_) => {
                return HandlerResponse::Text(
                    serde_json::json!({ "action": "error", "message": "Invalid JSON payload" }).to_string(),
                );
            }
        };

        let action = match json.get("action").and_then(|v| v.as_str()) {
            Some(a) => a,
            None => {
                return HandlerResponse::Text(
                    serde_json::json!({ "action": "error", "message": "Missing action field" }).to_string(),
                );
            }
        };

        match action {
            "list_assets" => {
                let assets = self.list_assets_internal();
                HandlerResponse::Text(
                    serde_json::json!({ "action": "asset_list", "assets": assets }).to_string(),
                )
            }
            "get_asset" => {
                let id = match json.get("id").and_then(|v| v.as_str()) {
                    Some(id) => id,
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing asset id" }).to_string(),
                        );
                    }
                };
                match crate::enclave::resolve_safe_path(&self.assets_dir, id) {
                    Ok(path) => {
                        if path.exists() {
                            HandlerResponse::StreamAsset {
                                id: id.to_string(),
                                path,
                            }
                        } else {
                            HandlerResponse::Text(
                                serde_json::json!({ "action": "error", "message": format!("Asset not found: {}", id) }).to_string(),
                            )
                        }
                    }
                    Err(e) => HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": format!("Invalid asset id: {}", e) }).to_string(),
                    ),
                }
            }
            "delete_asset" => {
                let id = match json.get("id").and_then(|v| v.as_str()) {
                    Some(id) => id,
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing asset id" }).to_string(),
                        );
                    }
                };
                match crate::enclave::resolve_safe_path(&self.assets_dir, id) {
                    Ok(path) => {
                        if path.exists() {
                            match std::fs::remove_file(path) {
                                Ok(()) => HandlerResponse::Text(
                                    serde_json::json!({ "action": "asset_deleted", "id": id, "success": true }).to_string(),
                                ),
                                Err(e) => HandlerResponse::Text(
                                    serde_json::json!({ "action": "error", "message": format!("Delete error: {}", e) }).to_string(),
                                ),
                            }
                        } else {
                            HandlerResponse::Text(
                                serde_json::json!({ "action": "error", "message": format!("Asset not found: {}", id) }).to_string(),
                            )
                        }
                    }
                    Err(e) => HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": format!("Invalid asset id: {}", e) }).to_string(),
                    ),
                }
            }
            "upload_start" => {
                let id = match json.get("id").and_then(|v| v.as_str()) {
                    Some(id) if !id.trim().is_empty() => id.trim(),
                    _ => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing or empty id for upload_start" }).to_string(),
                        );
                    }
                };
                let size = match json.get("size").and_then(|v| v.as_u64()) {
                    Some(s) if s > 0 && s <= MAX_TRANSFER_BYTES => s,
                    Some(_) => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Size exceeds maximum allowed limit (2GB) or is zero" }).to_string(),
                        );
                    }
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing mandatory size in upload_start" }).to_string(),
                        );
                    }
                };
                let sha256 = match json.get("sha256").and_then(|v| v.as_str()) {
                    Some(s) if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) => s.to_ascii_lowercase(),
                    Some(_) => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Invalid sha256 format (must be 64 hex characters)" }).to_string(),
                        );
                    }
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing mandatory sha256 in upload_start" }).to_string(),
                        );
                    }
                };

                let target_path = match crate::enclave::resolve_safe_path(&self.assets_dir, id) {
                    Ok(p) => p,
                    Err(e) => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": e.to_string() }).to_string(),
                        );
                    }
                };
                // Cancel any existing active upload on THIS channel handler before starting a new one
                let _ = self.cancel_active_upload();

                // Generate a unique per-upload temporary file name in assets_dir
                // Format: .{id}.{uuid}.part so it remains hidden, non-colliding, and filtered from asset lists
                let upload_token = uuid::Uuid::new_v4().simple();
                let temp_name = format!(".{}.{}.part", id, upload_token);
                let temp_path = target_path.with_file_name(&temp_name);

                let normalize_audio_32k = json
                    .get("normalize_audio_32k")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temp_path)
                {
                    Ok(f) => {
                        self.active_upload = Some(ActiveUpload {
                            id: id.to_string(),
                            expected_size: size,
                            received_size: 0,
                            expected_sha256: sha256,
                            hasher: Sha256::new(),
                            temp_path,
                            target_path,
                            file: f,
                            last_activity: std::time::Instant::now(),
                            normalize_audio_32k,
                        });
                        let ready_msg = if normalize_audio_32k {
                            serde_json::json!({ "action": "upload_ready", "id": id, "normalize_audio_32k": true })
                        } else {
                            serde_json::json!({ "action": "upload_ready", "id": id })
                        };
                        HandlerResponse::Text(ready_msg.to_string())
                    }
                    Err(e) => HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": format!("File create error: {}", e) }).to_string(),
                    ),
                }
            }
            "upload_finish" => {
                let id = match json.get("id").and_then(|v| v.as_str()) {
                    Some(id) => id,
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "Missing id in upload_finish" }).to_string(),
                        );
                    }
                };
                let upload = match self.active_upload.take() {
                    Some(u) => u,
                    None => {
                        return HandlerResponse::Text(
                            serde_json::json!({ "action": "error", "message": "No active upload in progress" }).to_string(),
                        );
                    }
                };

                if upload.id != id {
                    drop(upload.file);
                    let _ = std::fs::remove_file(&upload.temp_path);
                    return HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": "Upload ID mismatch" }).to_string(),
                    );
                }

                if upload.received_size != upload.expected_size {
                    drop(upload.file);
                    let _ = std::fs::remove_file(&upload.temp_path);
                    return HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": "Received size does not match declared size" }).to_string(),
                    );
                }

                let computed_sha256 = format!("{:x}", upload.hasher.finalize());
                if !computed_sha256.eq_ignore_ascii_case(&upload.expected_sha256) {
                    drop(upload.file);
                    let _ = std::fs::remove_file(&upload.temp_path);
                    return HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": "SHA-256 digest mismatch" }).to_string(),
                    );
                }

                drop(upload.file);
                if let Err(e) = std::fs::rename(&upload.temp_path, &upload.target_path) {
                    let _ = std::fs::remove_file(&upload.temp_path);
                    HandlerResponse::Text(
                        serde_json::json!({ "action": "error", "message": format!("Rename error: {}", e) }).to_string(),
                    )
                } else {
                    let mut normalized_id: Option<String> = None;
                    let mut normalize_error: Option<String> = None;
                    if upload.normalize_audio_32k {
                        match normalize_audio_to_32k_wav(&self.assets_dir, &upload.target_path, id) {
                            Ok(norm_name) => normalized_id = Some(norm_name),
                            Err(err) => normalize_error = Some(err),
                        }
                    }
                    let meta = self.get_single_asset_meta(&upload.target_path, id);
                    let mut resp = serde_json::json!({
                        "action": "asset_uploaded",
                        "asset": meta,
                        "success": true,
                        "sha256": computed_sha256
                    });
                    if let Some(ref norm) = normalized_id {
                        resp["normalized_id"] = serde_json::Value::String(norm.clone());
                    }
                    if let Some(ref err) = normalize_error {
                        resp["normalize_warning"] = serde_json::Value::String(err.clone());
                    }
                    HandlerResponse::Text(resp.to_string())
                }
            }
            "upload_cancel" => {
                let id = json.get("id").and_then(|v| v.as_str());
                if let Some(cancelled_id) = self.cancel_active_upload() {
                    HandlerResponse::Text(
                        serde_json::json!({ "action": "upload_cancelled", "id": cancelled_id }).to_string(),
                    )
                } else {
                    HandlerResponse::Text(
                        serde_json::json!({ "action": "upload_cancelled", "id": id.unwrap_or("") }).to_string(),
                    )
                }
            }
            "upload_asset" => {
                HandlerResponse::Text(
                    serde_json::json!({ "action": "error", "message": "Legacy base64 upload is disabled. Use chunked upload." }).to_string(),
                )
            }
            _ => HandlerResponse::Text(
                serde_json::json!({ "action": "error", "message": format!("Unknown action: {}", action) }).to_string(),
            ),
        }
    }

    pub fn handle_binary(&mut self, data: &[u8]) -> Option<String> {
        if self.check_and_clean_idle_upload() {
            return Some(
                serde_json::json!({ "action": "error", "message": "Active upload timed out due to inactivity" }).to_string(),
            );
        }

        let chunk_len = data.len() as u64;
        if chunk_len > MAX_CHUNK_SIZE as u64 {
            let _ = self.cancel_active_upload();
            return Some(
                serde_json::json!({ "action": "error", "message": "Chunk size exceeds MAX_CHUNK_SIZE limit" }).to_string(),
            );
        }

        let upload = match self.active_upload.as_mut() {
            Some(u) => u,
            None => {
                return Some(
                    serde_json::json!({ "action": "error", "message": "Binary chunk received without active upload" }).to_string(),
                );
            }
        };

        let next_size = upload.received_size.saturating_add(chunk_len);
        if next_size > upload.expected_size || next_size > MAX_TRANSFER_BYTES {
            let _ = self.cancel_active_upload();
            return Some(
                serde_json::json!({ "action": "error", "message": "Upload exceeded size limit" }).to_string(),
            );
        }

        use std::io::Write;
        upload.hasher.update(data);
        if let Err(e) = upload.file.write_all(data) {
            let _ = self.cancel_active_upload();
            return Some(
                serde_json::json!({ "action": "error", "message": format!("Write error: {}", e) }).to_string(),
            );
        }

        upload.received_size = next_size;
        upload.last_activity = std::time::Instant::now();
        None
    }

    fn list_assets_internal(&self) -> Vec<crate::enclave::AssetMetadata> {
        if !self.assets_dir.exists() {
            return Vec::new();
        }
        let mut assets = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&self.assets_dir) {
            for entry in entries.flatten() {
                if let Ok(metadata) = entry.metadata() {
                    if metadata.is_file() {
                        if let Some(name) = entry.file_name().to_str() {
                            if name.starts_with('.') || name.ends_with(".part") {
                                continue;
                            }
                            let modified_at = metadata
                                .modified()
                                .ok()
                                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                .map(|d| d.as_secs());
                            let full_path = entry.path().to_string_lossy().to_string();
                            assets.push(crate::enclave::AssetMetadata {
                                id: name.to_string(),
                                byte_length: metadata.len(),
                                modified_at,
                                mime_type: crate::enclave::infer_mime(name),
                                path: Some(full_path),
                            });
                        }
                    }
                }
            }
        }
        assets.sort_by(|a, b| b.modified_at.unwrap_or(0).cmp(&a.modified_at.unwrap_or(0)));
        assets
    }

    fn get_single_asset_meta(&self, path: &Path, id: &str) -> Option<crate::enclave::AssetMetadata> {
        let meta = std::fs::metadata(path).ok()?;
        let modified_at = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        Some(crate::enclave::AssetMetadata {
            id: id.to_string(),
            byte_length: meta.len(),
            modified_at,
            mime_type: crate::enclave::infer_mime(id),
            path: Some(path.to_string_lossy().to_string()),
        })
    }
}

/// Normalizes an uploaded audio reference inside the runner enclave to a clean
/// true 32 kHz stereo <= 15.0s PCM WAV (`<stem>_32k.wav`) for MiniMax-H3 Ref2VA voice cloning.
fn normalize_audio_to_32k_wav(
    assets_dir: &Path,
    source_path: &Path,
    asset_id: &str,
) -> Result<String, String> {
    let stem = Path::new(asset_id)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("voice_ref");
    let norm_name = if stem.ends_with("_32k") {
        format!("{stem}.wav")
    } else {
        format!("{stem}_32k.wav")
    };
    let dest_path = crate::enclave::resolve_safe_path(assets_dir, &norm_name)
        .map_err(|e| format!("Invalid normalized audio path: {e}"))?;
    let temp_dest = dest_path.with_file_name(format!(".{}.{}.wav", norm_name, uuid::Uuid::new_v4().simple()));
    let ffmpeg_bin = crate::inference::ffmpeg::resolve_ffmpeg_bin();
    let status = std::process::Command::new(&ffmpeg_bin)
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &source_path.to_string_lossy(),
            "-vn",
            "-t",
            "15.0",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            &temp_dest.to_string_lossy(),
        ])
        .status()
        .map_err(|e| format!("Failed to launch ffmpeg ({ffmpeg_bin}): {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&temp_dest);
        return Err(format!("ffmpeg 32kHz normalization exited with status {status}"));
    }
    std::fs::rename(&temp_dest, &dest_path)
        .map_err(|e| format!("Failed finalizing normalized WAV: {e}"))?;
    Ok(norm_name)
}

impl Drop for DataChannelHandler {
    fn drop(&mut self) {
        self.cancel_active_upload();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(transfer_id: &str, data: &[u8]) -> TransferMetadata {
        TransferMetadata {
            transfer_id: transfer_id.into(),
            content_type: "text/plain".into(),
            byte_length: data.len() as u64,
            sha256: format!("{:x}", Sha256::digest(data)),
            chunk_size: 1024,
        }
    }

    #[test]
    fn rejects_oversized_metadata() {
        let mut session = ReceiverSession::new();
        let mut value = metadata("oversized", b"");
        value.byte_length = MAX_TRANSFER_BYTES + 1;
        assert!(matches!(
            session.handle_metadata(value),
            Err(TransferError::TooLarge)
        ));
    }

    #[test]
    fn rejects_path_like_transfer_id() {
        let mut session = ReceiverSession::new();
        assert!(matches!(
            session.handle_metadata(metadata("../escape", b"hello")),
            Err(TransferError::InvalidProtocol)
        ));
    }

    #[tokio::test]
    async fn streams_verifies_and_saves() {
        let data = b"hello world";
        let id = format!("stream-test-{}", std::process::id());
        let mut session = ReceiverSession::new();
        session.handle_metadata(metadata(&id, data)).unwrap();
        session.handle_chunk(data).unwrap();
        let path = session.finalize().await.unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello world");
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn rejects_invalid_digest() {
        let data = b"hello world";
        let id = format!("digest-test-{}", std::process::id());
        let mut value = metadata(&id, data);
        value.sha256 = "0".repeat(64);
        let mut session = ReceiverSession::new();
        session.handle_metadata(value).unwrap();
        session.handle_chunk(data).unwrap();
        assert!(matches!(
            session.finalize().await,
            Err(TransferError::DigestMismatch)
        ));
    }

    #[tokio::test]
    async fn removes_partial_file_when_final_rename_fails() {
        let data = b"hello world";
        let id = format!("rename-test-{}", std::process::id());
        let mut session = ReceiverSession::new();
        session.handle_metadata(metadata(&id, data)).unwrap();
        session.handle_chunk(data).unwrap();

        let directory = get_cache_dir().unwrap();
        let partial_path = directory.join(format!("{id}.part"));
        let completed_path = directory.join(format!("{id}.cache"));
        std::fs::create_dir(&completed_path).unwrap();

        assert!(matches!(
            session.finalize().await,
            Err(TransferError::Storage(_))
        ));
        assert!(!partial_path.exists());
        std::fs::remove_dir(completed_path).unwrap();
    }

    #[test]
    fn test_datachannel_upload_success_and_digest_mismatch() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        let content = b"sample video payload data for testing";
        let expected_sha = format!("{:x}", Sha256::digest(content));

        // 1. Successful upload flow
        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "video1.mp4",
            "size": content.len(),
            "sha256": expected_sha
        }).to_string();

        let resp = handler.handle_text(&start_msg);
        assert_eq!(resp, HandlerResponse::Text(serde_json::json!({ "action": "upload_ready", "id": "video1.mp4" }).to_string()));
        let temp_path1 = handler.active_upload().unwrap().temp_path.clone();
        assert!(temp_path1.exists());

        // Send binary data
        let bin_res = handler.handle_binary(content);
        assert!(bin_res.is_none());

        // Finish upload
        let finish_msg = serde_json::json!({ "action": "upload_finish", "id": "video1.mp4" }).to_string();
        let finish_resp = handler.handle_text(&finish_msg);
        match finish_resp {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["action"], "asset_uploaded");
                assert_eq!(v["success"], true);
                assert_eq!(v["sha256"], expected_sha);
            }
            _ => panic!("Expected Text response for upload_finish"),
        }
        assert!(temp_dir.join("video1.mp4").exists());
        assert!(!temp_path1.exists());

        // 2. Digest mismatch flow
        let start_msg2 = serde_json::json!({
            "action": "upload_start",
            "id": "video2.mp4",
            "size": content.len(),
            "sha256": "0".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start_msg2);
        let temp_path2 = handler.active_upload().unwrap().temp_path.clone();
        assert!(temp_path2.exists());
        let _ = handler.handle_binary(content);
        let finish_msg2 = serde_json::json!({ "action": "upload_finish", "id": "video2.mp4" }).to_string();
        let finish_resp2 = handler.handle_text(&finish_msg2);
        match finish_resp2 {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["action"], "error");
                assert_eq!(v["message"], "SHA-256 digest mismatch");
            }
            _ => panic!("Expected Text response"),
        }
        // Assert cleanup
        assert!(!temp_dir.join("video2.mp4").exists());
        assert!(!temp_path2.exists());
        assert!(handler.active_upload().is_none());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_upload_cancel_and_unexpected_size() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_cancel_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        // Test explicit cancellation
        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "cancel_me.mp4",
            "size": 1000,
            "sha256": "a".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start_msg);
        let cancel_temp = handler.active_upload().unwrap().temp_path.clone();
        assert!(cancel_temp.exists());

        let _ = handler.handle_binary(b"partial");
        let cancel_msg = serde_json::json!({ "action": "upload_cancel", "id": "cancel_me.mp4" }).to_string();
        let cancel_resp = handler.handle_text(&cancel_msg);
        assert_eq!(cancel_resp, HandlerResponse::Text(serde_json::json!({ "action": "upload_cancelled", "id": "cancel_me.mp4" }).to_string()));
        assert!(!cancel_temp.exists());
        assert!(handler.active_upload().is_none());

        // Test unexpected size exceeding declared
        let start_msg2 = serde_json::json!({
            "action": "upload_start",
            "id": "overflow.mp4",
            "size": 10,
            "sha256": "b".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start_msg2);
        let overflow_temp = handler.active_upload().unwrap().temp_path.clone();
        assert!(overflow_temp.exists());

        let overflow_chunk = vec![0u8; 20];
        let err_resp = handler.handle_binary(&overflow_chunk);
        assert!(err_resp.is_some());
        let err_val: serde_json::Value = serde_json::from_str(&err_resp.unwrap()).unwrap();
        assert_eq!(err_val["action"], "error");
        assert_eq!(err_val["message"], "Upload exceeded size limit");
        assert!(!overflow_temp.exists());
        assert!(handler.active_upload().is_none());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_chunk_exceeds_max_chunk_size() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_chunk_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "huge_chunk.mp4",
            "size": 200_000,
            "sha256": "c".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start_msg);
        let huge_temp = handler.active_upload().unwrap().temp_path.clone();
        assert!(huge_temp.exists());

        let oversized_chunk = vec![0u8; (MAX_CHUNK_SIZE + 1) as usize];
        let err_resp = handler.handle_binary(&oversized_chunk);
        assert!(err_resp.is_some());
        let err_val: serde_json::Value = serde_json::from_str(&err_resp.unwrap()).unwrap();
        assert_eq!(err_val["action"], "error");
        assert_eq!(err_val["message"], "Chunk size exceeds MAX_CHUNK_SIZE limit");
        assert!(!huge_temp.exists());
        assert!(handler.active_upload().is_none());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_mandatory_metadata_and_legacy_rejection() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_meta_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        // Missing sha256
        let no_sha = serde_json::json!({
            "action": "upload_start",
            "id": "no_sha.mp4",
            "size": 100
        }).to_string();
        let resp = handler.handle_text(&no_sha);
        match resp {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["message"], "Missing mandatory sha256 in upload_start");
            }
            _ => panic!("Expected text error"),
        }

        // Missing size
        let no_size = serde_json::json!({
            "action": "upload_start",
            "id": "no_size.mp4",
            "sha256": "d".repeat(64)
        }).to_string();
        let resp2 = handler.handle_text(&no_size);
        match resp2 {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["message"], "Missing mandatory size in upload_start");
            }
            _ => panic!("Expected text error"),
        }

        // Legacy base64 upload route
        let legacy = serde_json::json!({
            "action": "upload_asset",
            "id": "legacy.mp4",
            "data_base64": "aGVsbG8="
        }).to_string();
        let resp3 = handler.handle_text(&legacy);
        match resp3 {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["message"], "Legacy base64 upload is disabled. Use chunked upload.");
            }
            _ => panic!("Expected text error"),
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_rejects_oversized_text() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_oversized_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        let oversized_str = "a".repeat(MAX_TEXT_SIZE + 10);
        let resp = handler.handle_text(&oversized_str);
        match resp {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["action"], "error");
                assert_eq!(v["message"], "Text frame exceeds MAX_TEXT_SIZE");
            }
            _ => panic!("Expected text response for oversized text frame"),
        }

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_idle_upload_timeout_cleanup() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_idle_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "idle_asset.mp4",
            "size": 1024,
            "sha256": "a".repeat(64)
        }).to_string();

        let resp = handler.handle_text(&start_msg);
        assert!(matches!(resp, HandlerResponse::Text(_)));
        let part_file = handler.active_upload().unwrap().temp_path.clone();
        assert!(part_file.exists());

        // Simulate idle timeout by winding back last_activity
        if let Some(upload) = handler.active_upload.as_mut() {
            upload.last_activity = std::time::Instant::now() - (UPLOAD_IDLE_TIMEOUT + std::time::Duration::from_secs(5));
        }

        // Sending binary chunk should detect idle timeout and clean up
        let bin_err = handler.handle_binary(b"some data");
        assert!(bin_err.is_some());
        let err_json: serde_json::Value = serde_json::from_str(&bin_err.unwrap()).unwrap();
        assert_eq!(err_json["action"], "error");
        assert_eq!(err_json["message"], "Active upload timed out due to inactivity");

        // Verify state and .part file are cleaned up
        assert!(handler.active_upload().is_none());
        assert!(!part_file.exists());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_replacement_ownership_cleanup() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_replace_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        // Start upload for file1
        let start1 = serde_json::json!({
            "action": "upload_start",
            "id": "first.mp4",
            "size": 2048,
            "sha256": "1".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start1);
        let _ = handler.handle_text(&start1);
        let part1 = handler.active_upload().unwrap().temp_path.clone();
        assert!(part1.exists());
        assert_eq!(handler.active_upload().unwrap().id, "first.mp4");

        // Start upload for file2 without cancelling file1
        let start2 = serde_json::json!({
            "action": "upload_start",
            "id": "second.mp4",
            "size": 4096,
            "sha256": "2".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start2);
        let part2 = handler.active_upload().unwrap().temp_path.clone();

        // file1's .part must be deleted, and file2's .part must exist
        assert!(!part1.exists(), "Previous upload part file must be deleted on replacement");
        assert!(part2.exists(), "New upload part file must exist");
        assert_eq!(handler.active_upload().unwrap().id, "second.mp4");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_explicit_cancel_on_channel_close() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_close_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let mut handler = DataChannelHandler::new(temp_dir.clone());

        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "closing.mp4",
            "size": 1024,
            "sha256": "c".repeat(64)
        }).to_string();
        let _ = handler.handle_text(&start_msg);
        let part_file = handler.active_upload().unwrap().temp_path.clone();
        assert!(part_file.exists());

        // Explicit cancel like on_close / on_error
        let cancelled = handler.cancel_active_upload();
        assert_eq!(cancelled, Some("closing.mp4".to_string()));
        assert!(handler.active_upload().is_none());
        assert!(!part_file.exists(), "Part file must be removed upon explicit cancellation");

        // Test Drop cleans up as well
        let _ = handler.handle_text(&start_msg);
        let part_file2 = handler.active_upload().unwrap().temp_path.clone();
        assert!(part_file2.exists());
        drop(handler);
        assert!(!part_file2.exists(), "Part file must be removed when DataChannelHandler is dropped");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_independent_channel_handlers_isolation() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_iso_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);

        // Two independent handlers representing two separate DataChannels
        let mut handler_a = DataChannelHandler::new(temp_dir.clone());
        let mut handler_b = DataChannelHandler::new(temp_dir.clone());

        let start_a = serde_json::json!({
            "action": "upload_start",
            "id": "file_a.mp4",
            "size": 100,
            "sha256": "a".repeat(64)
        }).to_string();
        let start_b = serde_json::json!({
            "action": "upload_start",
            "id": "file_b.mp4",
            "size": 200,
            "sha256": "b".repeat(64)
        }).to_string();

        let _ = handler_a.handle_text(&start_a);
        let _ = handler_b.handle_text(&start_b);

        let part_a = handler_a.active_upload().unwrap().temp_path.clone();
        let part_b = handler_b.active_upload().unwrap().temp_path.clone();
        assert!(part_a.exists());
        assert!(part_b.exists());

        // Channel B closes/errors and cancels its upload
        let cancelled_b = handler_b.cancel_active_upload();
        assert_eq!(cancelled_b, Some("file_b.mp4".to_string()));
        assert!(!part_b.exists(), "Channel B part file should be removed on cancel");

        // Channel A's active upload must remain intact!
        assert!(part_a.exists(), "Channel A part file must NOT be affected by Channel B's cancellation");
        assert!(handler_a.active_upload().is_some());
        assert_eq!(handler_a.active_upload().unwrap().id, "file_a.mp4");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_datachannel_concurrent_same_asset_id_isolation_and_atomic_completion() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_same_id_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);

        // Handlers A and B uploading concurrently to the SAME asset ID "shared_asset.bin"
        let mut handler_a = DataChannelHandler::new(temp_dir.clone());
        let mut handler_b = DataChannelHandler::new(temp_dir.clone());

        let content_a = b"AAAA_payload_content_for_upload_a";
        let sha_a = format!("{:x}", Sha256::digest(content_a));
        let content_b = b"BBBB_different_payload_for_upload_b";
        let sha_b = format!("{:x}", Sha256::digest(content_b));

        let start_a = serde_json::json!({
            "action": "upload_start",
            "id": "shared_asset.mp4",
            "size": content_a.len(),
            "sha256": sha_a
        }).to_string();
        let start_b = serde_json::json!({
            "action": "upload_start",
            "id": "shared_asset.mp4",
            "size": content_b.len(),
            "sha256": sha_b
        }).to_string();

        let resp_a = handler_a.handle_text(&start_a);
        assert!(matches!(resp_a, HandlerResponse::Text(_)));
        let resp_b = handler_b.handle_text(&start_b);
        assert!(matches!(resp_b, HandlerResponse::Text(_)));

        let temp_path_a = handler_a.active_upload().unwrap().temp_path.clone();
        let temp_path_b = handler_b.active_upload().unwrap().temp_path.clone();

        // Must be separate distinct files, neither truncating or overwriting the other
        assert_ne!(temp_path_a, temp_path_b);
        assert!(temp_path_a.exists());
        assert!(temp_path_b.exists());

        // Interleave binary chunk writes
        assert!(handler_a.handle_binary(&content_a[..10]).is_none());
        assert!(handler_b.handle_binary(&content_b[..15]).is_none());
        assert!(handler_a.handle_binary(&content_a[10..]).is_none());
        assert!(handler_b.handle_binary(&content_b[15..]).is_none());

        // Channel B cancels; its temp file must be deleted, but Channel A's temp file MUST remain intact
        let cancelled_b = handler_b.cancel_active_upload();
        assert_eq!(cancelled_b, Some("shared_asset.mp4".to_string()));
        assert!(!temp_path_b.exists(), "Channel B temp file must be cleaned up on cancel");
        assert!(temp_path_a.exists(), "Channel A temp file must NOT be deleted by B's cancel");

        // Channel A finishes successfully
        let finish_a = serde_json::json!({
            "action": "upload_finish",
            "id": "shared_asset.mp4"
        }).to_string();
        let finish_resp = handler_a.handle_text(&finish_a);
        match finish_resp {
            HandlerResponse::Text(s) => {
                let v: serde_json::Value = serde_json::from_str(&s).unwrap();
                assert_eq!(v["success"], true);
                assert_eq!(v["sha256"], sha_a);
            }
            _ => panic!("Expected text response"),
        }

        // Final target file in enclave must contain exactly complete, uncorrupted content A
        let final_path = temp_dir.join("shared_asset.mp4");
        assert!(final_path.exists());
        let read_content = std::fs::read(&final_path).unwrap();
        assert_eq!(read_content, content_a, "Final file must match verified content A exactly");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[tokio::test]
    async fn test_datachannel_periodic_idle_cleanup_without_subsequent_messages() {
        let temp_dir = std::env::temp_dir().join(format!("rti_dc_periodic_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let handler = Arc::new(tokio::sync::Mutex::new(DataChannelHandler::new(temp_dir.clone())));

        let start_msg = serde_json::json!({
            "action": "upload_start",
            "id": "idle_no_input.mp4",
            "size": 1024,
            "sha256": "f".repeat(64)
        }).to_string();

        {
            let mut guard = handler.lock().await;
            let _ = guard.handle_text(&start_msg);
            assert!(guard.active_upload().is_some());
        }

        let part_file = {
            let guard = handler.lock().await;
            guard.active_upload().unwrap().temp_path.clone()
        };
        assert!(part_file.exists());

        // Simulate idle timeout by winding back last_activity
        {
            let mut guard = handler.lock().await;
            if let Some(upload) = guard.active_upload.as_mut() {
                upload.last_activity = std::time::Instant::now() - (UPLOAD_IDLE_TIMEOUT + std::time::Duration::from_secs(5));
            }
        }

        // Spawn periodic watcher with weak ownership (identical to production logic)
        let weak_handler = Arc::downgrade(&handler);
        let channel_closed = Arc::new(tokio::sync::Notify::new());
        let watcher_closed = channel_closed.clone();

        let watcher = tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(50));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = watcher_closed.notified() => break,
                    _ = interval.tick() => {
                        if let Some(h) = weak_handler.upgrade() {
                            let mut guard = h.lock().await;
                            if guard.check_and_clean_idle_upload() {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        });

        // Wait for watcher to trigger idle cleanup without sending ANY subsequent input frame!
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), watcher).await;

        // Verify active upload was cancelled and part file deleted
        {
            let guard = handler.lock().await;
            assert!(guard.active_upload().is_none(), "Active upload must be cleaned up without any input frames");
        }
        assert!(!part_file.exists(), "Part file must be removed by periodic watcher without input frames");

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
