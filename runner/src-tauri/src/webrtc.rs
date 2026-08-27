use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use webrtc::api::APIBuilder;
use webrtc::ice_transport::ice_server::RTCIceServer;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::peer_connection::RTCPeerConnection;

pub const MAX_TRANSFER_BYTES: u64 = 100 * 1024 * 1024;
pub const MAX_CHUNK_SIZE: u32 = 64 * 1024;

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
                urls: vec![
                    "stun:stun.cloudflare.com:3478".to_string(),
                    "stun:stun.l.google.com:19302".to_string(),
                ],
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
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SignalMessage {
    #[serde(alias = "to_peer")]
    pub target_peer: String,
    #[serde(rename = "type", alias = "kind")]
    pub msg_type: String,
    pub payload: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_peer: Option<String>,
}

#[cfg(feature = "desktop")]
pub async fn start_signaling_loop(
    app: tauri::AppHandle,
    tenant_id: String,
    runner_id: String,
    cancel: crate::control::CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use tokio::sync::{mpsc, Mutex};
    use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
    use futures_util::{StreamExt, SinkExt};
    use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;
    use webrtc::peer_connection::RTCPeerConnection;
    use webrtc::data_channel::RTCDataChannel;
    use webrtc::data_channel::data_channel_message::DataChannelMessage;
    use webrtc::ice_transport::ice_candidate::RTCIceCandidateInit;
    use bytes::Bytes;
    
    let url = format!("ws://127.0.0.1:8081/api/v1/signal/ws?room_id={}&peer_id={}", tenant_id, runner_id);
    
    while !cancel.cancelled() {
        crate::append_log(Some(&app), &format!("[Signaling] Connecting to signaling server: {}", url));
        let ws_stream = match connect_async(&url).await {
            Ok((s, _)) => {
                crate::append_log(Some(&app), "[Signaling] WebSocket connected successfully");
                s
            },
            Err(e) => {
                crate::append_log(Some(&app), &format!("[Signaling] WebSocket connect failed: {}. Retrying in 2s...", e));
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                continue;
            }
        };

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let (tx, mut rx) = mpsc::channel::<Message>(32);
        let peers: Arc<Mutex<HashMap<String, Arc<RTCPeerConnection>>>> = Arc::new(Mutex::new(HashMap::new()));
        
        let write_task = tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if ws_write.send(msg).await.is_err() {
                    break;
                }
            }
        });
        
        while let Some(msg) = ws_read.next().await {
            if cancel.cancelled() {
                break;
            }
            match msg {
                Ok(Message::Text(text)) => {
                    crate::append_log(Some(&app), &format!("[Signaling] Received WS text: {}", text));
                    if let Ok(signal) = serde_json::from_str::<SignalMessage>(&text) {
                        let from_peer = match signal.from_peer {
                            Some(p) => p,
                            None => continue,
                        };
                        
                        if signal.msg_type == "offer" {
                            crate::append_log(Some(&app), &format!("[WebRTC] Processing offer from peer: {}", from_peer));
                            let offer: RTCSessionDescription = match serde_json::from_value(signal.payload) {
                                Ok(o) => o,
                                Err(e) => {
                                    crate::append_log(Some(&app), &format!("[WebRTC] Failed to parse offer: {}", e));
                                    continue;
                                }
                            };
                            let transport = match WebRtcTransport::new().await {
                                Ok(t) => t,
                                Err(e) => {
                                    crate::append_log(Some(&app), &format!("[WebRTC] Failed to create WebRtcTransport: {}", e));
                                    continue;
                                }
                            };

                            peers.lock().await.insert(from_peer.clone(), transport.connection.clone());
                            
                            let tx_clone = tx.clone();
                            let from_peer_clone = from_peer.clone();
                            let app_ice = app.clone();
                            transport.connection.on_ice_candidate(Box::new(move |c| {
                                let tx = tx_clone.clone();
                                let to_peer = from_peer_clone.clone();
                                let app = app_ice.clone();
                                Box::pin(async move {
                                    if let Some(candidate) = c {
                                        if let Ok(json) = candidate.to_json() {
                                            crate::append_log(Some(&app), &format!("[WebRTC] Generated ICE candidate for {}", to_peer));
                                            let msg = SignalMessage {
                                                from_peer: None,
                                                target_peer: to_peer,
                                                msg_type: "ice".to_string(),
                                                payload: serde_json::to_value(json).unwrap(),
                                            };
                                            let _ = tx.send(Message::Text(serde_json::to_string(&msg).unwrap())).await;
                                        }
                                    }
                                })
                            }));
                            
                            #[allow(dead_code)]
                            struct ActiveUpload {
                                id: String,
                                expected_size: u64,
                                received_size: u64,
                                temp_path: PathBuf,
                                target_path: PathBuf,
                                file: std::fs::File,
                            }
                            let active_upload: Arc<tokio::sync::Mutex<Option<ActiveUpload>>> = Arc::new(tokio::sync::Mutex::new(None));

                            let app_clone = app.clone();
                            transport.connection.on_data_channel(Box::new(move |d: Arc<RTCDataChannel>| {
                                let d_clone = Arc::clone(&d);
                                let app = app_clone.clone();
                                let active_upload_dc = active_upload.clone();
                                crate::append_log(Some(&app), "[WebRTC] Remote peer opened DataChannel");
                                Box::pin(async move {
                                    let d2 = d_clone.clone();
                                    let active_upload_msg = active_upload_dc.clone();
                                    d_clone.on_message(Box::new(move |msg: DataChannelMessage| {
                                        let app = app.clone();
                                        let d2 = d2.clone();
                                        let active_upload = active_upload_msg.clone();
                                        Box::pin(async move {
                                            if msg.is_string {
                                                if let Ok(text) = String::from_utf8(msg.data.to_vec()) {
                                                    crate::append_log(Some(&app), &format!("[WebRTC DC] Request: {}", text));
                                                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) {
                                                    if let Some(action) = json.get("action").and_then(|v| v.as_str()) {
                                                        if action == "list_assets" {
                                                            if let Ok(assets) = crate::enclave::list_assets(&app) {
                                                                let resp = serde_json::json!({ "action": "asset_list", "assets": assets }).to_string();
                                                                crate::append_log(Some(&app), &format!("[WebRTC DC] Sending asset list ({} items)", assets.len()));
                                                                let _ = d2.send_text(resp).await;
                                                            }
                                                        } else if action == "get_asset" {
                                                            if let Some(id) = json.get("id").and_then(|v| v.as_str()) {
                                                                crate::append_log(Some(&app), &format!("[WebRTC DC] Streaming asset: {}", id));
                                                                if let Ok(path) = crate::enclave::get_asset_path(&app, id) {
                                                                    if let Ok(bytes) = std::fs::read(&path) {
                                                                        let chunk_size = 64 * 1024;
                                                                        for (i, chunk) in bytes.chunks(chunk_size).enumerate() {
                                                                            let _ = d2.send(&Bytes::copy_from_slice(chunk)).await;
                                                                            if i % 8 == 0 {
                                                                                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                                                                            }
                                                                        }
                                                                        let _ = d2.send_text(serde_json::json!({"action": "asset_complete"}).to_string()).await;
                                                                        crate::append_log(Some(&app), &format!("[WebRTC DC] Asset complete: {} ({} bytes)", id, bytes.len()));
                                                                    } else {
                                                                        crate::append_log(Some(&app), &format!("[WebRTC DC] Could not read file: {:?}", path));
                                                                    }
                                                                } else {
                                                                    crate::append_log(Some(&app), &format!("[WebRTC DC] Asset not found: {}", id));
                                                                }
                                                            }
                                                        } else if action == "delete_asset" {
                                                            if let Some(id) = json.get("id").and_then(|v| v.as_str()) {
                                                                crate::append_log(Some(&app), &format!("[WebRTC DC] Deleting asset: {}", id));
                                                                match crate::enclave::delete_asset(&app, id) {
                                                                    Ok(()) => {
                                                                        let resp = serde_json::json!({ "action": "asset_deleted", "id": id, "success": true }).to_string();
                                                                        let _ = d2.send_text(resp).await;
                                                                        crate::append_log(Some(&app), &format!("[WebRTC DC] Asset deleted: {}", id));
                                                                    }
                                                                    Err(e) => {
                                                                        let resp = serde_json::json!({ "action": "error", "message": format!("{}", e) }).to_string();
                                                                        let _ = d2.send_text(resp).await;
                                                                    }
                                                                }
                                                            }
                                                        } else if action == "upload_start" {
                                                            if let (Some(id), Some(size)) = (json.get("id").and_then(|v| v.as_str()), json.get("size").and_then(|v| v.as_u64())) {
                                                                let dir = match crate::enclave::get_assets_dir(&app) {
                                                                    Ok(d) => d,
                                                                    Err(e) => {
                                                                        let _ = d2.send_text(serde_json::json!({ "action": "error", "message": e.to_string() }).to_string()).await;
                                                                        return;
                                                                    }
                                                                };
                                                                let target_path = match crate::enclave::resolve_safe_path(&dir, id) {
                                                                    Ok(p) => p,
                                                                    Err(e) => {
                                                                        let _ = d2.send_text(serde_json::json!({ "action": "error", "message": e.to_string() }).to_string()).await;
                                                                        return;
                                                                    }
                                                                };
                                                                let temp_name = format!("{}.part", id);
                                                                let temp_path = match crate::enclave::resolve_safe_path(&dir, &temp_name) {
                                                                    Ok(p) => p,
                                                                    Err(e) => {
                                                                        let _ = d2.send_text(serde_json::json!({ "action": "error", "message": e.to_string() }).to_string()).await;
                                                                        return;
                                                                    }
                                                                };
                                                                match std::fs::File::create(&temp_path) {
                                                                    Ok(f) => {
                                                                        let mut lock = active_upload.lock().await;
                                                                        *lock = Some(ActiveUpload {
                                                                            id: id.to_string(),
                                                                            expected_size: size,
                                                                            received_size: 0,
                                                                            temp_path,
                                                                            target_path,
                                                                            file: f,
                                                                        });
                                                                        let _ = d2.send_text(serde_json::json!({ "action": "upload_ready", "id": id }).to_string()).await;
                                                                        crate::append_log(Some(&app), &format!("[WebRTC DC] Chunked upload started: {} ({} bytes)", id, size));
                                                                    }
                                                                    Err(e) => {
                                                                        let _ = d2.send_text(serde_json::json!({ "action": "error", "message": format!("File create error: {}", e) }).to_string()).await;
                                                                    }
                                                                }
                                                            }
                                                        } else if action == "upload_finish" {
                                                            if let Some(id) = json.get("id").and_then(|v| v.as_str()) {
                                                                let mut lock = active_upload.lock().await;
                                                                if let Some(upload) = lock.take() {
                                                                    if upload.id == id {
                                                                        drop(upload.file);
                                                                        if let Err(e) = std::fs::rename(&upload.temp_path, &upload.target_path) {
                                                                            let _ = d2.send_text(serde_json::json!({ "action": "error", "message": format!("Rename error: {}", e) }).to_string()).await;
                                                                        } else {
                                                                            match crate::enclave::list_assets(&app) {
                                                                                Ok(assets) => {
                                                                                    let meta = assets.into_iter().find(|a| a.id == id);
                                                                                    let resp = serde_json::json!({ "action": "asset_uploaded", "asset": meta, "success": true }).to_string();
                                                                                    let _ = d2.send_text(resp).await;
                                                                                    crate::append_log(Some(&app), &format!("[WebRTC DC] Chunked upload finished: {}", id));
                                                                                }
                                                                                Err(e) => {
                                                                                    let _ = d2.send_text(serde_json::json!({ "action": "error", "message": e.to_string() }).to_string()).await;
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        } else if action == "upload_cancel" {
                                                            let mut lock = active_upload.lock().await;
                                                            if let Some(upload) = lock.take() {
                                                                let _ = std::fs::remove_file(&upload.temp_path);
                                                                crate::append_log(Some(&app), &format!("[WebRTC DC] Upload cancelled: {}", upload.id));
                                                            }
                                                        } else if action == "upload_asset" {
                                                            if let (Some(id), Some(b64)) = (json.get("id").and_then(|v| v.as_str()), json.get("data_base64").and_then(|v| v.as_str())) {
                                                                crate::append_log(Some(&app), &format!("[WebRTC DC] Uploading asset: {}", id));
                                                                use base64::Engine;
                                                                if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) {
                                                                    match crate::enclave::save_asset_bytes(&app, id, &bytes) {
                                                                        Ok(meta) => {
                                                                            let resp = serde_json::json!({ "action": "asset_uploaded", "asset": meta, "success": true }).to_string();
                                                                            let _ = d2.send_text(resp).await;
                                                                            crate::append_log(Some(&app), &format!("[WebRTC DC] Asset uploaded: {} ({} bytes)", id, bytes.len()));
                                                                        }
                                                                        Err(e) => {
                                                                            let resp = serde_json::json!({ "action": "error", "message": format!("{}", e) }).to_string();
                                                                            let _ = d2.send_text(resp).await;
                                                                        }
                                                                    }
                                                                } else {
                                                                    let resp = serde_json::json!({ "action": "error", "message": "Invalid base64 payload" }).to_string();
                                                                    let _ = d2.send_text(resp).await;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                                // Handle binary upload chunk
                                                let mut lock = active_upload.lock().await;
                                                if let Some(ref mut upload) = *lock {
                                                    use std::io::Write;
                                                    let _ = upload.file.write_all(&msg.data);
                                                    upload.received_size += msg.data.len() as u64;
                                                }
                                            }
                                        })
                                    }));
                                })
                            }));

                            if let Err(e) = transport.connection.set_remote_description(offer).await {
                                crate::append_log(Some(&app), &format!("[WebRTC] Failed to set remote description: {}", e));
                                continue;
                            }
                            
                            match transport.connection.create_answer(None).await {
                                Ok(answer) => {
                                    if let Err(e) = transport.connection.set_local_description(answer.clone()).await {
                                        crate::append_log(Some(&app), &format!("[WebRTC] Failed to set local description: {}", e));
                                    } else if let Ok(payload) = serde_json::to_value(answer) {
                                        crate::append_log(Some(&app), &format!("[WebRTC] Sending answer to {}", from_peer));
                                        let msg = SignalMessage {
                                            from_peer: None,
                                            target_peer: from_peer.clone(),
                                            msg_type: "answer".to_string(),
                                            payload,
                                        };
                                        if let Ok(s) = serde_json::to_string(&msg) {
                                            let _ = tx.send(Message::Text(s)).await;
                                        }
                                    }
                                }
                                Err(e) => {
                                    crate::append_log(Some(&app), &format!("[WebRTC] Failed to create answer: {}", e));
                                }
                            }
                        } else if signal.msg_type == "ice" {
                            crate::append_log(Some(&app), &format!("[WebRTC] Received ICE candidate from {}", from_peer));
                            if let Ok(candidate) = serde_json::from_value::<RTCIceCandidateInit>(signal.payload) {
                                let lock = peers.lock().await;
                                if let Some(pc) = lock.get(&from_peer) {
                                    let _ = pc.add_ice_candidate(candidate).await;
                                }
                            }
                        } else if signal.msg_type == "runner_deleted" {
                            crate::append_log(Some(&app), "[Signaling] Runner was deleted from the control plane. Cancelling loops...");
                            cancel.cancel();
                            break;
                        }
                    }
                }
                Ok(Message::Close(_)) | Err(_) => {
                    crate::append_log(Some(&app), "[Signaling] WebSocket closed/disconnected");
                    break;
                }
                _ => {}
            }
        }
        
        write_task.abort();
        if !cancel.cancelled() {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    }
    
    Ok(())
}
