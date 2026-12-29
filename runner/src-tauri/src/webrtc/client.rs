//! Direct peer-to-peer WebRTC DataChannel client (`P2pRunnerClient` & `rti-runner upload`).
//!
//! Performs a single ephemeral SDP/ICE handshake through `mcp.rti.ai` (`/signal/ws`),
//! opens both `"rti-rpc"` and `"rti-assets"` DataChannels directly to the target GPU
//! runner, and closes the signaling WebSocket immediately. Zero prompts, jobs, takes,
//! RPCs, or media bytes traverse Cloudflare.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use webrtc::data_channel::data_channel_message::DataChannelMessage;
use webrtc::data_channel::data_channel_state::RTCDataChannelState;
use webrtc::data_channel::RTCDataChannel;
use webrtc::ice_transport::ice_candidate::RTCIceCandidateInit;
use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;
use webrtc::peer_connection::RTCPeerConnection;

use super::datachannel::{WebRtcTransport, MAX_CHUNK_SIZE, MAX_TRANSFER_BYTES};
use super::signaling::SignalMessage;

#[derive(Debug, Clone)]
pub struct WebRtcUploadReceipt {
    pub runner_id: String,
    pub asset_id: String,
    pub normalized_id: Option<String>,
    pub sha256: String,
    pub bytes_sent: u64,
}

#[derive(Debug, Clone)]
pub struct WebRtcDownloadReceipt {
    pub runner_id: String,
    pub asset_id: String,
    pub local_path: String,
    pub bytes_received: u64,
}

enum AssetFrame {
    Text(String),
    Binary(Bytes),
}

pub(crate) fn build_signal_ws_url(backend_url: &url::Url) -> Result<url::Url, String> {
    let mut ws_url = backend_url.clone();
    let scheme = match ws_url.scheme() {
        "https" | "wss" => "wss",
        _ => "ws",
    };
    ws_url
        .set_scheme(scheme)
        .map_err(|_| "Failed to set WebSocket scheme on backend URL".to_string())?;
    {
        let mut segments = ws_url
            .path_segments_mut()
            .map_err(|_| "Backend URL cannot be a base URL".to_string())?;
        segments.pop_if_empty();
        segments.push("signal");
        segments.push("ws");
    }
    ws_url.set_query(None);
    ws_url.set_fragment(None);
    Ok(ws_url)
}

/// Persistent direct P2P WebRTC client connected to a single GPU runner.
pub struct P2pRunnerClient {
    runner_id: String,
    pc: Arc<RTCPeerConnection>,
    rpc_dc: Arc<RTCDataChannel>,
    assets_dc: Arc<RTCDataChannel>,
    pending_rpc: Arc<Mutex<HashMap<String, oneshot::Sender<Result<serde_json::Value, String>>>>>,
    assets_rx: Mutex<mpsc::Receiver<AssetFrame>>,
    assets_lock: Mutex<()>,
    closed: Arc<AtomicBool>,
}

impl P2pRunnerClient {
    pub async fn connect(
        backend_url: &url::Url,
        bearer_token: &str,
        target_runner_id: &str,
    ) -> Result<Self, String> {
        let ws_url = build_signal_ws_url(backend_url)?;
        let mut ws_req = ws_url
            .as_str()
            .into_client_request()
            .map_err(|e| format!("Invalid signaling WS URL: {e}"))?;
        if let Ok(auth_val) = HeaderValue::from_str(&format!("Bearer {bearer_token}")) {
            ws_req.headers_mut().insert("Authorization", auth_val);
        }

        let (ws_stream, _) = tokio::time::timeout(
            Duration::from_secs(15),
            tokio_tungstenite::connect_async(ws_req),
        )
        .await
        .map_err(|_| "Timed out connecting to signaling WS".to_string())?
        .map_err(|e| format!("Failed to connect signaling WS: {e}"))?;

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let (ws_tx, mut ws_rx) = mpsc::channel::<Message>(64);
        let writer_handle = tokio::spawn(async move {
            while let Some(msg) = ws_rx.recv().await {
                if ws_write.send(msg).await.is_err() {
                    break;
                }
            }
        });

        let transport = WebRtcTransport::new()
            .await
            .map_err(|e| format!("Failed to initialize WebRTC peer connection: {e}"))?;
        let pc = transport.connection.clone();

        let rpc_dc = pc
            .create_data_channel("rti-rpc", None)
            .await
            .map_err(|e| format!("Failed to create rti-rpc DataChannel: {e}"))?;
        let assets_dc = pc
            .create_data_channel("rti-assets", None)
            .await
            .map_err(|e| format!("Failed to create rti-assets DataChannel: {e}"))?;

        let closed = Arc::new(AtomicBool::new(false));
        let (rpc_open_tx, rpc_open_rx) = oneshot::channel::<()>();
        let rpc_open_tx = Arc::new(Mutex::new(Some(rpc_open_tx)));
        rpc_dc.on_open(Box::new(move || {
            let tx = rpc_open_tx.clone();
            Box::pin(async move {
                if let Some(ch) = tx.lock().await.take() {
                    let _ = ch.send(());
                }
            })
        }));

        let (assets_open_tx, assets_open_rx) = oneshot::channel::<()>();
        let assets_open_tx = Arc::new(Mutex::new(Some(assets_open_tx)));
        assets_dc.on_open(Box::new(move || {
            let tx = assets_open_tx.clone();
            Box::pin(async move {
                if let Some(ch) = tx.lock().await.take() {
                    let _ = ch.send(());
                }
            })
        }));

        let pending_rpc: Arc<Mutex<HashMap<String, oneshot::Sender<Result<serde_json::Value, String>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let closed_rpc = closed.clone();
        let pending_close = pending_rpc.clone();
        rpc_dc.on_close(Box::new(move || {
            let closed = closed_rpc.clone();
            let pending = pending_close.clone();
            Box::pin(async move {
                closed.store(true, Ordering::Release);
                let mut map = pending.lock().await;
                for (_, tx) in map.drain() {
                    let _ = tx.send(Err("P2P rti-rpc DataChannel closed".to_string()));
                }
            })
        }));

        let closed_assets = closed.clone();
        assets_dc.on_close(Box::new(move || {
            let closed = closed_assets.clone();
            Box::pin(async move {
                closed.store(true, Ordering::Release);
            })
        }));

        let pending_msg = pending_rpc.clone();
        rpc_dc.on_message(Box::new(move |msg: DataChannelMessage| {
            let pending = pending_msg.clone();
            Box::pin(async move {
                if !msg.is_string {
                    return;
                }
                let Ok(text) = String::from_utf8(msg.data.to_vec()) else {
                    return;
                };
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
                    return;
                };
                if v.get("type").and_then(|t| t.as_str()) != Some("rpc_response") {
                    return;
                }
                let Some(req_id) = v.get("req_id").and_then(|s| s.as_str()) else {
                    return;
                };
                let sender = pending.lock().await.remove(req_id);
                if let Some(tx) = sender {
                    if v.get("ok").and_then(|b| b.as_bool()).unwrap_or(true) {
                        let res = v.get("result").cloned().unwrap_or(serde_json::Value::Null);
                        let _ = tx.send(Ok(res));
                    } else {
                        let err = v
                            .get("error")
                            .and_then(|e| e.as_str())
                            .unwrap_or("Runner rejected RPC")
                            .to_string();
                        let _ = tx.send(Err(err));
                    }
                }
            })
        }));

        let (assets_tx, assets_rx) = mpsc::channel::<AssetFrame>(256);
        assets_dc.on_message(Box::new(move |msg: DataChannelMessage| {
            let tx = assets_tx.clone();
            Box::pin(async move {
                if msg.is_string {
                    if let Ok(text) = String::from_utf8(msg.data.to_vec()) {
                        let _ = tx.send(AssetFrame::Text(text)).await;
                    }
                } else {
                    let _ = tx.send(AssetFrame::Binary(msg.data)).await;
                }
            })
        }));

        let ice_ws_tx = ws_tx.clone();
        let ice_target = target_runner_id.to_string();
        pc.on_ice_candidate(Box::new(move |cand| {
            let ws_tx = ice_ws_tx.clone();
            let target = ice_target.clone();
            Box::pin(async move {
                if let Some(c) = cand {
                    if let Ok(json_cand) = c.to_json() {
                        let sig = SignalMessage {
                            target_peer: target,
                            msg_type: "ice".to_string(),
                            payload: serde_json::to_value(json_cand).unwrap_or_default(),
                            from_peer: None,
                        };
                        if let Ok(text) = serde_json::to_string(&sig) {
                            let _ = ws_tx.send(Message::Text(text.into())).await;
                        }
                    }
                }
            })
        }));

        let offer = pc
            .create_offer(None)
            .await
            .map_err(|e| format!("Failed to create SDP offer: {e}"))?;
        pc.set_local_description(offer.clone())
            .await
            .map_err(|e| format!("Failed to set local SDP offer: {e}"))?;

        let offer_msg = SignalMessage {
            target_peer: target_runner_id.to_string(),
            msg_type: "offer".to_string(),
            payload: serde_json::to_value(&offer).unwrap_or_default(),
            from_peer: None,
        };
        let offer_text = serde_json::to_string(&offer_msg).map_err(|e| e.to_string())?;
        ws_tx
            .send(Message::Text(offer_text.into()))
            .await
            .map_err(|_| "Failed to send WebRTC offer over signaling WS".to_string())?;

        let pc_reader = pc.clone();
        let reader_handle = tokio::spawn(async move {
            while let Some(Ok(Message::Text(text))) = ws_read.next().await {
                if let Ok(sig) = serde_json::from_str::<SignalMessage>(text.as_str()) {
                    if sig.msg_type == "answer" {
                        if let Ok(ans) = serde_json::from_value::<RTCSessionDescription>(sig.payload) {
                            let _ = pc_reader.set_remote_description(ans).await;
                        }
                    } else if sig.msg_type == "ice"
                        || sig.msg_type == "ice-candidate"
                        || sig.msg_type == "candidate"
                    {
                        if let Ok(cand) = serde_json::from_value::<RTCIceCandidateInit>(sig.payload) {
                            let _ = pc_reader.add_ice_candidate(cand).await;
                        }
                    }
                }
            }
        });

        let open_res = tokio::time::timeout(Duration::from_secs(30), async {
            rpc_open_rx
                .await
                .map_err(|_| "rti-rpc DataChannel closed before opening".to_string())?;
            assets_open_rx
                .await
                .map_err(|_| "rti-assets DataChannel closed before opening".to_string())?;
            Ok::<(), String>(())
        })
        .await;

        // Close signaling WS immediately — all future traffic is direct P2P WebRTC!
        let _ = ws_tx.send(Message::Close(None)).await;
        reader_handle.abort();
        writer_handle.abort();

        match open_res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = pc.close().await;
                return Err(e);
            }
            Err(_) => {
                let _ = pc.close().await;
                return Err(format!(
                    "Timed out opening P2P WebRTC DataChannels to runner '{target_runner_id}' (verify runner is online and reachable)"
                ));
            }
        }

        Ok(Self {
            runner_id: target_runner_id.to_string(),
            pc,
            rpc_dc,
            assets_dc,
            pending_rpc,
            assets_rx: Mutex::new(assets_rx),
            assets_lock: Mutex::new(()),
            closed,
        })
    }

    pub fn runner_id(&self) -> &str {
        &self.runner_id
    }

    pub fn is_open(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
            && self.rpc_dc.ready_state() == RTCDataChannelState::Open
            && self.assets_dc.ready_state() == RTCDataChannelState::Open
    }

    pub async fn rpc(
        &self,
        method: &str,
        params: serde_json::Value,
        timeout: Duration,
    ) -> Result<serde_json::Value, String> {
        if !self.is_open() {
            return Err(format!("P2P connection to runner '{}' is closed", self.runner_id));
        }
        let req_id = uuid::Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel();
        self.pending_rpc.lock().await.insert(req_id.clone(), tx);

        let payload = serde_json::json!({
            "type": "rpc_request",
            "req_id": req_id,
            "method": method,
            "params": params,
        });
        if let Err(e) = self.rpc_dc.send_text(payload.to_string()).await {
            self.pending_rpc.lock().await.remove(&req_id);
            return Err(format!("Failed sending P2P RPC '{method}': {e}"));
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err("P2P RPC channel dropped before response".to_string()),
            Err(_) => {
                self.pending_rpc.lock().await.remove(&req_id);
                Err(format!(
                    "P2P RPC '{method}' to runner '{}' timed out after {}s",
                    self.runner_id,
                    timeout.as_secs()
                ))
            }
        }
    }

    pub async fn list_assets(&self) -> Result<Vec<serde_json::Value>, String> {
        let _guard = self.assets_lock.lock().await;
        let mut rx = self.assets_rx.lock().await;
        while rx.try_recv().is_ok() {}
        self.assets_dc
            .send_text(serde_json::json!({ "action": "list" }).to_string())
            .await
            .map_err(|e| format!("Failed sending asset list request: {e}"))?;
        let text = match tokio::time::timeout(Duration::from_secs(15), rx.recv()).await {
            Ok(Some(AssetFrame::Text(t))) => t,
            _ => return Err("Timed out waiting for asset_list from runner".to_string()),
        };
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("Invalid asset_list JSON: {e}"))?;
        if v.get("action").and_then(|a| a.as_str()) != Some("asset_list") {
            return Err(v
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("Runner rejected asset list")
                .to_string());
        }
        Ok(v.get("assets")
            .and_then(|a| a.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub async fn upload_file(
        &self,
        file_path: &Path,
        asset_id: &str,
        normalize_audio_32k: bool,
    ) -> Result<WebRtcUploadReceipt, String> {
        let data = std::fs::read(file_path)
            .map_err(|e| format!("Failed to read local file {}: {e}", file_path.display()))?;
        let total_bytes = data.len() as u64;
        if total_bytes == 0 || total_bytes > MAX_TRANSFER_BYTES {
            return Err(format!(
                "File size ({total_bytes} bytes) must be between 1 byte and {} MB",
                MAX_TRANSFER_BYTES / (1024 * 1024)
            ));
        }
        let sha256 = format!("{:x}", Sha256::digest(&data));

        let _guard = self.assets_lock.lock().await;
        let mut rx = self.assets_rx.lock().await;
        while rx.try_recv().is_ok() {}

        let start_payload = serde_json::json!({
            "action": "upload_start",
            "id": asset_id,
            "size": total_bytes,
            "sha256": sha256,
            "normalize_audio_32k": normalize_audio_32k,
        });
        self.assets_dc
            .send_text(start_payload.to_string())
            .await
            .map_err(|e| format!("Failed to send upload_start: {e}"))?;

        let ready_text = match tokio::time::timeout(Duration::from_secs(15), rx.recv()).await {
            Ok(Some(AssetFrame::Text(t))) => t,
            _ => return Err("Timed out waiting for upload_ready from runner".to_string()),
        };
        let ready_json: serde_json::Value =
            serde_json::from_str(&ready_text).map_err(|e| format!("Invalid upload_ready JSON: {e}"))?;
        if ready_json.get("action").and_then(|v| v.as_str()) != Some("upload_ready") {
            return Err(ready_json
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Runner rejected upload_start")
                .to_string());
        }

        let chunk_size = (MAX_CHUNK_SIZE as usize).min(64 * 1024);
        for chunk in data.chunks(chunk_size) {
            while self.assets_dc.buffered_amount().await > 4 * 1024 * 1024 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            self.assets_dc
                .send(&Bytes::copy_from_slice(chunk))
                .await
                .map_err(|e| format!("Failed sending WebRTC binary chunk: {e}"))?;
        }

        let finish_payload = serde_json::json!({
            "action": "upload_finish",
            "id": asset_id,
        });
        self.assets_dc
            .send_text(finish_payload.to_string())
            .await
            .map_err(|e| format!("Failed to send upload_finish: {e}"))?;

        let done_text = match tokio::time::timeout(Duration::from_secs(90), rx.recv()).await {
            Ok(Some(AssetFrame::Text(t))) => t,
            _ => return Err("Timed out waiting for upload confirmation from runner".to_string()),
        };
        let done_json: serde_json::Value =
            serde_json::from_str(&done_text).map_err(|e| format!("Invalid upload completion JSON: {e}"))?;
        if done_json.get("action").and_then(|v| v.as_str()) != Some("asset_uploaded") {
            return Err(done_json
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Runner rejected upload_finish")
                .to_string());
        }

        let normalized_id = done_json
            .get("normalized_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(WebRtcUploadReceipt {
            runner_id: self.runner_id.clone(),
            asset_id: asset_id.to_string(),
            normalized_id,
            sha256,
            bytes_sent: total_bytes,
        })
    }

    pub async fn download_file(
        &self,
        asset_id: &str,
        dest_path: &Path,
    ) -> Result<WebRtcDownloadReceipt, String> {
        let _guard = self.assets_lock.lock().await;
        let mut rx = self.assets_rx.lock().await;
        while rx.try_recv().is_ok() {}

        self.assets_dc
            .send_text(serde_json::json!({ "action": "get", "id": asset_id }).to_string())
            .await
            .map_err(|e| format!("Failed sending asset get request: {e}"))?;

        if let Some(parent) = dest_path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        let tmp_path = dest_path.with_extension("part");
        let mut file = tokio::fs::File::create(&tmp_path)
            .await
            .map_err(|e| format!("Failed creating {}: {e}", tmp_path.display()))?;

        let mut received: u64 = 0;
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(120), rx.recv())
                .await
                .map_err(|_| {
                    let _ = std::fs::remove_file(&tmp_path);
                    format!("Timed out downloading asset '{asset_id}' from runner '{}'", self.runner_id)
                })?
                .ok_or_else(|| {
                    let _ = std::fs::remove_file(&tmp_path);
                    "DataChannel closed during asset download".to_string()
                })?;

            match frame {
                AssetFrame::Binary(chunk) => {
                    file.write_all(&chunk).await.map_err(|e| {
                        let _ = std::fs::remove_file(&tmp_path);
                        format!("Failed writing chunk: {e}")
                    })?;
                    received += chunk.len() as u64;
                }
                AssetFrame::Text(text) => {
                    let v: serde_json::Value = serde_json::from_str(&text)
                        .map_err(|e| format!("Invalid control frame during download: {e}"))?;
                    match v.get("action").and_then(|a| a.as_str()) {
                        Some("asset_complete") => {
                            file.flush().await.map_err(|e| format!("Flush failed: {e}"))?;
                            drop(file);
                            tokio::fs::rename(&tmp_path, dest_path)
                                .await
                                .map_err(|e| format!("Failed finalizing {}: {e}", dest_path.display()))?;
                            return Ok(WebRtcDownloadReceipt {
                                runner_id: self.runner_id.clone(),
                                asset_id: asset_id.to_string(),
                                local_path: dest_path.to_string_lossy().to_string(),
                                bytes_received: received,
                            });
                        }
                        Some("error") => {
                            drop(file);
                            let _ = tokio::fs::remove_file(&tmp_path).await;
                            let msg = v
                                .get("message")
                                .and_then(|m| m.as_str())
                                .unwrap_or("Runner returned error during asset download");
                            return Err(msg.to_string());
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    pub async fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let _ = self.rpc_dc.close().await;
        let _ = self.assets_dc.close().await;
        let _ = self.pc.close().await;
    }
}

/// One-shot P2P WebRTC DataChannel upload helper used by `rti-runner upload`.
pub async fn upload_file_via_webrtc(
    backend_url: &url::Url,
    bearer_token: &str,
    target_runner_id: &str,
    file_path: &Path,
    asset_id: &str,
    normalize_audio_32k: bool,
) -> Result<WebRtcUploadReceipt, String> {
    let client = P2pRunnerClient::connect(backend_url, bearer_token, target_runner_id).await?;
    let res = client
        .upload_file(file_path, asset_id, normalize_audio_32k)
        .await;
    client.close().await;
    res
}
