//! Peer-to-peer WebRTC DataChannel asset uploader client (`rti-runner upload`).
//!
//! Transfers local reference images, voice-cloning WAVs, or media assets directly to
//! one or more online remote GPU runners over a STUN-negotiated WebRTC DataChannel.
//! Zero media bytes ever traverse the RTI MCP server.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use webrtc::data_channel::data_channel_message::DataChannelMessage;
use webrtc::ice_transport::ice_candidate::RTCIceCandidateInit;
use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;

use super::datachannel::{WebRtcTransport, MAX_CHUNK_SIZE, MAX_TRANSFER_BYTES};
use super::signaling::{build_legacy_ws_url, SignalMessage};

#[derive(Debug, Clone)]
pub struct WebRtcUploadReceipt {
    pub runner_id: String,
    pub asset_id: String,
    pub normalized_id: Option<String>,
    pub sha256: String,
    pub bytes_sent: u64,
}

async fn request_signal_ticket(
    backend_url: &url::Url,
    bearer_token: &str,
) -> Result<String, String> {
    let mut ticket_url = backend_url.clone();
    ticket_url.set_path("/api/v1/signal/ticket");
    ticket_url.set_query(None);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let resp = client
        .post(ticket_url)
        .bearer_auth(bearer_token)
        .send()
        .await
        .map_err(|e| format!("Signaling ticket request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Signaling ticket rejected with HTTP {}", resp.status()));
    }
    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid signaling ticket JSON: {e}"))?;
    body.get("ticket")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| "Missing ticket in signaling ticket response".to_string())
}

/// Opens a direct P2P WebRTC DataChannel to `target_runner_id` using control-plane signaling
/// and streams `file_path` in <= 64 KiB binary chunks with SHA-256 verification.
pub async fn upload_file_via_webrtc(
    backend_url: &url::Url,
    bearer_token: &str,
    target_runner_id: &str,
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

    let ticket = request_signal_ticket(backend_url, bearer_token).await?;
    let ws_url = build_legacy_ws_url(backend_url, &ticket)?;
    let mut ws_req = ws_url
        .as_str()
        .into_client_request()
        .map_err(|e| format!("Invalid signaling WS URL: {e}"))?;
    if let Ok(auth_val) = HeaderValue::from_str(&format!("Bearer {bearer_token}")) {
        ws_req.headers_mut().insert("Authorization", auth_val);
    }

    let (ws_stream, _) = tokio_tungstenite::connect_async(ws_req)
        .await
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

    let dc = pc
        .create_data_channel("rti-assets", None)
        .await
        .map_err(|e| format!("Failed to create rti-assets DataChannel: {e}"))?;

    let (open_tx, open_rx) = oneshot::channel::<()>();
    let open_tx = Arc::new(tokio::sync::Mutex::new(Some(open_tx)));
    dc.on_open(Box::new(move || {
        let open_tx = open_tx.clone();
        Box::pin(async move {
            if let Some(tx) = open_tx.lock().await.take() {
                let _ = tx.send(());
            }
        })
    }));

    let (dc_msg_tx, mut dc_msg_rx) = mpsc::channel::<String>(32);
    dc.on_message(Box::new(move |msg: DataChannelMessage| {
        let dc_msg_tx = dc_msg_tx.clone();
        Box::pin(async move {
            if msg.is_string {
                if let Ok(text) = String::from_utf8(msg.data.to_vec()) {
                    let _ = dc_msg_tx.send(text).await;
                }
            }
        })
    }));

    let ice_ws_tx = ws_tx.clone();
    let ice_target = target_runner_id.to_string();
    pc.on_ice_candidate(Box::new(move |cand| {
        let ice_ws_tx = ice_ws_tx.clone();
        let ice_target = ice_target.clone();
        Box::pin(async move {
            if let Some(c) = cand {
                if let Ok(json_cand) = c.to_json() {
                    let sig = SignalMessage {
                        target_peer: ice_target,
                        msg_type: "ice-candidate".to_string(),
                        payload: serde_json::to_value(json_cand).unwrap_or_default(),
                        from_peer: None,
                    };
                    if let Ok(text) = serde_json::to_string(&sig) {
                        let _ = ice_ws_tx.send(Message::Text(text.into())).await;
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
                } else if sig.msg_type == "ice-candidate" || sig.msg_type == "candidate" {
                    if let Ok(cand) = serde_json::from_value::<RTCIceCandidateInit>(sig.payload) {
                        let _ = pc_reader.add_ice_candidate(cand).await;
                    }
                }
            }
        }
    });

    tokio::time::timeout(Duration::from_secs(30), open_rx)
        .await
        .map_err(|_| format!("Timed out waiting for P2P WebRTC DataChannel to runner '{target_runner_id}'"))?
        .map_err(|_| "WebRTC DataChannel closed before opening".to_string())?;

    // 1. Send upload_start handshake
    let start_payload = serde_json::json!({
        "action": "upload_start",
        "id": asset_id,
        "size": total_bytes,
        "sha256": sha256,
        "normalize_audio_32k": normalize_audio_32k,
    });
    dc.send_text(start_payload.to_string())
        .await
        .map_err(|e| format!("Failed to send upload_start: {e}"))?;

    let ready_text = tokio::time::timeout(Duration::from_secs(15), dc_msg_rx.recv())
        .await
        .map_err(|_| "Timed out waiting for upload_ready from runner".to_string())?
        .ok_or_else(|| "DataChannel closed before upload_ready".to_string())?;
    let ready_json: serde_json::Value =
        serde_json::from_str(&ready_text).map_err(|e| format!("Invalid upload_ready JSON: {e}"))?;
    if ready_json.get("action").and_then(|v| v.as_str()) != Some("upload_ready") {
        let msg = ready_json
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("Runner rejected upload_start");
        return Err(msg.to_string());
    }

    // 2. Stream raw binary chunks directly over P2P DataChannel
    let chunk_size = (MAX_CHUNK_SIZE as usize).min(64 * 1024);
    for chunk in data.chunks(chunk_size) {
        while dc.buffered_amount().await > 4 * 1024 * 1024 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        dc.send(&Bytes::copy_from_slice(chunk))
            .await
            .map_err(|e| format!("Failed sending WebRTC binary chunk: {e}"))?;
    }

    // 3. Send upload_finish and await SHA-256 verification (+ optional 32kHz normalization)
    let finish_payload = serde_json::json!({
        "action": "upload_finish",
        "id": asset_id,
    });
    dc.send_text(finish_payload.to_string())
        .await
        .map_err(|e| format!("Failed to send upload_finish: {e}"))?;

    let done_text = tokio::time::timeout(Duration::from_secs(60), dc_msg_rx.recv())
        .await
        .map_err(|_| "Timed out waiting for upload confirmation from runner".to_string())?
        .ok_or_else(|| "DataChannel closed before upload confirmation".to_string())?;
    let done_json: serde_json::Value =
        serde_json::from_str(&done_text).map_err(|e| format!("Invalid upload completion JSON: {e}"))?;
    if done_json.get("action").and_then(|v| v.as_str()) != Some("asset_uploaded") {
        let msg = done_json
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("Runner rejected upload_finish");
        return Err(msg.to_string());
    }

    let normalized_id = done_json
        .get("normalized_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let _ = dc.close().await;
    let _ = pc.close().await;
    reader_handle.abort();
    writer_handle.abort();

    Ok(WebRtcUploadReceipt {
        runner_id: target_runner_id.to_string(),
        asset_id: asset_id.to_string(),
        normalized_id,
        sha256,
        bytes_sent: total_bytes,
    })
}
