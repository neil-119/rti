use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use super::datachannel::*;

const MAX_BACKOFF_SECS: u64 = 60;
const UNSUPPORTED_BACKOFF_SECS: u64 = 300;
const HEALTHY_CONNECTION_SECS: u64 = 10;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignalingMode {
    Hub,
    LegacyTicket,
    Unsupported,
}

struct ConnectedFlagGuard {
    flag: Option<Arc<AtomicBool>>,
}

impl ConnectedFlagGuard {
    fn set(flag: Option<Arc<AtomicBool>>) -> Self {
        if let Some(ref f) = flag {
            f.store(true, Ordering::Release);
        }
        Self { flag }
    }
}

impl Drop for ConnectedFlagGuard {
    fn drop(&mut self) {
        if let Some(ref f) = self.flag {
            f.store(false, Ordering::Release);
        }
    }
}

pub(crate) fn build_hub_ws_url(backend_url: &url::Url, runner_id: &str) -> Result<url::Url, String> {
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
        segments.push("runners");
        segments.push(runner_id);
        segments.push("ws");
    }
    ws_url.set_query(None);
    ws_url.set_fragment(None);
    Ok(ws_url)
}

pub(crate) fn build_legacy_ws_url(backend_url: &url::Url, ticket: &str) -> Result<url::Url, String> {
    let mut ws_url = backend_url.clone();
    let scheme = match ws_url.scheme() {
        "https" | "wss" => "wss",
        _ => "ws",
    };
    ws_url
        .set_scheme(scheme)
        .map_err(|_| "Failed to set WebSocket scheme on backend URL".to_string())?;
    ws_url.set_path("/api/v1/signal/ws");
    ws_url.set_query(None);
    ws_url.query_pairs_mut().append_pair("ticket", ticket);
    ws_url.set_fragment(None);
    Ok(ws_url)
}

pub(crate) fn next_backoff_secs(current_secs: u64, cap_secs: u64) -> u64 {
    current_secs.saturating_mul(2).clamp(2, cap_secs)
}

fn is_endpoint_unavailable(status: u16) -> bool {
    matches!(status, 404 | 405 | 501 | 503)
}

pub async fn start_signaling_loop(
    app: Option<crate::LogAppHandle>,
    backend_url: url::Url,
    token_provider: Arc<dyn crate::auth::TokenProvider>,
    tenant_id: String,
    runner_id: String,
    owner_uid: String,
    cancel: crate::control::CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    start_signaling_loop_with_wakeup(
        app,
        backend_url,
        token_provider,
        tenant_id,
        runner_id,
        owner_uid,
        cancel,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn start_signaling_loop_with_wakeup(
    app: Option<crate::LogAppHandle>,
    backend_url: url::Url,
    token_provider: Arc<dyn crate::auth::TokenProvider>,
    tenant_id: String,
    runner_id: String,
    owner_uid: String,
    cancel: crate::control::CancellationToken,
    job_wakeup: Option<Arc<Notify>>,
    ws_connected: Option<Arc<AtomicBool>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let local_store = Arc::new(crate::control::LocalRunnerStore::in_memory());
    let local_plane = Arc::new(crate::control::LocalControlPlane::new(
        local_store.clone(),
        None,
    ));
    let gpu_semaphore = Arc::new(tokio::sync::Semaphore::new(1));
    start_signaling_loop_with_rpc(
        app,
        backend_url,
        token_provider,
        tenant_id,
        runner_id,
        owner_uid,
        cancel,
        job_wakeup,
        ws_connected,
        local_store,
        local_plane,
        gpu_semaphore,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn start_signaling_loop_with_rpc(
    app: Option<crate::LogAppHandle>,
    backend_url: url::Url,
    token_provider: Arc<dyn crate::auth::TokenProvider>,
    tenant_id: String,
    runner_id: String,
    owner_uid: String,
    cancel: crate::control::CancellationToken,
    job_wakeup: Option<Arc<Notify>>,
    ws_connected: Option<Arc<AtomicBool>>,
    local_store: Arc<crate::control::LocalRunnerStore>,
    local_plane: Arc<crate::control::LocalControlPlane>,
    gpu_semaphore: Arc<tokio::sync::Semaphore>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use bytes::Bytes;
    use futures_util::{SinkExt, StreamExt};
    use tokio::sync::{mpsc, Mutex};
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::tungstenite::http::HeaderValue;
    use tokio_tungstenite::tungstenite::protocol::Message;
    use tokio_tungstenite::tungstenite::Error as WsError;
    use tokio_tungstenite::connect_async;
    use webrtc::data_channel::data_channel_message::DataChannelMessage;
    use webrtc::data_channel::RTCDataChannel;
    use webrtc::ice_transport::ice_candidate::RTCIceCandidateInit;
    use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;
    use webrtc::peer_connection::RTCPeerConnection;

    let client = reqwest::Client::builder()
        .use_rustls_tls()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut mode = SignalingMode::Hub;
    let mut backoff_secs: u64 = 2;

    while !cancel.cancelled() {
        if mode == SignalingMode::Unsupported {
            tokio::select! {
                _ = cancel.wait_for_cancellation() => break,
                _ = tokio::time::sleep(Duration::from_secs(UNSUPPORTED_BACKOFF_SECS)) => {}
            }
            mode = SignalingMode::Hub;
            backoff_secs = 2;
            continue;
        }

        let token_res = tokio::time::timeout(
            Duration::from_secs(10),
            token_provider.fresh_token(),
        )
        .await;

        let token = match token_res {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Failed to acquire auth token: {}. Retrying in {}s...",
                        e, backoff_secs
                    ),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                }
                backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                continue;
            }
            Err(_) => {
                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Token acquisition timed out after 10s. Retrying in {}s...",
                        backoff_secs
                    ),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                }
                backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                continue;
            }
        };

        let ws_stream = match mode {
            SignalingMode::Hub => {
                let ws_url = match build_hub_ws_url(&backend_url, &runner_id) {
                    Ok(u) => u,
                    Err(e) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Invalid runner hub WebSocket URL: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                let mut req = match ws_url.as_str().into_client_request() {
                    Ok(r) => r,
                    Err(e) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Failed to build runner hub WS request: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                let auth_header = match HeaderValue::from_str(&format!("Bearer {}", token)) {
                    Ok(v) => v,
                    Err(_) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Invalid Authorization header value. Retrying in {}s...",
                                backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };
                let tenant_header = match HeaderValue::from_str(&tenant_id) {
                    Ok(v) => v,
                    Err(_) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Invalid x-rti-tenant-id header value. Retrying in {}s...",
                                backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                req.headers_mut().insert("Authorization", auth_header);
                req.headers_mut().insert("x-rti-tenant-id", tenant_header);

                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Connecting to runner hub WebSocket: {}://{}{}",
                        ws_url.scheme(),
                        ws_url.host_str().unwrap_or(""),
                        ws_url.path()
                    ),
                );

                match tokio::time::timeout(Duration::from_secs(10), connect_async(req)).await {
                    Ok(Ok((s, _))) => {
                        crate::append_log(app.as_ref(), "[Signaling] WebSocket connected successfully");
                        s
                    }
                    Ok(Err(WsError::Http(resp))) if is_endpoint_unavailable(resp.status().as_u16()) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Runner hub WebSocket unavailable (HTTP {}), falling back to legacy signal ticket endpoint...",
                                resp.status().as_u16()
                            ),
                        );
                        mode = SignalingMode::LegacyTicket;
                        continue;
                    }
                    Ok(Err(e)) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Runner hub WebSocket connect failed: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                    Err(_) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Runner hub WebSocket connect timed out after 10s. Retrying in {}s...",
                                backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                }
            }
            SignalingMode::LegacyTicket => {
                let ticket_url = format!(
                    "{}/api/v1/signal/ticket",
                    backend_url.as_str().trim_end_matches('/')
                );
                let ticket_req = client
                    .post(&ticket_url)
                    .header("Authorization", format!("Bearer {}", token))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({ "runner_id": runner_id }))
                    .send();

                let ticket_resp = match tokio::time::timeout(Duration::from_secs(10), ticket_req).await {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Failed to request signal ticket: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                    Err(_) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Signal ticket request timed out after 10s. Retrying in {}s...",
                                backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                if !ticket_resp.status().is_success() {
                    let status = ticket_resp.status();
                    if is_endpoint_unavailable(status.as_u16()) {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Legacy signal ticket endpoint unavailable ({}); using HTTP polling only. Rechecking in {}s...",
                                status, UNSUPPORTED_BACKOFF_SECS
                            ),
                        );
                        mode = SignalingMode::Unsupported;
                        continue;
                    }
                    crate::append_log(
                        app.as_ref(),
                        &format!(
                            "[Signaling] Signal ticket request failed: {}. Retrying in {}s...",
                            status, backoff_secs
                        ),
                    );
                    tokio::select! {
                        _ = cancel.wait_for_cancellation() => break,
                        _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                    }
                    backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                    continue;
                }

                #[derive(Deserialize)]
                struct TicketResp {
                    ticket: String,
                }
                let ticket_body: TicketResp = match ticket_resp.json().await {
                    Ok(b) => b,
                    Err(e) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Failed to parse ticket response: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                let ws_url = match build_legacy_ws_url(&backend_url, &ticket_body.ticket) {
                    Ok(u) => u,
                    Err(e) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] Invalid legacy WebSocket URL: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                };

                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Connecting to signaling server: {}://{}{}?ticket=[REDACTED]",
                        ws_url.scheme(),
                        ws_url.host_str().unwrap_or(""),
                        ws_url.path()
                    ),
                );
                match tokio::time::timeout(Duration::from_secs(10), connect_async(ws_url.as_str())).await {
                    Ok(Ok((s, _))) => {
                        crate::append_log(app.as_ref(), "[Signaling] WebSocket connected successfully");
                        s
                    }
                    Ok(Err(e)) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] WebSocket connect failed: {}. Retrying in {}s...",
                                e, backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                    Err(_) => {
                        crate::append_log(
                            app.as_ref(),
                            &format!(
                                "[Signaling] WebSocket connect timed out after 10s. Retrying in {}s...",
                                backoff_secs
                            ),
                        );
                        tokio::select! {
                            _ = cancel.wait_for_cancellation() => break,
                            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
                        }
                        backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
                        continue;
                    }
                }
            }
            SignalingMode::Unsupported => unreachable!(),
        };

        let connected_at = std::time::Instant::now();
        let _connected_guard = ConnectedFlagGuard::set(ws_connected.clone());

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let (tx, mut rx) = mpsc::channel::<Message>(32);
        let peers: Arc<Mutex<HashMap<String, Arc<RTCPeerConnection>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        #[cfg(feature = "desktop")]
        let assets_dir = app
            .as_ref()
            .and_then(|handle| crate::enclave::get_assets_dir(handle).ok())
            .or_else(|| crate::enclave::get_enclave_dir().ok())
            .unwrap_or_else(|| std::env::temp_dir().join("rti_assets"));
        #[cfg(not(feature = "desktop"))]
        let assets_dir = crate::enclave::get_enclave_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("rti_assets"));

        let write_task = tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if ws_write.send(msg).await.is_err() {
                    break;
                }
            }
        });

        while !cancel.cancelled() {
            tokio::select! {
                _ = cancel.wait_for_cancellation() => {
                    crate::append_log(app.as_ref(), "[Signaling] Cancellation triggered, closing signaling connection.");
                    break;
                }
                next_msg = ws_read.next() => {
                    let msg = match next_msg {
                        Some(m) => m,
                        None => {
                            crate::append_log(app.as_ref(), "[Signaling] WebSocket stream ended");
                            break;
                        }
                    };
                    match msg {
                        Ok(Message::Text(text)) => {
                            let text_str = text.as_str();
                            if text_str == "pong" {
                                continue;
                            }

                            if let Ok(value) = serde_json::from_str::<serde_json::Value>(text_str) {
                                match value.get("type").and_then(|t| t.as_str()) {
                                    Some("rpc_request") => {
                                        let req_id = value
                                            .get("req_id")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        let method = value
                                            .get("method")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("")
                                            .to_string();
                                        let params = value
                                            .get("params")
                                            .cloned()
                                            .unwrap_or_else(|| serde_json::json!({}));
                                        if req_id.is_empty() || method.is_empty() {
                                            continue;
                                        }
                                        let tx_rpc = tx.clone();
                                        let store_rpc = local_store.clone();
                                        let plane_rpc = local_plane.clone();
                                        let sem_rpc = gpu_semaphore.clone();
                                        let app_rpc = app.clone();
                                        let cancel_rpc = cancel.clone();
                                        tokio::spawn(async move {
                                            let resp = handle_rpc_request(
                                                &method,
                                                &params,
                                                store_rpc,
                                                plane_rpc,
                                                sem_rpc,
                                                app_rpc,
                                                cancel_rpc,
                                            )
                                            .await;
                                            let msg = match resp {
                                                Ok(result) => serde_json::json!({
                                                    "type": "rpc_response",
                                                    "req_id": req_id,
                                                    "ok": true,
                                                    "result": result,
                                                }),
                                                Err(err) => serde_json::json!({
                                                    "type": "rpc_response",
                                                    "req_id": req_id,
                                                    "ok": false,
                                                    "error": err,
                                                }),
                                            };
                                            let _ = tx_rpc.send(Message::Text(msg.to_string().into())).await;
                                        });
                                        continue;
                                    }
                                    Some("job_available") => {
                                        let take_id = value
                                            .get("take_id")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        crate::append_log(
                                            app.as_ref(),
                                            &format!(
                                                "[Signaling] Received job_available wakeup from hub (take_id={})",
                                                take_id
                                            ),
                                        );
                                        if let Some(ref notify) = job_wakeup {
                                            notify.notify_one();
                                        }
                                        continue;
                                    }
                                    Some("runner_deleted") => {
                                        crate::append_log(app.as_ref(), "[Signaling] Runner was deleted from the control plane. Cancelling loops...");
                                        cancel.cancel();
                                        break;
                                    }
                                    _ => {}
                                }
                            }

                            if let Ok(signal) = serde_json::from_str::<SignalMessage>(text_str) {
                                crate::append_log(app.as_ref(), &format!("[Signaling] Received WS message: type={}", signal.msg_type));
                                // Handle server control message directly without requiring from_peer
                                if signal.msg_type == "runner_deleted" {
                                    crate::append_log(app.as_ref(), "[Signaling] Runner was deleted from the control plane. Cancelling loops...");
                                    cancel.cancel();
                                    break;
                                }

                                let from_peer = match signal.from_peer {
                                    Some(p) => p,
                                    None => continue,
                                };

                                if signal.msg_type == "offer" {
                                    // Gate incoming offers strictly to the authenticated owner UID
                                    if from_peer != owner_uid {
                                        crate::append_log(app.as_ref(), &format!("[WebRTC] Rejecting offer from unauthorized peer: {} (expected: {})", from_peer, owner_uid));
                                        continue;
                                    }

                                    crate::append_log(app.as_ref(), &format!("[WebRTC] Processing authorized offer from peer: {}", from_peer));
                                    let offer: RTCSessionDescription = match serde_json::from_value(signal.payload) {
                                        Ok(o) => o,
                                        Err(e) => {
                                            crate::append_log(app.as_ref(), &format!("[WebRTC] Failed to parse offer: {}", e));
                                            continue;
                                        }
                                    };
                                    let transport = match WebRtcTransport::new().await {
                                        Ok(t) => t,
                                        Err(e) => {
                                            crate::append_log(app.as_ref(), &format!("[WebRTC] Failed to create WebRtcTransport: {}", e));
                                            continue;
                                        }
                                    };

                                    // Clean up existing RTCPeerConnection before replacing to prevent connection leaks
                                    {
                                        let mut lock = peers.lock().await;
                                        if let Some(old_pc) = lock.remove(&from_peer) {
                                            crate::append_log(app.as_ref(), &format!("[WebRTC] Closing previous connection for {}", from_peer));
                                            let _ = old_pc.close().await;
                                        }
                                        lock.insert(from_peer.clone(), transport.connection.clone());
                                    }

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
                                                    crate::append_log(app.as_ref(), &format!("[WebRTC] Generated ICE candidate for {}", to_peer));
                                                    let msg = SignalMessage {
                                                        from_peer: None,
                                                        target_peer: to_peer,
                                                        msg_type: "ice".to_string(),
                                                        payload: serde_json::to_value(json).unwrap(),
                                                    };
                                                    let _ = tx.send(Message::Text(serde_json::to_string(&msg).unwrap().into())).await;
                                                }
                                            }
                                        })
                                    }));

                                    let app_clone = app.clone();
                                    let cancel_stream = cancel.clone();
                                    let assets_dir_clone = assets_dir.clone();
                                    let store_dc = local_store.clone();
                                    let plane_dc = local_plane.clone();
                                    let sem_dc = gpu_semaphore.clone();
                                    let active_channels = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                                    transport.connection.on_data_channel(Box::new(move |d: Arc<RTCDataChannel>| {
                                        let app = app_clone.clone();
                                        let label = d.label().to_string();
                                        let current_count = active_channels.load(Ordering::SeqCst);
                                        if current_count >= MAX_CHANNELS_PER_PEER {
                                            crate::append_log(
                                                app.as_ref(),
                                                &format!(
                                                    "[WebRTC] Rejecting extra DataChannel ({}): limit of {} channels reached",
                                                    label, MAX_CHANNELS_PER_PEER
                                                ),
                                            );
                                            let d_close = d.clone();
                                            return Box::pin(async move {
                                                let _ = d_close.close().await;
                                            });
                                        }

                                        // Direct P2P RPC DataChannel ("rti-rpc"): zero traffic touches Cloudflare.
                                        if label == "rti-rpc" {
                                            active_channels.fetch_add(1, Ordering::SeqCst);
                                            let active_channels_ref = active_channels.clone();
                                            let channel_released = Arc::new(AtomicBool::new(false));
                                            let counter_close = active_channels_ref.clone();
                                            let released_close = channel_released.clone();
                                            d.on_close(Box::new(move || {
                                                let counter = counter_close.clone();
                                                let released = released_close.clone();
                                                Box::pin(async move {
                                                    if !released.swap(true, Ordering::SeqCst) {
                                                        counter.fetch_sub(1, Ordering::SeqCst);
                                                    }
                                                })
                                            }));
                                            let counter_err = active_channels_ref.clone();
                                            let released_err = channel_released.clone();
                                            d.on_error(Box::new(move |_err| {
                                                let counter = counter_err.clone();
                                                let released = released_err.clone();
                                                Box::pin(async move {
                                                    if !released.swap(true, Ordering::SeqCst) {
                                                        counter.fetch_sub(1, Ordering::SeqCst);
                                                    }
                                                })
                                            }));
                                            let store_rpc_dc = store_dc.clone();
                                            let plane_rpc_dc = plane_dc.clone();
                                            let sem_rpc_dc = sem_dc.clone();
                                            let cancel_rpc_dc = cancel_stream.clone();
                                            let weak_d = Arc::downgrade(&d);
                                            crate::append_log(app.as_ref(), "[WebRTC] Remote peer opened rti-rpc DataChannel");
                                            return Box::pin(async move {
                                                d.on_message(Box::new(move |msg: DataChannelMessage| {
                                                    let app = app.clone();
                                                    let weak_d = weak_d.clone();
                                                    let store_rpc = store_rpc_dc.clone();
                                                    let plane_rpc = plane_rpc_dc.clone();
                                                    let sem_rpc = sem_rpc_dc.clone();
                                                    let cancel_rpc = cancel_rpc_dc.clone();
                                                    Box::pin(async move {
                                                        if !msg.is_string {
                                                            return;
                                                        }
                                                        let Ok(text) = String::from_utf8(msg.data.to_vec()) else {
                                                            return;
                                                        };
                                                        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
                                                            return;
                                                        };
                                                        if value.get("type").and_then(|t| t.as_str()) != Some("rpc_request") {
                                                            return;
                                                        }
                                                        let req_id = value.get("req_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                                        let method = value.get("method").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                                        let params = value.get("params").cloned().unwrap_or_else(|| serde_json::json!({}));
                                                        if req_id.is_empty() || method.is_empty() {
                                                            return;
                                                        }
                                                        tokio::spawn(async move {
                                                            let resp = handle_rpc_request(
                                                                &method,
                                                                &params,
                                                                store_rpc,
                                                                plane_rpc,
                                                                sem_rpc,
                                                                app,
                                                                cancel_rpc,
                                                            )
                                                            .await;
                                                            let Some(d2) = weak_d.upgrade() else {
                                                                return;
                                                            };
                                                            let out = match resp {
                                                                Ok(result) => serde_json::json!({
                                                                    "type": "rpc_response",
                                                                    "req_id": req_id,
                                                                    "ok": true,
                                                                    "result": result,
                                                                }),
                                                                Err(err) => serde_json::json!({
                                                                    "type": "rpc_response",
                                                                    "req_id": req_id,
                                                                    "ok": false,
                                                                    "error": err,
                                                                }),
                                                            };
                                                            let _ = d2.send_text(out.to_string()).await;
                                                        });
                                                    })
                                                }));
                                            });
                                        }

                                        active_channels.fetch_add(1, Ordering::SeqCst);
                                        let active_channels_ref = active_channels.clone();
                                        let handler = Arc::new(tokio::sync::Mutex::new(DataChannelHandler::new(assets_dir_clone.clone())));
                                        let cancel = cancel_stream.clone();
                                        let channel_closed = Arc::new(Notify::new());

                                        // Spawn periodic idle-upload cleanup watcher tied to channel lifecycle using weak ownership
                                        let weak_handler = Arc::downgrade(&handler);
                                        let watcher_cancel = cancel.clone();
                                        let watcher_closed = channel_closed.clone();
                                        let watcher_app = app.clone();
                                        tokio::spawn(async move {
                                            let mut interval = tokio::time::interval(Duration::from_secs(1));
                                            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                                            loop {
                                                tokio::select! {
                                                    _ = watcher_cancel.wait_for_cancellation() => break,
                                                    _ = watcher_closed.notified() => break,
                                                    _ = interval.tick() => {
                                                        if let Some(h) = weak_handler.upgrade() {
                                                            let mut guard = h.lock().await;
                                                            if guard.check_and_clean_idle_upload() {
                                                                crate::append_log(watcher_app.as_ref(), "[WebRTC DC] Cleaned up idle upload via periodic watcher");
                                                            }
                                                        } else {
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        });

                                        crate::append_log(app.as_ref(), "[WebRTC] Remote peer opened DataChannel");

                                        // Attach on_close and on_error callbacks to clean up active upload and decrement channel counter
                                        let channel_released = Arc::new(AtomicBool::new(false));

                                        let handler_close = handler.clone();
                                        let channels_close = active_channels_ref.clone();
                                        let closed_notify = channel_closed.clone();
                                        let released_close = channel_released.clone();
                                        d.on_close(Box::new(move || {
                                            let handler = handler_close.clone();
                                            let counter = channels_close.clone();
                                            let notify = closed_notify.clone();
                                            let released = released_close.clone();
                                            Box::pin(async move {
                                                if !released.swap(true, Ordering::SeqCst) {
                                                    counter.fetch_sub(1, Ordering::SeqCst);
                                                    notify.notify_waiters();
                                                }
                                                let mut guard = handler.lock().await;
                                                let _ = guard.cancel_active_upload();
                                            })
                                        }));

                                        let handler_err = handler.clone();
                                        let channels_err = active_channels_ref.clone();
                                        let err_notify = channel_closed.clone();
                                        let released_err = channel_released.clone();
                                        d.on_error(Box::new(move |_err| {
                                            let handler = handler_err.clone();
                                            let counter = channels_err.clone();
                                            let notify = err_notify.clone();
                                            let released = released_err.clone();
                                            Box::pin(async move {
                                                if !released.swap(true, Ordering::SeqCst) {
                                                    counter.fetch_sub(1, Ordering::SeqCst);
                                                    notify.notify_waiters();
                                                }
                                                let mut guard = handler.lock().await;
                                                let _ = guard.cancel_active_upload();
                                            })
                                        }));

                                        let weak_d = Arc::downgrade(&d);

                                        Box::pin(async move {
                                            d.on_message(Box::new(move |msg: DataChannelMessage| {
                                                let app = app.clone();
                                                let weak_d = weak_d.clone();
                                                let handler = handler.clone();
                                                let cancel = cancel.clone();
                                                Box::pin(async move {
                                                    let Some(d2) = weak_d.upgrade() else {
                                                        return;
                                                    };

                                                    if msg.is_string {
                                                        if msg.data.len() > MAX_TEXT_SIZE {
                                                            crate::append_log(app.as_ref(), "[WebRTC DC] Rejected oversized text frame");
                                                            let err = serde_json::json!({
                                                                "action": "error",
                                                                "message": "Text frame exceeds MAX_TEXT_SIZE"
                                                            }).to_string();
                                                            let _ = d2.send_text(err).await;
                                                            return;
                                                        }

                                                        if let Ok(text) = String::from_utf8(msg.data.to_vec()) {
                                                            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&text) {
                                                                if let Some(act) = parsed.get("action").and_then(|a| a.as_str()) {
                                                                    crate::append_log(app.as_ref(), &format!("[WebRTC DC] Request action: {}", act));
                                                                } else {
                                                                    crate::append_log(app.as_ref(), "[WebRTC DC] Request with missing action");
                                                                }
                                                            }
                                                            let response = handler.lock().await.handle_text(&text);
                                                            match response {
                                                                HandlerResponse::Text(s) => {
                                                                    let _ = d2.send_text(s).await;
                                                                }
                                                                HandlerResponse::StreamAsset { id, path } => {
                                                                    crate::append_log(app.as_ref(), &format!("[WebRTC DC] Streaming asset: {}", id));
                                                                    match tokio::fs::File::open(&path).await {
                                                                        Ok(mut file) => {
                                                                            use tokio::io::AsyncReadExt;
                                                                            let mut buf = vec![0u8; 64 * 1024];
                                                                            let mut send_failed = false;
                                                                            let stream_start = std::time::Instant::now();
                                                                            let total_stream_timeout = Duration::from_secs(120);
                                                                            let max_drain_timeout = Duration::from_secs(5);

                                                                            loop {
                                                                                if cancel.cancelled() {
                                                                                    crate::append_log(app.as_ref(), "[WebRTC DC] Stream cancelled by cancellation token");
                                                                                    send_failed = true;
                                                                                    break;
                                                                                }
                                                                                if stream_start.elapsed() > total_stream_timeout {
                                                                                    crate::append_log(app.as_ref(), "[WebRTC DC] Total stream timeout exceeded (120s)");
                                                                                    send_failed = true;
                                                                                    break;
                                                                                }
                                                                                if d2.ready_state() != webrtc::data_channel::data_channel_state::RTCDataChannelState::Open {
                                                                                    crate::append_log(app.as_ref(), "[WebRTC DC] Data channel is no longer open");
                                                                                    send_failed = true;
                                                                                    break;
                                                                                }

                                                                                let drain_start = std::time::Instant::now();
                                                                                let mut drain_ok = true;
                                                                                while d2.buffered_amount().await > 1024 * 1024 {
                                                                                    if cancel.cancelled() || d2.ready_state() != webrtc::data_channel::data_channel_state::RTCDataChannelState::Open {
                                                                                        drain_ok = false;
                                                                                        break;
                                                                                    }
                                                                                    if drain_start.elapsed() > max_drain_timeout {
                                                                                        crate::append_log(app.as_ref(), "[WebRTC DC] Buffer drain timeout exceeded (5s)");
                                                                                        drain_ok = false;
                                                                                        break;
                                                                                    }
                                                                                    tokio::time::sleep(Duration::from_millis(5)).await;
                                                                                }
                                                                                if !drain_ok {
                                                                                    send_failed = true;
                                                                                    break;
                                                                                }

                                                                                match file.read(&mut buf).await {
                                                                                    Ok(0) => break,
                                                                                    Ok(n) => {
                                                                                        let chunk = Bytes::copy_from_slice(&buf[..n]);
                                                                                        match tokio::time::timeout(Duration::from_secs(5), d2.send(&chunk)).await {
                                                                                            Ok(Ok(_)) => {},
                                                                                            _ => {
                                                                                                send_failed = true;
                                                                                                break;
                                                                                            }
                                                                                        }
                                                                                    }
                                                                                    Err(e) => {
                                                                                        crate::append_log(app.as_ref(), &format!("[WebRTC DC] Read error: {}", e));
                                                                                        send_failed = true;
                                                                                        break;
                                                                                    }
                                                                                }
                                                                            }
                                                                            if !send_failed && d2.ready_state() == webrtc::data_channel::data_channel_state::RTCDataChannelState::Open {
                                                                                let _ = d2.send_text(serde_json::json!({"action": "asset_complete"}).to_string()).await;
                                                                                crate::append_log(app.as_ref(), &format!("[WebRTC DC] Asset complete: {}", id));
                                                                            }
                                                                        }
                                                                        Err(e) => {
                                                                            crate::append_log(app.as_ref(), &format!("[WebRTC DC] Failed to open asset {:?}: {}", path, e));
                                                                            let _ = d2.send_text(serde_json::json!({"action": "error", "message": format!("Failed to open asset: {}", e)}).to_string()).await;
                                                                        }
                                                                    }
                                                                }
                                                                HandlerResponse::None => {}
                                                            }
                                                        }
                                                    } else {
                                                        // Handle binary upload chunk
                                                        if let Some(err_json) = handler.lock().await.handle_binary(&msg.data) {
                                                            let _ = d2.send_text(err_json).await;
                                                        }
                                                    }
                                                })
                                            }));
                                        })
                                    }));

                                    if let Err(e) = transport.connection.set_remote_description(offer).await {
                                        crate::append_log(app.as_ref(), &format!("[WebRTC] Failed to set remote description: {}", e));
                                        continue;
                                    }

                                    match transport.connection.create_answer(None).await {
                                        Ok(answer) => {
                                            if let Err(e) = transport.connection.set_local_description(answer.clone()).await {
                                                crate::append_log(app.as_ref(), &format!("[WebRTC] Failed to set local description: {}", e));
                                            } else if let Ok(payload) = serde_json::to_value(answer) {
                                                crate::append_log(app.as_ref(), &format!("[WebRTC] Sending answer to {}", from_peer));
                                                let msg = SignalMessage {
                                                    from_peer: None,
                                                    target_peer: from_peer.clone(),
                                                    msg_type: "answer".to_string(),
                                                    payload,
                                                };
                                                if let Ok(s) = serde_json::to_string(&msg) {
                                                    let _ = tx.send(Message::Text(s.into())).await;
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            crate::append_log(app.as_ref(), &format!("[WebRTC] Failed to create answer: {}", e));
                                        }
                                    }
                                } else if signal.msg_type == "ice" || signal.msg_type == "ice-candidate" || signal.msg_type == "candidate" {
                                    crate::append_log(app.as_ref(), &format!("[WebRTC] Received ICE candidate from {}", from_peer));
                                    if let Ok(candidate) = serde_json::from_value::<RTCIceCandidateInit>(signal.payload) {
                                        let lock = peers.lock().await;
                                        if let Some(pc) = lock.get(&from_peer) {
                                            let _ = pc.add_ice_candidate(candidate).await;
                                        }
                                    }
                                }
                            }
                        }
                        Ok(Message::Close(_)) | Err(_) => {
                            crate::append_log(app.as_ref(), "[Signaling] WebSocket closed/disconnected");
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        write_task.abort();
        drop(_connected_guard);

        // Clean up all active connections on disconnect or cancellation
        {
            let mut peers_lock = peers.lock().await;
            for (peer, pc) in peers_lock.drain() {
                crate::append_log(app.as_ref(), &format!("[WebRTC] Disconnecting and closing RTCPeerConnection for {}", peer));
                let _ = pc.close().await;
            }
        }

        if !cancel.cancelled() {
            if connected_at.elapsed() >= Duration::from_secs(HEALTHY_CONNECTION_SECS) {
                backoff_secs = 2;
            } else {
                backoff_secs = next_backoff_secs(backoff_secs, MAX_BACKOFF_SECS);
            }
            tokio::select! {
                _ = cancel.wait_for_cancellation() => break,
                _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {}
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::SinkExt;
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    use tokio_tungstenite::tungstenite::Message;

    struct StaticTokenProvider(String);

    #[async_trait]
    impl crate::auth::TokenProvider for StaticTokenProvider {
        async fn fresh_token(&self) -> Result<String, crate::auth::AuthError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn test_build_hub_ws_url() {
        let https_url = url::Url::parse("https://mcp.rti.ai/").unwrap();
        assert_eq!(
            build_hub_ws_url(&https_url, "runner-1").unwrap().as_str(),
            "wss://mcp.rti.ai/runners/runner-1/ws"
        );

        let http_url = url::Url::parse("http://localhost:8081/prefix?ignored=1#frag").unwrap();
        assert_eq!(
            build_hub_ws_url(&http_url, "id with/slash").unwrap().as_str(),
            "ws://localhost:8081/prefix/runners/id%20with%2Fslash/ws"
        );
    }

    #[test]
    fn test_next_backoff_secs_caps_at_limit() {
        assert_eq!(next_backoff_secs(2, 60), 4);
        assert_eq!(next_backoff_secs(4, 60), 8);
        assert_eq!(next_backoff_secs(32, 60), 60);
        assert_eq!(next_backoff_secs(60, 60), 60);
    }

    #[tokio::test]
    async fn test_hub_ws_connects_with_headers_and_notifies_job_wakeup() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let captured_path = Arc::new(tokio::sync::Mutex::new(String::new()));
        let captured_auth = Arc::new(tokio::sync::Mutex::new(String::new()));
        let captured_tenant = Arc::new(tokio::sync::Mutex::new(String::new()));
        let connected_notify = Arc::new(Notify::new());

        let path_srv = captured_path.clone();
        let auth_srv = captured_auth.clone();
        let tenant_srv = captured_tenant.clone();
        let conn_srv = connected_notify.clone();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let callback = |req: &Request, response: Response| {
                if let Ok(mut p) = path_srv.try_lock() {
                    *p = req.uri().path().to_string();
                }
                if let Ok(mut a) = auth_srv.try_lock() {
                    *a = req
                        .headers()
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                }
                if let Ok(mut t) = tenant_srv.try_lock() {
                    *t = req
                        .headers()
                        .get("x-rti-tenant-id")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                }
                Ok(response)
            };
            let mut ws = tokio_tungstenite::accept_hdr_async(stream, callback)
                .await
                .unwrap();
            conn_srv.notify_one();
            ws.send(Message::Text("pong".into())).await.unwrap();
            ws.send(Message::Text(
                r#"{"type":"job_available","take_id":"t-1","ts":1}"#.into(),
            ))
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_millis(200)).await;
        });

        let backend_url = url::Url::parse(&format!("http://{}", addr)).unwrap();
        let token_provider: Arc<dyn crate::auth::TokenProvider> =
            Arc::new(StaticTokenProvider("tok-123".to_string()));
        let cancel = crate::control::CancellationToken::default();
        let wakeup = Arc::new(Notify::new());
        let ws_connected = Arc::new(AtomicBool::new(false));

        let cancel_loop = cancel.clone();
        let wakeup_loop = wakeup.clone();
        let flag_loop = ws_connected.clone();
        let loop_handle = tokio::spawn(async move {
            let _ = start_signaling_loop_with_wakeup(
                None,
                backend_url,
                token_provider,
                "tenant-abc".to_string(),
                "r-1".to_string(),
                "owner-1".to_string(),
                cancel_loop,
                Some(wakeup_loop),
                Some(flag_loop),
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(3), connected_notify.notified())
            .await
            .expect("server should accept WS connection");

        tokio::time::timeout(Duration::from_secs(3), wakeup.notified())
            .await
            .expect("job_available message should notify wakeup");

        assert!(ws_connected.load(Ordering::Acquire));
        assert_eq!(*captured_path.lock().await, "/runners/r-1/ws");
        assert_eq!(*captured_auth.lock().await, "Bearer tok-123");
        assert_eq!(*captured_tenant.lock().await, "tenant-abc");

        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(3), loop_handle)
            .await
            .expect("signaling loop should exit on cancel")
            .unwrap();
        assert!(!ws_connected.load(Ordering::Acquire));

        let _ = server.await;
    }

    #[tokio::test]
    async fn test_hub_ws_handles_rpc_requests_locally() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();

            let rpc_call = |id: &str, method: &str, params: serde_json::Value| {
                serde_json::json!({
                    "type": "rpc_request",
                    "req_id": id,
                    "method": method,
                    "params": params,
                })
                .to_string()
            };

            async fn read_rpc(
                ws: &mut tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
            ) -> serde_json::Value {
                use futures_util::StreamExt;
                while let Some(Ok(Message::Text(txt))) = ws.next().await {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(txt.as_str()) {
                        if v.get("type").and_then(|t| t.as_str()) == Some("rpc_response") {
                            return v;
                        }
                    }
                }
                panic!("stream ended before rpc_response");
            }

            ws.send(Message::Text(
                rpc_call(
                    "r1",
                    "enqueue_job",
                    serde_json::json!({
                        "take": {"id": "take-rpc-1", "prompt": "local only", "model_id": "m.safetensors"},
                        "job": {"id": "job-rpc-1", "take_id": "take-rpc-1", "job_type": "noop_test", "payload": {}}
                    }),
                )
                .into(),
            ))
            .await
            .unwrap();
            let r1 = read_rpc(&mut ws).await;
            assert_eq!(r1["req_id"], "r1");
            assert_eq!(r1["ok"], true);
            assert_eq!(r1["result"]["take"]["id"], "take-rpc-1");

            ws.send(Message::Text(
                rpc_call("r2", "get_take", serde_json::json!({"id": "take-rpc-1"})).into(),
            ))
            .await
            .unwrap();
            let r2 = read_rpc(&mut ws).await;
            assert_eq!(r2["ok"], true);
            assert_eq!(r2["result"]["take"]["prompt"], "local only");

            ws.send(Message::Text(
                rpc_call("r3", "list_takes", serde_json::json!({"limit": 10})).into(),
            ))
            .await
            .unwrap();
            let r3 = read_rpc(&mut ws).await;
            assert_eq!(r3["result"]["takes"].as_array().unwrap().len(), 1);

            ws.send(Message::Text(
                rpc_call(
                    "r4",
                    "upsert_profile",
                    serde_json::json!({"profile": {"id": "p-1", "name": "Hero"}}),
                )
                .into(),
            ))
            .await
            .unwrap();
            let r4 = read_rpc(&mut ws).await;
            assert_eq!(r4["result"]["profile"]["id"], "p-1");

            ws.send(Message::Text(
                rpc_call("r5", "list_profiles", serde_json::json!({})).into(),
            ))
            .await
            .unwrap();
            let r5 = read_rpc(&mut ws).await;
            assert_eq!(r5["result"]["profiles"].as_array().unwrap().len(), 1);

            ws.send(Message::Text(
                rpc_call("r6", "cancel_job", serde_json::json!({"id": "take-rpc-1"})).into(),
            ))
            .await
            .unwrap();
            let r6 = read_rpc(&mut ws).await;
            assert_eq!(r6["result"]["cancelled"], true);
        });

        let backend_url = url::Url::parse(&format!("http://{}", addr)).unwrap();
        let token_provider: Arc<dyn crate::auth::TokenProvider> =
            Arc::new(StaticTokenProvider("tok-rpc".to_string()));
        let cancel = crate::control::CancellationToken::default();
        let store = Arc::new(crate::control::LocalRunnerStore::in_memory());
        let plane = Arc::new(crate::control::LocalControlPlane::new(store.clone(), None));
        let sem = Arc::new(tokio::sync::Semaphore::new(1));

        let cancel_loop = cancel.clone();
        let loop_handle = tokio::spawn(async move {
            let _ = start_signaling_loop_with_rpc(
                None,
                backend_url,
                token_provider,
                "tenant-rpc".to_string(),
                "r-rpc".to_string(),
                "owner-rpc".to_string(),
                cancel_loop,
                None,
                None,
                store,
                plane,
                sem,
            )
            .await;
        });

        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("rpc server test should complete")
            .unwrap();

        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(3), loop_handle).await;
    }
}

pub(crate) async fn handle_rpc_request(
    method: &str,
    params: &serde_json::Value,
    store: Arc<crate::control::LocalRunnerStore>,
    plane: Arc<crate::control::LocalControlPlane>,
    gpu_semaphore: Arc<tokio::sync::Semaphore>,
    app: Option<crate::LogAppHandle>,
    global_cancel: crate::control::CancellationToken,
) -> Result<serde_json::Value, String> {
    match method {
        "enqueue_job" => {
            let take = params
                .get("take")
                .cloned()
                .ok_or_else(|| "Missing 'take' in enqueue_job".to_string())?;
            let job_val = params
                .get("job")
                .cloned()
                .ok_or_else(|| "Missing 'job' in enqueue_job".to_string())?;
            if serde_json::to_vec(&job_val)
                .map_err(|_| "Job payload cannot serialize".to_string())?
                .len()
                > 256 * 1024
            {
                return Err("Job payload exceeds 256 KiB".to_string());
            }
            let (stored_take, stored_job, job_cancel) = store.enqueue_job(take, job_val).await;
            let parsed_job: crate::model::Job = serde_json::from_value(stored_job.clone())
                .map_err(|e| format!("Invalid job shape: {e}"))?;
            let sem = gpu_semaphore.clone();
            let plane_exec = plane.clone();
            let app_exec = app.clone();
            tokio::spawn(async move {
                let _permit = tokio::select! {
                    p = sem.acquire() => match p {
                        Ok(p) => p,
                        Err(_) => return,
                    },
                    _ = job_cancel.wait_for_cancellation() => return,
                    _ = global_cancel.wait_for_cancellation() => return,
                };
                if job_cancel.cancelled() || global_cancel.cancelled() {
                    return;
                }
                if let Err(err) = crate::control::executor::process_job(plane_exec.as_ref(), &parsed_job).await {
                    crate::append_log(
                        app_exec.as_ref(),
                        &format!("[RPC] Job {} failed: {:?}", parsed_job.id, err),
                    );
                }
            });
            Ok(serde_json::json!({
                "take": stored_take,
                "job": stored_job,
            }))
        }
        "get_take" => {
            let id = params
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                return Err("Missing 'id' in get_take".to_string());
            }
            let take = store.get_take(id).await;
            Ok(serde_json::json!({ "take": take }))
        }
        "list_takes" => {
            let limit = params
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(50) as usize;
            let takes = store.list_takes(limit).await;
            Ok(serde_json::json!({ "takes": takes }))
        }
        "cancel_job" => {
            let id = params
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                return Err("Missing 'id' in cancel_job".to_string());
            }
            let cancelled = store.cancel_job(id).await;
            Ok(serde_json::json!({ "cancelled": cancelled }))
        }
        "upsert_profile" => {
            let profile = params
                .get("profile")
                .cloned()
                .ok_or_else(|| "Missing 'profile' in upsert_profile".to_string())?;
            let saved = store.upsert_profile(profile).await;
            Ok(serde_json::json!({ "profile": saved }))
        }
        "get_profile" => {
            let id = params
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                return Err("Missing 'id' in get_profile".to_string());
            }
            let profile = store.get_profile(id).await;
            Ok(serde_json::json!({ "profile": profile }))
        }
        "list_profiles" => {
            let profiles = store.list_profiles().await;
            Ok(serde_json::json!({ "profiles": profiles }))
        }
        _ => Err(format!("Unsupported RPC method: {method}")),
    }
}
