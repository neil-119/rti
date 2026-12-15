use std::sync::Arc;
use serde::{Deserialize, Serialize};
use super::datachannel::*;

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

pub async fn start_signaling_loop(
    app: Option<crate::LogAppHandle>,
    backend_url: url::Url,
    token_provider: Arc<dyn crate::auth::TokenProvider>,
    tenant_id: String,
    runner_id: String,
    owner_uid: String,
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

    let client = reqwest::Client::builder()
        .use_rustls_tls()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    while !cancel.cancelled() {
        let token_res = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            token_provider.fresh_token(),
        )
        .await;

        let token = match token_res {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Failed to acquire auth token for ticket: {}. Retrying in 2s...",
                        e
                    ),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
            Err(_) => {
                crate::append_log(
                    app.as_ref(),
                    "[Signaling] Token acquisition timed out after 10s. Retrying in 2s...",
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
        };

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

        let ticket_resp = match tokio::time::timeout(std::time::Duration::from_secs(10), ticket_req).await {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                crate::append_log(
                    app.as_ref(),
                    &format!(
                        "[Signaling] Failed to request signal ticket: {}. Retrying in 2s...",
                        e
                    ),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
            Err(_) => {
                crate::append_log(
                    app.as_ref(),
                    "[Signaling] Signal ticket request timed out after 10s. Retrying in 2s...",
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
        };

        if !ticket_resp.status().is_success() {
            let status = ticket_resp.status();
            crate::append_log(
                app.as_ref(),
                &format!(
                    "[Signaling] Signal ticket request failed: {}. Retrying in 2s...",
                    status
                ),
            );
            tokio::select! {
                _ = cancel.wait_for_cancellation() => break,
                _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
            }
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
                    &format!("[Signaling] Failed to parse ticket response: {}", e),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
        };

        let mut ws_url = backend_url.clone();
        let scheme = match ws_url.scheme() {
            "https" => "wss",
            _ => "ws",
        };
        let _ = ws_url.set_scheme(scheme);
        ws_url.set_path("/api/v1/signal/ws");
        ws_url.set_query(Some(&format!("ticket={}", ticket_body.ticket)));
        let url_str = ws_url.to_string();

        crate::append_log(
            app.as_ref(),
            &format!(
                "[Signaling] Connecting to signaling server: {}://{}{}?ticket=[REDACTED]",
                ws_url.scheme(),
                ws_url.host_str().unwrap_or(""),
                ws_url.path()
            ),
        );
        let ws_stream = match tokio::time::timeout(std::time::Duration::from_secs(10), connect_async(&url_str)).await {
            Ok(Ok((s, _))) => {
                crate::append_log(app.as_ref(), "[Signaling] WebSocket connected successfully");
                s
            }
            Ok(Err(e)) => {
                crate::append_log(
                    app.as_ref(),
                    &format!("[Signaling] WebSocket connect failed: {}. Retrying in 2s...", e),
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
            Err(_) => {
                crate::append_log(
                    app.as_ref(),
                    "[Signaling] WebSocket connect timed out after 10s. Retrying in 2s...",
                );
                tokio::select! {
                    _ = cancel.wait_for_cancellation() => break,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
                }
                continue;
            }
        };

        let (mut ws_write, mut ws_read) = ws_stream.split();
        let (tx, mut rx) = mpsc::channel::<Message>(32);
        let peers: Arc<Mutex<HashMap<String, Arc<RTCPeerConnection>>>> = Arc::new(Mutex::new(HashMap::new()));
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
                            if let Ok(signal) = serde_json::from_str::<SignalMessage>(&text) {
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
                                    let active_channels = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                                    transport.connection.on_data_channel(Box::new(move |d: Arc<RTCDataChannel>| {
                                        let app = app_clone.clone();
                                        let current_count = active_channels.load(std::sync::atomic::Ordering::SeqCst);
                                        if current_count >= MAX_CHANNELS_PER_PEER {
                                            crate::append_log(
                                                app.as_ref(),
                                                &format!(
                                                    "[WebRTC] Rejecting extra DataChannel: limit of {} channels reached",
                                                    MAX_CHANNELS_PER_PEER
                                                ),
                                            );
                                            let d_close = d.clone();
                                            return Box::pin(async move {
                                                let _ = d_close.close().await;
                                            });
                                        }

                                        active_channels.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                        let active_channels_ref = active_channels.clone();
                                        let handler = Arc::new(tokio::sync::Mutex::new(DataChannelHandler::new(assets_dir_clone.clone())));
                                        let cancel = cancel_stream.clone();
                                        let channel_closed = Arc::new(tokio::sync::Notify::new());

                                        // Spawn periodic idle-upload cleanup watcher tied to channel lifecycle using weak ownership
                                        let weak_handler = Arc::downgrade(&handler);
                                        let watcher_cancel = cancel.clone();
                                        let watcher_closed = channel_closed.clone();
                                        let watcher_app = app.clone();
                                        tokio::spawn(async move {
                                            let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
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
                                        let channel_released = Arc::new(std::sync::atomic::AtomicBool::new(false));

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
                                                if !released.swap(true, std::sync::atomic::Ordering::SeqCst) {
                                                    counter.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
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
                                                if !released.swap(true, std::sync::atomic::Ordering::SeqCst) {
                                                    counter.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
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
                                                                            let total_stream_timeout = std::time::Duration::from_secs(120);
                                                                            let max_drain_timeout = std::time::Duration::from_secs(5);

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
                                                                                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                                                                                }
                                                                                if !drain_ok {
                                                                                    send_failed = true;
                                                                                    break;
                                                                                }

                                                                                match file.read(&mut buf).await {
                                                                                    Ok(0) => break,
                                                                                    Ok(n) => {
                                                                                        let chunk = Bytes::copy_from_slice(&buf[..n]);
                                                                                        match tokio::time::timeout(std::time::Duration::from_secs(5), d2.send(&chunk)).await {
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
                                } else if signal.msg_type == "ice" {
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

        // Clean up all active connections on disconnect or cancellation
        {
            let mut peers_lock = peers.lock().await;
            for (peer, pc) in peers_lock.drain() {
                crate::append_log(app.as_ref(), &format!("[WebRTC] Disconnecting and closing RTCPeerConnection for {}", peer));
                let _ = pc.close().await;
            }
        }

        if !cancel.cancelled() {
            tokio::select! {
                _ = cancel.wait_for_cancellation() => break,
                _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
            }
        }
    }

    Ok(())
}
