use axum::extract::{Query, State};
use axum::extract::ws::{WebSocket, WebSocketUpgrade, Message};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use futures_util::{sink::SinkExt, stream::StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use super::resolve_claims;
use crate::error::{ApiError, Result};
use crate::models::{SignalCreate, SignalMessage};
use crate::signal::{build_message, validate_signal_label};
use crate::state::{AppState, BroadcastMsg};

#[derive(Debug, Deserialize)]
pub struct ListQuery {
    pub room_id: String,
}

pub async fn list(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Result<Json<Vec<SignalMessage>>> {
    let claims = resolve_claims(&state, &headers).await?;
    validate_signal_label("room_id", &q.room_id)?;
    let mut allowed_peers = HashSet::from([claims.uid.clone()]);
    for runner in state.repo.list_runners(&claims.tenant_id).await? {
        if runner.firebase_uid == claims.uid {
            allowed_peers.insert(runner.id);
        }
    }
    let items = state
        .repo
        .list_signal(&claims.tenant_id, &q.room_id)
        .await?
        .into_iter()
        .filter(|message| {
            allowed_peers.contains(&message.from_peer)
                || message
                    .to_peer
                    .as_ref()
                    .is_some_and(|peer| allowed_peers.contains(peer))
        })
        .take(100)
        .collect();
    Ok(Json(items))
}

pub async fn create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<SignalCreate>,
) -> Result<(StatusCode, Json<SignalMessage>)> {
    let claims = resolve_claims(&state, &headers).await?;
    let mut allowed_peers = HashSet::from([claims.uid.clone()]);
    for runner in state.repo.list_runners(&claims.tenant_id).await? {
        if runner.firebase_uid == claims.uid {
            allowed_peers.insert(runner.id);
        }
    }
    if !allowed_peers.contains(&dto.from_peer)
        || dto
            .to_peer
            .as_ref()
            .is_some_and(|peer| !allowed_peers.contains(peer))
    {
        return Err(ApiError::Forbidden(
            "signaling peers must belong to the authenticated identity".to_string(),
        ));
    }
    let msg = build_message(&claims.tenant_id, dto)?;
    state.repo.create_signal(&msg).await?;
    Ok((StatusCode::CREATED, Json(msg)))
}

#[derive(Debug, Deserialize)]
pub struct WsQuery {
    pub ticket: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreateSignalTicketRequest {
    pub runner_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CreateSignalTicketResponse {
    pub ticket: String,
    pub tenant_id: String,
    pub peer_id: String,
}

pub async fn create_ticket(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<CreateSignalTicketRequest>,
) -> Result<Json<CreateSignalTicketResponse>> {
    let claims = resolve_claims(&state, &headers).await?;

    let peer_id = if let Some(runner_id) = dto.runner_id {
        // Authenticate runner ownership
        let runner = state
            .repo
            .get_runner(&claims.tenant_id, &runner_id)
            .await?
            .ok_or_else(|| ApiError::NotFound)?;
        if runner.firebase_uid != claims.uid {
            return Err(ApiError::Forbidden(
                "runner does not belong to the authenticated user".to_string(),
            ));
        }
        runner_id
    } else {
        claims.uid.clone()
    };

    let ticket = format!("st_{}", uuid::Uuid::new_v4().simple());
    let expires_at = tokio::time::Instant::now() + std::time::Duration::from_secs(60);

    let mut lock = state.signal_tickets.write().await;
    let now = tokio::time::Instant::now();
    lock.retain(|_, v| v.expires_at > now);

    // Hard global limit and per-user quota
    if lock.len() >= 2000 {
        return Err(ApiError::TooManyRequests(
            "global signal ticket limit reached".to_string(),
        ));
    }
    let user_count = lock
        .values()
        .filter(|v| v.user_uid == claims.uid)
        .count();
    if user_count >= 10 {
        return Err(ApiError::TooManyRequests(
            "user signal ticket quota reached (max 10 active)".to_string(),
        ));
    }

    lock.insert(
        ticket.clone(),
        crate::state::SignalTicket {
            tenant_id: claims.tenant_id.clone(),
            peer_id: peer_id.clone(),
            user_uid: claims.uid,
            expires_at,
        },
    );

    Ok(Json(CreateSignalTicketResponse {
        ticket,
        tenant_id: claims.tenant_id,
        peer_id,
    }))
}

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(state): State<AppState>,
    Query(q): Query<WsQuery>,
) -> axum::response::Response {
    use axum::response::IntoResponse;

    // Strict origin validation
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let is_valid_origin = state.config.cors_allow_origins.iter().any(|allowed| allowed == origin || allowed == "*")
            || origin == "tauri://localhost"
            || origin == "http://tauri.localhost"
            || (state.config.allow_test_auth && (
                origin.starts_with("http://localhost:")
                    || origin.starts_with("http://127.0.0.1:")
                    || origin.starts_with("https://localhost:")
                    || origin.starts_with("https://127.0.0.1:")
            ));
        if !is_valid_origin {
            return (StatusCode::FORBIDDEN, "unauthorized origin").into_response();
        }
    }

    let ticket_str = match q.ticket {
        Some(t) => t,
        None => return (StatusCode::UNAUTHORIZED, "missing signal ticket").into_response(),
    };

    let mut lock = state.signal_tickets.write().await;
    let now = tokio::time::Instant::now();
    lock.retain(|_, v| v.expires_at > now);
    let ticket = match lock.remove(&ticket_str) {
        Some(t) if t.expires_at > now => t,
        _ => return (StatusCode::UNAUTHORIZED, "invalid or expired signal ticket").into_response(),
    };
    drop(lock);

    // Recheck tenant membership at upgrade
    match state.repo.check_membership(&ticket.tenant_id, &ticket.user_uid).await {
        Ok(Some(_)) => {}
        _ => return (StatusCode::FORBIDDEN, "user is not a member of this tenant").into_response(),
    }

    // If peer is a runner, verify runner still exists and belongs to this user
    if ticket.peer_id != ticket.user_uid {
        match state.repo.get_runner(&ticket.tenant_id, &ticket.peer_id).await {
            Ok(Some(runner)) if runner.firebase_uid == ticket.user_uid => {}
            _ => return (StatusCode::UNAUTHORIZED, "runner revoked or deleted").into_response(),
        }
    }

    let lease = match crate::state::WsSlotLease::try_acquire(state.clone(), &ticket.tenant_id, &ticket.user_uid, &ticket.peer_id) {
        Some(l) => l,
        None => return (StatusCode::TOO_MANY_REQUESTS, "WebSocket quota exceeded").into_response(),
    };

    let ws = ws.max_frame_size(65536).max_message_size(65536);
    ws.on_upgrade(move |socket| handle_socket(socket, state, ticket, lease))
}

#[derive(serde::Deserialize, serde::Serialize, Debug, Clone)]
pub struct ClientWsMessage {
    pub target_peer: String,
    #[serde(rename = "type")]
    pub msg_type: String,
    pub payload: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_peer: Option<String>,
}

async fn handle_socket(socket: WebSocket, state: AppState, ticket: crate::state::SignalTicket, _lease: crate::state::WsSlotLease) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.signal_tx.subscribe();

    let room_id = ticket.tenant_id.clone();
    let peer_id = ticket.peer_id.clone();
    let user_uid = ticket.user_uid.clone();
    let is_runner = ticket.peer_id != ticket.user_uid;
    let runner_id_check = if is_runner { Some(ticket.peer_id.clone()) } else { None };

    let mut send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(msg) => {
                    if msg.room_id == room_id && msg.target_peer == peer_id {
                        if sender.send(Message::Text(msg.payload)).await.is_err() {
                            break;
                        }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::warn!(skipped, room_id = %room_id, peer_id = %peer_id, "Signal receiver lagged, continuing");
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    break;
                }
            }
        }
    });

    let tx = state.signal_tx.clone();
    let room_id_recv = ticket.tenant_id.clone();
    let peer_id_recv = ticket.peer_id.clone();
    let state_clone = state.clone();

    let mut recv_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(10));
        let mut message_count = 0usize;
        let mut rate_window_start = tokio::time::Instant::now();
        const MAX_MESSAGES_PER_SEC: usize = 50;
        let mut allowed_cache = HashSet::from([user_uid.clone()]);
        let mut last_cache_refresh = tokio::time::Instant::now() - std::time::Duration::from_secs(60);

        loop {
            tokio::select! {
                _ = interval.tick() => {
                    // Periodic live revocation check: tenant membership & runner existence
                    if !matches!(state_clone.repo.check_membership(&room_id_recv, &user_uid).await, Ok(Some(_))) {
                        break;
                    }
                    if let Some(ref r_id) = runner_id_check {
                        if !matches!(state_clone.repo.get_runner(&room_id_recv, r_id).await, Ok(Some(ref r)) if r.firebase_uid == user_uid) {
                            break;
                        }
                    }
                }
                msg_opt = receiver.next() => {
                    let now = tokio::time::Instant::now();
                    if now.duration_since(rate_window_start) >= std::time::Duration::from_secs(1) {
                        rate_window_start = now;
                        message_count = 0;
                    }
                    message_count += 1;
                    if message_count > MAX_MESSAGES_PER_SEC {
                        continue;
                    }

                    match msg_opt {
                        Some(Ok(Message::Text(text))) => {
                            // Bound signaling payload size: max 64 KB
                            if text.len() > 65536 {
                                continue;
                            }
                            if let Ok(mut parsed) = serde_json::from_str::<ClientWsMessage>(&text) {
                                let valid_types = ["offer", "answer", "ice", "candidate"];
                                if !valid_types.contains(&parsed.msg_type.as_str()) {
                                    continue;
                                }

                                // Authorize target_peer: must belong to the tenant and this user
                                if last_cache_refresh.elapsed() > std::time::Duration::from_secs(10) {
                                    allowed_cache = HashSet::from([user_uid.clone()]);
                                    if let Ok(runners) = state_clone.repo.list_runners(&room_id_recv).await {
                                        for r in runners {
                                            if r.firebase_uid == user_uid {
                                                allowed_cache.insert(r.id);
                                            }
                                        }
                                    }
                                    last_cache_refresh = tokio::time::Instant::now();
                                }
                                if !allowed_cache.contains(&parsed.target_peer) {
                                    continue;
                                }

                                // Server-side identity binding
                                parsed.from_peer = Some(peer_id_recv.clone());
                                if let Ok(new_text) = serde_json::to_string(&parsed) {
                                    let bmsg = BroadcastMsg {
                                        room_id: room_id_recv.clone(),
                                        target_peer: parsed.target_peer.clone(),
                                        payload: new_text,
                                    };
                                    let _ = tx.send(bmsg);
                                }
                            }
                        }
                        Some(Ok(Message::Close(_))) | None => break,
                        _ => {}
                    }
                }
            }
        }
    });

    tokio::select! {
        _ = (&mut send_task) => recv_task.abort(),
        _ = (&mut recv_task) => send_task.abort(),
    };
    // _lease will drop here, automatically releasing the slot
}
