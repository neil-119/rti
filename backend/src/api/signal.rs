use axum::extract::{Query, State};
use axum::extract::ws::{WebSocket, WebSocketUpgrade, Message};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use futures_util::{sink::SinkExt, stream::StreamExt};
use serde::Deserialize;
use std::collections::HashSet;

use super::resolve_claims;
use crate::error::{ApiError, Result};
use crate::models::{SignalCreate, SignalMessage};
use crate::signal::{build_message, validate_signal_label};
use crate::state::{AppState, BroadcastMsg};

#[derive(Debug, Deserialize)]
pub struct WsQuery {
    pub room_id: String,
    pub peer_id: String,
}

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

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Query(q): Query<WsQuery>,
) -> axum::response::Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state, q))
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

async fn handle_socket(socket: WebSocket, state: AppState, q: WsQuery) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.signal_tx.subscribe();

    let room_id = q.room_id.clone();
    let peer_id = q.peer_id.clone();

    // Register active peer
    state.active_peers.write().await.insert(peer_id.clone());

    let mut send_task = tokio::spawn(async move {
        while let Ok(msg) = rx.recv().await {
            if msg.room_id == room_id && msg.target_peer == peer_id {
                if sender.send(Message::Text(msg.payload)).await.is_err() {
                    break;
                }
            }
        }
    });

    let tx = state.signal_tx.clone();
    let room_id_recv = q.room_id.clone();
    let peer_id_recv = q.peer_id.clone();
    
    let mut recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = receiver.next().await {
            if let Message::Text(text) = msg {
                if let Ok(mut parsed) = serde_json::from_str::<ClientWsMessage>(&text) {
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
        }
    });

    tokio::select! {
        _ = (&mut send_task) => recv_task.abort(),
        _ = (&mut recv_task) => send_task.abort(),
    };

    // Unregister active peer
    state.active_peers.write().await.remove(&q.peer_id);
}
