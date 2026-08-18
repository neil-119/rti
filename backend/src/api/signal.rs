use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::Deserialize;
use std::collections::HashSet;

use super::resolve_claims;
use crate::error::{ApiError, Result};
use crate::models::{SignalCreate, SignalMessage};
use crate::signal::{build_message, validate_signal_label};
use crate::state::AppState;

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
