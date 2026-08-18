use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::Deserialize;

use super::resolve_claims;
use crate::error::Result;
use crate::models::{SignalCreate, SignalMessage};
use crate::signal::build_message;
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
    let items = state
        .repo
        .list_signal(&claims.tenant_id, &q.room_id)
        .await?;
    Ok(Json(items))
}

pub async fn create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<SignalCreate>,
) -> Result<(StatusCode, Json<SignalMessage>)> {
    let claims = resolve_claims(&state, &headers).await?;
    let msg = build_message(&claims.tenant_id, dto)?;
    state.repo.create_signal(&msg).await?;
    Ok((StatusCode::CREATED, Json(msg)))
}
