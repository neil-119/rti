use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use serde::{Deserialize, Serialize};

use super::resolve_claims;
use crate::error::{ApiError, Result};
use crate::models::{OutboundMessage, Runner, RunnerMessage};
use crate::runner::{self, Inbox};
use crate::signal::{validate_control_payload, MAX_METADATA_BYTES};
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct RegisterResponse {
    pub runner: Runner,
}

#[derive(Debug, Serialize)]
pub struct HeartbeatResponse {
    pub ok: bool,
}

#[derive(Debug, Serialize)]
pub struct AckResponse {
    pub jobs_acked: usize,
    pub messages_acked: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AckRequest {
    #[serde(default)]
    pub job_ids: Vec<String>,
    #[serde(default)]
    pub message_ids: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct InboxQuery {
    pub timeout_ms: Option<u64>,
}

async fn require_runner(
    state: &AppState,
    tenant_id: &str,
    firebase_uid: &str,
    runner_id: &str,
) -> Result<()> {
    let runner = state.repo.get_runner(tenant_id, runner_id).await?;
    if !runner.is_some_and(|runner| runner.firebase_uid == firebase_uid) {
        return Err(ApiError::NotFound);
    }
    Ok(())
}

pub async fn register(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(dto): Json<crate::models::RunnerRegister>,
) -> Result<(StatusCode, Json<RegisterResponse>)> {
    let claims = resolve_claims(&state, &headers).await?;
    let trimmed_name = dto.name.trim().to_string();
    if trimmed_name.is_empty() || trimmed_name.chars().count() > 100 || trimmed_name.chars().any(char::is_control) {
        return Err(ApiError::BadRequest(
            "runner name must be 1-100 printable characters".to_string(),
        ));
    }
    let mut reg = dto;
    reg.name = trimmed_name;
    let runner = Runner::new(
        &claims.tenant_id,
        &claims.uid,
        reg,
    );
    state.repo.upsert_runner(&runner).await?;
    Ok((StatusCode::CREATED, Json(RegisterResponse { runner })))
}

pub async fn list(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Vec<Runner>>> {
    let claims = resolve_claims(&state, &headers).await?;
    let runners = state.repo.list_runners(&claims.tenant_id).await?;
    let active_peers = state.active_peers.read().unwrap();
    let items: Vec<Runner> = runners
        .into_iter()
        .filter(|runner| runner.firebase_uid == claims.uid)
        .map(|mut runner| {
            let is_online = active_peers.contains_key(&runner.id);
            runner.status = if is_online {
                crate::models::RunnerStatus::Active
            } else {
                crate::models::RunnerStatus::Idle
            };
            runner
        })
        .collect();
    Ok(Json(items))
}

pub async fn update(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
    Json(u): Json<crate::models::RunnerUpdate>,
) -> Result<Json<Runner>> {
    let claims = resolve_claims(&state, &headers).await?;
    let r = state
        .repo
        .get_runner(&claims.tenant_id, &runner_id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if r.firebase_uid != claims.uid {
        return Err(ApiError::NotFound);
    }
    let r = crate::models::apply_runner(r, u)?;
    state.repo.upsert_runner(&r).await?;
    Ok(Json(r))
}

pub async fn delete_runner(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
) -> Result<StatusCode> {
    let claims = resolve_claims(&state, &headers).await?;
    let r = state
        .repo
        .get_runner(&claims.tenant_id, &runner_id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if r.firebase_uid != claims.uid {
        return Err(ApiError::NotFound);
    }
    state.repo.delete_runner(&claims.tenant_id, &runner_id).await?;
    
    // Broadcast delete notification to signaling channel
    let msg = crate::state::BroadcastMsg {
        room_id: claims.tenant_id.clone(),
        target_peer: runner_id.clone(),
        payload: serde_json::json!({
            "target_peer": runner_id,
            "type": "runner_deleted",
            "payload": { "runner_id": runner_id }
        }).to_string(),
    };
    let _ = state.signal_tx.send(msg);

    Ok(StatusCode::NO_CONTENT)
}

#[derive(Debug, Serialize)]
pub struct RunnerStats {
    pub runner_id: String,
    pub name: String,
    pub status: crate::models::RunnerStatus,
    pub inventory_count: usize,
    pub active_jobs_count: usize,
    pub completed_takes_count: usize,
    pub last_seen_at: chrono::DateTime<chrono::Utc>,
}

pub async fn stats(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
) -> Result<Json<RunnerStats>> {
    let claims = resolve_claims(&state, &headers).await?;
    let runner = state
        .repo
        .get_runner(&claims.tenant_id, &runner_id)
        .await?
        .ok_or(ApiError::NotFound)?;
    if runner.firebase_uid != claims.uid {
        return Err(ApiError::NotFound);
    }
    let jobs = state
        .repo
        .list_jobs(&claims.tenant_id, Some(&runner_id))
        .await?;
    let active_jobs_count = jobs
        .iter()
        .filter(|j| {
            j.status == crate::models::JobStatus::InProgress
                || j.status == crate::models::JobStatus::Received
        })
        .count();
    let takes = state.repo.list_takes(&claims.tenant_id, None).await?;
    let completed_takes_count = takes
        .iter()
        .filter(|t| t.status == crate::models::TakeStatus::Completed)
        .count();

    let is_online = state.active_peers.read().unwrap().contains_key(&runner_id);
    let dynamic_status = if is_online {
        crate::models::RunnerStatus::Active
    } else {
        crate::models::RunnerStatus::Idle
    };

    Ok(Json(RunnerStats {
        runner_id: runner.id,
        name: runner.name,
        status: dynamic_status,
        inventory_count: runner.inventory.len(),
        active_jobs_count,
        completed_takes_count,
        last_seen_at: runner.last_seen_at,
    }))
}

pub async fn queue(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
) -> Result<Json<crate::models::RunnerQueueResponse>> {
    let claims = resolve_claims(&state, &headers).await?;
    let res = state
        .repo
        .get_runner_queue(&claims.tenant_id, &runner_id, &claims.uid)
        .await?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(res))
}

pub async fn heartbeat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
) -> Result<Json<HeartbeatResponse>> {
    let claims = resolve_claims(&state, &headers).await?;
    require_runner(&state, &claims.tenant_id, &claims.uid, &runner_id).await?;
    let ok = state
        .repo
        .touch_runner(&claims.tenant_id, &runner_id)
        .await?;
    if !ok {
        return Err(ApiError::NotFound);
    }
    Ok(Json(HeartbeatResponse { ok: true }))
}

pub async fn inbox(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
    Query(q): Query<InboxQuery>,
) -> Result<Json<Inbox>> {
    let claims = resolve_claims(&state, &headers).await?;
    require_runner(&state, &claims.tenant_id, &claims.uid, &runner_id).await?;
    let timeout = q
        .timeout_ms
        .unwrap_or(state.config.runner_poll_timeout_ms)
        .min(state.config.max_poll_timeout_ms);
    let inbox = runner::poll_inbox(&*state.repo, &claims.tenant_id, &runner_id, timeout).await?;
    Ok(Json(inbox))
}

pub async fn ack(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
    Json(req): Json<AckRequest>,
) -> Result<Json<AckResponse>> {
    let claims = resolve_claims(&state, &headers).await?;
    require_runner(&state, &claims.tenant_id, &claims.uid, &runner_id).await?;
    let res = runner::ack_items(
        &*state.repo,
        &claims.tenant_id,
        &runner_id,
        &req.job_ids,
        &req.message_ids,
    )
    .await?;
    Ok(Json(AckResponse {
        jobs_acked: res.jobs_acked,
        messages_acked: res.messages_acked,
    }))
}

pub async fn receipts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
) -> Result<Json<Vec<OutboundMessage>>> {
    let claims = resolve_claims(&state, &headers).await?;
    require_runner(&state, &claims.tenant_id, &claims.uid, &runner_id).await?;
    let items = state
        .repo
        .list_outbound(&claims.tenant_id, Some(&runner_id))
        .await?;
    Ok(Json(items))
}

/// Accepts runner-originated control-plane metadata. This is deliberately a
/// different collection from server-to-runner outbound deliveries, so it cannot
/// be accidentally sent back to a runner on its next inbox poll.
pub async fn create_message(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(runner_id): Path<String>,
    Json(req): Json<RunnerMessageCreate>,
) -> Result<(StatusCode, Json<RunnerMessageResponse>)> {
    let claims = resolve_claims(&state, &headers).await?;
    require_runner(&state, &claims.tenant_id, &claims.uid, &runner_id).await?;
    validate_metadata_label("client_message_id", &req.client_message_id)?;
    validate_metadata_label("kind", &req.kind)?;
    validate_control_payload(&req.payload, MAX_METADATA_BYTES)?;

    if let Some(existing) = state
        .repo
        .find_runner_message(&claims.tenant_id, &runner_id, &req.client_message_id)
        .await?
    {
        return Ok((
            StatusCode::CREATED,
            Json(RunnerMessageResponse {
                id: existing.id,
                client_message_id: existing.client_message_id,
                created: false,
            }),
        ));
    }

    let message = RunnerMessage::new(
        &claims.tenant_id,
        &runner_id,
        &req.client_message_id,
        &req.kind,
        req.payload,
    );
    let created = state.repo.create_runner_message(&message).await?;
    let persisted = if created {
        handle_runner_message(&state, &claims.tenant_id, &runner_id, &message).await;
        message
    } else {
        state
            .repo
            .find_runner_message(&claims.tenant_id, &runner_id, &req.client_message_id)
            .await?
            .ok_or_else(|| {
                ApiError::Internal("idempotent runner message disappeared".to_string())
            })?
    };
    Ok((
        StatusCode::CREATED,
        Json(RunnerMessageResponse {
            id: persisted.id,
            client_message_id: persisted.client_message_id,
            created,
        }),
    ))
}

async fn handle_runner_message(
    state: &AppState,
    tenant_id: &str,
    runner_id: &str,
    message: &RunnerMessage,
) {
    if message.kind == "job_progress" {
        let Some(job_id) = message.payload.get("job_id").and_then(|v| v.as_str()) else {
            return;
        };
        let Some(progress) = message
            .payload
            .get("progress")
            .and_then(|v| v.as_u64())
            .map(|v| v.min(100) as u8)
        else {
            return;
        };
        let step = message.payload.get("step").and_then(|v| v.as_u64()).map(|v| v as u32);
        let total_steps = message.payload.get("total_steps").and_then(|v| v.as_u64()).map(|v| v as u32);
        let chunk = message.payload.get("chunk").and_then(|v| v.as_u64()).map(|v| v as u32);
        let total_chunks = message.payload.get("total_chunks").and_then(|v| v.as_u64()).map(|v| v as u32);
        let stage = message.payload.get("stage").and_then(|v| v.as_str()).map(|s| s.to_string());

        if let Ok(Some(mut job)) = state.repo.get_job(tenant_id, job_id).await {
            if job.runner_id == runner_id {
                job.progress = Some(progress);
                job.step = step;
                job.total_steps = total_steps;
                job.chunk = chunk;
                job.total_chunks = total_chunks;
                job.stage = stage.clone();
                job.updated_at = chrono::Utc::now();
                let _ = state.repo.update_job(&job).await;
            }
        }
        if let Some(take_id) = message.payload.get("take_id").and_then(|v| v.as_str()) {
            if let Ok(Some(mut take)) = state.repo.get_take(tenant_id, take_id).await {
                if take.job_id.as_deref() == Some(job_id) {
                    take.progress = Some(progress);
                    take.step = step;
                    take.total_steps = total_steps;
                    take.chunk = chunk;
                    take.total_chunks = total_chunks;
                    take.stage = stage;
                    take.updated_at = chrono::Utc::now();
                    let _ = state.repo.update_take(&take).await;
                }
            }
        }
        return;
    }

    if message.kind == "job_complete" || message.kind == "job_failed" {
        let is_complete = message.kind == "job_complete";
        let Some(job_id) = message.payload.get("job_id").and_then(|v| v.as_str()) else {
            return;
        };
        let Ok(Some(mut job)) = state.repo.get_job(tenant_id, job_id).await else {
            return;
        };
        if job.runner_id != runner_id {
            return;
        }
        job.status = if is_complete {
            crate::models::JobStatus::Completed
        } else {
            crate::models::JobStatus::Failed
        };
        job.progress = if is_complete { Some(100) } else { None };
        job.stage = if is_complete { Some("Complete".to_string()) } else { Some("Failed".to_string()) };
        job.updated_at = chrono::Utc::now();
        let _ = state.repo.update_job(&job).await;

        if let Some(take_id) = message.payload.get("take_id").and_then(|v| v.as_str()) {
            if let Ok(Some(mut take)) = state.repo.get_take(tenant_id, take_id).await {
                if take.job_id.as_deref() == Some(job_id) {
                    if is_complete {
                        take.status = crate::models::TakeStatus::Completed;
                        take.job_status = Some(crate::models::JobStatus::Completed);
                        take.progress = Some(100);
                        take.stage = Some("Complete".to_string());
                        if let Some(asset_id) =
                            message.payload.get("asset_id").and_then(|v| v.as_str())
                        {
                            take.image = Some(asset_id.to_string());
                        }
                    } else {
                        take.status = crate::models::TakeStatus::Failed;
                        take.job_status = Some(crate::models::JobStatus::Failed);
                        take.stage = Some("Failed".to_string());
                    }
                    take.updated_at = chrono::Utc::now();
                    let _ = state.repo.update_take(&take).await;
                }
            }
        }

        if let Some(episode_id) = message.payload.get("episode_id").and_then(|v| v.as_str()) {
            if let Ok(Some(mut episode)) = state.repo.get_episode(tenant_id, episode_id).await {
                if episode.render_job_id.as_deref() == Some(job_id) {
                    if is_complete {
                        episode.render_status = Some("completed".to_string());
                        if let Some(asset_id) =
                            message.payload.get("asset_id").and_then(|v| v.as_str())
                        {
                            episode.render_asset_id = Some(asset_id.to_string());
                        }
                    } else {
                        episode.render_status = Some("failed".to_string());
                    }
                    episode.updated_at = chrono::Utc::now();
                    let _ = state.repo.update_episode(&episode).await;
                }
            }
        }
    }
}

const MAX_RUNNER_METADATA_LABEL_BYTES: usize = 128;

fn validate_metadata_label(field: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > MAX_RUNNER_METADATA_LABEL_BYTES
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
    {
        return Err(ApiError::BadRequest(format!(
            "{field} must be 1-{MAX_RUNNER_METADATA_LABEL_BYTES} ASCII identifier characters"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunnerMessageCreate {
    pub client_message_id: String,
    pub kind: String,
    pub payload: serde_json::Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunnerMessageResponse {
    pub id: String,
    pub client_message_id: String,
    pub created: bool,
}
