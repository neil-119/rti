use axum::{extract::State, http::header, http::HeaderMap, Json};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, Result};
use crate::models::{Role, Tenant, TenantMembership};
use crate::state::AppState;

#[derive(Deserialize)]
pub struct CreateTenantRequest {
    pub name: String,
}

#[derive(Serialize)]
pub struct MembershipResponse {
    pub id: String,
    pub tenant_id: String,
    pub firebase_uid: String,
    pub role: crate::models::Role,
    pub tenant_name: Option<String>,
}

#[derive(Serialize)]
pub struct SessionResponse {
    pub uid: String,
    pub memberships: Vec<MembershipResponse>,
}

pub async fn get_session(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<SessionResponse>> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(|_| ApiError::Unauthorized("authentication failed".to_string()))?;

    let db_memberships = state.repo.list_user_memberships(&identity.uid).await?;
    let mut memberships = Vec::new();
    for m in db_memberships {
        let tenant = state.repo.get_tenant(&m.tenant_id).await?;
        memberships.push(MembershipResponse {
            id: m.id,
            tenant_id: m.tenant_id,
            firebase_uid: m.firebase_uid,
            role: m.role,
            tenant_name: tenant.map(|t| t.name),
        });
    }

    Ok(Json(SessionResponse {
        uid: identity.uid,
        memberships,
    }))
}

pub async fn create_tenant(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateTenantRequest>,
) -> Result<Json<Tenant>> {
    let name = req.name.trim();
    if name.is_empty() || name.chars().count() > 100 || name.chars().any(char::is_control) {
        return Err(ApiError::BadRequest(
            "tenant name must be 1-100 printable characters".to_string(),
        ));
    }
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(|_| ApiError::Unauthorized("authentication failed".to_string()))?;

    let tenant = Tenant::new(name.to_string());
    state.repo.create_tenant(&tenant).await?;

    let membership = TenantMembership::new(&tenant.id, &identity.uid, Role::Owner);
    if let Err(error) = state.repo.create_membership(&membership).await {
        if let Err(rollback_error) = state.repo.delete_entire_tenant(&tenant.id).await {
            tracing::error!(
                tenant_id = %tenant.id,
                error = %rollback_error,
                "failed to roll back tenant after owner membership creation failed"
            );
        }
        return Err(error.into());
    }

    Ok(Json(tenant))
}

pub async fn delete_tenant(
    State(state): State<AppState>,
    headers: HeaderMap,
    axum::extract::Path(tenant_id): axum::extract::Path<String>,
) -> Result<axum::http::StatusCode> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(|_| ApiError::Unauthorized("authentication failed".to_string()))?;

    let db_memberships = state.repo.list_user_memberships(&identity.uid).await?;
    let membership = db_memberships
        .into_iter()
        .find(|m| m.tenant_id == tenant_id)
        .ok_or_else(|| ApiError::Forbidden("not a member of this tenant".to_string()))?;

    if membership.role != Role::Owner {
        return Err(ApiError::Forbidden(
            "only owners can delete a tenant".to_string(),
        ));
    }

    state.repo.delete_entire_tenant(&tenant_id).await?;

    Ok(axum::http::StatusCode::NO_CONTENT)
}

#[derive(Debug, Deserialize)]
pub struct CreateRunnerCodeRequest {
    pub code_challenge: String,
    pub state: String,
    pub id_token: String,
    #[serde(default)]
    pub refresh_token: String,
}

#[derive(Debug, Serialize)]
pub struct CreateRunnerCodeResponse {
    pub code: String,
}

#[derive(Debug, Deserialize)]
pub struct ExchangeRunnerCodeRequest {
    pub code: String,
    pub code_verifier: String,
    pub state: String,
}

#[derive(Debug, Serialize)]
pub struct ExchangeRunnerCodeResponse {
    pub id_token: String,
    pub refresh_token: String,
    pub user_uid: String,
}

pub async fn create_runner_code(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<CreateRunnerCodeRequest>,
) -> Result<Json<CreateRunnerCodeResponse>> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let caller_identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(|_| ApiError::Unauthorized("authentication failed".to_string()))?;

    // Verify that the payload id_token is authentic and matches the caller's UID
    if payload.id_token.trim().is_empty() {
        return Err(ApiError::BadRequest("id_token cannot be empty".to_string()));
    }
    let token_identity = state
        .auth
        .verify(&format!("Bearer {}", payload.id_token.trim()))
        .await
        .map_err(|_| ApiError::Unauthorized("id_token verification failed".to_string()))?;

    if token_identity.uid != caller_identity.uid {
        return Err(ApiError::Forbidden(
            "id_token identity does not match authenticated user".to_string(),
        ));
    }

    // Validate PKCE code_challenge: 43-128 URL-safe characters
    if payload.code_challenge.len() < 43
        || payload.code_challenge.len() > 128
        || !payload.code_challenge.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ApiError::BadRequest(
            "invalid code_challenge: must be 43-128 URL-safe characters".to_string(),
        ));
    }

    // Validate state parameter: 16-128 URL-safe characters
    if payload.state.len() < 16
        || payload.state.len() > 128
        || !payload.state.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ApiError::BadRequest(
            "invalid state parameter: must be 16-128 alphanumeric/URL-safe chars".to_string(),
        ));
    }

    if payload.refresh_token.len() > 2048 {
        return Err(ApiError::BadRequest(
            "refresh_token exceeds max length of 2048".to_string(),
        ));
    }

    let mut lock = state.runner_codes.write().await;
    let now = tokio::time::Instant::now();
    lock.retain(|_, v| v.expires_at > now);

    // Hard global limit and per-user quota
    if lock.len() >= 1000 {
        return Err(ApiError::TooManyRequests(
            "global runner authorization code limit reached".to_string(),
        ));
    }
    let user_count = lock
        .values()
        .filter(|v| v.user_uid == caller_identity.uid)
        .count();
    if user_count >= 5 {
        return Err(ApiError::TooManyRequests(
            "user runner authorization code quota reached (max 5 active)".to_string(),
        ));
    }

    // Generate single-use, short-lived code (60-second TTL)
    let code = format!("rc_{}", uuid::Uuid::new_v4().simple());
    let expires_at = now + std::time::Duration::from_secs(60);

    lock.insert(
        code.clone(),
        crate::state::RunnerAuthCode {
            user_uid: caller_identity.uid,
            code_challenge: payload.code_challenge,
            state: payload.state,
            id_token: payload.id_token,
            refresh_token: payload.refresh_token,
            expires_at,
        },
    );

    Ok(Json(CreateRunnerCodeResponse { code }))
}

pub async fn exchange_runner_code(
    State(state): State<AppState>,
    Json(payload): Json<ExchangeRunnerCodeRequest>,
) -> Result<Json<ExchangeRunnerCodeResponse>> {
    // Validate code_verifier format
    if payload.code_verifier.len() < 43
        || payload.code_verifier.len() > 128
        || !payload.code_verifier.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ApiError::BadRequest(
            "invalid code_verifier: must be 43-128 URL-safe characters".to_string(),
        ));
    }

    let mut lock = state.runner_codes.write().await;
    let now = tokio::time::Instant::now();
    lock.retain(|_, v| v.expires_at > now);

    // Single-use retrieval: remove immediately on attempt
    let entry = lock
        .remove(&payload.code)
        .ok_or_else(|| ApiError::Unauthorized("invalid or expired authorization code".to_string()))?;

    if entry.expires_at <= now {
        return Err(ApiError::Unauthorized("authorization code has expired".to_string()));
    }

    if entry.state != payload.state {
        return Err(ApiError::Unauthorized("state parameter mismatch".to_string()));
    }

    // Verify PKCE S256 code challenge
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(payload.code_verifier.as_bytes());
    use base64::Engine;
    let computed_challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(hash);

    if computed_challenge != entry.code_challenge {
        return Err(ApiError::Unauthorized("PKCE code_verifier verification failed".to_string()));
    }

    Ok(Json(ExchangeRunnerCodeResponse {
        id_token: entry.id_token,
        refresh_token: entry.refresh_token,
        user_uid: entry.user_uid,
    }))
}
