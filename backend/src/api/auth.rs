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
