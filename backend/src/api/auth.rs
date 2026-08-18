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
        .map_err(ApiError::Unauthorized)?;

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
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(ApiError::Unauthorized)?;

    let tenant = Tenant::new(req.name);
    state.repo.create_tenant(&tenant).await?;

    let membership = TenantMembership::new(&tenant.id, &identity.uid, Role::Owner);
    state.repo.create_membership(&membership).await?;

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
        .map_err(ApiError::Unauthorized)?;

    let db_memberships = state.repo.list_user_memberships(&identity.uid).await?;
    let membership = db_memberships
        .into_iter()
        .find(|m| m.tenant_id == tenant_id)
        .ok_or_else(|| ApiError::Forbidden("not a member of this tenant".to_string()))?;

    if membership.role != Role::Owner {
        return Err(ApiError::Forbidden("only owners can delete a tenant".to_string()));
    }

    // 1. Delete cloud/local assets for this tenant
    let _ = state.storage.delete_tenant_assets(&tenant_id).await;

    // 2. Delete all MongoDB documents for this tenant across all collections
    state.repo.delete_entire_tenant(&tenant_id).await?;

    Ok(axum::http::StatusCode::NO_CONTENT)
}
