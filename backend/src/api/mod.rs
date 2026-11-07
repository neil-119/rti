pub mod auth;
pub mod crud;
pub mod runner;
pub mod signal;
#[cfg(test)]
mod tests;

use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::auth::TokenClaims;
use crate::error::{ApiError, Result};
use crate::state::AppState;

/// Resolves the authenticated tenant from the `Authorization` header via the
/// configured verifier (Firebase in production, test auth when enabled).
pub async fn resolve_claims(state: &AppState, headers: &HeaderMap) -> Result<TokenClaims> {
    let auth_header = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing Authorization header".to_string()))?;

    let identity = state
        .auth
        .verify(auth_header)
        .await
        .map_err(|_| ApiError::Unauthorized("authentication failed".to_string()))?;

    let tenant_id = headers
        .get("X-RTI-Tenant-Id")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| ApiError::Unauthorized("missing X-RTI-Tenant-Id header".to_string()))?;

    let membership = state
        .repo
        .check_membership(tenant_id, &identity.uid)
        .await?;
    if membership.is_none() {
        return Err(ApiError::Forbidden("not a member of tenant".to_string()));
    }

    Ok(TokenClaims {
        uid: identity.uid,
        tenant_id: tenant_id.to_string(),
        email: identity.email,
        project_id: identity.project_id,
    })
}

pub fn router(state: AppState) -> Router {
    let config = state.config.clone();
    let cors = if config.cors_allow_origins.is_empty() {
        None
    } else if config.cors_allow_origins.iter().any(|o| o == "*") {
        Some(
            CorsLayer::new()
                .allow_origin(tower_http::cors::Any)
                .allow_methods([
                    Method::GET,
                    Method::POST,
                    Method::PATCH,
                    Method::DELETE,
                    Method::OPTIONS,
                ])
                .allow_headers([
                    header::AUTHORIZATION,
                    header::CONTENT_TYPE,
                    header::HeaderName::from_static("x-rti-tenant-id"),
                ]),
        )
    } else {
        let origins: Vec<HeaderValue> = config
            .cors_allow_origins
            .iter()
            .filter_map(|o| HeaderValue::from_str(o).ok())
            .collect();
        Some(
            CorsLayer::new()
                .allow_origin(origins)
                .allow_methods([
                    Method::GET,
                    Method::POST,
                    Method::PATCH,
                    Method::DELETE,
                    Method::OPTIONS,
                ])
                .allow_headers([
                    header::AUTHORIZATION,
                    header::CONTENT_TYPE,
                    header::HeaderName::from_static("x-rti-tenant-id"),
                ]),
        )
    };

    let mut router = Router::new()
        .route("/healthz", get(healthz))
        .route("/auth/session", get(auth::get_session))
        .route("/auth/tenants", post(auth::create_tenant))
        .route(
            "/auth/tenants/:id",
            axum::routing::delete(auth::delete_tenant),
        )
        .route("/auth/runner-code", post(auth::create_runner_code))
        .route("/auth/runner-exchange", post(auth::exchange_runner_code))
        .route("/teams", get(crud::list_team).post(crud::create_team))
        .route(
            "/teams/:id",
            get(crud::get_team)
                .patch(crud::update_team)
                .delete(crud::delete_team),
        )
        .route(
            "/projects",
            get(crud::list_project).post(crud::create_project),
        )
        .route(
            "/projects/:id",
            get(crud::get_project)
                .patch(crud::update_project)
                .delete(crud::delete_project),
        )
        .route("/seasons", get(crud::list_season).post(crud::create_season))
        .route(
            "/seasons/:id",
            get(crud::get_season)
                .patch(crud::update_season)
                .delete(crud::delete_season),
        )
        .route(
            "/episodes",
            get(crud::list_episode).post(crud::create_episode),
        )
        .route(
            "/episodes/:id",
            get(crud::get_episode)
                .patch(crud::update_episode)
                .delete(crud::delete_episode),
        )
        .route("/episodes/:id/render", post(crud::render_episode))
        .route("/scenes", get(crud::list_scene).post(crud::create_scene))
        .route(
            "/scenes/:id",
            get(crud::get_scene)
                .patch(crud::update_scene)
                .delete(crud::delete_scene),
        )
        .route(
            "/characters",
            get(crud::list_character).post(crud::create_character),
        )
        .route(
            "/characters/:id",
            get(crud::get_character)
                .patch(crud::update_character)
                .delete(crud::delete_character),
        )
        .route("/characters/:id/assets", post(crud::add_character_asset))
        .route(
            "/characters/:id/assets/:asset_id",
            axum::routing::patch(crud::update_character_asset)
                .delete(crud::delete_character_asset),
        )
        .route("/takes", get(crud::list_take).post(crud::create_take))
        .route(
            "/takes/:id",
            get(crud::get_take)
                .patch(crud::update_take)
                .delete(crud::delete_take),
        )
        .route("/takes/:id/prioritize", post(crud::prioritize_take))
        .route("/jobs/:id/prioritize", post(crud::prioritize_job))
        .route("/runners/register", post(runner::register))
        .route("/runners", get(runner::list))
        .route(
            "/runners/:id",
            axum::routing::patch(runner::update).delete(runner::delete_runner),
        )
        .route("/runners/:id/stats", get(runner::stats))
        .route("/runners/:id/queue", get(runner::queue))
        .route("/runners/:id/heartbeat", post(runner::heartbeat))
        .route("/runners/:id/inbox", get(runner::inbox))
        .route("/runners/:id/ack", post(runner::ack))
        .route("/runners/:id/receipts", get(runner::receipts))
        .route("/runners/:id/messages", post(runner::create_message))
        .route("/signal/messages", get(signal::list).post(signal::create))
        .route("/signal/ticket", post(signal::create_ticket))
        .route("/api/v1/signal/ticket", post(signal::create_ticket))
        .route("/signal/ws", get(signal::ws_handler))
        .route("/api/v1/signal/ws", get(signal::ws_handler))
        .layer(TraceLayer::new_for_http())
        .layer(DefaultBodyLimit::max(config.max_body_bytes));
    if let Some(cors) = cors {
        router = router.layer(cors);
    }
    router.with_state(state)
}

async fn healthz() -> &'static str {
    "ok"
}
