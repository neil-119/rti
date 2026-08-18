pub mod auth;
pub mod config;
pub mod control;
pub mod gateway;
pub mod model;
pub mod transport;
pub mod webrtc;

#[cfg(feature = "desktop")]
use std::sync::Arc;

#[cfg(feature = "desktop")]
use auth::{FirebaseTokenProvider, TokenProvider};
#[cfg(feature = "desktop")]
use config::RunnerConfig;
#[cfg(feature = "desktop")]
use gateway::HttpControlPlane;
#[cfg(feature = "desktop")]
use model::{RunnerMessageRequest, RunnerMessageResponse};
#[cfg(feature = "desktop")]
use serde::Serialize;

#[cfg(feature = "desktop")]
pub struct AppState {
    config: Option<RunnerConfig>,
    config_error: Option<String>,
    token_provider: Option<Arc<dyn TokenProvider>>,
}

#[cfg(feature = "desktop")]
impl AppState {
    fn from_environment() -> Self {
        match RunnerConfig::from_env() {
            Ok(config) => {
                let provider: Arc<dyn TokenProvider> =
                    Arc::new(FirebaseTokenProvider::new(&config));
                Self {
                    config: Some(config),
                    config_error: None,
                    token_provider: Some(provider),
                }
            }
            Err(error) => Self {
                config: None,
                config_error: Some(error.to_string()),
                token_provider: None,
            },
        }
    }
}

#[cfg(feature = "desktop")]
#[derive(Serialize)]
struct StatusView {
    configuration_required: bool,
    authenticated: bool,
    tenant_id: Option<String>,
    runner_id: Option<String>,
    backend_url: Option<String>,
    transport_policy: &'static str,
    model_download: &'static str,
    detail: Option<String>,
}

#[cfg(feature = "desktop")]
#[tauri::command]
fn status(state: tauri::State<'_, AppState>) -> StatusView {
    StatusView {
        configuration_required: state.config.is_none(),
        // The placeholder provider never mints a token. This must remain false
        // until an interactive Firebase implementation replaces it.
        authenticated: false,
        tenant_id: state.config.as_ref().map(|config| config.tenant_id.clone()),
        runner_id: state.config.as_ref().map(|config| config.runner_id.clone()),
        backend_url: state
            .config
            .as_ref()
            .map(|config| config.backend_url.to_string()),
        transport_policy: "webrtc-only data plane; Cloudflare STUN only",
        model_download: "placeholder: model downloads are not implemented",
        detail: state.config_error.clone(),
    }
}

/// Prepared for the runner UI/control-plane once Firebase login is available.
/// With placeholder credentials this fails closed before issuing an HTTP call.
#[cfg(feature = "desktop")]
#[tauri::command]
async fn send_metadata(
    state: tauri::State<'_, AppState>,
    client_message_id: String,
    kind: String,
    payload: serde_json::Value,
) -> Result<RunnerMessageResponse, String> {
    let config = state
        .config
        .as_ref()
        .ok_or_else(|| "runner configuration is incomplete".to_string())?;
    let provider = state
        .token_provider
        .as_ref()
        .ok_or_else(|| "runner authentication is unavailable".to_string())?;
    let plane = HttpControlPlane::new(config, Arc::clone(provider));
    control::post_metadata(
        &plane,
        RunnerMessageRequest {
            client_message_id,
            kind,
            payload,
        },
    )
    .await
    .map_err(|error| error.to_string())
}

#[cfg(feature = "desktop")]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::from_environment())
        .invoke_handler(tauri::generate_handler![status, send_metadata])
        .run(tauri::generate_context!())
        .expect("RTI runner failed to start");
}
