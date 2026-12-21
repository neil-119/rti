use std::path::Path;
use std::sync::Arc;

use serde::Serialize;

use crate::auth::TokenProvider;
use crate::gateway::HttpControlPlane;
use crate::inference::vram_manager::vram_manager;
use crate::model::{RunnerMessageRequest, RunnerMessageResponse};
use crate::runner_setup::{
    download_model_core, install_model_family_core, login_via_browser_internal, logout_internal,
};
use crate::state::{snapshot_logs, AppState};
use crate::{config, control, enclave, hardware, integrations};

#[derive(Serialize)]
pub struct StatusView {
    configuration_required: bool,
    authenticated: bool,
    tenant_id: Option<String>,
    runner_id: Option<String>,
    runner_name: Option<String>,
    backend_url: Option<String>,
    transport_policy: &'static str,
    model_download: &'static str,
    detail: Option<String>,
}

#[tauri::command]
pub fn show_main_window(window: tauri::WebviewWindow) {
    let _ = window.show();
    let _ = window.set_focus();
}

#[tauri::command]
pub async fn get_logs() -> Result<Vec<String>, String> {
    snapshot_logs()
}

#[tauri::command]
pub async fn status(state: tauri::State<'_, AppState>) -> Result<StatusView, String> {
    let mut authenticated = false;
    if let Some(provider) = &state.token_provider {
        authenticated = provider.is_authenticated().await;
    }

    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();
    let runner_name = state.runner_name.lock().await.clone();

    Ok(StatusView {
        configuration_required: state.config.is_none(),
        authenticated,
        tenant_id,
        runner_id,
        runner_name,
        backend_url: state
            .config
            .as_ref()
            .map(|config| config.backend_url.to_string()),
        transport_policy: "webrtc-only data plane; Cloudflare STUN only",
        model_download: "safetensors-only HuggingFace Hub streaming",
        detail: state.config_error.clone(),
    })
}

#[tauri::command]
pub async fn set_runner_name(state: tauri::State<'_, AppState>, name: String) -> Result<(), String> {
    let trimmed = name.trim().to_string();
    if trimmed.is_empty() {
        return Err("Runner name cannot be empty".to_string());
    }
    let state_inner = state.inner().clone();
    let snapshot_res = state
        .lifecycle
        .snapshot_active(|_epoch| async move {
            let runner_id = state_inner.runner_id.lock().await.clone();
            let tenant_id = state_inner.tenant_id.lock().await.clone();
            let owner_uid = state_inner.owner_uid.lock().await.clone();
            let config = state_inner.config.clone();
            let provider = state_inner.token_provider.clone();
            Ok::<_, String>((runner_id, tenant_id, owner_uid, config, provider))
        })
        .await;

    let (run_epoch, (runner_id_opt, tenant_id_opt, owner_uid_opt, config_opt, provider_opt)) =
        match snapshot_res {
            Ok(data) => data,
            Err(e) => return Err(format!("Cannot update runner name during pending login: {}", e)),
        };

    if let (Some(runner_id), Some(tenant_id), Some(config), Some(provider)) =
        (runner_id_opt, tenant_id_opt, config_opt, provider_opt)
    {
        if provider.is_authenticated().await {
            if let Ok(token) = provider.fresh_token().await {
                let patch_url = format!(
                    "{}/runners/{}",
                    config.backend_url.as_str().trim_end_matches('/'),
                    runner_id
                );
                let resp = state
                    .http_client
                    .patch(&patch_url)
                    .header("Authorization", format!("Bearer {}", token))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({ "name": trimmed }))
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    return Err(format!("Failed to update runner name: {}", resp.status()));
                }

                let state_guard = state.inner().clone();
                let s_tenant = tenant_id.clone();
                let s_runner = runner_id.clone();
                let s_name = trimmed.clone();
                let s_owner = owner_uid_opt.clone();
                state
                    .lifecycle
                    .execute_guarded_update(run_epoch, |_ep| async move {
                        *state_guard.runner_name.lock().await = Some(s_name.clone());
                        let session_data = serde_json::json!({
                            "tenant_id": s_tenant,
                            "runner_id": s_runner,
                            "runner_name": s_name,
                            "owner_uid": s_owner,
                        })
                        .to_string();
                        let _ = state_guard.session_store.save_session(&session_data);
                        Ok::<(), String>(())
                    })
                    .await
                    .map_err(|_| "Session changed while updating runner name".to_string())?;
            }
        } else {
            let state_guard = state.inner().clone();
            let s_name = trimmed.clone();
            state
                .lifecycle
                .execute_guarded_update(run_epoch, |_ep| async move {
                    *state_guard.runner_name.lock().await = Some(s_name);
                    Ok::<(), String>(())
                })
                .await
                .map_err(|_| "Session changed while updating runner name".to_string())?;
        }
    } else {
        let state_guard = state.inner().clone();
        let s_name = trimmed.clone();
        state
            .lifecycle
            .execute_guarded_update(run_epoch, |_ep| async move {
                *state_guard.runner_name.lock().await = Some(s_name);
                Ok::<(), String>(())
            })
            .await
            .map_err(|_| "Session changed while updating runner name".to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub async fn get_working_dir(app: tauri::AppHandle) -> Result<String, String> {
    enclave::get_assets_dir(&app)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_working_dir(app: tauri::AppHandle, path: String) -> Result<String, String> {
    enclave::set_working_dir(&app, &path)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn reset_working_dir(app: tauri::AppHandle) -> Result<String, String> {
    enclave::reset_working_dir(&app)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_auto_unload_models(state: tauri::State<'_, AppState>) -> Result<bool, String> {
    Ok(state.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed))
}

#[tauri::command]
pub async fn set_auto_unload_models(state: tauri::State<'_, AppState>, enabled: bool) -> Result<(), String> {
    state
        .auto_unload_models
        .store(enabled, std::sync::atomic::Ordering::SeqCst);
    vram_manager().set_auto_unload(enabled);
    if enabled {
        let _unloaded = vram_manager().unload_all();
    }
    println!("[Model Lifecycle] Auto-unload models set to: {}", enabled);

    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();
    let runner_name = state.runner_name.lock().await.clone();
    let owner_uid = state.owner_uid.lock().await.clone();

    if let (Some(t), Some(r)) = (tenant_id.as_ref(), runner_id.as_ref()) {
        let session_data = serde_json::json!({
            "tenant_id": t,
            "runner_id": r,
            "runner_name": runner_name.clone().unwrap_or_default(),
            "owner_uid": owner_uid.clone().unwrap_or_default(),
            "auto_unload_models": enabled,
        })
        .to_string();
        let _ = state.session_store.save_session(&session_data);

        if let (Some(config), Some(provider)) = (&state.config, &state.token_provider) {
            if let Ok(token) = provider.fresh_token().await {
                let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r);
                let _ = state
                    .http_client
                    .patch(&patch_url)
                    .header("Authorization", format!("Bearer {}", token))
                    .header("x-rti-tenant-id", t)
                    .json(&serde_json::json!({ "auto_unload_models": enabled }))
                    .send()
                    .await;
            }
        }
    }

    Ok(())
}

#[tauri::command]
pub async fn import_asset(app: tauri::AppHandle, path: String) -> Result<enclave::AssetMetadata, String> {
    enclave::import_asset(&app, Path::new(&path)).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_asset_bytes(
    app: tauri::AppHandle,
    id: String,
    data: Vec<u8>,
) -> Result<enclave::AssetMetadata, String> {
    enclave::save_asset_bytes(&app, &id, &data).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_asset(app: tauri::AppHandle, id: String) -> Result<(), String> {
    enclave::delete_asset(&app, &id).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_assets(app: tauri::AppHandle) -> Result<Vec<enclave::AssetMetadata>, String> {
    tokio::task::spawn_blocking(move || enclave::list_assets(&app).map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn login_via_browser(state: tauri::State<'_, AppState>, app: tauri::AppHandle) -> Result<(), String> {
    login_via_browser_internal(state.inner(), Some(&app)).await
}

#[tauri::command]
pub async fn logout(state: tauri::State<'_, AppState>, app: tauri::AppHandle) -> Result<(), String> {
    logout_internal(state.inner(), Some(&app)).await
}

#[tauri::command]
pub async fn send_metadata(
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
    let tenant_id = state
        .tenant_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "tenant unselected".to_string())?;
    let runner_id = state
        .runner_id
        .lock()
        .await
        .clone()
        .ok_or_else(|| "runner unselected".to_string())?;

    let plane = HttpControlPlane::new(
        config,
        provider.clone() as Arc<dyn TokenProvider>,
        tenant_id,
        runner_id,
        state.auto_unload_models.clone(),
    );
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

#[tauri::command]
pub async fn get_system_info() -> Result<hardware::SystemSpecs, String> {
    tokio::task::spawn_blocking(|| {
        let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
        Ok(hardware::detect_hardware(&enclave_dir))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_model_catalog() -> Result<hardware::ModelCatalogResponse, String> {
    tokio::task::spawn_blocking(|| {
        let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
        let specs = hardware::detect_hardware(&enclave_dir);
        Ok(hardware::get_model_catalog(&specs, &enclave_dir))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn get_auto_recommendations(strategy: String) -> Result<hardware::AutoRecommendation, String> {
    tokio::task::spawn_blocking(move || {
        let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
        let specs = hardware::detect_hardware(&enclave_dir);
        Ok(hardware::get_auto_mode_recommendation(&specs, &strategy, &enclave_dir))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn download_model(model_id: String, quant_id: String) -> Result<String, String> {
    download_model_core(model_id, quant_id).await
}

#[tauri::command]
pub async fn get_auto_download_plan(family: String) -> Result<hardware::AutoDownloadPlan, String> {
    tokio::task::spawn_blocking(move || {
        let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
        let specs = hardware::detect_hardware(&enclave_dir);
        hardware::get_auto_download_plan(&family, &specs, &enclave_dir)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn install_model_family(family: String) -> Result<String, String> {
    install_model_family_core(family, None, true).await
}

fn resolved_mcp_url(state: &AppState) -> String {
    let base = state
        .config
        .as_ref()
        .map(|c| c.backend_url.as_str())
        .unwrap_or(config::DEFAULT_BACKEND_URL);
    format!("{}/mcp", base.trim_end_matches('/'))
}

#[tauri::command]
pub async fn get_ai_integrations(
    state: tauri::State<'_, AppState>,
) -> Result<integrations::AiIntegrationsResponse, String> {
    let mcp_url = resolved_mcp_url(&state);
    tokio::task::spawn_blocking(move || integrations::list_ai_integrations(&mcp_url))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn install_ai_integration(
    state: tauri::State<'_, AppState>,
    client_id: String,
) -> Result<integrations::AiIntegrationStatus, String> {
    let mcp_url = resolved_mcp_url(&state);
    tokio::task::spawn_blocking(move || integrations::install_ai_integration(&client_id, &mcp_url))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn uninstall_ai_integration(
    state: tauri::State<'_, AppState>,
    client_id: String,
) -> Result<integrations::AiIntegrationStatus, String> {
    let mcp_url = resolved_mcp_url(&state);
    tokio::task::spawn_blocking(move || integrations::uninstall_ai_integration(&client_id, &mcp_url))
        .await
        .map_err(|e| e.to_string())?
}
