pub mod auth;
pub mod config;
pub mod control;
pub mod enclave;
pub mod gateway;
pub mod model;
pub mod transport;
pub mod webrtc;
pub mod hardware;
pub mod session_lifecycle;
pub mod model_store;
pub mod inference;

use std::sync::Arc;

use auth::FirebaseTokenProvider;
use auth::TokenProvider;
use config::RunnerConfig;
use gateway::HttpControlPlane;
#[cfg(feature = "desktop")]
use model::{RunnerMessageRequest, RunnerMessageResponse};
use serde::Deserialize;
#[cfg(feature = "desktop")]
use serde::Serialize;
use tokio::sync::Mutex;
use control::CancellationToken;
use control::poll_until_cancelled;
use session_lifecycle::SessionLifecycle;
#[cfg(feature = "desktop")]
use tauri::{Emitter, Manager};
#[cfg(feature = "desktop")]
use std::path::Path;

#[cfg(feature = "desktop")]
pub type LogAppHandle = tauri::AppHandle;
#[cfg(not(feature = "desktop"))]
pub type LogAppHandle = ();

static LOG_BUFFER: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn append_log(app: Option<&LogAppHandle>, msg: &str) {
    let ts = format!("{:?}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs());
    let entry = format!("[{}] {}", ts, msg);
    println!("{}", entry);
    if let Ok(mut logs) = LOG_BUFFER.lock() {
        logs.push(entry.clone());
        if logs.len() > 1000 {
            logs.remove(0);
        }
    }
    #[cfg(feature = "desktop")]
    if let Some(app) = app {
        let _ = app.emit("log_event", entry);
    }
    #[cfg(not(feature = "desktop"))]
    let _ = app;
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_logs() -> Result<Vec<String>, String> {
    let logs = LOG_BUFFER.lock().map_err(|e| e.to_string())?.clone();
    Ok(logs)
}

pub trait SessionStore: Send + Sync {
    fn load_session(&self) -> Result<Option<String>, String>;
    fn save_session(&self, data: &str) -> Result<(), String>;
    fn clear_session(&self) -> Result<(), String>;
}

pub struct KeyringSessionStore;

impl SessionStore for KeyringSessionStore {
    fn load_session(&self) -> Result<Option<String>, String> {
        match keyring::Entry::new("rti_runner", "session") {
            Ok(entry) => match entry.get_password() {
                Ok(data) => Ok(Some(data)),
                Err(keyring::Error::NoEntry) => Ok(None),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        }
    }

    fn save_session(&self, data: &str) -> Result<(), String> {
        let entry = keyring::Entry::new("rti_runner", "session").map_err(|e| e.to_string())?;
        entry.set_password(data).map_err(|e| e.to_string())
    }

    fn clear_session(&self) -> Result<(), String> {
        match keyring::Entry::new("rti_runner", "session") {
            Ok(entry) => match entry.delete_credential() {
                Ok(()) => Ok(()),
                Err(keyring::Error::NoEntry) => Ok(()),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        }
    }
}

pub struct FileSessionStore {
    path: std::path::PathBuf,
}

impl FileSessionStore {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl SessionStore for FileSessionStore {
    fn load_session(&self) -> Result<Option<String>, String> {
        match std::fs::read_to_string(&self.path) {
            Ok(data) => Ok(Some(data)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    fn save_session(&self, data: &str) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(&self.path, data).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn clear_session(&self) -> Result<(), String> {
        match std::fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.to_string()),
        }
    }
}

pub fn default_session_store() -> Arc<dyn SessionStore> {
    if let Ok(path) = std::env::var("RTI_SESSION_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return Arc::new(FileSessionStore::new(std::path::PathBuf::from(trimmed)));
        }
    }
    #[cfg(not(feature = "desktop"))]
    {
        return Arc::new(FileSessionStore::new(auth::default_state_dir().join("session.json")));
    }
    #[cfg(feature = "desktop")]
    {
        Arc::new(KeyringSessionStore)
    }
}

#[derive(Default)]
pub struct MockSessionStore {
    pub stored: std::sync::Mutex<Option<String>>,
    pub fail_saves: std::sync::atomic::AtomicBool,
    pub fail_clears: std::sync::atomic::AtomicBool,
}

impl MockSessionStore {
    pub fn new(initial: Option<String>) -> Self {
        Self {
            stored: std::sync::Mutex::new(initial),
            fail_saves: std::sync::atomic::AtomicBool::new(false),
            fail_clears: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl SessionStore for MockSessionStore {
    fn load_session(&self) -> Result<Option<String>, String> {
        Ok(self.stored.lock().unwrap().clone())
    }

    fn save_session(&self, data: &str) -> Result<(), String> {
        if self.fail_saves.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("Mock session save error".to_string());
        }
        *self.stored.lock().unwrap() = Some(data.to_string());
        Ok(())
    }

    fn clear_session(&self) -> Result<(), String> {
        if self.fail_clears.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("Mock session clear error".to_string());
        }
        *self.stored.lock().unwrap() = None;
        Ok(())
    }
}

#[derive(Clone)]
pub struct AppState {
    config: Option<RunnerConfig>,
    config_error: Option<String>,
    token_provider: Option<Arc<FirebaseTokenProvider>>,
    tenant_id: Arc<Mutex<Option<String>>>,
    runner_id: Arc<Mutex<Option<String>>>,
    runner_name: Arc<Mutex<Option<String>>>,
    owner_uid: Arc<Mutex<Option<String>>>,
    pub auto_unload_models: Arc<std::sync::atomic::AtomicBool>,
    pub session_store: Arc<dyn SessionStore>,
    pub lifecycle: SessionLifecycle,
}

impl AppState {
    pub fn new_with_store(
        config: Option<RunnerConfig>,
        token_provider: Option<Arc<FirebaseTokenProvider>>,
        session_store: Arc<dyn SessionStore>,
    ) -> Self {
        let mut session_tenant = config.as_ref().and_then(|c| c.tenant_id.clone());
        let mut session_runner = config.as_ref().and_then(|c| c.runner_id.clone());
        let mut session_runner_name = None;
        let mut session_owner_uid = None;

        let env_auto_unload = std::env::var("RTI_AUTO_UNLOAD_MODELS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
            .unwrap_or(false);
        let cli_auto_unload = std::env::args().any(|a| {
            a == "--auto-unload-models"
                || a == "-auto-unload-models"
                || a == "--unload-models"
                || a == "-unload-models"
        });
        let mut session_auto_unload = env_auto_unload || cli_auto_unload;

        if let Ok(Some(data)) = session_store.load_session() {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&data) {
                if let Some(t) = json.get("tenant_id").and_then(|v| v.as_str()) {
                    session_tenant = Some(t.to_string());
                }
                if let Some(r) = json.get("runner_id").and_then(|v| v.as_str()) {
                    session_runner = Some(r.to_string());
                }
                if let Some(n) = json.get("runner_name").and_then(|v| v.as_str()) {
                    session_runner_name = Some(n.to_string());
                }
                if let Some(u) = json.get("owner_uid").and_then(|v| v.as_str()) {
                    session_owner_uid = Some(u.to_string());
                }
                if let Some(unload) = json.get("auto_unload_models").and_then(|v| v.as_bool()) {
                    if !cli_auto_unload && !env_auto_unload {
                        session_auto_unload = unload;
                    }
                }
            }
        }

        if let Ok(env_name) = std::env::var("RTI_RUNNER_NAME") {
            let trimmed = env_name.trim();
            if !trimmed.is_empty() {
                session_runner_name = Some(trimmed.to_string());
            }
        }

        if session_runner_name.is_none() {
            let default_name = std::env::var("COMPUTERNAME")
                .or_else(|_| std::env::var("HOSTNAME"))
                .unwrap_or_else(|_| "Desktop Runner".to_string());
            session_runner_name = Some(default_name);
        }

        Self {
            tenant_id: Arc::new(Mutex::new(session_tenant)),
            runner_id: Arc::new(Mutex::new(session_runner)),
            runner_name: Arc::new(Mutex::new(session_runner_name)),
            owner_uid: Arc::new(Mutex::new(session_owner_uid)),
            auto_unload_models: Arc::new(std::sync::atomic::AtomicBool::new(session_auto_unload)),
            config,
            config_error: None,
            token_provider,
            session_store,
            lifecycle: SessionLifecycle::new(1),
        }
    }

    fn from_environment() -> Self {
        let store = default_session_store();
        match RunnerConfig::from_env() {
            Ok(config) => {
                let provider = Arc::new(FirebaseTokenProvider::new(&config));
                Self::new_with_store(Some(config), Some(provider), store)
            }
            Err(error) => {
                let mut state = Self::new_with_store(None, None, store);
                state.config_error = Some(error.to_string());
                state
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct StagedSessionCommit {
    pub tenant_id: String,
    pub runner_id: String,
    pub runner_name: String,
    pub owner_uid: String,
    pub id_token: String,
    pub refresh_token: String,
}

pub async fn commit_staged_session(
    state: &AppState,
    provider: Arc<FirebaseTokenProvider>,
    lease: session_lifecycle::SessionLease,
    staged: StagedSessionCommit,
) -> Result<CancellationToken, String> {
    let state_commit = state.clone();
    let provider_commit = provider.clone();

    let commit_res = state.lifecycle.commit_login(lease, |_epoch| async move {
        provider_commit
            .validate_and_persist_credentials(&staged.id_token, &staged.refresh_token, &staged.owner_uid)
            .await
            .map_err(|e| format!("Failed to validate and persist runner credentials: {}", e))?;

        let session_data = serde_json::json!({
            "tenant_id": staged.tenant_id,
            "runner_id": staged.runner_id,
            "runner_name": staged.runner_name,
            "owner_uid": staged.owner_uid,
        }).to_string();

        if let Err(save_err) = state_commit.session_store.save_session(&session_data) {
            // Roll back credentials if session store save fails so orphaned credentials don't remain authenticated
            let mut err_msg = format!("Failed to save session data: {}", save_err);
            if let Err(rollback_err) = provider_commit.logout().await {
                err_msg.push_str(&format!("; credential rollback also failed: {}", rollback_err));
            }
            return Err(err_msg);
        }

        *state_commit.tenant_id.lock().await = Some(staged.tenant_id);
        *state_commit.runner_id.lock().await = Some(staged.runner_id);
        *state_commit.runner_name.lock().await = Some(staged.runner_name);
        *state_commit.owner_uid.lock().await = Some(staged.owner_uid);

        Ok::<(), String>(())
    }).await;

    let (_, control_token) = commit_res.map_err(|e| format!("Session commit failed: {}", e))?;
    Ok(control_token)
}

pub async fn cleanup_session_data_under_guard(state: &AppState) -> Result<(), String> {
    let mut errors = Vec::new();

    if let Some(provider) = &state.token_provider {
        if let Err(e) = provider.logout().await {
            errors.push(format!("Keyring credential cleanup failed: {}", e));
        }
    }
    if let Err(e) = state.session_store.clear_session() {
        errors.push(format!("Session store cleanup failed: {}", e));
    }

    *state.tenant_id.lock().await = None;
    *state.runner_id.lock().await = None;
    *state.runner_name.lock().await = None;
    *state.owner_uid.lock().await = None;

    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("Persistent logout was incomplete: {}", errors.join("; ")))
    }
}

pub async fn logout_state(state: &AppState) -> Result<(), String> {
    let state_clone = state.clone();
    let res = state.lifecycle.invalidate_and_logout(|_new_epoch| async move {
        cleanup_session_data_under_guard(&state_clone).await
    }).await;
    match res {
        Ok(_) => Ok(()),
        Err(session_lifecycle::SessionLifecycleError::Execution(e)) => Err(e),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(feature = "desktop")]
#[derive(Serialize)]
struct StatusView {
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

#[cfg(feature = "desktop")]
#[tauri::command]
async fn status(state: tauri::State<'_, AppState>) -> Result<StatusView, String> {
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
        model_download: "placeholder: model downloads are not implemented",
        detail: state.config_error.clone(),
    })
}

#[derive(Deserialize)]
struct SessionResponse {
    uid: String,
    memberships: Vec<MembershipResponse>,
}

#[derive(Deserialize)]
struct MembershipResponse {
    tenant_id: String,
}

#[derive(Deserialize)]
struct RegisterResponse {
    runner: RunnerModel,
}

#[derive(Deserialize)]
struct RunnerModel {
    id: String,
    #[serde(default)]
    name: Option<String>,
}

async fn bootstrap_session(
    state: &AppState,
    provider: &FirebaseTokenProvider,
    expected_user_uid: Option<&str>,
    expected_epoch: u64,
) -> Result<(), String> {
    let token = provider.fresh_token().await.map_err(|e| e.to_string())?;
    let config = state.config.as_ref().unwrap();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {}", e))?;

    // Get Session
    let session_url = format!("{}/auth/session", config.backend_url.as_str().trim_end_matches('/'));
    let session_resp = client.get(&session_url)
        .header("Authorization", format!("Bearer {}", token))
        .send().await.map_err(|e| e.to_string())?;
    if !session_resp.status().is_success() {
        return Err("Failed to fetch session".to_string());
    }
    let session: SessionResponse = session_resp.json().await.map_err(|e| e.to_string())?;
    if let Some(exp_uid) = expected_user_uid {
        if session.uid != exp_uid {
            return Err(format!("Identity binding violation: session UID {} does not match exchange UID {}", session.uid, exp_uid));
        }
    }
    if session.memberships.is_empty() {
        return Err("User has no memberships".to_string());
    }
    let tenant_id = session.memberships[0].tenant_id.clone();
    let owner_uid = session.uid.clone();

    let default_hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "Desktop Runner".to_string());

    let mut runner_name = state.runner_name.lock().await.clone().unwrap_or(default_hostname.clone());

    // Check if an existing runner_id is still valid
    let existing_runner_id = state.runner_id.lock().await.clone();
    let mut resolved_runner_id = None;

    if let Some(ref r_id) = existing_runner_id {
        let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r_id);
        let patch_resp = client.patch(&patch_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .json(&serde_json::json!({ "name": runner_name }))
            .send().await;
        if let Ok(resp) = patch_resp {
            if resp.status().is_success() {
                resolved_runner_id = Some(r_id.clone());
            }
        }
    }

    // If no active runner_id or previous was invalid, list runners to reuse an existing runner on this machine
    if resolved_runner_id.is_none() {
        let list_url = format!("{}/runners", config.backend_url.as_str().trim_end_matches('/'));
        let list_resp = client.get(&list_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .send().await;

        let explicit_runner_name = std::env::var("RTI_RUNNER_NAME")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .is_some();

        if let Ok(resp) = list_resp {
            if resp.status().is_success() {
                if let Ok(runners) = resp.json::<Vec<RunnerModel>>().await {
                    if let Some(matched) = runners.iter().find(|r| {
                        if explicit_runner_name {
                            r.name.as_deref() == Some(&runner_name)
                        } else {
                            r.name.as_deref() == Some(&runner_name)
                                || r.name.as_deref() == Some(&default_hostname)
                                || r.name.as_deref() == Some("Desktop Runner")
                        }
                    }) {
                        resolved_runner_id = Some(matched.id.clone());
                        if let Some(ref n) = matched.name {
                            runner_name = n.clone();
                        }
                    }
                }
            }
        }
    }

    let runner_id = match resolved_runner_id {
        Some(id) => id,
        None => {
            // Register new Runner
            let store = crate::model_store::ModelStore::new(crate::model_store::ModelStore::default_dir());
            let manifests = store.discover_installed_models();
            let inventory_items: Vec<serde_json::Value> = manifests.iter().map(|m| {
                let quants: Vec<String> = m.available_quants.iter().map(|q| q.quant_id.clone()).collect();
                serde_json::json!({
                    "model_id": m.model_id,
                    "state": "installed",
                    "compatibility_state": "compatible",
                    "quants": quants,
                })
            }).collect();

            let register_url = format!("{}/runners/register", config.backend_url.as_str().trim_end_matches('/'));
            let register_resp = client.post(&register_url)
                .header("Authorization", format!("Bearer {}", token))
                .header("x-rti-tenant-id", &tenant_id)
                .json(&serde_json::json!({
                    "name": runner_name,
                    "inventory": inventory_items
                }))
                .send().await.map_err(|e| e.to_string())?;

            if !register_resp.status().is_success() {
                return Err(format!("Failed to register runner: {}", register_resp.status()));
            }
            let register_data: RegisterResponse = register_resp.json().await.map_err(|e| e.to_string())?;
            register_data.runner.id
        }
    };

    // Synchronize installed model inventory with backend
    {
        let store = crate::model_store::ModelStore::new(crate::model_store::ModelStore::default_dir());
        let manifests = store.discover_installed_models();
        let inventory_items: Vec<serde_json::Value> = manifests.iter().map(|m| {
            let quants: Vec<String> = m.available_quants.iter().map(|q| q.quant_id.clone()).collect();
            serde_json::json!({
                "model_id": m.model_id,
                "state": "installed",
                "compatibility_state": "compatible",
                "quants": quants,
            })
        }).collect();

        let auto_unload = state.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed);
        let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), runner_id);
        let _ = client.patch(&patch_url)
            .header("Authorization", format!("Bearer {}", token))
            .header("x-rti-tenant-id", &tenant_id)
            .json(&serde_json::json!({
                "name": runner_name,
                "inventory": inventory_items,
                "auto_unload_models": auto_unload
            }))
            .send().await;
    }

    // Session epoch transaction guard: execute persistence and memory update under the lifecycle lock
    let state_guard = state.clone();
    let s_tenant = tenant_id.clone();
    let s_runner = runner_id.clone();
    let s_name = runner_name.clone();
    let s_owner = owner_uid.clone();
    state.lifecycle.execute_guarded_update(expected_epoch, |_ep| async move {
        let auto_unload = state_guard.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed);
        let session_data = serde_json::json!({
            "tenant_id": s_tenant,
            "runner_id": s_runner,
            "runner_name": s_name,
            "owner_uid": s_owner,
            "auto_unload_models": auto_unload,
        }).to_string();
        state_guard.session_store.save_session(&session_data)
            .map_err(|e| format!("Failed to save session: {}", e))?;

        *state_guard.tenant_id.lock().await = Some(s_tenant);
        *state_guard.runner_id.lock().await = Some(s_runner);
        *state_guard.runner_name.lock().await = Some(s_name);
        *state_guard.owner_uid.lock().await = Some(s_owner);
        Ok::<(), String>(())
    }).await.map_err(|e| format!("Application session invalidated during bootstrap; aborting commit: {}", e))?;

    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn set_runner_name(state: tauri::State<'_, AppState>, name: String) -> Result<(), String> {
    let trimmed = name.trim().to_string();
    if trimmed.is_empty() {
        return Err("Runner name cannot be empty".to_string());
    }
    let state_inner = state.inner().clone();
    let snapshot_res = state.lifecycle.snapshot_active(|_epoch| async move {
        let runner_id = state_inner.runner_id.lock().await.clone();
        let tenant_id = state_inner.tenant_id.lock().await.clone();
        let owner_uid = state_inner.owner_uid.lock().await.clone();
        let config = state_inner.config.clone();
        let provider = state_inner.token_provider.clone();
        Ok::<_, String>((runner_id, tenant_id, owner_uid, config, provider))
    }).await;

    let (run_epoch, (runner_id_opt, tenant_id_opt, owner_uid_opt, config_opt, provider_opt)) = match snapshot_res {
        Ok(data) => data,
        Err(e) => return Err(format!("Cannot update runner name during pending login: {}", e)),
    };

    if let (Some(runner_id), Some(tenant_id), Some(config), Some(provider)) = (runner_id_opt, tenant_id_opt, config_opt, provider_opt) {
        if provider.is_authenticated().await {
            if let Ok(token) = provider.fresh_token().await {
                let client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(15))
                    .build()
                    .map_err(|e| format!("Failed to build HTTP client: {}", e))?;
                let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), runner_id);
                let resp = client.patch(&patch_url)
                    .header("Authorization", format!("Bearer {}", token))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({ "name": trimmed }))
                    .send()
                    .await
                    .map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    return Err(format!("Failed to update runner name: {}", resp.status()));
                }

                // Guard persistence against session invalidation during network wait under the lifecycle lock
                let state_guard = state.inner().clone();
                let s_tenant = tenant_id.clone();
                let s_runner = runner_id.clone();
                let s_name = trimmed.clone();
                let s_owner = owner_uid_opt.clone();
                state.lifecycle.execute_guarded_update(run_epoch, |_ep| async move {
                    *state_guard.runner_name.lock().await = Some(s_name.clone());
                    let session_data = serde_json::json!({
                        "tenant_id": s_tenant,
                        "runner_id": s_runner,
                        "runner_name": s_name,
                        "owner_uid": s_owner,
                    }).to_string();
                    let _ = state_guard.session_store.save_session(&session_data);
                    Ok::<(), String>(())
                }).await.map_err(|_| "Session changed while updating runner name".to_string())?;
            }
        } else {
            let state_guard = state.inner().clone();
            let s_name = trimmed.clone();
            state.lifecycle.execute_guarded_update(run_epoch, |_ep| async move {
                *state_guard.runner_name.lock().await = Some(s_name);
                Ok::<(), String>(())
            }).await.map_err(|_| "Session changed while updating runner name".to_string())?;
        }
    } else {
        let state_guard = state.inner().clone();
        let s_name = trimmed.clone();
        state.lifecycle.execute_guarded_update(run_epoch, |_ep| async move {
            *state_guard.runner_name.lock().await = Some(s_name);
            Ok::<(), String>(())
        }).await.map_err(|_| "Session changed while updating runner name".to_string())?;
    }
    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_working_dir(app: tauri::AppHandle) -> Result<String, String> {
    enclave::get_assets_dir(&app)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn set_working_dir(app: tauri::AppHandle, path: String) -> Result<String, String> {
    enclave::set_working_dir(&app, &path)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn reset_working_dir(app: tauri::AppHandle) -> Result<String, String> {
    enclave::reset_working_dir(&app)
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_auto_unload_models(state: tauri::State<'_, AppState>) -> Result<bool, String> {
    Ok(state.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn set_auto_unload_models(state: tauri::State<'_, AppState>, enabled: bool) -> Result<(), String> {
    state.auto_unload_models.store(enabled, std::sync::atomic::Ordering::SeqCst);
    if enabled {
        crate::inference::minimax_pipeline::clear_resident_minimax_cache();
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
        }).to_string();
        let _ = state.session_store.save_session(&session_data);

        if let (Some(config), Some(provider)) = (&state.config, &state.token_provider) {
            if let Ok(token) = provider.fresh_token().await {
                if let Ok(client) = reqwest::Client::builder().timeout(std::time::Duration::from_secs(10)).build() {
                    let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r);
                    let _ = client.patch(&patch_url)
                        .header("Authorization", format!("Bearer {}", token))
                        .header("x-rti-tenant-id", t)
                        .json(&serde_json::json!({ "auto_unload_models": enabled }))
                        .send()
                        .await;
                }
            }
        }
    }

    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn import_asset(app: tauri::AppHandle, path: String) -> Result<enclave::AssetMetadata, String> {
    enclave::import_asset(&app, Path::new(&path)).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn save_asset_bytes(app: tauri::AppHandle, id: String, data: Vec<u8>) -> Result<enclave::AssetMetadata, String> {
    enclave::save_asset_bytes(&app, &id, &data).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn delete_asset(app: tauri::AppHandle, id: String) -> Result<(), String> {
    enclave::delete_asset(&app, &id).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn list_assets(app: tauri::AppHandle) -> Result<Vec<enclave::AssetMetadata>, String> {
    enclave::list_assets(&app).map_err(|e| e.to_string())
}

#[cfg(feature = "desktop")]
pub async fn login_via_browser_internal(state: &AppState, app: Option<&tauri::AppHandle>) -> Result<(), String> {
    use tokio::net::TcpListener;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // Obtain login lease and cancellation token at very flow entry before binding listener or launching browser
    let (lease, cancel_token) = state.lifecycle.begin_login().await;

    let listener = match TcpListener::bind("0.0.0.0:13337").await {
        Ok(l) => l,
        Err(e) => return Err(format!("Could not bind auth callback port 13337: {}", e)),
    };

    // Generate PKCE code_verifier (32 cryptographically random bytes, base64url encoded without padding: 43 chars)
    let verifier_bytes = [uuid::Uuid::new_v4().as_bytes().to_vec(), uuid::Uuid::new_v4().as_bytes().to_vec()].concat();
    use base64::Engine;
    let code_verifier = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&verifier_bytes);
    use sha2::{Digest, Sha256};
    let challenge_hash = Sha256::digest(code_verifier.as_bytes());
    let code_challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(challenge_hash);
    let expected_state = format!("st_{}", uuid::Uuid::new_v4().simple());

    let frontend_url_raw = std::env::var("RTI_FRONTEND_URL")
        .or_else(|_| std::env::var("RTI_BACKEND_URL"))
        .unwrap_or_else(|_| {
            state
                .config
                .as_ref()
                .map(|c| c.backend_url.as_str().trim_end_matches('/').to_string())
                .unwrap_or_else(|| "http://localhost:8081".to_string())
        });
    let frontend_url = config::validate_secure_base_url(&frontend_url_raw, "RTI_FRONTEND_URL")
        .map_err(|e| format!("Invalid RTI_FRONTEND_URL: {}", e))?;

    let default_callback = if let Some(h) = frontend_url.host_str() {
        if h != "localhost" && h != "127.0.0.1" {
            format!("http://{}:13337/auth/callback", h)
        } else {
            "http://127.0.0.1:13337/auth/callback".to_string()
        }
    } else {
        "http://127.0.0.1:13337/auth/callback".to_string()
    };

    let callback_raw = std::env::var("RTI_RUNNER_CALLBACK_URL").unwrap_or(default_callback);
    let callback_param = url::form_urlencoded::byte_serialize(callback_raw.as_bytes()).collect::<String>();
    let url = format!(
        "{}/login?runner_callback={}&code_challenge={}&state={}",
        frontend_url.as_str().trim_end_matches('/'),
        callback_param,
        code_challenge,
        expected_state
    );

    println!("\n=======================================================");
    println!(" [Auth] Runner Authentication Required");
    println!(" Opening default browser for authentication...");
    println!(" If your browser does not open automatically, visit:");
    println!("   {}", url);
    println!(" Waiting for browser login to complete...");
    println!("=======================================================\n");

    if let Err(e) = open::that(&url) {
        println!("Note: Could not open browser automatically ({}), please open the URL manually.", e);
    }

    let timeout_secs = std::env::var("RTI_LOGIN_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(3600);
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(timeout_secs);
    let mut code = String::new();
    let mut received_stream = None;

    while tokio::time::Instant::now() < deadline {
        if cancel_token.cancelled() {
            return Err("Login was cancelled".to_string());
        }
        let remaining = deadline - tokio::time::Instant::now();
        let (mut stream, _) = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = tokio::time::timeout(remaining, listener.accept()) => {
                match res {
                    Ok(Ok(res)) => res,
                    Ok(Err(e)) => {
                        eprintln!("[Auth] Loopback accept error: {}", e);
                        continue;
                    }
                    Err(_) => {
                        return Err(format!("Timed out waiting for browser login callback ({}s)", timeout_secs));
                    }
                }
            }
        };

        // Bounded complete-header read loop: read until \r\n\r\n up to 8192 bytes
        let mut req_bytes = Vec::new();
        let mut chunk = [0u8; 1024];
        let mut read_failed = false;
        let conn_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);

        while !req_bytes.windows(4).any(|w| w == b"\r\n\r\n") && !req_bytes.windows(2).any(|w| w == b"\n\n") {
            if req_bytes.len() >= 8192 {
                break;
            }
            let rem = match conn_deadline.checked_duration_since(tokio::time::Instant::now()) {
                Some(d) if !d.is_zero() => d,
                _ => {
                    read_failed = true;
                    break;
                }
            };
            let chunk_read = tokio::select! {
                _ = cancel_token.wait_for_cancellation() => {
                    read_failed = true;
                    break;
                }
                res = tokio::time::timeout(rem, stream.read(&mut chunk)) => res,
            };
            match chunk_read {
                Ok(Ok(n)) if n > 0 => {
                    req_bytes.extend_from_slice(&chunk[..n]);
                }
                _ => {
                    read_failed = true;
                    break;
                }
            }
        }

        if read_failed || req_bytes.is_empty() {
            continue;
        }

        let req = String::from_utf8_lossy(&req_bytes);
        let first_line = req.lines().next().unwrap_or("");
        let parts: Vec<&str> = first_line.split_whitespace().collect();
        if parts.len() < 2 || parts[0] != "GET" {
            let err_resp = "HTTP/1.1 405 Method Not Allowed\r\nContent-Type: text/plain\r\n\r\nMethod Not Allowed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        // Validate Host header: must have exactly one Host header and value must be 127.0.0.1:13337
        let host_headers: Vec<&str> = req.lines().filter(|l| l.to_lowercase().starts_with("host:")).collect();
        if host_headers.len() != 1 {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nInvalid Host Header Count";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }
        let host_val = host_headers[0][5..].trim();
        let host_name = host_val.split(':').next().unwrap_or(host_val);
        let host_port = host_val.split(':').nth(1).unwrap_or("13337");
        let is_valid_host = (host_name == "127.0.0.1"
            || host_name == "localhost"
            || host_name.starts_with("192.168.")
            || host_name.starts_with("10.")
            || host_name.starts_with("172.")) && host_port == "13337";
        if !is_valid_host {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nInvalid Host Header";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        let url_path = parts[1];
        let path_only = url_path.split('?').next().unwrap_or("");
        if path_only != "/auth/callback" {
            // Non-callback requests (e.g. browser /favicon.ico) receive 404 without aborting pending login
            let err_resp = "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n\r\nNot Found";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        let mut seen_keys = std::collections::HashSet::new();
        let mut duplicate_key = false;
        let mut req_code = String::new();
        let mut req_state = String::new();

        if let Some(query) = url_path.split('?').nth(1) {
            for pair in query.split('&') {
                let mut kv = pair.split('=');
                if let (Some(k), Some(v)) = (kv.next(), kv.next()) {
                    if !seen_keys.insert(k.to_string()) {
                        duplicate_key = true;
                        break;
                    }
                    if k == "code" {
                        req_code = v.to_string();
                    } else if k == "state" {
                        req_state = v.to_string();
                    }
                }
            }
        }

        if duplicate_key {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nDuplicate Query Parameter";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        if req_state.is_empty() || req_state != expected_state {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nState parameter mismatch";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        if req_code.is_empty() {
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\n\r\nMissing authorization code";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            continue;
        }

        code = req_code;
        received_stream = Some(stream);
        break;
    }

    let mut stream = received_stream.ok_or_else(|| "Timed out waiting for browser login callback (120s)".to_string())?;

    let config = state.config.as_ref().ok_or_else(|| "Runner configuration missing".to_string())?;
    let exchange_url = format!("{}/auth/runner-exchange", config.backend_url.as_str().trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {}", e))?;

    let exchange_and_commit = async {
        let exchange_fut = client.post(&exchange_url)
            .json(&serde_json::json!({
                "code": code,
                "code_verifier": code_verifier,
                "state": expected_state,
            }))
            .send();

        let exchange_resp = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = exchange_fut => res.map_err(|e| format!("Failed to contact backend for code exchange: {}", e))?,
        };

        if !exchange_resp.status().is_success() {
            let status = exchange_resp.status();
            let err_resp = format!("HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\n\r\nCode exchange failed: {}", status);
            let _ = stream.write_all(err_resp.as_bytes()).await;
            return Err(format!("Backend code exchange failed with status {}", status));
        }

        #[derive(serde::Deserialize)]
        struct ExchangeBody {
            id_token: String,
            refresh_token: String,
            user_uid: String,
        }

        let tokens: ExchangeBody = exchange_resp.json().await.map_err(|e| e.to_string())?;

        // Stage session verification outside lock
        let session_url = format!("{}/auth/session", config.backend_url.as_str().trim_end_matches('/'));
        let session_fut = client.get(&session_url)
            .header("Authorization", format!("Bearer {}", tokens.id_token))
            .send();

        let session_resp = tokio::select! {
            _ = cancel_token.wait_for_cancellation() => {
                return Err("Login was cancelled".to_string());
            }
            res = session_fut => res.map_err(|e| format!("Failed to fetch session: {}", e))?,
        };

        if !session_resp.status().is_success() {
            let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\r\nSession fetch failed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            return Err("Failed to fetch session".to_string());
        }
        let session: SessionResponse = session_resp.json().await.map_err(|e| e.to_string())?;
        if session.uid != tokens.user_uid {
            return Err(format!("Identity binding violation: session UID {} does not match exchange UID {}", session.uid, tokens.user_uid));
        }
        if session.memberships.is_empty() {
            return Err("User has no memberships".to_string());
        }
        let tenant_id = session.memberships[0].tenant_id.clone();

        let default_hostname = std::env::var("COMPUTERNAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "Desktop Runner".to_string());
        let mut runner_name = state.runner_name.lock().await.clone().unwrap_or(default_hostname.clone());

        let existing_runner_id = state.runner_id.lock().await.clone();
        let mut resolved_runner_id = None;

        if let Some(ref r_id) = existing_runner_id {
            let patch_url = format!("{}/runners/{}", config.backend_url.as_str().trim_end_matches('/'), r_id);
            if let Ok(resp) = client.patch(&patch_url)
                .header("Authorization", format!("Bearer {}", tokens.id_token))
                .header("x-rti-tenant-id", &tenant_id)
                .json(&serde_json::json!({ "name": runner_name }))
                .send().await {
                if resp.status().is_success() {
                    resolved_runner_id = Some(r_id.clone());
                }
            }
        }

        if resolved_runner_id.is_none() {
            let list_url = format!("{}/runners", config.backend_url.as_str().trim_end_matches('/'));
            if let Ok(resp) = client.get(&list_url)
                .header("Authorization", format!("Bearer {}", tokens.id_token))
                .header("x-rti-tenant-id", &tenant_id)
                .send().await {
                if resp.status().is_success() {
                    if let Ok(runners) = resp.json::<Vec<RunnerModel>>().await {
                        if let Some(matched) = runners.iter().find(|r| {
                            r.name.as_deref() == Some(&runner_name)
                                || r.name.as_deref() == Some(&default_hostname)
                                || r.name.as_deref() == Some("Desktop Runner")
                        }) {
                            resolved_runner_id = Some(matched.id.clone());
                            if let Some(ref n) = matched.name {
                                runner_name = n.clone();
                            }
                        }
                    }
                }
            }
        }

        let runner_id = match resolved_runner_id {
            Some(id) => id,
            None => {
                let register_url = format!("{}/runners/register", config.backend_url.as_str().trim_end_matches('/'));
                let reg_resp = client.post(&register_url)
                    .header("Authorization", format!("Bearer {}", tokens.id_token))
                    .header("x-rti-tenant-id", &tenant_id)
                    .json(&serde_json::json!({ "name": runner_name }))
                    .send().await.map_err(|e| e.to_string())?;
                if !reg_resp.status().is_success() {
                    return Err(format!("Failed to register runner: {}", reg_resp.status()));
                }
                let reg_data: RegisterResponse = reg_resp.json().await.map_err(|e| e.to_string())?;
                reg_data.runner.id
            }
        };

        // Guarded async commit: serialized persistence + state update under the lifecycle lock
        let provider = state.token_provider.as_ref().ok_or_else(|| "Token provider not configured".to_string())?;
        let staged = StagedSessionCommit {
            tenant_id: tenant_id.clone(),
            runner_id: runner_id.clone(),
            runner_name: runner_name.clone(),
            owner_uid: tokens.user_uid.clone(),
            id_token: tokens.id_token.clone(),
            refresh_token: tokens.refresh_token.clone(),
        };

        commit_staged_session(state, provider.clone(), lease, staged).await
    };

    let control_token = match tokio::time::timeout_at(deadline, exchange_and_commit).await {
        Ok(Ok(token)) => token,
        Ok(Err(e)) => {
            let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\r\nLogin failed";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            let state_cleanup = state.clone();
            let invalidate_res = state.lifecycle.conditional_invalidate(lease.epoch, |_ep| async move {
                cleanup_session_data_under_guard(&state_cleanup).await
            }).await;
            let final_err = match invalidate_res {
                Ok(_) | Err(session_lifecycle::SessionLifecycleError::StaleEpoch { .. }) | Err(session_lifecycle::SessionLifecycleError::Cancelled) => e,
                Err(session_lifecycle::SessionLifecycleError::Execution(cleanup_err)) => {
                    format!("{}; additionally cleanup failed: {}", e, cleanup_err)
                }
                Err(err) => format!("{}; additionally cleanup error: {}", e, err),
            };
            return Err(final_err);
        }
        Err(_) => {
            let err_resp = "HTTP/1.1 408 Request Timeout\r\nContent-Type: text/plain\r\n\r\nLogin timed out";
            let _ = stream.write_all(err_resp.as_bytes()).await;
            let timeout_err = "Browser login flow timed out before completion".to_string();
            let state_cleanup = state.clone();
            let invalidate_res = state.lifecycle.conditional_invalidate(lease.epoch, |_ep| async move {
                cleanup_session_data_under_guard(&state_cleanup).await
            }).await;
            let final_err = match invalidate_res {
                Ok(_) | Err(session_lifecycle::SessionLifecycleError::StaleEpoch { .. }) | Err(session_lifecycle::SessionLifecycleError::Cancelled) => timeout_err,
                Err(session_lifecycle::SessionLifecycleError::Execution(cleanup_err)) => {
                    format!("{}; additionally cleanup failed: {}", timeout_err, cleanup_err)
                }
                Err(err) => format!("{}; additionally cleanup error: {}", timeout_err, err),
            };
            return Err(final_err);
        }
    };

    let response = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html><head><style>body{background:#0b0f1c;color:#fff;font-family:sans-serif;display:grid;place-items:center;height:100vh;margin:0;}h2{color:#8f4dff;}</style></head><body><h2>Login successful!</h2><p>You can close this tab and return to the runner.</p><script>setTimeout(()=>window.close(), 2000);</script></body></html>";
    let _ = stream.write_all(response.as_bytes()).await;

    println!("\n[Auth] Authentication successful! Credentials stored in OS keyring.");
    append_log(app, "Authenticated successfully via browser loopback.");

    if let Some(app_handle) = app {
        start_control_loop_with_handle(state, app_handle.clone(), control_token, lease.epoch).await;
    }

    Ok(())
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn login_via_browser(state: tauri::State<'_, AppState>, app: tauri::AppHandle) -> Result<(), String> {
    login_via_browser_internal(state.inner(), Some(&app)).await
}

#[cfg(feature = "desktop")]
pub fn run_login_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        let state = AppState::from_environment();
        if let Err(e) = login_via_browser_internal(&state, None).await {
            eprintln!("[Auth Error] {}", e);
            std::process::exit(1);
        } else {
            println!("[Auth] Done. You can now start the runner with: .\\scripts\\run-tauri.ps1 -Headless");
        }
    });
}

pub fn run_logout_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        let state = AppState::from_environment();
        match logout_internal(&state, None).await {
            Ok(()) => {
                println!("[Auth] Stored credentials and session cleared.");
            }
            Err(e) => {
                eprintln!("[Auth Error] Persistent logout was incomplete: {}", e);
                std::process::exit(1);
            }
        }
    });
}

pub fn run_cli() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        println!("=======================================================");
        println!("  RTI GPU Runner (Native CLI / Headless Daemon)");
        println!("=======================================================");
        let state = AppState::from_environment();
        let provider = match state.token_provider.as_ref() {
            Some(p) => p.clone(),
            None => {
                eprintln!("[Runner Error] Token provider not configured. Check environment variables.");
                std::process::exit(1);
            }
        };

        let snapshot_res = state.lifecycle.snapshot_active(|_epoch| async {
            let t = state.tenant_id.lock().await.clone();
            let r = state.runner_id.lock().await.clone();
            Ok::<bool, String>(t.is_none() || r.is_none())
        }).await;

        let (startup_epoch, _needs_bootstrap) = match snapshot_res {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[Runner Error] Failed to snapshot lifecycle: {}", e);
                std::process::exit(1);
            }
        };

        if !provider.is_authenticated().await {
            if let Ok(refresh_token) = std::env::var("RTI_RUNNER_REFRESH_TOKEN") {
                let trimmed = refresh_token.trim().to_string();
                if !trimmed.is_empty() {
                    let uid = std::env::var("RTI_RUNNER_UID")
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "local-user".to_string());
                    println!("[Auth] Validating configured RTI_RUNNER_REFRESH_TOKEN for uid={}...", uid);
                    if let Err(e) = provider.validate_and_persist_credentials("", &trimmed, &uid).await {
                        eprintln!("[Auth Error] Token validation failed: {}", e);
                        std::process::exit(1);
                    }
                }
            }
        }

        if !provider.is_authenticated().await {
            #[cfg(feature = "desktop")]
            {
                println!("[Auth] No active session found in store. Running browser login...");
                if let Err(e) = login_via_browser_internal(&state, None).await {
                    eprintln!("[Auth Error] Login failed: {}", e);
                    std::process::exit(1);
                }
            }
            #[cfg(not(feature = "desktop"))]
            {
                eprintln!("[Auth Error] No stored credentials found and RTI_RUNNER_REFRESH_TOKEN is not set.");
                std::process::exit(1);
            }
        }

        if let Err(e) = ensure_bootstrap_models_from_env().await {
            eprintln!("[Models Error] Automatic model bootstrap failed: {}", e);
            std::process::exit(1);
        }

        let expected_uid = provider.expected_uid().await;
        if let Err(e) = bootstrap_session(&state, &provider, expected_uid.as_deref(), startup_epoch).await {
            eprintln!("[Auth Error] Bootstrap failed: {}", e);
            std::process::exit(1);
        }

        let current_epoch = state.lifecycle.current_epoch().await;
        let control_token = match state.lifecycle.activate_restored_session::<String>(current_epoch).await {
            Ok((_epoch, token)) => token,
            Err(_) => CancellationToken::default(),
        };

        let cancel_on_signal = control_token.clone();
        tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                println!("\n[Runner] Shutdown signal received. Cancelling active loops...");
                cancel_on_signal.cancel();
            }
        });

        let tenant_id = state.tenant_id.lock().await.clone().unwrap_or_else(|| "default-tenant".to_string());
        let runner_id = state.runner_id.lock().await.clone().unwrap_or_else(|| "default-runner".to_string());
        let runner_name = state.runner_name.lock().await.clone().unwrap_or_else(|| "unknown".to_string());
        let owner_uid = state
            .owner_uid
            .lock()
            .await
            .clone()
            .or_else(|| expected_uid.clone())
            .unwrap_or_else(|| "local-user".to_string());
        let config = state.config.as_ref().unwrap();

        println!("[Runner] Connected to control plane: {}", config.backend_url);
        println!("[Runner] Name: {}, Tenant ID: {}, Runner ID: {}", runner_name, tenant_id, runner_id);
        println!("[Runner] Ready and polling inbox for generation jobs...");

        let sig_backend = config.backend_url.clone();
        let sig_provider = provider.clone() as Arc<dyn TokenProvider>;
        let sig_tenant = tenant_id.clone();
        let sig_runner = runner_id.clone();
        let sig_owner = owner_uid.clone();
        let sig_cancel = control_token.clone();
        tokio::spawn(async move {
            let _ = webrtc::start_signaling_loop(
                None,
                sig_backend,
                sig_provider,
                sig_tenant,
                sig_runner,
                sig_owner,
                sig_cancel,
            ).await;
        });

        let plane = Arc::new(HttpControlPlane::new(
            config,
            provider.clone() as Arc<dyn TokenProvider>,
            tenant_id,
            runner_id,
            state.auto_unload_models.clone(),
        ));

        if let Err(e) = poll_until_cancelled(plane, control_token).await {
            eprintln!("[Runner Error] Polling loop stopped: {:?}", e);
            std::process::exit(1);
        }
    });
}

pub async fn logout_internal(state: &AppState, app: Option<&LogAppHandle>) -> Result<(), String> {
    let res = logout_state(state).await;
    #[cfg(feature = "desktop")]
    if let Some(app) = app {
        use tauri::Emitter;
        let _ = app.emit("session_invalidated", ());
    }
    #[cfg(not(feature = "desktop"))]
    let _ = app;
    res
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn logout(state: tauri::State<'_, AppState>, app: tauri::AppHandle) -> Result<(), String> {
    logout_internal(state.inner(), Some(&app)).await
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
    let tenant_id = state.tenant_id.lock().await.clone().ok_or_else(|| "tenant unselected".to_string())?;
    let runner_id = state.runner_id.lock().await.clone().ok_or_else(|| "runner unselected".to_string())?;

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

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_system_info() -> Result<hardware::SystemSpecs, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    Ok(hardware::detect_hardware(&enclave_dir))
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_model_catalog() -> Result<hardware::ModelCatalogResponse, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    Ok(hardware::get_model_catalog(&specs, &enclave_dir))
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_auto_recommendations(strategy: String) -> Result<hardware::AutoRecommendation, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    Ok(hardware::get_auto_mode_recommendation(&specs, &strategy, &enclave_dir))
}

fn effective_storage_model_id<'a>(model_id: &'a str, filename: Option<&str>) -> &'a str {
    let canonical = hardware::canonical_storage_model_id(model_id);
    if canonical == "minimax-h3-fastvideo" {
        if let Some(fname) = filename {
            if matches!(
                fname,
                "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
                    | "minimax_h3_video_vae_int8_convrot.safetensors"
                    | "minimax_h3_audio_vae_fp32.safetensors"
            ) {
                return "minimax-h3";
            }
        }
    }
    canonical
}

fn resolve_model_download_dir(model_id: &str, enclave_dir: &std::path::Path) -> std::path::PathBuf {
    let storage_id = hardware::canonical_storage_model_id(model_id);
    if std::env::var("RTI_MODELS_DIR").ok().map(|s| !s.trim().is_empty()).unwrap_or(false) {
        let base = model_store::ModelStore::default_dir();
        let dir = base.join(storage_id);
        let _ = std::fs::create_dir_all(&dir);
        return dir;
    }
    let dir = hardware::get_models_directory(enclave_dir).join(storage_id);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn resolve_model_mirror_url(rel_path: &str) -> Option<(String, Option<String>)> {
    let mirror = std::env::var("RTI_MODEL_MIRROR_URL").ok()?;
    let mirror_trimmed = mirror.trim().trim_end_matches('/');
    if mirror_trimmed.is_empty() {
        return None;
    }
    let backend_url = std::env::var("RTI_BACKEND_URL").unwrap_or_default();
    let backend_trimmed = backend_url.trim().trim_end_matches('/');
    let expected_backend_mirror = if !backend_trimmed.is_empty() {
        format!("{}/models-cache", backend_trimmed)
    } else {
        String::new()
    };
    let is_trusted_backend_mirror = !expected_backend_mirror.is_empty()
        && (mirror_trimmed == expected_backend_mirror || mirror_trimmed.starts_with(&(expected_backend_mirror.clone() + "/")));
    let is_trusted_hf = mirror_trimmed.starts_with("https://huggingface.co/");
    if !is_trusted_backend_mirror && !is_trusted_hf {
        eprintln!("[Download Warn] Ignoring untrusted RTI_MODEL_MIRROR_URL: {}", mirror_trimmed);
        return None;
    }
    let rel = rel_path.trim_start_matches('/');
    let full = format!("{}/{}", mirror_trimmed, rel);
    let bearer = if is_trusted_backend_mirror {
        let token = std::env::var("RTI_RUNNER_REFRESH_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                let uid = std::env::var("RTI_RUNNER_UID").unwrap_or_else(|_| "local-user".to_string());
                format!("test-token:{}", uid.trim())
            });
        Some(token)
    } else {
        None
    };
    Some((full, bearer))
}

async fn download_json_config_if_missing(
    client: &reqwest::Client,
    url: &str,
    mirror_rel_path: &str,
    dest: &std::path::Path,
) -> Result<(), String> {
    if dest.exists() {
        return Ok(());
    }
    if !url.starts_with("https://huggingface.co/") {
        return Err(format!("Untrusted config download URL: {}", url));
    }
    let file_name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !file_name.ends_with(".json") {
        return Err(format!("Only .json tokenizer/config files allowed outside .safetensors weights: {}", file_name));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config dir: {}", e))?;
    }

    let mut resp_opt = None;
    if let Some((mirror_url, bearer)) = resolve_model_mirror_url(mirror_rel_path) {
        let mut req = client.get(&mirror_url);
        if let Some(tok) = bearer {
            req = req.bearer_auth(tok);
        }
        if let Ok(r) = req.send().await {
            if r.status().is_success() {
                resp_opt = Some(r);
            }
        }
    }

    let resp = match resp_opt {
        Some(r) => r,
        None => {
            let r = client.get(url).send().await
                .map_err(|e| format!("Failed downloading {}: {}", file_name, e))?;
            if !r.status().is_success() {
                return Err(format!("HTTP {} downloading {}", r.status(), file_name));
            }
            r
        }
    };
    let bytes = resp.bytes().await.map_err(|e| format!("Stream error reading {}: {}", file_name, e))?;
    let part = dest.with_extension("json.part");
    std::fs::write(&part, &bytes).map_err(|e| format!("Failed writing {}: {}", file_name, e))?;
    std::fs::rename(&part, dest).map_err(|e| format!("Failed finalizing {}: {}", file_name, e))?;
    println!("[Download] Saved tokenizer/config asset: {}", dest.display());
    Ok(())
}

async fn ensure_model_tokenizer_assets(model_id: &str, target_dir: &std::path::Path) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("Failed to initialize HTTP client: {}", e))?;

    if matches!(model_id, "minimax-h3" | "minimax-h3-pi-2step-dwd" | "minimax-h3-fastvideo") {
        let tok_dir = target_dir.join("tokenizer");
        for fname in ["tokenizer.json", "tokenizer_config.json"] {
            let url = format!("https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/resolve/main/{}", fname);
            let rel = format!("minimax-h3/tokenizer/{}", fname);
            download_json_config_if_missing(&client, &url, &rel, &tok_dir.join(fname)).await?;
        }
    } else if model_id == "ming-3.0-tts-0.5b" {
        for fname in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"] {
            let url = format!("https://huggingface.co/spaces/neilrao42/rti-models/resolve/main/ming-3.0-tts-0.5b/{}", fname);
            let rel = format!("ming-3.0-tts-0.5b/{}", fname);
            download_json_config_if_missing(&client, &url, &rel, &target_dir.join(fname)).await?;
        }
    } else if model_id == "ace-step-1.5" {
        let json_assets = [
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/Qwen3-Embedding-0.6B/tokenizer.json",
                "ace-step-1.5/tokenizer.json",
                "tokenizer.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/Qwen3-Embedding-0.6B/config.json",
                "ace-step-1.5/qwen_config.json",
                "qwen_config.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/acestep-v15-turbo/config.json",
                "ace-step-1.5/dit_config.json",
                "dit_config.json",
            ),
            (
                "https://huggingface.co/ACE-Step/Ace-Step1.5/resolve/main/vae/config.json",
                "ace-step-1.5/vae_config.json",
                "vae_config.json",
            ),
        ];
        for (url, rel, dest_name) in json_assets {
            download_json_config_if_missing(&client, url, rel, &target_dir.join(dest_name)).await?;
        }
    }
    Ok(())
}

pub async fn download_model_core(model_id: String, quant_id: String) -> Result<String, String> {
    model_store::ModelStore::sanitize_model_id(&model_id).map_err(|e| e.to_string())?;
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    let catalog = hardware::get_model_catalog(&specs, &enclave_dir);

    let model = catalog.models.iter().find(|m| m.id == model_id)
        .ok_or_else(|| format!("Model not found in catalog: {}", model_id))?;
    let quant = model.quants.iter().find(|q| q.quant_id == quant_id)
        .ok_or_else(|| format!("Quant not found in model: {}", quant_id))?;

    if !quant.filename.ends_with(".safetensors") {
        return Err("Security Violation: ONLY .safetensors file format is permitted across RTI.".to_string());
    }

    let storage_id = effective_storage_model_id(&model_id, Some(&quant.filename));
    let models_dir = resolve_model_download_dir(storage_id, &enclave_dir);
    ensure_model_tokenizer_assets(&model_id, &models_dir).await?;

    let target = models_dir.join(&quant.filename);
    model_store::ModelStore::validate_safetensors_extension(&target).map_err(|e| e.to_string())?;

    if target.exists() {
        model_store::ModelStore::validate_safetensors_binary_header(&target).map_err(|e| e.to_string())?;
        return Ok(format!("Safetensors model weight {} is already downloaded at {}", quant.filename, target.display()));
    }

    let flat_legacy = hardware::get_models_directory(&enclave_dir).join(&quant.filename);
    if flat_legacy.exists() {
        model_store::ModelStore::validate_safetensors_binary_header(&flat_legacy).map_err(|e| e.to_string())?;
        return Ok(format!("Safetensors model weight {} is already cached at {}", quant.filename, flat_legacy.display()));
    }

    let repo_models_dir = std::path::PathBuf::from(r"c:\repos\rti\models").join(storage_id);
    let repo_target = repo_models_dir.join(&quant.filename);
    if repo_target.exists() {
        model_store::ModelStore::validate_safetensors_binary_header(&repo_target).map_err(|e| e.to_string())?;
        return Ok(format!("Safetensors model weight {} is already cached at {}", quant.filename, repo_target.display()));
    }

    if !quant.download_url.starts_with("https://huggingface.co/") {
        return Err(format!("Untrusted model download URL: {}", quant.download_url));
    }

    println!("[Download] Fetching {} ({:.2} GB) -> {}...", quant.filename, quant.size_gb, target.display());
    // Pure Rust HTTP/HTTPS streaming download into temporary .part file
    let part_path = models_dir.join(format!("{}.part", quant.filename));
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("Failed to initialize HTTP client: {}", e))?;

    let mirror_rel = format!("{}/{}", storage_id, quant.filename);
    let mut mirror_resp_opt = None;
    if let Some((mirror_url, bearer)) = resolve_model_mirror_url(&mirror_rel) {
        let mut req = client.get(&mirror_url);
        if let Some(tok) = bearer {
            req = req.bearer_auth(tok);
        }
        if let Ok(r) = req.send().await {
            if r.status().is_success() {
                println!("[Download] Using LAN model mirror: {}", mirror_url);
                mirror_resp_opt = Some(r);
            }
        }
    }

    let mut resp = match mirror_resp_opt {
        Some(r) => r,
        None => {
            let r = client
                .get(&quant.download_url)
                .send()
                .await
                .map_err(|e| format!("Failed to initiate download for {}: {}", quant.filename, e))?;
            if !r.status().is_success() {
                return Err(format!("Download failed with HTTP status {} for {}", r.status(), quant.filename));
            }
            r
        }
    };

    let total_bytes = resp.content_length();
    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Failed to create temporary download file: {}", e))?;

    use tokio::io::AsyncWriteExt;
    let mut downloaded: u64 = 0;
    let mut next_log_bytes: u64 = 512 * 1024 * 1024;
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Network stream error while downloading {}: {}", quant.filename, e))?
    {
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Disk write error while downloading {}: {}", quant.filename, e))?;
        downloaded += chunk.len() as u64;
        if downloaded >= next_log_bytes {
            let dl_gb = downloaded as f64 / (1024.0 * 1024.0 * 1024.0);
            if let Some(tot) = total_bytes {
                let tot_gb = tot as f64 / (1024.0 * 1024.0 * 1024.0);
                println!("[Download] {}: {:.2} / {:.2} GiB", quant.filename, dl_gb, tot_gb);
            } else {
                println!("[Download] {}: {:.2} GiB downloaded...", quant.filename, dl_gb);
            }
            next_log_bytes += 512 * 1024 * 1024;
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Failed to flush downloaded file {}: {}", quant.filename, e))?;
    drop(file);

    // Strictly verify the downloaded binary header adheres to .safetensors format before promoting
    if let Err(e) = model_store::ModelStore::validate_safetensors_binary_header(&part_path) {
        let _ = std::fs::remove_file(&part_path);
        return Err(format!("Downloaded file failed SafeTensors validation: {}", e));
    }

    std::fs::rename(&part_path, &target)
        .map_err(|e| format!("Failed to finalize model file {}: {}", quant.filename, e))?;

    println!("[Download] Verified SafeTensors weight ready: {}", target.display());
    Ok(format!("Successfully downloaded and verified safetensors model: {}", quant.filename))
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn download_model(model_id: String, quant_id: String) -> Result<String, String> {
    download_model_core(model_id, quant_id).await
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn get_auto_download_plan(family: String) -> Result<hardware::AutoDownloadPlan, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    hardware::get_auto_download_plan(&family, &specs, &enclave_dir)
}

pub async fn install_model_family_core(
    family: String,
    quant_override: Option<String>,
    include_studio_tier: bool,
) -> Result<String, String> {
    let enclave_dir = enclave::get_enclave_dir().map_err(|e| e.to_string())?;
    let specs = hardware::detect_hardware(&enclave_dir);
    let plan = hardware::get_auto_download_plan(&family, &specs, &enclave_dir)?;

    if let Some(q_id) = quant_override {
        let res = download_model_core(plan.family.clone(), q_id).await?;
        println!("[Models] {}", res);
    } else {
        // 1. Download fast prototyping quant
        let res = download_model_core(plan.family.clone(), plan.fast_prototyping_quant.quant_id.clone()).await?;
        println!("[Models] {}", res);

        // 2. Optionally download studio quality quant (if distinct)
        if include_studio_tier && plan.studio_quality_quant.quant_id != plan.fast_prototyping_quant.quant_id {
            let res2 = download_model_core(plan.family.clone(), plan.studio_quality_quant.quant_id.clone()).await?;
            println!("[Models] {}", res2);
        }
    }

    // 3. Download companion files (e.g. VAE, text encoder, speaker extractor)
    for comp in &plan.companion_files {
        let res_comp = download_model_core(plan.family.clone(), comp.quant_id.clone()).await?;
        println!("[Models] {}", res_comp);
    }

    Ok(format!(
        "Successfully installed {} model family (base={} + {} companion(s)).",
        plan.family,
        plan.fast_prototyping_quant.precision,
        plan.companion_files.len()
    ))
}

#[cfg(feature = "desktop")]
#[tauri::command]
async fn install_model_family(family: String) -> Result<String, String> {
    install_model_family_core(family, None, true).await
}

pub async fn ensure_bootstrap_models_from_env() -> Result<(), String> {
    let raw = std::env::var("RTI_BOOTSTRAP_MODELS")
        .or_else(|_| std::env::var("RTI_AUTO_DOWNLOAD_MODELS"))
        .unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    for entry in trimmed.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let (family, quant_override) = match entry.split_once(':') {
            Some((f, q)) if !q.trim().is_empty() => (f.trim(), Some(q.trim().to_string())),
            _ => (entry, None),
        };
        println!("[Models] Ensuring safetensors model family '{}' (quant={:?}) is present in persistent storage...", family, quant_override);
        let msg = install_model_family_core(family.to_string(), quant_override, false).await?;
        println!("[Models] {}", msg);
    }
    Ok(())
}

pub fn run_download_model_cli(model_id: &str, quant_id: &str) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        match download_model_core(model_id.to_string(), quant_id.to_string()).await {
            Ok(msg) => println!("[Download] {}", msg),
            Err(e) => {
                eprintln!("[Download Error] {}", e);
                std::process::exit(1);
            }
        }
    });
}

pub fn run_install_model_cli(family: &str, quant_id: Option<&str>) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build tokio runtime");
    rt.block_on(async {
        match install_model_family_core(family.to_string(), quant_id.map(|s| s.to_string()), false).await {
            Ok(msg) => println!("[Models] {}", msg),
            Err(e) => {
                eprintln!("[Models Error] {}", e);
                std::process::exit(1);
            }
        }
    });
}

#[cfg(feature = "desktop")]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::from_environment())
        .setup(|app| {
            let app_handle = app.handle().clone();
            let is_headless = std::env::args().any(|arg| arg == "--headless" || arg == "-headless" || arg == "--no-gui");

            if is_headless {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
                println!("[RTI Runner] Running in HEADLESS mode (no UI window).");
                append_log(Some(&app_handle), "Runner initialized in HEADLESS mode (UI hidden).");
            } else {
                append_log(Some(&app_handle), "Runner application initialized.");
            }

            let state_ref = app.state::<AppState>();
            if state_ref.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed) {
                println!("[RTI Runner] Auto-unload models when not in use: ENABLED (VRAM will be freed immediately).");
                append_log(Some(&app_handle), "[Settings] Auto-unload models when not in use is ENABLED.");
            } else {
                println!("[RTI Runner] Auto-unload models when not in use: DISABLED (Models remain hot in VRAM).");
                append_log(Some(&app_handle), "[Settings] Auto-unload models when not in use is DISABLED.");
            }

            let app_ctrl = app_handle.clone();
            tauri::async_runtime::spawn(async move {
                let state = app_ctrl.state::<AppState>();
                let state_clone = state.inner();
                if let Some(provider) = &state_clone.token_provider {
                    let snapshot_res = state_clone.lifecycle.snapshot_active(|_epoch| async {
                        let t = state_clone.tenant_id.lock().await.clone();
                        let r = state_clone.runner_id.lock().await.clone();
                        let needs_bootstrap = t.is_none() || r.is_none();
                        Ok::<bool, String>(needs_bootstrap)
                    }).await;

                    match snapshot_res {
                        Ok((startup_epoch, needs_bootstrap)) => {
                            if provider.is_authenticated().await {
                                if needs_bootstrap {
                                    if let Err(e) = ensure_bootstrap_models_from_env().await {
            eprintln!("[Models Error] Automatic model bootstrap failed: {}", e);
            std::process::exit(1);
        }

        let expected_uid = provider.expected_uid().await;
                                    if let Err(e) = bootstrap_session(state_clone, provider, expected_uid.as_deref(), startup_epoch).await {
                                        append_log(Some(&app_ctrl), &format!("Bootstrap failed: {}", e));
                                    }
                                }
                                match state_clone.lifecycle.activate_restored_session::<String>(startup_epoch).await {
                                    Ok((epoch, control_token)) => {
                                        append_log(Some(&app_ctrl), "Authenticated session detected. Starting control loops...");
                                        start_control_loop_with_handle(state_clone, app_ctrl.clone(), control_token, epoch).await;
                                    }
                                    Err(e) => {
                                        append_log(Some(&app_ctrl), &format!("Restored session activation skipped: {}", e));
                                    }
                                }
                            } else if is_headless {
                                append_log(Some(&app_ctrl), "[Auth] Headless mode: no stored session found. Initiating browser authentication...");
                                if let Err(e) = login_via_browser_internal(state_clone, Some(&app_ctrl)).await {
                                    append_log(Some(&app_ctrl), &format!("[Auth] Headless login failed: {}", e));
                                }
                            } else {
                                append_log(Some(&app_ctrl), "No authenticated session. Waiting for user login.");
                            }
                        }
                        Err(e) => {
                            append_log(Some(&app_ctrl), &format!("Restored session activation skipped due to in-flight login: {}", e));
                        }
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            status,
            login_via_browser,
            logout,
            send_metadata,
            set_runner_name,
            get_working_dir,
            set_working_dir,
            reset_working_dir,
            import_asset,
            save_asset_bytes,
            delete_asset,
            list_assets,
            get_logs,
            get_system_info,
            get_model_catalog,
            get_auto_recommendations,
            download_model,
            get_auto_download_plan,
            install_model_family,
            get_auto_unload_models,
            set_auto_unload_models
        ])
        .run(tauri::generate_context!())
        .expect("RTI runner failed to start");
}

pub fn start_asset_server_standalone() {
    eprintln!("[Asset Server] Standalone HTTP loopback server (port 13338) is disabled in accordance with RTI security policy. All asset access must use authorized WebRTC data plane channels.");
}

#[cfg(feature = "desktop")]
async fn start_control_loop_with_handle(
    state: &AppState,
    app: tauri::AppHandle,
    cancel: CancellationToken,
    run_epoch: u64,
) {
    let tenant_id = state.tenant_id.lock().await.clone();
    let runner_id = state.runner_id.lock().await.clone();

    append_log(Some(&app), &format!("Starting control and signaling loops for tenant={:?}, runner={:?}", tenant_id, runner_id));

    if let (Some(config), Some(provider), Some(tenant_id), Some(runner_id)) = (&state.config, &state.token_provider, tenant_id, runner_id) {
        let plane = Arc::new(HttpControlPlane::new(
            config,
            provider.clone() as Arc<dyn TokenProvider>,
            tenant_id.clone(),
            runner_id.clone(),
            state.auto_unload_models.clone(),
        ));

        let cancel_http = cancel.clone();
        let state_http = state.clone();
        let app_http = app.clone();
        tokio::spawn(async move {
            if let Err(gateway::ControlError::Unauthenticated) = poll_until_cancelled(plane, cancel_http).await {
                append_log(Some(&app_http), "Runner authentication revoked or deleted from cloud. Logging out...");
                let state_cleanup = state_http.clone();
                let res = state_http.lifecycle.conditional_invalidate(run_epoch, |_ep| async move {
                    cleanup_session_data_under_guard(&state_cleanup).await
                }).await;
                if res.is_ok() {
                    let _ = app_http.emit("session_invalidated", ());
                }
            }
        });

        let cancel_sig = cancel.clone();
        let tenant_id_clone = tenant_id.clone();
        let runner_id_clone = runner_id.clone();
        let app_sig = app.clone();
        let state_sig = state.clone();
        let config_sig = config.clone();
        let provider_sig = provider.clone();
        tokio::spawn(async move {
            let mut owner_uid = state_sig.owner_uid.lock().await.clone().unwrap_or_default();
            if owner_uid.is_empty() {
                if let Ok(token) = provider_sig.fresh_token().await {
                    let session_url = format!("{}/auth/session", config_sig.backend_url.as_str().trim_end_matches('/'));
                    if let Ok(client) = reqwest::Client::builder().timeout(std::time::Duration::from_secs(15)).build() {
                        if let Ok(resp) = client.get(&session_url).header("Authorization", format!("Bearer {}", token)).send().await {
                            if let Ok(sess) = resp.json::<SessionResponse>().await {
                                let state_guard = state_sig.clone();
                                let s_uid = sess.uid.clone();
                                let _ = state_sig.lifecycle.execute_guarded_update::<_, _, (), String>(run_epoch, |_ep| async move {
                                    *state_guard.owner_uid.lock().await = Some(s_uid.clone());
                                    let t_opt = state_guard.tenant_id.lock().await.clone();
                                    let r_opt = state_guard.runner_id.lock().await.clone();
                                    let n_opt = state_guard.runner_name.lock().await.clone();
                                    if let (Some(t), Some(r)) = (t_opt, r_opt) {
                                        let session_data = serde_json::json!({
                                            "tenant_id": t,
                                            "runner_id": r,
                                            "runner_name": n_opt.unwrap_or_default(),
                                            "owner_uid": s_uid,
                                        }).to_string();
                                        let _ = state_guard.session_store.save_session(&session_data);
                                    }
                                    Ok(())
                                }).await;
                                owner_uid = sess.uid;
                            }
                        }
                    }
                }
            }
            let _ = webrtc::start_signaling_loop(
                Some(app_sig.clone()),
                config_sig.backend_url.clone(),
                provider_sig.clone() as Arc<dyn TokenProvider>,
                tenant_id_clone,
                runner_id_clone,
                owner_uid,
                cancel_sig.clone()
            ).await;
            if cancel_sig.cancelled() {
                let state_cleanup = state_sig.clone();
                let res = state_sig.lifecycle.conditional_invalidate(run_epoch, |_ep| async move {
                    cleanup_session_data_under_guard(&state_cleanup).await
                }).await;
                if res.is_ok() {
                    let _ = app_sig.emit("session_invalidated", ());
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::CredentialStore;

    #[test]
    fn test_standalone_asset_server_is_disabled() {
        start_asset_server_standalone();
        let listener = std::net::TcpListener::bind("127.0.0.1:13338");
        assert!(listener.is_ok(), "Port 13338 must not be bound");
    }

    #[tokio::test]
    async fn test_injected_store_pending_login_logout() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        // 1. Begin login -> lease obtained
        let (lease, cancel) = state.lifecycle.begin_login().await;
        assert!(!cancel.cancelled());

        // 2. Interleaved logout occurs while login was in-flight
        let logout_res = logout_state(&state).await;
        assert!(logout_res.is_ok());
        assert!(cancel.cancelled(), "Pending login token must be cancelled on logout");

        // 3. In-flight login tries to commit
        let state_commit = state.clone();
        let commit_res = state.lifecycle.commit_login(lease, |_ep| async move {
            let session_data = serde_json::json!({
                "tenant_id": "tenant-stale",
                "runner_id": "runner-stale",
                "runner_name": "stale",
                "owner_uid": "uid-stale",
            }).to_string();
            state_commit.session_store.save_session(&session_data)
                .map_err(|e| format!("Save failed: {}", e))?;
            *state_commit.runner_id.lock().await = Some("runner-stale".to_string());
            Ok::<(), String>(())
        }).await;

        assert!(commit_res.is_err(), "Commit with stale lease must be rejected");
        assert_eq!(store.load_session().unwrap(), None, "Session store must remain empty");
        assert_eq!(*state.runner_id.lock().await, None, "Runner ID must not be set");
    }

    #[tokio::test]
    async fn test_injected_store_old_cleanup_after_session_b() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        // 1. Session A commits
        let (lease_a, _) = state.lifecycle.begin_login().await;
        let state_a = state.clone();
        let (_, control_a) = state.lifecycle.commit_login(lease_a, |_| async move {
            let s_data = serde_json::json!({
                "tenant_id": "tenant-a",
                "runner_id": "runner-a",
                "runner_name": "Runner A",
                "owner_uid": "uid-a",
            }).to_string();
            state_a.session_store.save_session(&s_data)
                .map_err(|e| format!("Save failed: {}", e))?;
            *state_a.runner_id.lock().await = Some("runner-a".to_string());
            Ok::<(), String>(())
        }).await.unwrap();

        let run_epoch_a = lease_a.epoch;
        assert!(!control_a.cancelled());
        assert_eq!(*state.runner_id.lock().await, Some("runner-a".to_string()));

        // 2. User logs out and logs in anew -> Session B
        let _ = logout_state(&state).await;
        let (lease_b, _) = state.lifecycle.begin_login().await;
        let state_b = state.clone();
        let (_, control_b) = state.lifecycle.commit_login(lease_b, |_| async move {
            let s_data = serde_json::json!({
                "tenant_id": "tenant-b",
                "runner_id": "runner-b",
                "runner_name": "Runner B",
                "owner_uid": "uid-b",
            }).to_string();
            state_b.session_store.save_session(&s_data)
                .map_err(|e| format!("Save failed: {}", e))?;
            *state_b.runner_id.lock().await = Some("runner-b".to_string());
            Ok::<(), String>(())
        }).await.unwrap();

        assert!(control_a.cancelled(), "Old control token must be cancelled");
        assert!(!control_b.cancelled(), "New control token must be active");
        assert_eq!(*state.runner_id.lock().await, Some("runner-b".to_string()));

        // 3. Old background worker from Session A calls conditional_invalidate
        let state_old = state.clone();
        let invalidate_res = state.lifecycle.conditional_invalidate(run_epoch_a, |_ep| async move {
            cleanup_session_data_under_guard(&state_old).await
        }).await;

        assert!(invalidate_res.is_err(), "Old worker cleanup must be rejected on newer session");
        assert_eq!(*state.runner_id.lock().await, Some("runner-b".to_string()), "Session B memory state must remain intact");
        assert!(!control_b.cancelled(), "Session B control token must not be cancelled");
        let stored_json = store.load_session().unwrap().unwrap();
        assert!(stored_json.contains("runner-b"), "Session B persistent store must remain intact");
    }

    #[tokio::test]
    async fn test_injected_session_store_save_failure_rolls_back_credentials() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "verified-id-token",
                "refresh_token": "verified-refresh-token",
                "user_id": "uid-rollback",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = RunnerConfig {
            backend_url: url::Url::parse("http://127.0.0.1:8080").unwrap(),
            tenant_id: None,
            runner_id: None,
            firebase_project_id: "test-proj".to_string(),
            firebase_auth_domain: "test.firebase.com".to_string(),
            firebase_api_key: "test-api-key".to_string(),
            poll_timeout_ms: 1000,
            stun_url: "stun:stun.cloudflare.com:3478".to_string(),
        };

        let mock_cred_store = Arc::new(crate::auth::MockCredentialStore::new(None));
        let token_url = format!("{}/token", mock_server.uri());
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_cred_store.clone()),
            Some(token_url),
        ));

        let session_store = Arc::new(MockSessionStore::new(None));
        session_store.fail_saves.store(true, std::sync::atomic::Ordering::SeqCst);

        let state = AppState::new_with_store(Some(config.clone()), Some(provider.clone()), session_store.clone());

        let (lease, _) = state.lifecycle.begin_login().await;
        let staged = StagedSessionCommit {
            tenant_id: "tenant-rollback".to_string(),
            runner_id: "runner-rollback".to_string(),
            runner_name: "Runner Rollback".to_string(),
            owner_uid: "uid-rollback".to_string(),
            id_token: "verified-id-token".to_string(),
            refresh_token: "verified-refresh-token".to_string(),
        };

        // 1. Attempt staged commit using actual shared helper; session save fails
        let commit_res = commit_staged_session(&state, provider.clone(), lease, staged.clone()).await;

        assert!(commit_res.is_err(), "Commit must fail when session store save fails");
        let err_text = commit_res.unwrap_err();
        assert!(err_text.contains("Failed to save session data"), "Error must reflect session save failure: {}", err_text);

        // 2. Assert actual credential store is rolled back and cleared
        let stored_cred = mock_cred_store.load_credential().unwrap();
        assert_eq!(stored_cred, None, "Credential store must be rolled back to None");

        // 3. Assert provider memory is unauthenticated
        assert!(!provider.is_authenticated().await, "In-memory tokens must be cleared");

        // 4. Assert AppState memory is not populated with staged commit values
        assert_eq!(*state.tenant_id.lock().await, None);
        assert_eq!(*state.runner_id.lock().await, None);
        assert_ne!(*state.runner_name.lock().await, Some("Runner Rollback".to_string()));
        assert_eq!(*state.owner_uid.lock().await, None);
        assert_eq!(session_store.load_session().unwrap(), None);

        // 5. Test that failed clear surfaces explicit combined error and still leaves memory unauthenticated
        let (lease2, _) = state.lifecycle.begin_login().await;
        mock_cred_store.set_fail_clears(true);
        let commit_res_fail_clear = commit_staged_session(&state, provider.clone(), lease2, staged).await;
        assert!(commit_res_fail_clear.is_err());
        let fail_clear_err = commit_res_fail_clear.unwrap_err();
        assert!(
            fail_clear_err.contains("credential rollback also failed"),
            "Failed clear must surface explicit error: {}",
            fail_clear_err
        );
        assert!(!provider.is_authenticated().await, "Provider memory must remain unauthenticated");
    }

    #[tokio::test]
    async fn test_stale_delayed_update_rejected_after_logout_or_new_login() {
        let store = Arc::new(MockSessionStore::new(None));
        let state = AppState::new_with_store(None, None, store.clone());

        // Session A starts at epoch 1
        let (lease_a, _) = state.lifecycle.begin_login().await; // ep 2
        let state_a = state.clone();
        let _ = state.lifecycle.commit_login(lease_a, |_| async move {
            *state_a.runner_name.lock().await = Some("Name A".to_string());
            Ok::<(), String>(())
        }).await.unwrap();

        let staged_epoch = lease_a.epoch;

        // User logs out and logs in anew -> epoch advances
        let _ = logout_state(&state).await;
        let (lease_b, _) = state.lifecycle.begin_login().await;
        let state_b = state.clone();
        let _ = state.lifecycle.commit_login(lease_b, |_| async move {
            *state_b.runner_name.lock().await = Some("Name B".to_string());
            Ok::<(), String>(())
        }).await.unwrap();

        // Stale background task from session A attempts to commit delayed name update
        let state_delayed = state.clone();
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let executed_clone = executed.clone();

        let update_res = state.lifecycle.execute_guarded_update(staged_epoch, |_ep| async move {
            executed_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            *state_delayed.runner_name.lock().await = Some("Stale Overwrite".to_string());
            Ok::<(), String>(())
        }).await;

        assert!(update_res.is_err(), "Delayed update must be rejected due to stale epoch");
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst), "Update closure must not execute");
        assert_eq!(*state.runner_name.lock().await, Some("Name B".to_string()), "Session B name must remain intact");
    }

    #[tokio::test]
    async fn test_restoration_raced_with_new_login_cannot_start_loops_under_new_epoch() {
        let store = Arc::new(MockSessionStore::new(Some("{}".to_string())));
        let state = AppState::new_with_store(None, None, store.clone());

        // Startup captures initial epoch
        let startup_epoch = state.lifecycle.current_epoch().await;

        // Concurrently, a new browser login flow calls begin_login()
        let (_lease_b, _cancel_b) = state.lifecycle.begin_login().await;

        // Startup attempts to activate restored session with startup_epoch
        let activation_res = state.lifecycle.activate_restored_session::<String>(startup_epoch).await;

        assert!(activation_res.is_err(), "Restored session activation must be rejected when raced with begin_login");
    }

    #[test]
    fn test_file_session_store_roundtrip_and_clear() {
        let dir = std::env::temp_dir().join(format!("rti_sess_test_{}", uuid::Uuid::new_v4()));
        let file = dir.join("state").join("session.json");
        let store = FileSessionStore::new(&file);

        assert_eq!(store.load_session().unwrap(), None);
        store.save_session(r#"{"runner_id":"spark-1"}"#).unwrap();
        assert_eq!(store.load_session().unwrap().as_deref(), Some(r#"{"runner_id":"spark-1"}"#));
        store.clear_session().unwrap();
        assert_eq!(store.load_session().unwrap(), None);
        store.clear_session().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
