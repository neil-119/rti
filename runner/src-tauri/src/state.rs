use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Mutex;

use crate::auth::FirebaseTokenProvider;
use crate::config::RunnerConfig;
use crate::control::CancellationToken;
use crate::inference::vram_manager::vram_manager;
use crate::session_lifecycle::{self, SessionLifecycle};

#[cfg(feature = "desktop")]
pub type LogAppHandle = tauri::AppHandle;
#[cfg(not(feature = "desktop"))]
pub type LogAppHandle = ();

static LOG_BUFFER: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn append_log(app: Option<&LogAppHandle>, msg: &str) {
    let ts = format!(
        "{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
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
        use tauri::Emitter;
        let _ = app.emit("log_event", entry);
    }
    #[cfg(not(feature = "desktop"))]
    let _ = app;
}

#[cfg(feature = "desktop")]
pub(crate) fn snapshot_logs() -> Result<Vec<String>, String> {
    Ok(LOG_BUFFER.lock().map_err(|e| e.to_string())?.clone())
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
        return Arc::new(FileSessionStore::new(crate::auth::default_state_dir().join("session.json")));
    }
    #[cfg(feature = "desktop")]
    {
        Arc::new(KeyringSessionStore)
    }
}

#[cfg(test)]
#[derive(Default)]
pub struct MockSessionStore {
    pub stored: std::sync::Mutex<Option<String>>,
    pub fail_saves: std::sync::atomic::AtomicBool,
    pub fail_clears: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
impl MockSessionStore {
    pub fn new(initial: Option<String>) -> Self {
        Self {
            stored: std::sync::Mutex::new(initial),
            fail_saves: std::sync::atomic::AtomicBool::new(false),
            fail_clears: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

#[cfg(test)]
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
    pub config: Option<RunnerConfig>,
    pub config_error: Option<String>,
    pub token_provider: Option<Arc<FirebaseTokenProvider>>,
    pub http_client: reqwest::Client,
    pub tenant_id: Arc<Mutex<Option<String>>>,
    pub runner_id: Arc<Mutex<Option<String>>>,
    pub runner_name: Arc<Mutex<Option<String>>>,
    pub owner_uid: Arc<Mutex<Option<String>>>,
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

        vram_manager().set_auto_unload(session_auto_unload);
        let http_client = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            tenant_id: Arc::new(Mutex::new(session_tenant)),
            runner_id: Arc::new(Mutex::new(session_runner)),
            runner_name: Arc::new(Mutex::new(session_runner_name)),
            owner_uid: Arc::new(Mutex::new(session_owner_uid)),
            auto_unload_models: Arc::new(std::sync::atomic::AtomicBool::new(session_auto_unload)),
            config,
            config_error: None,
            token_provider,
            http_client,
            session_store,
            lifecycle: SessionLifecycle::new(1),
        }
    }

    pub fn from_environment() -> Self {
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
    // Perform Firebase network validation BEFORE acquiring the SessionLifecycle mutex.
    state
        .lifecycle
        .validate_epoch::<String>(lease.epoch)
        .await
        .map_err(|e| format!("Session commit failed: {}", e))?;

    let auth_epoch = provider.current_generation().await;
    let validated = provider
        .validate_refresh_token_network(&staged.refresh_token, &staged.owner_uid)
        .await
        .map_err(|e| {
            format!(
                "Session commit failed: Failed to validate runner credentials: {}",
                e
            )
        })?;

    let state_commit = state.clone();
    let provider_commit = provider.clone();

    let commit_res = state
        .lifecycle
        .commit_login(lease, |_epoch| async move {
            provider_commit
                .commit_validated_credentials(auth_epoch, validated, &staged.owner_uid)
                .await
                .map_err(|e| format!("Failed to persist runner credentials: {}", e))?;

            let session_data = serde_json::json!({
                "tenant_id": staged.tenant_id,
                "runner_id": staged.runner_id,
                "runner_name": staged.runner_name,
                "owner_uid": staged.owner_uid,
            })
            .to_string();

            if let Err(save_err) = state_commit.session_store.save_session(&session_data) {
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
        })
        .await;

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
    let res = state
        .lifecycle
        .invalidate_and_logout(|_new_epoch| async move {
            cleanup_session_data_under_guard(&state_clone).await
        })
        .await;
    match res {
        Ok(_) => Ok(()),
        Err(session_lifecycle::SessionLifecycleError::Execution(e)) => Err(e),
        Err(e) => Err(e.to_string()),
    }
}
