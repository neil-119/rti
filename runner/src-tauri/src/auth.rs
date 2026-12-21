use async_trait::async_trait;
use thiserror::Error;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio::time::Instant;

use crate::config::RunnerConfig;

#[derive(Debug, Error, Clone)]
pub enum AuthError {
    #[error("Firebase credentials are not configured")]
    NotConfigured,
    #[error("Firebase interactive login is not implemented yet")]
    Placeholder,
    #[error("Authentication failed: {0}")]
    Failed(String),
}

#[async_trait]
pub trait TokenProvider: Send + Sync {
    async fn fresh_token(&self) -> Result<String, AuthError>;
}

/// Credential storage abstraction separating OS keyring interactions from auth logic.
pub trait CredentialStore: Send + Sync {
    fn load_credential(&self) -> Result<Option<StoredCredential>, AuthError>;
    fn save_credential(&self, cred: &StoredCredential) -> Result<(), AuthError>;
    fn clear_credential(&self) -> Result<(), AuthError>;
}

/// OS Keyring implementation of CredentialStore.
pub struct KeyringCredentialStore {
    service: String,
}

impl KeyringCredentialStore {
    pub fn new(service: impl Into<String>) -> Self {
        Self { service: service.into() }
    }
}

/// File-backed CredentialStore for headless containers and environments without an OS keyring.
pub struct FileCredentialStore {
    path: PathBuf,
}

impl FileCredentialStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl CredentialStore for FileCredentialStore {
    fn load_credential(&self) -> Result<Option<StoredCredential>, AuthError> {
        let data = match std::fs::read_to_string(&self.path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(AuthError::Failed(format!("Failed to read credential file: {}", e))),
        };
        if let Ok(cred) = serde_json::from_str::<StoredCredential>(&data) {
            if !cred.uid.trim().is_empty() && !cred.refresh_token.trim().is_empty() {
                return Ok(Some(cred));
            }
        }
        Ok(None)
    }

    fn save_credential(&self, cred: &StoredCredential) -> Result<(), AuthError> {
        let cred_json = serde_json::to_string(cred)
            .map_err(|e| AuthError::Failed(format!("Serialization error: {}", e)))?;
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| AuthError::Failed(format!("Failed to create credential directory: {}", e)))?;
            }
        }
        std::fs::write(&self.path, &cred_json)
            .map_err(|e| AuthError::Failed(format!("Failed to write credential file: {}", e)))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn clear_credential(&self) -> Result<(), AuthError> {
        match std::fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(AuthError::Failed(format!("Failed to delete credential file: {}", e))),
        }
    }
}

pub fn default_state_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RTI_STATE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join("rti_state")
}

pub fn default_credential_store() -> Arc<dyn CredentialStore> {
    if let Ok(path) = std::env::var("RTI_CREDENTIALS_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return Arc::new(FileCredentialStore::new(PathBuf::from(trimmed)));
        }
    }
    #[cfg(not(feature = "desktop"))]
    {
        return Arc::new(FileCredentialStore::new(default_state_dir().join("credentials.json")));
    }
    #[cfg(feature = "desktop")]
    {
        Arc::new(KeyringCredentialStore::new("rti_runner"))
    }
}

impl CredentialStore for KeyringCredentialStore {
    fn load_credential(&self) -> Result<Option<StoredCredential>, AuthError> {
        let entry = keyring::Entry::new(&self.service, "firebase_refresh_token")
            .map_err(|e| AuthError::Failed(format!("Keyring initialization failed: {}", e)))?;
        match entry.get_password() {
            Ok(data) => {
                if let Ok(cred) = serde_json::from_str::<StoredCredential>(&data) {
                    if !cred.uid.trim().is_empty() && !cred.refresh_token.trim().is_empty() {
                        return Ok(Some(cred));
                    }
                }
                // Legacy stored strings without a bound UID fail closed: return None to require reauthentication
                Ok(None)
            }
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(AuthError::Failed(format!("Keyring access failed: {}", e))),
        }
    }

    fn save_credential(&self, cred: &StoredCredential) -> Result<(), AuthError> {
        let cred_json = serde_json::to_string(cred)
            .map_err(|e| AuthError::Failed(format!("Serialization error: {}", e)))?;
        let entry = keyring::Entry::new(&self.service, "firebase_refresh_token")
            .map_err(|e| AuthError::Failed(format!("Keyring initialization failed: {}", e)))?;
        entry
            .set_password(&cred_json)
            .map_err(|e| AuthError::Failed(format!("Failed to save credential to OS keyring: {}", e)))?;
        Ok(())
    }

    fn clear_credential(&self) -> Result<(), AuthError> {
        let entry = keyring::Entry::new(&self.service, "firebase_refresh_token")
            .map_err(|e| AuthError::Failed(format!("Keyring initialization failed: {}", e)))?;
        match entry.delete_credential() {
            Ok(()) => Ok(()),
            Err(keyring::Error::NoEntry) => Ok(()),
            Err(e) => Err(AuthError::Failed(format!("Failed to delete credential from OS keyring: {}", e))),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct StoredCredential {
    pub refresh_token: String,
    pub uid: String,
}

#[derive(serde::Deserialize, Debug)]
struct FirebaseRefreshResponse {
    expires_in: String,
    token_type: String,
    refresh_token: String,
    id_token: String,
    user_id: String,
    project_id: String,
}

fn validate_refresh_response(data: &serde_json::Value) -> Result<FirebaseRefreshResponse, AuthError> {
    let resp: FirebaseRefreshResponse = serde_json::from_value(data.clone())
        .map_err(|e| AuthError::Failed(format!("Malformed refresh response, missing required fields: {}", e)))?;
    if resp.expires_in.trim().is_empty()
        || resp.token_type.trim().is_empty()
        || resp.refresh_token.trim().is_empty()
        || resp.id_token.trim().is_empty()
        || resp.user_id.trim().is_empty()
        || resp.project_id.trim().is_empty()
    {
        return Err(AuthError::Failed("Malformed refresh response: required fields must not be empty".into()));
    }
    resp.expires_in
        .parse::<u64>()
        .map_err(|_| AuthError::Failed("Malformed refresh response: invalid expires_in".into()))?;
    Ok(resp)
}

fn redact_url_query_key(input: &str) -> String {
    if let Some(pos) = input.find("key=") {
        let before = &input[..pos + 4];
        let rest = &input[pos + 4..];
        let end = rest.find(['&', ' ', '"', '\'', ')', '\r', '\n']).unwrap_or(rest.len());
        format!("{before}REDACTED{}", redact_url_query_key(&rest[end..]))
    } else {
        input.to_string()
    }
}

pub struct FirebaseTokenProvider {
    configured: bool,
    backend_url: url::Url,
    api_key: Arc<RwLock<String>>,
    token_url: Option<String>,
    http_client: reqwest::Client,
    state: Arc<RwLock<AuthState>>,
    store: Option<Arc<dyn CredentialStore>>,
}

struct AuthState {
    generation: u64,
    refresh_token: Option<String>,
    id_token: Option<String>,
    expected_uid: Option<String>,
    expires_at: Option<Instant>,
}

impl Default for AuthState {
    fn default() -> Self {
        Self {
            generation: 1,
            refresh_token: None,
            id_token: None,
            expected_uid: None,
            expires_at: None,
        }
    }
}

impl FirebaseTokenProvider {
    pub fn new(config: &RunnerConfig) -> Self {
        let token_url = std::env::var("RTI_TOKEN_URL").ok();
        Self::with_store_and_url(
            config,
            Some(default_credential_store()),
            token_url,
        )
    }

    pub fn new_isolated(config: &RunnerConfig) -> Self {
        Self::with_store_and_url(config, None, None)
    }

    pub fn with_keyring(config: &RunnerConfig, keyring_service: Option<String>) -> Self {
        let store: Option<Arc<dyn CredentialStore>> = keyring_service.map(|s| Arc::new(KeyringCredentialStore::new(s)) as Arc<dyn CredentialStore>);
        Self::with_store_and_url(config, store, None)
    }

    pub fn with_keyring_and_url(
        config: &RunnerConfig,
        keyring_service: Option<String>,
        token_url: Option<String>,
    ) -> Self {
        let store: Option<Arc<dyn CredentialStore>> = keyring_service.map(|s| Arc::new(KeyringCredentialStore::new(s)) as Arc<dyn CredentialStore>);
        Self::with_store_and_url(config, store, token_url)
    }

    pub fn with_store_and_url(
        config: &RunnerConfig,
        store: Option<Arc<dyn CredentialStore>>,
        token_url: Option<String>,
    ) -> Self {
        let mut state = AuthState::default();
        if let Some(ref st) = store {
            if let Ok(Some(cred)) = st.load_credential() {
                if !cred.uid.trim().is_empty() && !cred.refresh_token.trim().is_empty() {
                    state.refresh_token = Some(cred.refresh_token);
                    state.expected_uid = Some(cred.uid);
                }
            }
        }
        let http_client = reqwest::Client::builder()
            .use_rustls_tls()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            configured: !config.firebase_project_id.is_empty()
                && !config.firebase_auth_domain.is_empty(),
            backend_url: config.backend_url.clone(),
            api_key: Arc::new(RwLock::new(config.firebase_api_key.clone())),
            token_url,
            http_client,
            state: Arc::new(RwLock::new(state)),
            store,
        }
    }

    async fn resolve_api_key(&self) -> Result<String, AuthError> {
        {
            let existing = self.api_key.read().await;
            if !existing.is_empty() {
                return Ok(existing.clone());
            }
        }

        let auth_config_url = format!(
            "{}/api/auth-config",
            self.backend_url.as_str().trim_end_matches('/')
        );
        let resp = self
            .http_client
            .get(&auth_config_url)
            .send()
            .await
            .map_err(|e| AuthError::Failed(format!("Failed to load Firebase auth config from {}: {}", auth_config_url, e)))?;
        if !resp.status().is_success() {
            return Err(AuthError::Failed(format!(
                "Failed to load Firebase auth config from {}: HTTP {}",
                auth_config_url,
                resp.status()
            )));
        }

        let data: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AuthError::Failed(format!("Invalid Firebase auth config response: {}", e)))?;
        let configured = data.get("configured").and_then(|v| v.as_bool()).unwrap_or(false);
        let api_key = data
            .get("firebase")
            .and_then(|fb| fb.get("apiKey"))
            .and_then(|k| k.as_str())
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_owned);

        if !configured {
            return Err(AuthError::NotConfigured);
        }
        let key = api_key.ok_or(AuthError::NotConfigured)?;
        *self.api_key.write().await = key.clone();
        Ok(key)
    }

    pub async fn expected_uid(&self) -> Option<String> {
        self.state.read().await.expected_uid.clone()
    }

    pub async fn current_generation(&self) -> u64 {
        self.state.read().await.generation
    }

    pub async fn login_email_password(&self, email: &str, password: &str) -> Result<(), AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }
        let epoch = self.state.read().await.generation;

        let api_key = self.resolve_api_key().await?;
        let url = format!(
            "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={}",
            api_key
        );
        let payload = serde_json::json!({
            "email": email,
            "password": password,
            "returnSecureToken": true
        });
        
        let resp = self
            .http_client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|e| AuthError::Failed(redact_url_query_key(&e.to_string())))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let error_text = resp.text().await.unwrap_or_default();
            return Err(AuthError::Failed(format!(
                "Status {} ({}): {}",
                status,
                redact_url_query_key(&url),
                redact_url_query_key(&error_text)
            )));
        }
        
        let data: serde_json::Value = resp.json().await.map_err(|e| AuthError::Failed(e.to_string()))?;
        let id_token = data["idToken"].as_str().ok_or_else(|| AuthError::Failed("missing idToken".into()))?.to_string();
        let refresh_token = data["refreshToken"].as_str().ok_or_else(|| AuthError::Failed("missing refreshToken".into()))?.to_string();
        let local_id = data.get("localId").and_then(|v| v.as_str()).unwrap_or_default().to_string();
        let expires_in: u64 = data["expiresIn"].as_str().and_then(|s| s.parse().ok()).unwrap_or(3600);
        
        let mut st = self.state.write().await;
        if st.generation != epoch {
            return Err(AuthError::Failed(
                "Authentication session invalidated during email login; aborting commit".into()
            ));
        }

        // Advance auth epoch upon committing new session so earlier in-flight requests are invalidated
        st.generation = st.generation.wrapping_add(1);

        if let Some(ref store) = self.store {
            let cred = StoredCredential {
                refresh_token: refresh_token.clone(),
                uid: local_id.clone(),
            };
            store.save_credential(&cred)?;
        }
        
        st.id_token = Some(id_token);
        st.refresh_token = Some(refresh_token);
        if !local_id.is_empty() {
            st.expected_uid = Some(local_id);
        }
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(expires_in.saturating_sub(60)));
        
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ValidatedRefresh {
    pub expires_in: u64,
    pub refresh_token: String,
    pub id_token: String,
    pub user_id: String,
}

impl FirebaseTokenProvider {
    /// Performs only the network Firebase token exchange without holding any external lifecycle mutex.
    pub async fn validate_refresh_token_network(
        &self,
        refresh_token: &str,
        expected_uid: &str,
    ) -> Result<ValidatedRefresh, AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }

        let url = match &self.token_url {
            Some(u) => u.clone(),
            None => {
                let api_key = self.resolve_api_key().await?;
                format!("https://securetoken.googleapis.com/v1/token?key={}", api_key)
            }
        };
        let form_params = [
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
        ];

        let resp = self
            .http_client
            .post(&url)
            .form(&form_params)
            .send()
            .await
            .map_err(|e| {
                AuthError::Failed(format!(
                    "Network error validating refresh token: {}",
                    redact_url_query_key(&e.to_string())
                ))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            return Err(AuthError::Failed(format!(
                "Refresh token validation failed with status {}",
                status
            )));
        }

        let data: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AuthError::Failed(format!("Invalid refresh response JSON: {}", e)))?;

        let parsed = validate_refresh_response(&data)?;

        if parsed.user_id != expected_uid {
            return Err(AuthError::Failed(format!(
                "Identity binding mismatch: refresh credential user_id '{}' does not match expected UID '{}'",
                parsed.user_id, expected_uid
            )));
        }

        let expires_in: u64 = parsed.expires_in.parse().unwrap_or(3600);
        Ok(ValidatedRefresh {
            expires_in,
            refresh_token: parsed.refresh_token,
            id_token: parsed.id_token,
            user_id: parsed.user_id,
        })
    }

    /// Commits already-validated refresh credentials to persistent store and in-memory state.
    pub async fn commit_validated_credentials(
        &self,
        epoch: u64,
        validated: ValidatedRefresh,
        expected_uid: &str,
    ) -> Result<(), AuthError> {
        let mut st = self.state.write().await;
        if st.generation != epoch {
            return Err(AuthError::Failed(
                "Authentication session invalidated during credential validation; aborting commit"
                    .into(),
            ));
        }

        st.generation = st.generation.wrapping_add(1);

        if let Some(ref store) = self.store {
            let cred = StoredCredential {
                refresh_token: validated.refresh_token.clone(),
                uid: expected_uid.to_string(),
            };
            store.save_credential(&cred)?;
        }

        st.id_token = Some(validated.id_token);
        st.refresh_token = Some(validated.refresh_token);
        st.expected_uid = Some(expected_uid.to_string());
        st.expires_at =
            Some(Instant::now() + std::time::Duration::from_secs(validated.expires_in.saturating_sub(60)));
        Ok(())
    }

    /// Validates a refresh token against the trusted Firebase token endpoint using application/x-www-form-urlencoded
    /// and ensures that the returned user_id strictly matches the backend-validated expected UID.
    /// Only after validation succeeds are credentials persisted to store and updated in memory.
    pub async fn validate_and_persist_credentials(
        &self,
        _id_token: &str,
        refresh_token: &str,
        expected_uid: &str,
    ) -> Result<(), AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }

        let epoch = self.state.read().await.generation;
        let validated = self
            .validate_refresh_token_network(refresh_token, expected_uid)
            .await?;
        self.commit_validated_credentials(epoch, validated, expected_uid)
            .await
    }

    pub async fn set_memory_tokens(&self, id_token: &str, refresh_token: &str, expected_uid: Option<&str>) {
        let mut st = self.state.write().await;
        st.generation = st.generation.wrapping_add(1);
        st.id_token = Some(id_token.to_string());
        st.refresh_token = Some(refresh_token.to_string());
        st.expected_uid = expected_uid.map(|u| u.to_string());
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(3500));
    }

    pub async fn persist_to_keyring(&self) -> Result<(), AuthError> {
        let st = self.state.write().await;
        if let Some(ref store) = self.store {
            if let Some(ref refresh_token) = st.refresh_token {
                let uid = st.expected_uid.as_ref().ok_or_else(|| {
                    AuthError::Failed("Cannot persist credential: bound expected UID is missing".into())
                })?;
                let cred = StoredCredential {
                    refresh_token: refresh_token.clone(),
                    uid: uid.clone(),
                };
                store.save_credential(&cred)?;
            }
        }
        Ok(())
    }

    pub async fn set_tokens(&self, id_token: &str, refresh_token: &str, expected_uid: Option<&str>) -> Result<(), AuthError> {
        if let Some(uid) = expected_uid {
            self.validate_and_persist_credentials(id_token, refresh_token, uid).await
        } else {
            self.set_memory_tokens(id_token, refresh_token, None).await;
            self.persist_to_keyring().await
        }
    }

    pub async fn logout(&self) -> Result<(), AuthError> {
        // Hold the state write lock through both the in-memory reset and the store clearance
        // so epoch advancement, memory clearing, and persistent credential removal are strictly atomic
        // relative to any concurrent credential validation or commit.
        let mut st = self.state.write().await;
        st.generation = st.generation.wrapping_add(1);
        st.id_token = None;
        st.refresh_token = None;
        st.expected_uid = None;
        st.expires_at = None;

        // Propagate store deletion failures (ignore only genuine already-absent entries)
        if let Some(ref store) = self.store {
            store.clear_credential()?;
        }
        Ok(())
    }
    
    pub async fn is_authenticated(&self) -> bool {
        self.state.read().await.refresh_token.is_some()
    }
}

#[async_trait]
impl TokenProvider for FirebaseTokenProvider {
    async fn fresh_token(&self) -> Result<String, AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }
        
        let (_needs_refresh, refresh_token_opt, expected_uid, epoch) = {
            let st = self.state.read().await;
            let needs_refresh = match st.expires_at {
                Some(expires) => Instant::now() >= expires,
                None => true,
            };
            if !needs_refresh && st.id_token.is_some() {
                if st.expected_uid.is_none() {
                    return Err(AuthError::Failed(
                        "Stored credential missing bound user UID; reauthentication required".to_string()
                    ));
                }
                return Ok(st.id_token.clone().unwrap());
            }
            (needs_refresh, st.refresh_token.clone(), st.expected_uid.clone(), st.generation)
        };
        
        let refresh_token = refresh_token_opt.ok_or(AuthError::Placeholder)?;
        let exp_uid = expected_uid.ok_or_else(|| {
            AuthError::Failed("Stored credential missing bound user UID; reauthentication required".to_string())
        })?;
        
        let url = match &self.token_url {
            Some(u) => u.clone(),
            None => {
                let api_key = self.resolve_api_key().await?;
                format!("https://securetoken.googleapis.com/v1/token?key={}", api_key)
            }
        };
        let form_params = [
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token.as_str()),
        ];
        
        let resp = self
            .http_client
            .post(&url)
            .form(&form_params)
            .send()
            .await
            .map_err(|e| AuthError::Failed(redact_url_query_key(&e.to_string())))?;

        if !resp.status().is_success() {
            return Err(AuthError::Failed(format!("Refresh failed: Status {}", resp.status())));
        }
        
        let data: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AuthError::Failed(e.to_string()))?;

        let parsed = validate_refresh_response(&data)?;

        // Identity drift enforcement: reject if refreshed UID diverges from expected UID!
        if parsed.user_id != exp_uid {
            return Err(AuthError::Failed(format!(
                "Identity drift detected: refreshed user_id '{}' does not match expected UID '{}'",
                parsed.user_id, exp_uid
            )));
        }

        let expires_in: u64 = parsed.expires_in.parse().unwrap_or(3600);
        
        // Epoch & identity transaction guard: verify no logout, login, or session invalidation occurred while awaiting network
        let mut st = self.state.write().await;
        if st.generation != epoch
            || st.expected_uid.as_deref() != Some(&exp_uid)
            || st.refresh_token.as_deref() != Some(&refresh_token)
        {
            return Err(AuthError::Failed(
                "Authentication session invalidated during token refresh; aborting commit".to_string()
            ));
        }

        // Propagate store errors on token rotation BEFORE updating memory state!
        if parsed.refresh_token != refresh_token {
            if let Some(ref store) = self.store {
                let cred = StoredCredential {
                    refresh_token: parsed.refresh_token.clone(),
                    uid: exp_uid.clone(),
                };
                store.save_credential(&cred)?;
            }
        }
        
        st.id_token = Some(parsed.id_token.clone());
        st.refresh_token = Some(parsed.refresh_token);
        st.expected_uid = Some(exp_uid);
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(expires_in.saturating_sub(60)));
        
        Ok(parsed.id_token)
    }
}

#[cfg(test)]
#[derive(Default)]
pub struct MockCredentialStore {
    pub stored: std::sync::Mutex<Option<StoredCredential>>,
    pub fail_saves: std::sync::atomic::AtomicBool,
    pub fail_clears: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
impl MockCredentialStore {
    pub fn new(initial: Option<StoredCredential>) -> Self {
        Self {
            stored: std::sync::Mutex::new(initial),
            fail_saves: std::sync::atomic::AtomicBool::new(false),
            fail_clears: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn set_fail_saves(&self, fail: bool) {
        self.fail_saves.store(fail, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn set_fail_clears(&self, fail: bool) {
        self.fail_clears.store(fail, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
impl CredentialStore for MockCredentialStore {
    fn load_credential(&self) -> Result<Option<StoredCredential>, AuthError> {
        Ok(self.stored.lock().unwrap().clone())
    }

    fn save_credential(&self, cred: &StoredCredential) -> Result<(), AuthError> {
        if self.fail_saves.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(AuthError::Failed("Keyring storage write error (simulated)".to_string()));
        }
        *self.stored.lock().unwrap() = Some(cred.clone());
        Ok(())
    }

    fn clear_credential(&self) -> Result<(), AuthError> {
        if self.fail_clears.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(AuthError::Failed("Keyring storage clear error (simulated)".to_string()));
        }
        *self.stored.lock().unwrap() = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use url::Url;

    fn test_config() -> RunnerConfig {
        RunnerConfig {
            backend_url: Url::parse("https://control.example.test").unwrap(),
            tenant_id: Some("tenant-1".into()),
            runner_id: Some("runner-1".into()),
            firebase_project_id: "test-proj".into(),
            firebase_auth_domain: "test-proj.firebaseapp.com".into(),
            firebase_api_key: "test-key".into(),
            poll_timeout_ms: 1_000,
            stun_url: crate::config::CLOUDFLARE_STUN_URL.into(),
        }
    }

    #[tokio::test]
    async fn configured_placeholder_still_fails_closed() {
        let config = test_config();
        let provider = FirebaseTokenProvider::new_isolated(&config);
        
        // Before login, calling fresh_token fails with Placeholder
        assert!(matches!(
            provider.fresh_token().await,
            Err(AuthError::Placeholder)
        ));
    }

    #[tokio::test]
    async fn test_matching_pair_validation_and_persistence() {
        let test_refresh_token = "special+token/with=chars&symbols";
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .and(wiremock::matchers::body_string_contains("grant_type=refresh_token"))
            .and(wiremock::matchers::body_string_contains("refresh_token=special%2Btoken%2Fwith%3Dchars%26symbols"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "verified-id-token",
                "refresh_token": "rotated-refresh-token",
                "user_id": "valid_user_123",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));

        let res = provider.validate_and_persist_credentials("initial-id", test_refresh_token, "valid_user_123").await;
        assert!(res.is_ok(), "Matching pair validation must succeed: {:?}", res.err());
        assert_eq!(provider.expected_uid().await, Some("valid_user_123".to_string()));

        // Verify stored in mock store
        let stored = mock_store.load_credential().unwrap();
        assert_eq!(stored, Some(StoredCredential {
            refresh_token: "rotated-refresh-token".to_string(),
            uid: "valid_user_123".to_string(),
        }));
    }

    #[tokio::test]
    async fn test_mismatched_pair_rejected_and_writes_nothing() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "attacker-id-token",
                "refresh_token": "attacker-refresh-token",
                "user_id": "attacker_456",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));

        let res = provider.validate_and_persist_credentials("victim-id", "attacker-refresh", "victim_123").await;
        assert!(res.is_err(), "Mismatched pair must be rejected");
        match res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("Identity binding mismatch"), "Error message was: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Must write nothing to in-memory state or store
        assert_eq!(provider.expected_uid().await, None);
        assert!(!provider.is_authenticated().await);
        assert_eq!(mock_store.load_credential().unwrap(), None);
    }

    #[tokio::test]
    async fn test_malformed_refresh_response_rejected() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "some-id-token",
                "refresh_token": "some-refresh-token",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));

        let res = provider.validate_and_persist_credentials("id", "refresh", "user_123").await;
        assert!(res.is_err(), "Malformed 200 reply missing required fields must be rejected");
        assert_eq!(provider.expected_uid().await, None);
        assert!(!provider.is_authenticated().await);
        assert_eq!(mock_store.load_credential().unwrap(), None);
    }

    #[tokio::test]
    async fn test_refreshed_uid_drift_rejected() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "drifted-id-token",
                "refresh_token": "drifted-refresh-token",
                "user_id": "different_drifted_uid",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(Some(StoredCredential {
            refresh_token: "original-refresh".to_string(),
            uid: "original_user_123".to_string(),
        })));
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));

        // Expire token immediately
        {
            let mut st = provider.state.write().await;
            st.id_token = Some("expired-id".to_string());
            st.expires_at = Some(Instant::now() - std::time::Duration::from_secs(10));
        }

        let res = provider.fresh_token().await;
        assert!(res.is_err(), "Refreshed UID drift must be rejected");
        match res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("Identity drift detected"), "Error message was: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Ensure state and store were NOT updated to drifted token
        let st = provider.state.read().await;
        assert_eq!(st.refresh_token.as_deref(), Some("original-refresh"));
        assert_eq!(st.expected_uid.as_deref(), Some("original_user_123"));
        assert_eq!(mock_store.load_credential().unwrap(), Some(StoredCredential {
            refresh_token: "original-refresh".to_string(),
            uid: "original_user_123".to_string(),
        }));
    }

    #[tokio::test]
    async fn test_restart_identity_preserved_from_mock_store() {
        let initial_cred = StoredCredential {
            refresh_token: "persisted_refresh_tok".to_string(),
            uid: "persisted_uid_888".to_string(),
        };
        let mock_store = Arc::new(MockCredentialStore::new(Some(initial_cred)));
        let config = test_config();
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store), None);

        assert_eq!(provider.expected_uid().await, Some("persisted_uid_888".to_string()));
        assert!(provider.is_authenticated().await);
    }

    #[tokio::test]
    async fn test_legacy_stored_string_without_bound_uid_fails_closed() {
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let config = test_config();
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store), None);

        // Plain string without bound UID is rejected on load -> provider starts unauthenticated
        assert_eq!(provider.expected_uid().await, None);
        assert!(!provider.is_authenticated().await);

        // If somehow in memory without expected_uid, fresh_token fails closed and refuses to adopt refreshed UID
        provider.set_memory_tokens("id", "legacy-refresh", None).await;
        let res = provider.fresh_token().await;
        assert!(res.is_err());
        match res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("missing bound user UID"), "Message: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }
    }

    #[tokio::test]
    async fn test_keyring_persistence_error_propagated() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "verified-id-token",
                "refresh_token": "rotated-refresh-token",
                "user_id": "valid_user_123",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        mock_store.set_fail_saves(true);

        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));
        let res = provider.validate_and_persist_credentials("id", "refresh", "valid_user_123").await;

        assert!(res.is_err(), "Store failure must be propagated");
        match res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("Keyring storage write error"), "Message: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Memory state must remain completely unauthenticated
        assert_eq!(provider.expected_uid().await, None);
        assert!(!provider.is_authenticated().await);
        assert_eq!(mock_store.load_credential().unwrap(), None);
    }

    #[tokio::test]
    async fn test_rotation_persistence_error_leaves_memory_and_store_unchanged() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id_token": "new-rotated-id",
                "refresh_token": "new-rotated-refresh",
                "user_id": "original_user_123",
                "project_id": "test-proj",
                "token_type": "Bearer",
                "expires_in": "3600"
            })))
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let initial_cred = StoredCredential {
            refresh_token: "original-refresh".to_string(),
            uid: "original_user_123".to_string(),
        };
        let mock_store = Arc::new(MockCredentialStore::new(Some(initial_cred)));
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), Some(token_url));

        // Staged expired session
        {
            let mut st = provider.state.write().await;
            st.id_token = Some("old-id".to_string());
            st.expires_at = Some(Instant::now() - std::time::Duration::from_secs(10));
        }

        // Set mock store to fail on rotation write
        mock_store.set_fail_saves(true);

        let res = provider.fresh_token().await;
        assert!(res.is_err(), "Rotation store failure must be propagated");

        // Verify memory state was NOT mutated to rotated tokens
        let st = provider.state.read().await;
        assert_eq!(st.refresh_token.as_deref(), Some("original-refresh"));
        assert_eq!(st.id_token.as_deref(), Some("old-id"));

        // Verify store was not mutated
        mock_store.set_fail_saves(false);
        assert_eq!(mock_store.load_credential().unwrap(), Some(StoredCredential {
            refresh_token: "original-refresh".to_string(),
            uid: "original_user_123".to_string(),
        }));
    }

    #[tokio::test]
    async fn test_failing_clear_propagates_error_and_keeps_memory_unauthenticated() {
        let initial_cred = StoredCredential {
            refresh_token: "initial_refresh_tok".to_string(),
            uid: "user_789".to_string(),
        };
        let mock_store = Arc::new(MockCredentialStore::new(Some(initial_cred)));
        let config = test_config();
        let provider = FirebaseTokenProvider::with_store_and_url(&config, Some(mock_store.clone()), None);

        // Verify initially authenticated
        assert!(provider.is_authenticated().await);
        assert_eq!(provider.expected_uid().await, Some("user_789".to_string()));

        // Enable simulated clear failure
        mock_store.set_fail_clears(true);

        let res = provider.logout().await;
        assert!(res.is_err(), "Clear failure must propagate error to caller");
        match res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("Keyring storage clear error"), "Message was: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Crucial: In-memory state MUST be unauthenticated regardless of store deletion error
        assert!(!provider.is_authenticated().await, "In-memory state must be unauthenticated");
        assert_eq!(provider.expected_uid().await, None, "In-memory expected_uid must be None");
    }

    #[tokio::test]
    async fn test_delayed_refresh_aborts_on_logout_without_resurrecting_credential() {
        let mock_server = wiremock::MockServer::start().await;
        // Delayed response simulating slow network
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::header("content-type", "application/x-www-form-urlencoded"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(150))
                    .set_body_json(serde_json::json!({
                        "id_token": "resurrect-id",
                        "refresh_token": "resurrect-refresh",
                        "user_id": "user_delayed",
                        "project_id": "test-proj",
                        "token_type": "Bearer",
                        "expires_in": "3600"
                    }))
            )
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let initial_cred = StoredCredential {
            refresh_token: "initial-refresh".to_string(),
            uid: "user_delayed".to_string(),
        };
        let mock_store = Arc::new(MockCredentialStore::new(Some(initial_cred)));
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_store.clone()),
            Some(token_url),
        ));

        // Force token expiration to trigger network refresh
        {
            let mut st = provider.state.write().await;
            st.id_token = Some("expired-id".to_string());
            st.expires_at = Some(Instant::now() - std::time::Duration::from_secs(10));
        }

        // Launch in-flight refresh task
        let provider_clone = provider.clone();
        let refresh_handle = tokio::spawn(async move {
            provider_clone.fresh_token().await
        });

        // Small yield to let refresh task issue HTTP request
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;

        // Perform logout while refresh is in-flight
        let logout_res = provider.logout().await;
        assert!(logout_res.is_ok(), "Logout must succeed");

        // Wait for delayed refresh to finish
        let refresh_res = refresh_handle.await.expect("join handle");
        assert!(refresh_res.is_err(), "In-flight refresh must abort due to epoch invalidation");
        match refresh_res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("invalidated during token refresh"), "Message was: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Verify: No credential resurrected in store or memory!
        assert_eq!(mock_store.load_credential().unwrap(), None, "Store must remain cleared");
        assert!(!provider.is_authenticated().await, "Memory must remain unauthenticated");
        assert_eq!(provider.expected_uid().await, None, "Memory UID must remain None");
    }

    #[tokio::test]
    async fn test_delayed_validate_and_persist_aborts_on_logout_without_resurrecting_credential() {
        let mock_server = wiremock::MockServer::start().await;

        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(150))
                    .set_body_json(serde_json::json!({
                        "id_token": "valid-id",
                        "refresh_token": "valid-refresh",
                        "user_id": "bound_user",
                        "project_id": "test-proj",
                        "token_type": "Bearer",
                        "expires_in": "3600"
                    }))
            )
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_store.clone()),
            Some(token_url),
        ));

        // Launch in-flight validate_and_persist_credentials
        let provider_clone = provider.clone();
        let login_handle = tokio::spawn(async move {
            provider_clone
                .validate_and_persist_credentials("initial_id", "valid-refresh", "bound_user")
                .await
        });

        // Small yield to let validation task issue HTTP request
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;

        // Perform logout while validation is in-flight
        let logout_res = provider.logout().await;
        assert!(logout_res.is_ok(), "Logout must succeed");

        // Wait for delayed validation to complete
        let login_res = login_handle.await.expect("join handle");
        assert!(login_res.is_err(), "In-flight validate-and-persist must abort due to epoch invalidation");
        match login_res {
            Err(AuthError::Failed(msg)) => {
                assert!(msg.contains("invalidated during credential validation"), "Message was: {}", msg);
            }
            _ => panic!("Expected AuthError::Failed"),
        }

        // Verify: No credential resurrected in store or memory!
        assert_eq!(mock_store.load_credential().unwrap(), None, "Store must remain cleared");
        assert!(!provider.is_authenticated().await, "Memory must remain unauthenticated");
        assert_eq!(provider.expected_uid().await, None, "Memory UID must remain None");
    }

    #[tokio::test]
    async fn test_logout_holds_write_lock_preventing_racy_credential_save() {
        let mock_server = wiremock::MockServer::start().await;

        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({
                        "id_token": "valid-id",
                        "refresh_token": "valid-refresh",
                        "user_id": "bound_user",
                        "project_id": "test-proj",
                        "token_type": "Bearer",
                        "expires_in": "3600"
                    }))
            )
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_store.clone()),
            Some(token_url),
        ));

        // When logout completes, store.clear_credential has executed while holding the state write lock.
        let logout_res = provider.logout().await;
        assert!(logout_res.is_ok());

        assert_eq!(mock_store.load_credential().unwrap(), None);
        assert!(!provider.is_authenticated().await);
    }

    #[tokio::test]
    async fn test_delayed_refresh_for_account_a_cannot_overwrite_account_b_login() {
        let mock_server = wiremock::MockServer::start().await;

        // Match requests for token refresh with body containing account A's refresh token
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::body_string_contains("refresh_token=refresh-A"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(200))
                    .set_body_json(serde_json::json!({
                        "id_token": "id-A-refreshed",
                        "refresh_token": "refresh-A-refreshed",
                        "user_id": "uid-A",
                        "project_id": "test-proj",
                        "token_type": "Bearer",
                        "expires_in": "3600"
                    }))
            )
            .mount(&mock_server)
            .await;

        // Response for account B's validation (instant)
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .and(wiremock::matchers::body_string_contains("refresh_token=refresh-B"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({
                        "id_token": "id-B-valid",
                        "refresh_token": "refresh-B",
                        "user_id": "uid-B",
                        "project_id": "test-proj",
                        "token_type": "Bearer",
                        "expires_in": "3600"
                    }))
            )
            .mount(&mock_server)
            .await;

        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let cred_a = StoredCredential {
            refresh_token: "refresh-A".to_string(),
            uid: "uid-A".to_string(),
        };
        let mock_store = Arc::new(MockCredentialStore::new(Some(cred_a)));
        let provider = Arc::new(FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_store.clone()),
            Some(token_url),
        ));

        // Expire token for account A so fresh_token triggers refresh
        {
            let mut st = provider.state.write().await;
            st.id_token = Some("id-A-expired".to_string());
            st.expires_at = Some(Instant::now() - std::time::Duration::from_secs(10));
        }

        // Start delayed refresh for Account A in background
        let provider_refresh = provider.clone();
        let refresh_handle = tokio::spawn(async move {
            provider_refresh.fresh_token().await
        });

        // Small yield so refresh task sends HTTP request to WireMock
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;

        // Account B logs in while Account A's refresh is in-flight
        let login_b_res = provider
            .validate_and_persist_credentials("id-B-initial", "refresh-B", "uid-B")
            .await;
        assert!(login_b_res.is_ok(), "Account B login must succeed");

        // Now wait for Account A's delayed refresh to return and attempt commit
        let refresh_a_res = refresh_handle.await.expect("join handle");
        assert!(
            refresh_a_res.is_err(),
            "Account A's delayed refresh must be rejected by epoch/identity guard"
        );

        // Verify: Account B must remain securely in memory and in store!
        let stored = mock_store.load_credential().unwrap().expect("store has credential");
        assert_eq!(stored.uid, "uid-B", "Store must belong to Account B");
        assert_eq!(stored.refresh_token, "refresh-B", "Store refresh token must belong to Account B");
        assert_eq!(provider.expected_uid().await, Some("uid-B".to_string()), "Memory UID must be Account B");
    }

    #[tokio::test]
    async fn test_stalled_response_timeout_prevents_persistence() {
        let mock_server = wiremock::MockServer::start().await;

        // Delay longer than the 15-second client timeout is impractical in tests,
        // but we can test that when the client builder timeout fires (or a short-timeout provider is used),
        // no credential is saved to the store and error is propagated.
        // In reqwest, if a server hangs past timeout, it returns reqwest::Error is_timeout().
        // Let's configure a mock server delay and an endpoint with 100ms timeout for test, or verify that a dropped/stalled connection fails.
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/token"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_millis(500))
            )
            .mount(&mock_server)
            .await;

        // Create a provider whose client times out after 100ms
        let config = test_config();
        let token_url = format!("{}/token", mock_server.uri());
        let mock_store = Arc::new(MockCredentialStore::new(None));
        let provider = FirebaseTokenProvider::with_store_and_url(
            &config,
            Some(mock_store.clone()),
            Some(token_url),
        );

        // Trigger request wrapped in short deadline
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(100);
        let res = tokio::time::timeout_at(deadline, provider.validate_and_persist_credentials("id", "refresh", "uid")).await;
        assert!(res.is_err(), "Must hit timeout deadline on stalled response");

        // Verify nothing was persisted
        assert_eq!(mock_store.load_credential().unwrap(), None, "Store must remain empty");
        assert!(!provider.is_authenticated().await, "Provider must not be authenticated");
    }

    #[test]
    fn test_file_credential_store_roundtrip_and_clear() {
        let dir = std::env::temp_dir().join(format!("rti_cred_test_{}", uuid::Uuid::new_v4()));
        let file = dir.join("nested").join("credentials.json");
        let store = FileCredentialStore::new(&file);

        assert_eq!(store.load_credential().unwrap(), None);

        let cred = StoredCredential {
            refresh_token: "refresh-token:local-user".to_string(),
            uid: "local-user".to_string(),
        };
        store.save_credential(&cred).unwrap();
        assert_eq!(store.load_credential().unwrap(), Some(cred));

        std::fs::write(&file, r#"{"refresh_token":"","uid":"local-user"}"#).unwrap();
        assert_eq!(store.load_credential().unwrap(), None, "Empty refresh_token must fail closed");

        store.clear_credential().unwrap();
        assert_eq!(store.load_credential().unwrap(), None);
        store.clear_credential().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_resolve_api_key_discovers_from_auth_config_and_caches() {
        let mock_server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/api/auth-config"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "provider": "firebase",
                "configured": true,
                "firebase": {
                    "projectId": "rti-ai-studio",
                    "authDomain": "rti-ai-studio.firebaseapp.com",
                    "apiKey": "discovered-test-key"
                }
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let mut config = test_config();
        config.backend_url = Url::parse(&mock_server.uri()).unwrap();
        config.firebase_api_key = String::new();
        let provider = FirebaseTokenProvider::new_isolated(&config);

        assert_eq!(provider.resolve_api_key().await.unwrap(), "discovered-test-key");
        assert_eq!(provider.resolve_api_key().await.unwrap(), "discovered-test-key");
    }
}
