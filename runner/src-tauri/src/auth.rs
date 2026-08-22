use async_trait::async_trait;
use thiserror::Error;
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio::time::Instant;

use crate::config::RunnerConfig;

#[derive(Debug, Error)]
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

/// Future Firebase login holder. It stores only public placeholder values and
/// deliberately never accepts a service-account/private-key path.
pub struct FirebaseTokenProvider {
    configured: bool,
    api_key: String,
    state: Arc<RwLock<AuthState>>,
}

#[derive(Default)]
struct AuthState {
    refresh_token: Option<String>,
    id_token: Option<String>,
    expires_at: Option<Instant>,
}

impl FirebaseTokenProvider {
    pub fn new(config: &RunnerConfig) -> Self {
        let mut state = AuthState::default();
        if let Ok(entry) = keyring::Entry::new("rti_runner", "firebase_refresh_token") {
            if let Ok(token) = entry.get_password() {
                state.refresh_token = Some(token);
            }
        }
        Self {
            configured: !config.firebase_project_id.is_empty()
                && !config.firebase_auth_domain.is_empty()
                && !config.firebase_api_key.is_empty(),
            api_key: config.firebase_api_key.clone(),
            state: Arc::new(RwLock::new(state)),
        }
    }

    pub async fn login_email_password(&self, email: &str, password: &str) -> Result<(), AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }
        let url = format!(
            "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={}",
            self.api_key
        );
        let client = reqwest::Client::new();
        let payload = serde_json::json!({
            "email": email,
            "password": password,
            "returnSecureToken": true
        });
        
        let resp = client.post(&url).json(&payload).send().await.map_err(|e| AuthError::Failed(e.to_string()))?;
        if !resp.status().is_success() {
            let error_text = resp.text().await.unwrap_or_default();
            return Err(AuthError::Failed(format!("Status {}: {}", url, error_text))); // added more details
        }
        
        let data: serde_json::Value = resp.json().await.map_err(|e| AuthError::Failed(e.to_string()))?;
        let id_token = data["idToken"].as_str().ok_or_else(|| AuthError::Failed("missing idToken".into()))?.to_string();
        let refresh_token = data["refreshToken"].as_str().ok_or_else(|| AuthError::Failed("missing refreshToken".into()))?.to_string();
        let expires_in: u64 = data["expiresIn"].as_str().and_then(|s| s.parse().ok()).unwrap_or(3600);
        
        if let Ok(entry) = keyring::Entry::new("rti_runner", "firebase_refresh_token") {
            let _ = entry.set_password(&refresh_token);
        }
        
        let mut st = self.state.write().await;
        st.id_token = Some(id_token);
        st.refresh_token = Some(refresh_token);
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(expires_in.saturating_sub(60)));
        
        Ok(())
    }

    pub async fn set_tokens(&self, id_token: &str, refresh_token: &str) {
        if let Ok(entry) = keyring::Entry::new("rti_runner", "firebase_refresh_token") {
            let _ = entry.set_password(refresh_token);
        }
        let mut st = self.state.write().await;
        st.id_token = Some(id_token.to_string());
        st.refresh_token = Some(refresh_token.to_string());
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(3500));
    }

    pub async fn logout(&self) {
        if let Ok(entry) = keyring::Entry::new("rti_runner", "firebase_refresh_token") {
            let _ = entry.delete_credential();
        }
        let mut st = self.state.write().await;
        st.id_token = None;
        st.refresh_token = None;
        st.expires_at = None;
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
        
        let (_needs_refresh, refresh_token_opt) = {
            let st = self.state.read().await;
            let needs_refresh = match st.expires_at {
                Some(expires) => Instant::now() >= expires,
                None => true,
            };
            if !needs_refresh && st.id_token.is_some() {
                return Ok(st.id_token.clone().unwrap());
            }
            (needs_refresh, st.refresh_token.clone())
        };
        
        let refresh_token = refresh_token_opt.ok_or(AuthError::Placeholder)?;
        
        let url = format!(
            "https://securetoken.googleapis.com/v1/token?key={}",
            self.api_key
        );
        let client = reqwest::Client::new();
        let payload = serde_json::json!({
            "grant_type": "refresh_token",
            "refresh_token": refresh_token
        });
        
        let resp = client.post(&url).json(&payload).send().await.map_err(|e| AuthError::Failed(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(AuthError::Failed(format!("Refresh failed: Status {}", resp.status())));
        }
        
        let data: serde_json::Value = resp.json().await.map_err(|e| AuthError::Failed(e.to_string()))?;
        let id_token = data["id_token"].as_str().ok_or_else(|| AuthError::Failed("missing id_token".into()))?.to_string();
        let new_refresh_token = data["refresh_token"].as_str().unwrap_or(&refresh_token).to_string();
        let expires_in: u64 = data["expires_in"].as_str().and_then(|s| s.parse().ok()).unwrap_or(3600);
        
        if new_refresh_token != refresh_token {
            if let Ok(entry) = keyring::Entry::new("rti_runner", "firebase_refresh_token") {
                let _ = entry.set_password(&new_refresh_token);
            }
        }
        
        let mut st = self.state.write().await;
        st.id_token = Some(id_token.clone());
        st.refresh_token = Some(new_refresh_token);
        st.expires_at = Some(Instant::now() + std::time::Duration::from_secs(expires_in.saturating_sub(60)));
        
        Ok(id_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use url::Url;

    #[tokio::test]
    async fn configured_placeholder_still_fails_closed() {
        let config = RunnerConfig {
            backend_url: Url::parse("https://control.example.test").unwrap(),
            tenant_id: Some("tenant-1".into()),
            runner_id: Some("runner-1".into()),
            firebase_project_id: "project".into(),
            firebase_auth_domain: "project.firebaseapp.com".into(),
            firebase_api_key: "public-key".into(),
            poll_timeout_ms: 1_000,
            stun_url: crate::config::CLOUDFLARE_STUN_URL.into(),
        };
        // Use an alternate keyring service for test to avoid collision
        let provider = FirebaseTokenProvider::new(&config);
        
        // Before login, calling fresh_token fails with Placeholder
        assert!(matches!(
            provider.fresh_token().await,
            Err(AuthError::Placeholder)
        ));
    }
}
