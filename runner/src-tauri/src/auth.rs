use async_trait::async_trait;
use thiserror::Error;

use crate::config::RunnerConfig;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("Firebase credentials are not configured")]
    NotConfigured,
    #[error("Firebase interactive login is not implemented yet")]
    Placeholder,
}

#[async_trait]
pub trait TokenProvider: Send + Sync {
    async fn fresh_token(&self) -> Result<String, AuthError>;
}

/// Future Firebase login holder. It stores only public placeholder values and
/// deliberately never accepts a service-account/private-key path.
pub struct FirebaseTokenProvider {
    configured: bool,
}

impl FirebaseTokenProvider {
    pub fn new(config: &RunnerConfig) -> Self {
        Self {
            configured: !config.firebase_project_id.is_empty()
                && !config.firebase_auth_domain.is_empty()
                && !config.firebase_api_key.is_empty(),
        }
    }
}

#[async_trait]
impl TokenProvider for FirebaseTokenProvider {
    async fn fresh_token(&self) -> Result<String, AuthError> {
        if !self.configured {
            return Err(AuthError::NotConfigured);
        }
        // Public Firebase configuration is not a credential. Until the desktop
        // interactive login and refresh flow exists, never fabricate a bearer
        // token or issue an authenticated control-plane request.
        Err(AuthError::Placeholder)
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
            tenant_id: "tenant-1".into(),
            runner_id: "runner-1".into(),
            firebase_project_id: "project".into(),
            firebase_auth_domain: "project.firebaseapp.com".into(),
            firebase_api_key: "public-key".into(),
            poll_timeout_ms: 1_000,
            stun_url: crate::config::CLOUDFLARE_STUN_URL.into(),
        };
        let provider = FirebaseTokenProvider::new(&config);
        assert!(matches!(
            provider.fresh_token().await,
            Err(AuthError::Placeholder)
        ));
    }
}
