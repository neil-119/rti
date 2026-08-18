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
        // TODO: Implement real Firebase authentication using a desktop-compatible OAuth flow.
        // Return a mocked token for now.
        Ok("mock_firebase_token".to_string())
    }
}
