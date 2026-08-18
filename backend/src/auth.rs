use std::sync::Arc;

use async_trait::async_trait;

use crate::config::Config;

pub const TEST_IDENTITY: &str = "test-user@rti.local";

#[derive(Debug, Clone)]
pub struct TokenIdentity {
    pub uid: String,
    pub email: Option<String>,
    pub project_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TokenClaims {
    pub uid: String,
    pub tenant_id: String,
    pub email: Option<String>,
    pub project_id: Option<String>,
}

#[async_trait]
pub trait AuthVerifier: Send + Sync {
    async fn verify(&self, bearer: &str) -> Result<TokenIdentity, String>;
}

pub struct FirebaseJwksVerifier {
    auth: firebase_auth::FirebaseAuth,
}

impl FirebaseJwksVerifier {
    pub async fn new(project_id: Option<String>) -> Self {
        let pid = project_id.unwrap_or_default();
        let auth = firebase_auth::FirebaseAuth::new(&pid).await;
        Self { auth }
    }
}

#[async_trait]
impl AuthVerifier for FirebaseJwksVerifier {
    async fn verify(&self, bearer: &str) -> Result<TokenIdentity, String> {
        let token = bearer
            .strip_prefix("Bearer ")
            .ok_or_else(|| "missing bearer token".to_string())?;

        let user: firebase_auth::FirebaseUser = self
            .auth
            .verify(token)
            .map_err(|e| {
                tracing::error!("Firebase verification failed: {e}");
                format!("firebase verification failed: {e}")
            })?;

        Ok(TokenIdentity {
            uid: user.sub,
            email: user.email,
            project_id: None,
        })
    }
}

/// Test-only identity verifier. Any bearer token of the form `Bearer <tenant>:<uid>`
/// is accepted. Only ever mounted when `RTI_ALLOW_TEST_AUTH=true`.
pub struct TestAuthVerifier;

#[async_trait]
impl AuthVerifier for TestAuthVerifier {
    async fn verify(&self, bearer: &str) -> Result<TokenIdentity, String> {
        let token = bearer
            .strip_prefix("Bearer ")
            .ok_or_else(|| "missing bearer token".to_string())?;
        let mut parts = token.splitn(2, ':');
        let _tenant_id = parts.next().unwrap_or_default().trim().to_string(); // Ignored now
        let uid = parts
            .next()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| TEST_IDENTITY.to_string());
        Ok(TokenIdentity {
            uid,
            email: None,
            project_id: None,
        })
    }
}

pub struct CompositeVerifier {
    firebase: FirebaseJwksVerifier,
    test: TestAuthVerifier,
}

#[async_trait]
impl AuthVerifier for CompositeVerifier {
    async fn verify(&self, bearer: &str) -> Result<TokenIdentity, String> {
        let token = bearer
            .strip_prefix("Bearer ")
            .ok_or_else(|| "missing bearer token".to_string())?;
        
        // JWTs start with eyJ (base64 for {"). If it looks like a JWT, use Firebase.
        // Also if it doesn't contain a colon, it might be a Firebase token.
        // We will try Firebase first if it starts with 'eyJ'.
        if token.starts_with("eyJ") {
            self.firebase.verify(bearer).await
        } else {
            self.test.verify(bearer).await
        }
    }
}

pub async fn make_verifier(config: &Config) -> Arc<dyn AuthVerifier> {
    let firebase = FirebaseJwksVerifier::new(config.firebase_project_id.clone()).await;
    if config.allow_test_auth {
        Arc::new(CompositeVerifier {
            firebase,
            test: TestAuthVerifier,
        })
    } else {
        Arc::new(firebase)
    }
}
