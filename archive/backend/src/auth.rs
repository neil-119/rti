use std::sync::Arc;

use async_trait::async_trait;

use crate::config::Config;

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
    pub async fn new(project_id: &str) -> Self {
        let auth = firebase_auth::FirebaseAuth::new(project_id).await;
        Self { auth }
    }
}

#[async_trait]
impl AuthVerifier for FirebaseJwksVerifier {
    async fn verify(&self, bearer: &str) -> Result<TokenIdentity, String> {
        let token = bearer
            .strip_prefix("Bearer ")
            .ok_or_else(|| "authentication failed".to_string())?;

        let user: firebase_auth::FirebaseUser = self.auth.verify(token).map_err(|_| {
            tracing::warn!("Firebase token verification rejected");
            "authentication failed".to_string()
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
        let (tenant_id, uid) = token
            .split_once(':')
            .ok_or_else(|| "invalid test bearer token".to_string())?;
        if tenant_id.trim().is_empty() || uid.trim().is_empty() {
            return Err("invalid test bearer token".to_string());
        }
        Ok(TokenIdentity {
            uid: uid.trim().to_string(),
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
            .ok_or_else(|| "authentication failed".to_string())?;
        
        // Test tokens are formatted as `tenant_id:uid`. Firebase JWTs are base64url and contain no colons.
        if token.contains(':') {
            self.test.verify(bearer).await
        } else {
            self.firebase.verify(bearer).await
        }
    }
}

pub async fn make_verifier(config: &Config) -> std::io::Result<Arc<dyn AuthVerifier>> {
    let project_id = config.firebase_project_id.as_deref().map(str::trim).filter(|v| !v.is_empty());

    if config.allow_test_auth {
        if let Some(pid) = project_id {
            return Ok(Arc::new(CompositeVerifier {
                firebase: FirebaseJwksVerifier::new(pid).await,
                test: TestAuthVerifier,
            }));
        }
        return Ok(Arc::new(TestAuthVerifier));
    }

    let pid = project_id.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "RTI_FIREBASE_PROJECT_ID is required when test auth is disabled",
        )
    })?;
    Ok(Arc::new(FirebaseJwksVerifier::new(pid).await))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn production_verifier_requires_a_firebase_project() {
        let mut config = Config::test();
        config.allow_test_auth = false;
        config.firebase_project_id = None;

        assert!(make_verifier(&config).await.is_err());
    }

    #[tokio::test]
    async fn test_verifier_rejects_malformed_tokens() {
        let verifier = TestAuthVerifier;
        for bearer in [
            "Bearer token-without-colon",
            "Bearer :uid",
            "Bearer tenant:",
        ] {
            assert!(verifier.verify(bearer).await.is_err());
        }
    }
}
