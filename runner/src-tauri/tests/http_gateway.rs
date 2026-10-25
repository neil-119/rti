use std::sync::Arc;

use async_trait::async_trait;
use rti_runner::auth::{AuthError, TokenProvider};
use rti_runner::config::RunnerConfig;
use rti_runner::gateway::ControlPlane;
use rti_runner::gateway::HttpControlPlane;
use url::Url;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

struct MockTokenProvider {
    token: Result<String, AuthError>,
}

#[async_trait]
impl TokenProvider for MockTokenProvider {
    async fn fresh_token(&self) -> Result<String, AuthError> {
        self.token.clone()
    }
}

fn test_config(url: Url) -> RunnerConfig {
    RunnerConfig {
        backend_url: url,
        tenant_id: Some("test-tenant".into()),
        runner_id: Some("test-runner".into()),
        firebase_project_id: "p".into(),
        firebase_auth_domain: "d".into(),
        firebase_api_key: "k".into(),
        poll_timeout_ms: 1000,
        stun_url: "stun:stun.cloudflare.com:3478".into(),
    }
}

#[tokio::test]
async fn poll_uses_current_token_and_tenant_header() {
    let mock_server = MockServer::start().await;
    let config = test_config(Url::parse(&mock_server.uri()).unwrap());

    Mock::given(method("GET"))
        .and(path("/runners/test-runner/inbox"))
        .and(header("authorization", "Bearer my-fresh-token"))
        .and(header("x-rti-tenant-id", "test-tenant"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "jobs": [],
            "messages": []
        })))
        .expect(1)
        .mount(&mock_server)
        .await;

    let provider = Arc::new(MockTokenProvider {
        token: Ok("my-fresh-token".into()),
    });

    let plane = HttpControlPlane::new(
        &config,
        provider,
        "test-tenant".into(),
        "test-runner".into(),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let result = plane.poll().await;

    assert!(
        result.is_ok(),
        "poll must match the authenticated tenant request"
    );
}

#[tokio::test]
async fn failed_absent_auth_configuration() {
    let mock_server = MockServer::start().await;
    let config = test_config(Url::parse(&mock_server.uri()).unwrap());
    let provider = Arc::new(MockTokenProvider {
        token: Err(AuthError::NotConfigured),
    });

    let plane = HttpControlPlane::new(
        &config,
        provider,
        "test-tenant".into(),
        "test-runner".into(),
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    );
    let result = plane.poll().await;
    assert!(matches!(
        result,
        Err(rti_runner::gateway::ControlError::Unauthenticated)
    ));
}

#[test]
fn standalone_asset_server_is_disabled_and_does_not_bind_port() {
    // Calling start_asset_server_standalone() should return immediately
    rti_runner::start_asset_server_standalone();

    // Verify port 13338 is not bound
    let listener = std::net::TcpListener::bind("127.0.0.1:13338");
    assert!(
        listener.is_ok(),
        "Port 13338 must remain unbound and available"
    );
}
