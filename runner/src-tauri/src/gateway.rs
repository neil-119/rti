use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{HeaderName, AUTHORIZATION};
use reqwest::Client;
use thiserror::Error;
use url::Url;

use crate::auth::TokenProvider;
use crate::config::RunnerConfig;
use crate::model::{
    validate_runner_message, AckRequest, AckResponse, Inbox, RunnerMessageRequest,
    RunnerMessageResponse,
};

#[derive(Debug, Error)]
pub enum ControlError {
    #[error("runner authentication is unavailable")]
    Unauthenticated,
    #[error("invalid runner endpoint")]
    InvalidEndpoint,
    #[error("control-plane request failed")]
    Request,
    #[error("control-plane rejected the request with status {0}")]
    Rejected(u16),
    #[error("control-plane response was invalid")]
    Response,
    #[error("invalid runner metadata: {0}")]
    InvalidMetadata(String),
    #[error("runner inbox could not be stored durably")]
    Persistence,
}

#[async_trait]
pub trait ControlPlane: Send + Sync {
    async fn poll(&self) -> Result<Inbox, ControlError>;
    /// Ack means the runner received control metadata, never that it generated.
    async fn acknowledge(&self, request: AckRequest) -> Result<AckResponse, ControlError>;
    async fn send_message(
        &self,
        request: RunnerMessageRequest,
    ) -> Result<RunnerMessageResponse, ControlError>;
    fn auto_unload_models(&self) -> bool {
        false
    }
}

pub struct HttpControlPlane {
    client: Client,
    base_url: Url,
    runner_id: String,
    tenant_id: String,
    poll_timeout_ms: u64,
    token_provider: Arc<dyn TokenProvider>,
    pub auto_unload_models: Arc<std::sync::atomic::AtomicBool>,
}

impl HttpControlPlane {
    pub fn new(
        config: &RunnerConfig,
        token_provider: Arc<dyn TokenProvider>,
        tenant_id: String,
        runner_id: String,
        auto_unload_models: Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        let client = Client::builder()
            .use_rustls_tls()
            .timeout(Duration::from_millis(config.poll_timeout_ms + 5_000))
            .build()
            .expect("reqwest rustls client should be constructible");
        Self {
            client,
            base_url: config.backend_url.clone(),
            runner_id,
            tenant_id,
            poll_timeout_ms: config.poll_timeout_ms,
            token_provider,
            auto_unload_models,
        }
    }

    fn endpoint(&self, suffix: &str) -> Result<Url, ControlError> {
        let mut endpoint = self.base_url.clone();
        let mut segments = endpoint
            .path_segments_mut()
            .map_err(|_| ControlError::InvalidEndpoint)?;
        segments.pop_if_empty();
        segments.push("runners");
        // Url path segment APIs percent-encode this value; it cannot modify
        // the endpoint path or query even if an environment value is hostile.
        segments.push(&self.runner_id);
        segments.push(suffix);
        drop(segments);
        Ok(endpoint)
    }

    async fn bearer(&self) -> Result<String, ControlError> {
        let token = self
            .token_provider
            .fresh_token()
            .await
            .map_err(|_| ControlError::Unauthenticated)?;
        if token.trim().is_empty() {
            return Err(ControlError::Unauthenticated);
        }
        Ok(token)
    }

    async fn response_ok(response: reqwest::Response) -> Result<reqwest::Response, ControlError> {
        let status = response.status();
        if status.is_success() {
            Ok(response)
        } else {
            Err(ControlError::Rejected(status.as_u16()))
        }
    }
}

#[async_trait]
impl ControlPlane for HttpControlPlane {
    async fn poll(&self) -> Result<Inbox, ControlError> {
        let token = self.bearer().await?;
        let mut endpoint = self.endpoint("inbox")?;
        endpoint
            .query_pairs_mut()
            .append_pair("timeout_ms", &self.poll_timeout_ms.to_string());
        let response = self
            .client
            .get(endpoint)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        Self::response_ok(response)
            .await?
            .json()
            .await
            .map_err(|_| ControlError::Response)
    }

    async fn acknowledge(&self, request: AckRequest) -> Result<AckResponse, ControlError> {
        let token = self.bearer().await?;
        let response = self
            .client
            .post(self.endpoint("ack")?)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .json(&request)
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        Self::response_ok(response)
            .await?
            .json()
            .await
            .map_err(|_| ControlError::Response)
    }

    async fn send_message(
        &self,
        request: RunnerMessageRequest,
    ) -> Result<RunnerMessageResponse, ControlError> {
        validate_runner_message(&request).map_err(ControlError::InvalidMetadata)?;
        let token = self.bearer().await?;
        let response = self
            .client
            .post(self.endpoint("messages")?)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .json(&request)
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        Self::response_ok(response)
            .await?
            .json()
            .await
            .map_err(|_| ControlError::Response)
    }

    fn auto_unload_models(&self) -> bool {
        self.auto_unload_models.load(std::sync::atomic::Ordering::Relaxed)
    }
}
