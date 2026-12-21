use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::header::{HeaderName, AUTHORIZATION, CONTENT_LENGTH};
use reqwest::{Body, Client};
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;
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

const MAX_ASSET_BYTES: u64 = 250 * 1024 * 1024;

#[async_trait]
pub trait DataPlane: Send + Sync {
    async fn download_asset(
        &self,
        asset_ref: &str,
        dest_dir: &std::path::Path,
    ) -> Result<std::path::PathBuf, ControlError>;
    async fn upload_asset(
        &self,
        local_path: &std::path::Path,
        asset_id: &str,
    ) -> Result<(), ControlError>;
}

#[async_trait]
impl DataPlane for HttpControlPlane {
    async fn download_asset(
        &self,
        asset_ref: &str,
        dest_dir: &std::path::Path,
    ) -> Result<std::path::PathBuf, ControlError> {
        <Self as ControlPlane>::download_asset(self, asset_ref, dest_dir).await
    }

    async fn upload_asset(
        &self,
        local_path: &std::path::Path,
        asset_id: &str,
    ) -> Result<(), ControlError> {
        <Self as ControlPlane>::upload_asset(self, local_path, asset_id).await
    }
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
    async fn heartbeat(&self) -> Result<(), ControlError> {
        Ok(())
    }
    async fn download_asset(
        &self,
        _asset_ref: &str,
        _dest_dir: &std::path::Path,
    ) -> Result<std::path::PathBuf, ControlError> {
        Err(ControlError::Rejected(501))
    }
    async fn upload_asset(
        &self,
        _local_path: &std::path::Path,
        _asset_id: &str,
    ) -> Result<(), ControlError> {
        Ok(())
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

    async fn heartbeat(&self) -> Result<(), ControlError> {
        let token = self.bearer().await?;
        let response = self
            .client
            .post(self.endpoint("heartbeat")?)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .json(&serde_json::json!({ "status": "online" }))
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        Self::response_ok(response).await?;
        Ok(())
    }

    async fn download_asset(
        &self,
        asset_ref: &str,
        dest_dir: &std::path::Path,
    ) -> Result<std::path::PathBuf, ControlError> {
        let raw_file_name = parse_authorized_asset_filename(&self.base_url, asset_ref)?;
        let dest_path = crate::enclave::resolve_safe_path(dest_dir, &raw_file_name)
            .map_err(|e| ControlError::InvalidMetadata(e.to_string()))?;
        if dest_path.is_file() {
            return Ok(dest_path);
        }

        let mut asset_url = self.base_url.clone();
        {
            let mut segs = asset_url
                .path_segments_mut()
                .map_err(|_| ControlError::InvalidEndpoint)?;
            segs.pop_if_empty();
            segs.push("assets");
            segs.push(&raw_file_name);
        }

        let token = self.bearer().await?;
        let response = self
            .client
            .get(asset_url)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        let ok_resp = Self::response_ok(response).await?;
        if let Some(len) = ok_resp.content_length() {
            if len == 0 || len > MAX_ASSET_BYTES {
                return Err(ControlError::Response);
            }
        }

        let tmp_name = format!(".dl_{}_{}", uuid::Uuid::new_v4().simple(), raw_file_name);
        let tmp_path = crate::enclave::resolve_safe_path(dest_dir, &tmp_name)
            .map_err(|e| ControlError::InvalidMetadata(e.to_string()))?;

        let stream_result: Result<u64, ControlError> = async {
            let mut file = tokio::fs::File::create(&tmp_path)
                .await
                .map_err(|_| ControlError::Persistence)?;
            let mut stream = ok_resp.bytes_stream();
            let mut total_bytes: u64 = 0;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|_| ControlError::Response)?;
                total_bytes = total_bytes
                    .checked_add(chunk.len() as u64)
                    .ok_or(ControlError::Response)?;
                if total_bytes > MAX_ASSET_BYTES {
                    return Err(ControlError::Response);
                }
                file.write_all(&chunk)
                    .await
                    .map_err(|_| ControlError::Persistence)?;
            }
            file.flush().await.map_err(|_| ControlError::Persistence)?;
            Ok(total_bytes)
        }
        .await;

        let total_bytes = match stream_result {
            Ok(n) if n > 0 => n,
            Ok(_) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return Err(ControlError::Response);
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                return Err(err);
            }
        };
        let _ = total_bytes;

        if tokio::fs::rename(&tmp_path, &dest_path).await.is_err() {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(ControlError::Persistence);
        }
        Ok(dest_path)
    }

    async fn upload_asset(
        &self,
        local_path: &std::path::Path,
        asset_id: &str,
    ) -> Result<(), ControlError> {
        let safe_name = std::path::Path::new(asset_id)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .trim();
        if safe_name.is_empty() || !crate::enclave::is_allowed_media_file(safe_name) {
            return Err(ControlError::InvalidMetadata(format!(
                "Disallowed upload asset filename: {}",
                asset_id
            )));
        }

        let mut upload_url = self.base_url.clone();
        {
            let mut segs = upload_url
                .path_segments_mut()
                .map_err(|_| ControlError::InvalidEndpoint)?;
            segs.pop_if_empty();
            segs.push("runners");
            segs.push(&self.runner_id);
            segs.push("assets");
            segs.push(safe_name);
        }

        let meta = tokio::fs::metadata(local_path)
            .await
            .map_err(|_| ControlError::Persistence)?;
        let file_len = meta.len();
        if file_len == 0 || file_len > MAX_ASSET_BYTES {
            return Err(ControlError::InvalidMetadata(format!(
                "Asset size out of bounds ({} bytes) for upload",
                file_len
            )));
        }

        let file = tokio::fs::File::open(local_path)
            .await
            .map_err(|_| ControlError::Persistence)?;
        let stream = ReaderStream::new(file);
        let body = Body::wrap_stream(stream);

        let token = self.bearer().await?;
        let response = self
            .client
            .put(upload_url)
            .header(AUTHORIZATION, format!("Bearer {token}"))
            .header(
                HeaderName::from_static("x-rti-tenant-id"),
                self.tenant_id.as_str(),
            )
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .header(CONTENT_LENGTH, file_len)
            .body(body)
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .map_err(|_| ControlError::Request)?;
        let _ = Self::response_ok(response).await?;
        Ok(())
    }
}

/// Validates and extracts a safe media basename from an asset path or HTTP URL,
/// enforcing same-origin/port constraints against `base_url` to block SSRF.
pub fn parse_authorized_asset_filename(base_url: &Url, asset_ref: &str) -> Result<String, ControlError> {
    let trimmed = asset_ref.trim();
    let path_part = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let parsed = Url::parse(trimmed).map_err(|_| ControlError::InvalidEndpoint)?;
        if parsed.scheme() != base_url.scheme() {
            return Err(ControlError::InvalidEndpoint);
        }
        let expected_host = base_url.host_str().unwrap_or("");
        let incoming_host = parsed.host_str().unwrap_or("");
        let is_same_loopback = matches!(expected_host, "localhost" | "127.0.0.1")
            && matches!(incoming_host, "localhost" | "127.0.0.1");
        if incoming_host != expected_host && !is_same_loopback {
            return Err(ControlError::InvalidEndpoint);
        }
        if parsed.port_or_known_default() != base_url.port_or_known_default() {
            return Err(ControlError::InvalidEndpoint);
        }
        parsed.path().to_string()
    } else {
        if trimmed.contains("..") {
            return Err(ControlError::InvalidMetadata(
                "Path traversal rejected in asset reference".into(),
            ));
        }
        trimmed.split('?').next().unwrap_or(trimmed).to_string()
    };

    let raw_file_name = path_part.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if raw_file_name.is_empty() || !crate::enclave::is_allowed_media_file(raw_file_name) {
        return Err(ControlError::InvalidMetadata(format!(
            "Disallowed or invalid media asset reference: {}",
            raw_file_name
        )));
    }
    Ok(raw_file_name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_authorized_asset_filename_blocks_ssrf_and_traversal() {
        let base = Url::parse("http://localhost:8081").unwrap();
        assert_eq!(
            parse_authorized_asset_filename(&base, "http://127.0.0.1:8081/assets/frame_1.png").unwrap(),
            "frame_1.png"
        );
        assert_eq!(
            parse_authorized_asset_filename(&base, "/data/stitched/tail_2.wav").unwrap(),
            "tail_2.wav"
        );
        assert!(parse_authorized_asset_filename(&base, "http://evil.example/assets/frame_1.png").is_err());
        assert!(parse_authorized_asset_filename(&base, "https://localhost:8081/assets/frame_1.png").is_err());
        assert!(parse_authorized_asset_filename(&base, "http://localhost:9000/assets/frame_1.png").is_err());
        assert!(parse_authorized_asset_filename(&base, "../secrets/frame_1.png").is_err());
        assert!(parse_authorized_asset_filename(&base, "payload.exe").is_err());
    }
}
