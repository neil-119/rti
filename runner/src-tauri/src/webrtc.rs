use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use webrtc::api::APIBuilder;
use webrtc::ice_transport::ice_server::RTCIceServer;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::peer_connection::RTCPeerConnection;

pub const MAX_TRANSFER_BYTES: u64 = 100 * 1024 * 1024;
pub const MAX_CHUNK_SIZE: u32 = 64 * 1024;

#[derive(Debug, Error)]
pub enum TransferError {
    #[error("transfer exceeded size limit")]
    TooLarge,
    #[error("integrity check failed")]
    DigestMismatch,
    #[error("invalid protocol message")]
    InvalidProtocol,
    #[error("transfer cancelled or timed out")]
    Cancelled,
    #[error("storage error: {0}")]
    Storage(String),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TransferMetadata {
    pub transfer_id: String,
    pub content_type: String,
    pub byte_length: u64,
    pub sha256: String,
    pub chunk_size: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type", content = "payload")]
#[serde(rename_all = "snake_case")]
pub enum ProtocolMessage {
    Metadata(TransferMetadata),
    State(TransferState),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TransferState {
    Ready,
    Complete,
    Error(String),
}

pub struct WebRtcTransport {
    pub connection: Arc<RTCPeerConnection>,
}

impl WebRtcTransport {
    pub async fn new() -> Result<Self, webrtc::Error> {
        let api = APIBuilder::new().build();
        let config = RTCConfiguration {
            ice_servers: vec![RTCIceServer {
                urls: vec!["stun:stun.cloudflare.com:3478".to_string()],
                ..Default::default()
            }],
            ..Default::default()
        };
        let connection = Arc::new(api.new_peer_connection(config).await?);
        Ok(Self { connection })
    }
}

pub fn get_cache_dir() -> Result<PathBuf, TransferError> {
    let directory = std::env::temp_dir().join("rti_cache");
    std::fs::create_dir_all(&directory)
        .map_err(|error| TransferError::Storage(error.to_string()))?;
    Ok(directory)
}

pub struct ReceiverSession {
    metadata: Option<TransferMetadata>,
    file: Option<File>,
    partial_path: Option<PathBuf>,
    received: u64,
    hasher: Sha256,
}

impl ReceiverSession {
    pub fn new() -> Self {
        Self {
            metadata: None,
            file: None,
            partial_path: None,
            received: 0,
            hasher: Sha256::new(),
        }
    }

    pub fn handle_metadata(&mut self, metadata: TransferMetadata) -> Result<(), TransferError> {
        if self.metadata.is_some() || metadata.byte_length > MAX_TRANSFER_BYTES {
            return Err(if metadata.byte_length > MAX_TRANSFER_BYTES {
                TransferError::TooLarge
            } else {
                TransferError::InvalidProtocol
            });
        }
        if metadata.chunk_size == 0 || metadata.chunk_size > MAX_CHUNK_SIZE {
            return Err(TransferError::InvalidProtocol);
        }
        if !valid_identifier(&metadata.transfer_id)
            || metadata.content_type.is_empty()
            || metadata.content_type.len() > 128
            || !metadata
                .content_type
                .bytes()
                .all(|byte| byte.is_ascii_graphic())
            || metadata.sha256.len() != 64
            || !metadata.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(TransferError::InvalidProtocol);
        }

        let directory = get_cache_dir()?;
        let partial_path = directory.join(format!("{}.part", metadata.transfer_id));
        let completed_path = directory.join(format!("{}.cache", metadata.transfer_id));
        if completed_path.exists() {
            return Err(TransferError::InvalidProtocol);
        }
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial_path)
            .map_err(|error| TransferError::Storage(error.to_string()))?;

        self.file = Some(file);
        self.partial_path = Some(partial_path);
        self.metadata = Some(metadata);
        Ok(())
    }

    pub fn handle_chunk(&mut self, data: &[u8]) -> Result<(), TransferError> {
        let metadata = self
            .metadata
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?;
        if data.len() > metadata.chunk_size as usize {
            return Err(TransferError::InvalidProtocol);
        }
        let next = self
            .received
            .checked_add(data.len() as u64)
            .ok_or(TransferError::TooLarge)?;
        if next > metadata.byte_length {
            return Err(TransferError::TooLarge);
        }
        self.file
            .as_mut()
            .ok_or(TransferError::InvalidProtocol)?
            .write_all(data)
            .map_err(|error| TransferError::Storage(error.to_string()))?;
        self.hasher.update(data);
        self.received = next;
        Ok(())
    }

    pub async fn finalize(&mut self) -> Result<PathBuf, TransferError> {
        let metadata = self
            .metadata
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?;
        let transfer_id = metadata.transfer_id.clone();
        let expected_length = metadata.byte_length;
        let expected_digest = metadata.sha256.clone();
        if self.received != expected_length {
            return Err(TransferError::InvalidProtocol);
        }
        let digest = format!("{:x}", self.hasher.clone().finalize());
        if !digest.eq_ignore_ascii_case(&expected_digest) {
            self.remove_partial();
            return Err(TransferError::DigestMismatch);
        }

        let file = self.file.take().ok_or(TransferError::InvalidProtocol)?;
        file.sync_all()
            .map_err(|error| TransferError::Storage(error.to_string()))?;
        drop(file);
        let partial_path = self
            .partial_path
            .as_ref()
            .ok_or(TransferError::InvalidProtocol)?
            .clone();
        let completed_path = get_cache_dir()?.join(format!("{transfer_id}.cache"));
        if let Err(error) = std::fs::rename(&partial_path, &completed_path) {
            self.remove_partial();
            return Err(TransferError::Storage(error.to_string()));
        }
        self.partial_path = None;
        Ok(completed_path)
    }

    fn remove_partial(&mut self) {
        self.file.take();
        if let Some(path) = self.partial_path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Default for ReceiverSession {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ReceiverSession {
    fn drop(&mut self) {
        self.remove_partial();
    }
}

fn valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata(transfer_id: &str, data: &[u8]) -> TransferMetadata {
        TransferMetadata {
            transfer_id: transfer_id.into(),
            content_type: "text/plain".into(),
            byte_length: data.len() as u64,
            sha256: format!("{:x}", Sha256::digest(data)),
            chunk_size: 1024,
        }
    }

    #[test]
    fn rejects_oversized_metadata() {
        let mut session = ReceiverSession::new();
        let mut value = metadata("oversized", b"");
        value.byte_length = MAX_TRANSFER_BYTES + 1;
        assert!(matches!(
            session.handle_metadata(value),
            Err(TransferError::TooLarge)
        ));
    }

    #[test]
    fn rejects_path_like_transfer_id() {
        let mut session = ReceiverSession::new();
        assert!(matches!(
            session.handle_metadata(metadata("../escape", b"hello")),
            Err(TransferError::InvalidProtocol)
        ));
    }

    #[tokio::test]
    async fn streams_verifies_and_saves() {
        let data = b"hello world";
        let id = format!("stream-test-{}", std::process::id());
        let mut session = ReceiverSession::new();
        session.handle_metadata(metadata(&id, data)).unwrap();
        session.handle_chunk(data).unwrap();
        let path = session.finalize().await.unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello world");
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn rejects_invalid_digest() {
        let data = b"hello world";
        let id = format!("digest-test-{}", std::process::id());
        let mut value = metadata(&id, data);
        value.sha256 = "0".repeat(64);
        let mut session = ReceiverSession::new();
        session.handle_metadata(value).unwrap();
        session.handle_chunk(data).unwrap();
        assert!(matches!(
            session.finalize().await,
            Err(TransferError::DigestMismatch)
        ));
    }

    #[tokio::test]
    async fn removes_partial_file_when_final_rename_fails() {
        let data = b"hello world";
        let id = format!("rename-test-{}", std::process::id());
        let mut session = ReceiverSession::new();
        session.handle_metadata(metadata(&id, data)).unwrap();
        session.handle_chunk(data).unwrap();

        let directory = get_cache_dir().unwrap();
        let partial_path = directory.join(format!("{id}.part"));
        let completed_path = directory.join(format!("{id}.cache"));
        std::fs::create_dir(&completed_path).unwrap();

        assert!(matches!(
            session.finalize().await,
            Err(TransferError::Storage(_))
        ));
        assert!(!partial_path.exists());
        std::fs::remove_dir(completed_path).unwrap();
    }
}
