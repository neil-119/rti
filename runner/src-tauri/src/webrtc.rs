use std::sync::Arc;
use tokio::sync::Mutex;
use webrtc::api::APIBuilder;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::ice_transport::ice_server::RTCIceServer;
use webrtc::peer_connection::RTCPeerConnection;
use sha2::{Sha256, Digest};
use bytes::BytesMut;
use serde::{Serialize, Deserialize};
use thiserror::Error;
use std::path::PathBuf;
use tokio::io::AsyncWriteExt;

pub const MAX_TRANSFER_BYTES: u64 = 100 * 1024 * 1024; // 100 MB
pub const MAX_CHUNK_SIZE: u32 = 64 * 1024; // 64 KB

#[derive(Debug, Error)]
pub enum TransferError {
    #[error("Transfer exceeded size limit")]
    TooLarge,
    #[error("Integrity check failed")]
    DigestMismatch,
    #[error("Invalid protocol message")]
    InvalidProtocol,
    #[error("Transfer cancelled or timed out")]
    Cancelled,
    #[error("Storage error: {0}")]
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
pub enum ProtocolMessage {
    Metadata(TransferMetadata),
    State(TransferState),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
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
        
        // Use stun:stun.cloudflare.com:3478 as the only ICE server in current scope.
        // Do not add TURN, third-party relay, or cloud-storage fallback.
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

pub fn get_cache_dir() -> PathBuf {
    let dir = std::env::temp_dir().join("rti_cache");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

pub struct ReceiverSession {
    pub metadata: Option<TransferMetadata>,
    pub buffer: BytesMut,
    pub hasher: Sha256,
}

impl ReceiverSession {
    pub fn new() -> Self {
        Self {
            metadata: None,
            buffer: BytesMut::new(),
            hasher: Sha256::new(),
        }
    }

    pub fn handle_metadata(&mut self, metadata: TransferMetadata) -> Result<(), TransferError> {
        if metadata.byte_length > MAX_TRANSFER_BYTES {
            return Err(TransferError::TooLarge);
        }
        if metadata.chunk_size > MAX_CHUNK_SIZE {
            return Err(TransferError::InvalidProtocol);
        }
        self.metadata = Some(metadata);
        Ok(())
    }

    pub fn handle_chunk(&mut self, data: &[u8]) -> Result<(), TransferError> {
        let meta = self.metadata.as_ref().ok_or(TransferError::InvalidProtocol)?;
        
        if self.buffer.len() + data.len() > meta.byte_length as usize {
            return Err(TransferError::TooLarge);
        }
        
        self.buffer.extend_from_slice(data);
        self.hasher.update(data);
        
        Ok(())
    }

    pub async fn finalize(&mut self) -> Result<PathBuf, TransferError> {
        let meta = self.metadata.as_ref().ok_or(TransferError::InvalidProtocol)?;
        
        if self.buffer.len() != meta.byte_length as usize {
            return Err(TransferError::InvalidProtocol);
        }
        
        let hash = format!("{:x}", self.hasher.clone().finalize());
        if hash != meta.sha256 {
            return Err(TransferError::DigestMismatch);
        }
        
        let cache_path = get_cache_dir().join(format!("{}.cache", meta.transfer_id));
        let mut file = tokio::fs::File::create(&cache_path)
            .await
            .map_err(|e| TransferError::Storage(e.to_string()))?;
            
        file.write_all(&self.buffer)
            .await
            .map_err(|e| TransferError::Storage(e.to_string()))?;
            
        Ok(cache_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_oversized_metadata() {
        let mut session = ReceiverSession::new();
        let meta = TransferMetadata {
            transfer_id: "t-1".into(),
            content_type: "image/png".into(),
            byte_length: MAX_TRANSFER_BYTES + 1,
            sha256: "abc".into(),
            chunk_size: 1024,
        };
        let res = session.handle_metadata(meta);
        assert!(matches!(res, Err(TransferError::TooLarge)));
    }

    #[tokio::test]
    async fn verifies_digest_and_saves() {
        let mut session = ReceiverSession::new();
        let data = b"hello world";
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash = format!("{:x}", hasher.finalize());

        let meta = TransferMetadata {
            transfer_id: "t-2".into(),
            content_type: "text/plain".into(),
            byte_length: data.len() as u64,
            sha256: hash,
            chunk_size: 1024,
        };

        session.handle_metadata(meta).unwrap();
        session.handle_chunk(data).unwrap();
        
        let path = session.finalize().await.unwrap();
        assert!(path.exists());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello world");
        std::fs::remove_file(path).unwrap();
    }
    
    #[tokio::test]
    async fn rejects_invalid_digest() {
        let mut session = ReceiverSession::new();
        let data = b"hello world";

        let meta = TransferMetadata {
            transfer_id: "t-3".into(),
            content_type: "text/plain".into(),
            byte_length: data.len() as u64,
            sha256: "invalid_hash".into(),
            chunk_size: 1024,
        };

        session.handle_metadata(meta).unwrap();
        session.handle_chunk(data).unwrap();
        
        let res = session.finalize().await;
        assert!(matches!(res, Err(TransferError::DigestMismatch)));
    }
}
