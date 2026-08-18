use thiserror::Error;
use url::Url;

use crate::config::CLOUDFLARE_STUN_URL;

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("data-plane transfers must use a webrtc:// descriptor")]
    NonWebRtc,
    #[error("only Cloudflare STUN is allowed")]
    InvalidStun,
}

/// This is a policy gate, not a WebRTC transfer implementation. Real media,
/// previews, assets, and future model files may proceed only after a WebRTC
/// data channel/media track has been negotiated through this boundary.
pub fn validate_data_plane_descriptor(descriptor: &str) -> Result<(), TransportError> {
    let url = Url::parse(descriptor).map_err(|_| TransportError::NonWebRtc)?;
    if url.scheme() != "webrtc" {
        return Err(TransportError::NonWebRtc);
    }
    Ok(())
}

pub fn validate_stun(stun_url: &str) -> Result<(), TransportError> {
    if stun_url == CLOUDFLARE_STUN_URL {
        Ok(())
    } else {
        Err(TransportError::InvalidStun)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_webrtc_descriptors_are_data_plane_eligible() {
        assert!(validate_data_plane_descriptor("webrtc://peer/session").is_ok());
        assert!(validate_data_plane_descriptor("https://bucket.invalid/model").is_err());
        assert!(validate_data_plane_descriptor("blob:preview").is_err());
    }
}
