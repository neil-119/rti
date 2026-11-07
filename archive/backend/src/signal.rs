use serde_json::Value;

use crate::error::{ApiError, Result};
use crate::models::{SignalCreate, SignalMessage};

pub const MAX_METADATA_BYTES: usize = 64 * 1024;
/// Max accepted payload for outbound control-plane messages.
pub const MAX_PAYLOAD_BYTES: usize = 128 * 1024;
pub const MAX_SIGNAL_LABEL_BYTES: usize = 128;
/// Maximum per-scalar string length (sized for signaling metadata, not assets).
const MAX_STRING_CHARS: usize = 16 * 1024;
/// Maximum object/array nesting depth.
const MAX_DEPTH: usize = 8;
/// Maximum total number of JSON values in a payload.
const MAX_VALUES: usize = 512;
const FORBIDDEN_KEYS: [&str; 11] = [
    "asset", "model", "file", "image", "video", "audio", "media", "blob", "bytes", "binary",
    "raw_data",
];

/// Builds a signaling message, enforcing the "metadata only" rule: the cloud API
/// relays WebRTC signaling metadata (offers/answers/ICE candidate metadata) but
/// never asset or model bytes.
pub fn build_message(tenant_id: &str, dto: SignalCreate) -> Result<SignalMessage> {
    validate_signal_label("room_id", &dto.room_id)?;
    validate_signal_label("kind", &dto.kind)?;
    validate_signal_label("from_peer", &dto.from_peer)?;
    if let Some(to_peer) = dto.to_peer.as_deref() {
        validate_signal_label("to_peer", to_peer)?;
    }
    validate_control_payload(&dto.metadata, MAX_METADATA_BYTES)?;
    Ok(SignalMessage::new(tenant_id, dto))
}

pub fn validate_signal_label(field: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > MAX_SIGNAL_LABEL_BYTES
        || !value.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'@' | b'+')
        })
    {
        return Err(ApiError::BadRequest(format!(
            "{field} must be 1-{MAX_SIGNAL_LABEL_BYTES} ASCII identifier characters"
        )));
    }
    Ok(())
}

/// Validates a control-plane payload (signaling metadata or outbound job
/// payload): bounded serialized size and no binary/asset/model keys that would
/// indicate media bytes being smuggled over the API or signaling routes.
pub fn validate_control_payload(v: &Value, max_bytes: usize) -> Result<()> {
    if serde_json::to_vec(v).map_err(err_internal)?.len() > max_bytes {
        return Err(ApiError::BadRequest(
            "control-plane payload exceeds size limit; media assets are not supported".to_string(),
        ));
    }
    let mut count = 0usize;
    validate_control_value(v, 1, &mut count)
}

fn validate_control_value(v: &Value, depth: usize, count: &mut usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(ApiError::BadRequest(
            "control-plane payload exceeds nesting depth limit".to_string(),
        ));
    }
    *count += 1;
    if *count > MAX_VALUES {
        return Err(ApiError::BadRequest(
            "control-plane payload has too many values".to_string(),
        ));
    }
    match v {
        Value::String(s) => {
            if s.chars().count() > MAX_STRING_CHARS {
                return Err(ApiError::BadRequest(
                    "control-plane scalar string exceeds length limit; media assets are not supported"
                        .to_string(),
                ));
            }
            if looks_like_encoded_blob(s) {
                return Err(ApiError::BadRequest(
                    "control-plane payload must not carry base64/data-URL binary values"
                        .to_string(),
                ));
            }
        }
        Value::Object(map) => {
            for (k, value) in map {
                let key = k.to_lowercase();
                if FORBIDDEN_KEYS.iter().any(|f| key.contains(f)) {
                    return Err(ApiError::BadRequest(format!(
                        "control-plane payload must not carry media/asset bytes (key '{k}')"
                    )));
                }
                validate_control_value(value, depth + 1, count)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                validate_control_value(item, depth + 1, count)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Detects base64 / data-URL / binary-looking scalar strings that are not part
/// of legitimate WebRTC signaling metadata (e.g. SDP), which contain non-base64
/// punctuation such as `.` and `:`.
fn looks_like_encoded_blob(s: &str) -> bool {
    if s.starts_with("data:") || s.contains('\u{0}') {
        return true;
    }
    if s.len() < 64 {
        return false;
    }
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    compact.len() >= 64
        && compact
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '-' | '_'))
}

fn err_internal<E: std::fmt::Display>(e: E) -> ApiError {
    ApiError::Internal(e.to_string())
}
