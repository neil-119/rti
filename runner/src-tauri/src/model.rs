use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_METADATA_BYTES: usize = 64 * 1024;
const FORBIDDEN_KEYS: [&str; 11] = [
    "asset", "model", "file", "image", "video", "audio", "media", "blob", "bytes", "binary",
    "raw_data",
];

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Job {
    pub id: String,
    pub job_type: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OutboundMessage {
    pub id: String,
    pub kind: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Inbox {
    #[serde(default)]
    pub jobs: Vec<Job>,
    #[serde(default)]
    pub messages: Vec<OutboundMessage>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AckRequest {
    #[serde(default)]
    pub job_ids: Vec<String>,
    #[serde(default)]
    pub message_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AckResponse {
    pub jobs_acked: usize,
    pub messages_acked: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunnerMessageRequest {
    pub client_message_id: String,
    pub kind: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RunnerMessageResponse {
    pub id: String,
    pub client_message_id: String,
    pub created: bool,
}

pub fn validate_runner_message(request: &RunnerMessageRequest) -> Result<(), String> {
    validate_identifier("client_message_id", &request.client_message_id)?;
    validate_identifier("kind", &request.kind)?;
    validate_metadata(&request.payload)
}

pub fn validate_metadata(value: &Value) -> Result<(), String> {
    if serde_json::to_vec(value)
        .map_err(|_| "metadata could not serialize".to_string())?
        .len()
        > MAX_METADATA_BYTES
    {
        return Err("metadata exceeds 64 KiB".into());
    }
    walk(value, 0)
}

fn validate_identifier(name: &str, value: &str) -> Result<(), String> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
    {
        return Err(format!("{name} must be a 1-128 byte ASCII identifier"));
    }
    Ok(())
}

fn walk(value: &Value, depth: usize) -> Result<(), String> {
    if depth > 8 {
        return Err("metadata nesting exceeds limit".into());
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let lower = key.to_ascii_lowercase();
                let is_safe_id_ref = matches!(
                    lower.as_str(),
                    "asset_id" | "model_id" | "latent_tail_asset_id"
                ) && (child.is_string() || child.is_null());
                if !is_safe_id_ref
                    && FORBIDDEN_KEYS
                        .iter()
                        .any(|forbidden| lower.contains(forbidden))
                {
                    return Err(format!(
                        "metadata key '{key}' is not control-plane metadata"
                    ));
                }
                walk(child, depth + 1)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                walk(item, depth + 1)?;
            }
        }
        Value::String(text) if text.starts_with("data:") || text.contains('\0') => {
            return Err("metadata contains a binary-looking value".into());
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_data_plane_metadata() {
        let request = RunnerMessageRequest {
            client_message_id: "m-1".into(),
            kind: "runner.received".into(),
            payload: serde_json::json!({"asset": {"bytes": [1, 2]}}),
        };
        assert!(validate_runner_message(&request).is_err());
    }

    #[test]
    fn accepts_bounded_control_metadata() {
        let request = RunnerMessageRequest {
            client_message_id: "m-1".into(),
            kind: "runner.received".into(),
            payload: serde_json::json!({"job_id": "j-1", "state": "received"}),
        };
        assert!(validate_runner_message(&request).is_ok());
    }

    #[test]
    fn accepts_job_complete_with_asset_id_and_model_id() {
        let request = RunnerMessageRequest {
            client_message_id: "done-j-1".into(),
            kind: "job_complete".into(),
            payload: serde_json::json!({
                "job_id": "j-1",
                "take_id": "t-1",
                "asset_id": "minimax_h3_1234.mp4",
                "latent_tail_asset_id": "latent_tail_minimax_h3_1234.safetensors",
                "model_id": "minimax-h3-fl2va-int8.safetensors",
                "status": "completed"
            }),
        };
        assert!(validate_runner_message(&request).is_ok());

        let request_null_tail = RunnerMessageRequest {
            client_message_id: "done-j-2".into(),
            kind: "job_complete".into(),
            payload: serde_json::json!({
                "job_id": "j-2",
                "take_id": "t-2",
                "asset_id": "minimax_h3_5678.mp4",
                "latent_tail_asset_id": null,
                "status": "completed"
            }),
        };
        assert!(validate_runner_message(&request_null_tail).is_ok());
    }
}
