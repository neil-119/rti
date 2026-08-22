use std::env;

use thiserror::Error;
use url::Url;

pub const CLOUDFLARE_STUN_URL: &str = "stun:stun.cloudflare.com:3478";

#[derive(Debug, Clone)]
pub struct RunnerConfig {
    pub backend_url: Url,
    pub tenant_id: Option<String>,
    pub runner_id: Option<String>,
    pub firebase_project_id: String,
    pub firebase_auth_domain: String,
    pub firebase_api_key: String,
    pub poll_timeout_ms: u64,
    pub stun_url: String,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("missing required environment variable: {0}")]
    Missing(&'static str),
    #[error("invalid {field}: {reason}")]
    Invalid { field: &'static str, reason: String },
}

fn required(key: &'static str) -> Result<String, ConfigError> {
    env::var(key)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .ok_or(ConfigError::Missing(key))
}

fn bounded_identifier(key: &'static str) -> Result<String, ConfigError> {
    let value = required(key)?;
    if value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
    {
        return Err(ConfigError::Invalid {
            field: key,
            reason: "must be a 1-128 byte ASCII identifier".into(),
        });
    }
    Ok(value)
}

impl RunnerConfig {
    pub fn from_env() -> Result<Self, ConfigError> {
        let backend_url =
            Url::parse(&required("RTI_BACKEND_URL")?).map_err(|error| ConfigError::Invalid {
                field: "RTI_BACKEND_URL",
                reason: error.to_string(),
            })?;
        if !matches!(backend_url.scheme(), "http" | "https") || backend_url.host_str().is_none() {
            return Err(ConfigError::Invalid {
                field: "RTI_BACKEND_URL",
                reason: "must be an absolute http(s) URL with a host".into(),
            });
        }
        let stun_url = env::var("RTI_STUN_URL").unwrap_or_else(|_| CLOUDFLARE_STUN_URL.into());
        if stun_url != CLOUDFLARE_STUN_URL {
            return Err(ConfigError::Invalid {
                field: "RTI_STUN_URL",
                reason: "only Cloudflare STUN is allowed".into(),
            });
        }
        let poll_timeout_ms = env::var("RTI_POLL_TIMEOUT_MS")
            .ok()
            .map(|value| {
                value.parse::<u64>().map_err(|_| ConfigError::Invalid {
                    field: "RTI_POLL_TIMEOUT_MS",
                    reason: "must be an integer".into(),
                })
            })
            .transpose()?
            .unwrap_or(20_000)
            .clamp(500, 30_000);
        Ok(Self {
            backend_url,
            tenant_id: bounded_identifier("RTI_TENANT_ID").ok(),
            runner_id: bounded_identifier("RTI_RUNNER_ID").ok(),
            firebase_project_id: required("RTI_FIREBASE_PROJECT_ID")?,
            firebase_auth_domain: required("RTI_FIREBASE_AUTH_DOMAIN")?,
            firebase_api_key: required("RTI_FIREBASE_API_KEY")?,
            poll_timeout_ms,
            stun_url,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloudflare_stun_is_fixed() {
        assert_eq!(CLOUDFLARE_STUN_URL, "stun:stun.cloudflare.com:3478");
    }
}
