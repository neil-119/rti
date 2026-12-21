use std::env;

use thiserror::Error;
use url::Url;

pub const CLOUDFLARE_STUN_URL: &str = "stun:stun.cloudflare.com:3478";
pub const DEFAULT_BACKEND_URL: &str = "https://mcp.rti.ai";
pub const DEFAULT_FIREBASE_PROJECT_ID: &str = "rti-ai-studio";
pub const DEFAULT_FIREBASE_AUTH_DOMAIN: &str = "rti-ai-studio.firebaseapp.com";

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

fn env_or_default(key: &'static str, default: &str) -> String {
    env::var(key)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| default.to_owned())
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

/// Validates base URLs according to the RTI secure URL policy:
/// - Must parse as an absolute HTTP or HTTPS URL with a valid host
/// - Non-loopback hosts must use HTTPS to prevent plaintext credential exposure
/// - Explicit loopback development hosts (127.0.0.1, localhost, ::1) are permitted with HTTP
/// - Must not contain credentials (userinfo), URL fragments, or query parameters
pub fn validate_secure_base_url(raw: &str, field: &'static str) -> Result<Url, ConfigError> {
    let url = Url::parse(raw).map_err(|error| ConfigError::Invalid {
        field,
        reason: error.to_string(),
    })?;

    if !matches!(url.scheme(), "http" | "https") {
        return Err(ConfigError::Invalid {
            field,
            reason: "must be an http or https URL".into(),
        });
    }

    let host = url.host_str().ok_or_else(|| ConfigError::Invalid {
        field,
        reason: "URL must include a host".into(),
    })?;

    if !url.username().is_empty() || url.password().is_some() {
        return Err(ConfigError::Invalid {
            field,
            reason: "URL must not contain user credentials".into(),
        });
    }

    if url.fragment().is_some() {
        return Err(ConfigError::Invalid {
            field,
            reason: "base URL must not contain a fragment".into(),
        });
    }

    if url.query().is_some() {
        return Err(ConfigError::Invalid {
            field,
            reason: "base URL must not contain query parameters".into(),
        });
    }

    let is_loopback = host == "localhost"
        || host == "127.0.0.1"
        || host == "::1"
        || host == "[::1]";

    let is_lan = if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        match ip {
            std::net::IpAddr::V4(ipv4) => ipv4.is_loopback() || ipv4.is_private() || ipv4.is_link_local(),
            std::net::IpAddr::V6(ipv6) => ipv6.is_loopback(),
        }
    } else {
        false
    };

    if url.scheme() == "http" && !is_loopback && !is_lan {
        return Err(ConfigError::Invalid {
            field,
            reason: "non-loopback and non-LAN hosts must use HTTPS to prevent plaintext credential exposure".into(),
        });
    }

    Ok(url)
}

impl RunnerConfig {
    pub fn from_env() -> Result<Self, ConfigError> {
        let backend_raw = env_or_default("RTI_BACKEND_URL", DEFAULT_BACKEND_URL);
        let backend_url = validate_secure_base_url(&backend_raw, "RTI_BACKEND_URL")?;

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
            firebase_project_id: env_or_default("RTI_FIREBASE_PROJECT_ID", DEFAULT_FIREBASE_PROJECT_ID),
            firebase_auth_domain: env_or_default("RTI_FIREBASE_AUTH_DOMAIN", DEFAULT_FIREBASE_AUTH_DOMAIN),
            firebase_api_key: env_or_default("RTI_FIREBASE_API_KEY", ""),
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

    #[test]
    fn test_remote_http_rejected() {
        let res = validate_secure_base_url("http://api.example.com", "RTI_BACKEND_URL");
        assert!(res.is_err());
        assert!(res.unwrap_err().to_string().contains("must use HTTPS"));
    }

    #[test]
    fn test_remote_https_accepted() {
        let res = validate_secure_base_url("https://api.example.com:8443", "RTI_BACKEND_URL");
        assert!(res.is_ok());
    }

    #[test]
    fn test_loopback_and_lan_http_accepted() {
        assert!(validate_secure_base_url("http://127.0.0.1:8081", "RTI_BACKEND_URL").is_ok());
        assert!(validate_secure_base_url("http://localhost:8080", "RTI_FRONTEND_URL").is_ok());
        assert!(validate_secure_base_url("http://192.168.1.50:3000", "RTI_FRONTEND_URL").is_ok());
        assert!(validate_secure_base_url("http://10.0.0.5:8081", "RTI_BACKEND_URL").is_ok());
    }

    #[test]
    fn test_userinfo_and_fragment_rejected() {
        assert!(validate_secure_base_url("https://user:pass@api.example.com", "RTI_BACKEND_URL").is_err());
        assert!(validate_secure_base_url("https://api.example.com#section", "RTI_BACKEND_URL").is_err());
        assert!(validate_secure_base_url("https://api.example.com?query=1", "RTI_BACKEND_URL").is_err());
    }

    #[test]
    fn test_default_cloud_config_is_valid() {
        let url = validate_secure_base_url(DEFAULT_BACKEND_URL, "RTI_BACKEND_URL").unwrap();
        assert_eq!(url.as_str(), "https://mcp.rti.ai/");
        assert!(!DEFAULT_FIREBASE_PROJECT_ID.is_empty());
        assert!(DEFAULT_FIREBASE_AUTH_DOMAIN.ends_with(".firebaseapp.com"));
        assert_eq!(
            env_or_default("RTI_NONEXISTENT_TEST_VAR_9F3A", DEFAULT_BACKEND_URL),
            DEFAULT_BACKEND_URL
        );
    }
}
